"""Convert cuad-rag-eval artifacts (READ-ONLY) into generalized harness inputs.

Reads from the old repo:
  data/processed/contracts.jsonl      -> taskset.jsonl + sources.json
  data/processed/chunks.jsonl         -> chunk char offsets (citation hints, retrieval segments)
  data/processed/agent_outputs.jsonl  -> answers.jsonl (ReplayAdapter format)

Mapping (see PORTING_NOTES.md): task id = "<contract_id>::<clause_type>";
clause_type goes to task.metadata["category"]. Mirrors the old harness exactly:
only (contract, clause_type) pairs that have BOTH a gold label and an agent output
become tasks (the old scoring loop skipped outputs without gold).

Usage:
  python convert_cuad.py --cuad /path/to/cuad-rag-eval --out out/ [--run-name sonnet_k5]
"""

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuad", required=True, help="Path to cuad-rag-eval repo (read-only)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--run-name", default=None, help="Named run (agent_outputs_<name>.jsonl)")
    args = ap.parse_args()

    processed = Path(args.cuad) / "data" / "processed"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    contracts = {c["contract_id"]: c for c in load_jsonl(processed / "contracts.jsonl")}
    chunks_by_id = {c["chunk_id"]: c for c in load_jsonl(processed / "chunks.jsonl")}
    outputs_name = f"agent_outputs_{args.run_name}.jsonl" if args.run_name else "agent_outputs.jsonl"
    outputs = load_jsonl(processed / outputs_name)

    gold_lookup = {
        (cid, label["clause_type"]): label
        for cid, crec in contracts.items()
        for label in crec["gold_labels"]
    }

    tasks, answers = [], []
    skipped_no_gold = 0
    for out in outputs:
        cid, ct = out["contract_id"], out["clause_type"]
        gold = gold_lookup.get((cid, ct))
        if gold is None:
            skipped_no_gold += 1  # old harness skipped these too
            continue

        task_id = f"{cid}::{ct}"
        present = not gold["is_impossible"]
        spans = [
            {
                "source_id": cid,
                "start": a["answer_start"],
                "end": a["answer_start"] + len(a["text"]),
            }
            for a in gold["answers"]
        ]
        tasks.append(
            {
                "id": task_id,
                "input": out["question"],
                "source_ids": [cid],
                "ground_truth": {
                    "present": present,
                    "answers": [a["text"] for a in gold["answers"]] if present else [],
                    "spans": spans if present else [],
                },
                "metadata": {"category": ct},
            }
        )

        citations = []
        if out.get("supporting_clause_text"):
            src_chunk = chunks_by_id.get(out.get("source_citation") or "")
            citations.append(
                {
                    "source_id": cid,
                    "text": out["supporting_clause_text"],
                    "start": src_chunk["char_start"] if src_chunk else None,
                    "end": src_chunk["char_end"] if src_chunk else None,
                }
            )
        retrieved = [
            {
                "source_id": chunks_by_id[chid]["contract_id"],
                "start": chunks_by_id[chid]["char_start"],
                "end": chunks_by_id[chid]["char_end"],
            }
            for chid in out["retrieved_chunk_ids"]
            if chid in chunks_by_id  # old retrieval_recall skipped unknown ids
        ]
        answers.append(
            {
                "task_id": task_id,
                "answer": {
                    "found": not out["is_absent"],
                    "answer": out.get("answer"),
                    "citations": citations,
                    "retrieved": retrieved,
                    "input_tokens": out["input_tokens"],
                    "output_tokens": out["output_tokens"],
                    "latency_s": out["latency_s"],
                },
            }
        )

    sources = {cid: crec["context"] for cid, crec in contracts.items()}

    with (out_dir / "taskset.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")
    with (out_dir / "sources.json").open("w", encoding="utf-8") as f:
        json.dump(sources, f)

    print(f"Tasks: {len(tasks)}  (skipped {skipped_no_gold} outputs without gold labels)")
    print(f"Wrote taskset.jsonl, answers.jsonl, sources.json to {out_dir}")


if __name__ == "__main__":
    main()