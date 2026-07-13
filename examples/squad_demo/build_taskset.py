"""Build the SQuAD 2.0 demo task set (regeneration script).

The generated slice ships in examples/squad_demo/data/ so the quickstart runs
offline; this script documents exactly how it was produced and lets anyone rebuild
or resize it.

Downloads the official SQuAD 2.0 dev set (CC BY-SA 4.0) and slices a small,
deterministic task set:
- present tasks from answerable questions (verbatim answer spans in the paragraph)
- absent tasks from SQuAD's own unanswerable questions (is_impossible=true), so the
  FP-on-absent headline metric is measured, not UNMEASURED

Sources are individual paragraphs (source_id = "<title>_p<idx>"); ground-truth span
offsets are in paragraph coordinates, matching SQuAD's answer_start.

Usage:
  python build_taskset.py [--n-present 60] [--n-absent 60] [--n-articles 8]
"""

import argparse
import json
import urllib.request
from pathlib import Path

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-present", type=int, default=60)
    ap.add_argument("--n-absent", type=int, default=60)
    ap.add_argument("--n-articles", type=int, default=8)
    ap.add_argument("--input", default=None, help="Use a local dev-v2.0.json instead of downloading")
    args = ap.parse_args()

    if args.input:
        squad = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        print(f"Downloading {SQUAD_URL} ...")
        with urllib.request.urlopen(SQUAD_URL) as resp:
            squad = json.load(resp)

    sources: dict[str, str] = {}
    present, absent = [], []
    # Deterministic slice: first N articles, paragraphs and questions in file order,
    # with per-article quotas so every article contributes to the category breakdown.
    present_quota = -(-args.n_present // args.n_articles)  # ceil
    absent_quota = -(-args.n_absent // args.n_articles)
    for article in squad["data"][: args.n_articles]:
        title = article["title"]
        art_present = art_absent = 0
        for p_idx, para in enumerate(article["paragraphs"]):
            source_id = f"{title}_p{p_idx}"
            context = para["context"]
            sources[source_id] = context
            for qa in para["qas"]:
                if qa["is_impossible"]:
                    if art_absent >= absent_quota or len(absent) >= args.n_absent:
                        continue
                    art_absent += 1
                    absent.append(
                        {
                            "id": qa["id"],
                            "input": qa["question"],
                            "source_ids": [source_id],
                            "ground_truth": {"present": False, "answers": [], "spans": []},
                            "metadata": {"category": title},
                        }
                    )
                else:
                    if (
                        art_present >= present_quota
                        or len(present) >= args.n_present
                        or not qa["answers"]
                    ):
                        continue
                    art_present += 1
                    present.append(
                        {
                            "id": qa["id"],
                            "input": qa["question"],
                            "source_ids": [source_id],
                            "ground_truth": {
                                "present": True,
                                "answers": [a["text"] for a in qa["answers"]],
                                "spans": [
                                    {
                                        "source_id": source_id,
                                        "start": a["answer_start"],
                                        "end": a["answer_start"] + len(a["text"]),
                                    }
                                    for a in qa["answers"]
                                ],
                            },
                            "metadata": {"category": title},
                        }
                    )

    tasks = present + absent
    DATA_DIR.mkdir(exist_ok=True)
    with (DATA_DIR / "taskset.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    with (DATA_DIR / "sources.json").open("w", encoding="utf-8") as f:
        json.dump(sources, f)

    print(f"Wrote {len(tasks)} tasks ({len(present)} present, {len(absent)} absent), "
          f"{len(sources)} source paragraphs to {DATA_DIR}")


if __name__ == "__main__":
    main()
