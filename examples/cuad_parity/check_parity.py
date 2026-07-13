"""Parity check: replay the CUAD agent's frozen outputs through the new harness and
compare against the OLD harness's artifacts.

Two comparison layers, strongest first:
  1. Per-task: every scored field vs the old scored_results.jsonl (410 rows) —
     citation_iou (rounded 4dp), citation_hit, match_type, retrieval_recall,
     presence flags.
  2. Published report: every number in reports/report.txt at its published rounding —
     headline metrics with N/D counts, latency/token averages, citation diagnostics,
     taxonomy counts, the full per-clause-type table, and the FP breakdown.

The judge column is replayed from the old scored_results (judge_correct), never
re-run: parity must be falsifiable.

Usage:
  python check_parity.py --cuad /path/to/cuad-rag-eval --converted out/ [--report report.txt]
"""

import argparse
import json
import re
import sys
from pathlib import Path

from arh.adapters.replay import ReplayAdapter
from arh.harness.runner import run_taskset
from arh.reports.schema import JudgeReport
from arh.tasks.taskset import load_taskset

FAILURES: list[str] = []


def check(label: str, new_value, old_value) -> None:
    if new_value != old_value:
        FAILURES.append(f"{label}: new={new_value!r} old={old_value!r}")


def fmt_pct1(x: float) -> str:
    return f"{x * 100:.1f}%"


def fmt_pct0(x: float | None) -> str:
    return f"{x * 100:.0f}%" if x is not None else "n/a"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuad", required=True)
    ap.add_argument("--converted", required=True)
    ap.add_argument("--report", default="report.txt", help="Old report file name to diff against")
    ap.add_argument("--scored", default="scored_results.jsonl")
    ap.add_argument("--md", default=None, help="Also write a markdown report to this path")
    ap.add_argument("--phoenix", action="store_true", help="Log the run to Arize Phoenix")
    ap.add_argument("--phoenix-project", default="cuad-replay-parity")
    args = ap.parse_args()

    cuad = Path(args.cuad)
    conv = Path(args.converted)

    # --- Run the new harness on the replayed outputs ---
    taskset = load_taskset(conv / "taskset.jsonl")
    sources = json.loads((conv / "sources.json").read_text(encoding="utf-8"))
    adapter = ReplayAdapter.from_jsonl(conv / "answers.jsonl", name="cuad-replay")

    old_scored = load_jsonl(cuad / "data" / "processed" / args.scored)
    judge_scores = {
        f"{r['contract_id']}::{r['clause_type']}": (1.0 if r["judge_correct"] else 0.0)
        for r in old_scored
        if r.get("judge_correct") is not None
    }
    judge_report = JudgeReport(
        model="replayed-from-old-scored-results",
        mean_score=sum(judge_scores.values()) / len(judge_scores) if judge_scores else 0.0,
        scores_by_task=judge_scores,
    )

    report = run_taskset(
        adapter,
        taskset,
        sources,
        iou_threshold=0.5,
        category_field="category",
        taskset_path=conv / "taskset.jsonl",
        judge_report=judge_report,
    )
    results_by_id = {r.task_id: r for r in report.results}

    # =====================================================================
    # Layer 1: per-task parity vs old scored_results.jsonl
    # =====================================================================
    check("n scored tasks", len(report.results), len(old_scored))
    for old in old_scored:
        tid = f"{old['contract_id']}::{old['clause_type']}"
        new = results_by_id.get(tid)
        if new is None:
            FAILURES.append(f"{tid}: missing from new results")
            continue
        check(f"{tid} gold_present", new.gold_present, not old["gold_is_impossible"])
        check(f"{tid} agent_found", new.answer.found, not old["agent_is_absent"])
        check(f"{tid} retrieval_recall", bool(new.retrieval_hit), old["retrieval_recall"])
        check(f"{tid} citation_hit", new.grounding_hit, old["citation_hit"])
        check(f"{tid} citation_iou", new.grounding_iou or 0.0, old["citation_iou"])
        check(f"{tid} match_type", new.match_type, old["match_type"])

    # =====================================================================
    # Layer 2: published report parity (values at published rounding)
    # =====================================================================
    old_text = (cuad / "reports" / args.report).read_text(encoding="utf-8")
    h = report.headline
    present_n, absent_n = h.n_present_tasks, h.n_absent_tasks

    m = re.search(r"Total queries:\s+(\d+) \((\d+) present, (\d+) absent\)", old_text)
    check("total queries", (h.n_tasks, present_n, absent_n), tuple(map(int, m.groups())))

    # Headline lines: rate at .1f plus raw hit/total counts
    m = re.search(r"False-Positive Rate:\s+([\d.]+)%\s+\(.*?, (\d+)/(\d+)\)", old_text)
    check("headline fp rate", fmt_pct1(h.fp_on_absent_rate), m.group(1) + "%")
    fp_count = sum(1 for r in report.results if not r.gold_present and r.answer.found)
    check("headline fp counts", (fp_count, absent_n), (int(m.group(2)), int(m.group(3))))

    m = re.search(r"Citation Grounding \(IoU>=([\d.]+)\):\s+([\d.]+)%\s+\(.*?, (\d+)/(\d+)\)", old_text)
    check("iou threshold", f"{h.iou_threshold}", m.group(1))
    check("headline grounding rate", fmt_pct1(h.grounding_rate), m.group(2) + "%")
    hits = sum(1 for r in report.results if r.gold_present and r.grounding_hit)
    check("headline grounding counts", (hits, present_n), (int(m.group(3)), int(m.group(4))))

    m = re.search(r"Retrieval Recall@\d+:\s+([\d.]+)%\s+\(.*?, (\d+)/(\d+)\)", old_text)
    check("headline recall rate", fmt_pct1(h.retrieval_recall), m.group(1) + "%")
    rhits = sum(1 for r in report.results if r.gold_present and r.retrieval_hit)
    check("headline recall counts", (rhits, present_n), (int(m.group(2)), int(m.group(3))))

    m = re.search(r"LLM-Judge Correctness:\s+([\d.]+)%\s+\(.*?, (\d+)/(\d+)\)", old_text)
    jhits = sum(1 for v in judge_scores.values() if v == 1.0)
    check("judge rate", fmt_pct1(jhits / len(judge_scores)), m.group(1) + "%")
    check("judge counts", (jhits, len(judge_scores)), (int(m.group(2)), int(m.group(3))))

    # Presence table: latency (s, .2f) and tokens (.0f) — new stores ms, convert
    lc = report.latency_cost
    m = re.search(r"Avg latency \(s\)\s+([\d.]+)\s+([\d.]+)", old_text)
    check("avg latency present (s)", f"{lc.latency_ms_mean_present / 1000:.2f}", m.group(1))
    check("avg latency absent (s)", f"{lc.latency_ms_mean_absent / 1000:.2f}", m.group(2))
    m = re.search(r"Avg tokens \(in\+out\)\s+(\d+)\s+(\d+)", old_text)
    check("avg tokens present", f"{lc.tokens_mean_present:.0f}", m.group(1))
    check("avg tokens absent", f"{lc.tokens_mean_absent:.0f}", m.group(2))

    # Citation match diagnostics
    for old_label, key in [
        ("Exact match", "exact"),
        ("Whitespace-rescued", "whitespace_rescued"),
        (r"Not found \(true miss\)", "not_found"),
    ]:
        m = re.search(old_label + r":\s+(\d+)", old_text)
        check(f"match_type {key}", report.match_type_counts.get(key, 0), int(m.group(1)))
    m = re.search(r"Agent returned null:\s+(\d+)", old_text)
    nulls = sum(1 for r in report.results if r.gold_present and not r.answer.found)
    check("agent returned null", nulls, int(m.group(1)))

    # Taxonomy counts (old category name -> new accounting)
    tax = {k.value: v for k, v in report.taxonomy_counts.items()}
    successes = sum(1 for r in report.results if r.gold_present and r.success)
    true_negs = sum(1 for r in report.results if not r.gold_present and r.success)
    for old_cat, new_val in [
        ("SUCCESS", successes),
        ("WRONG_RETRIEVED", tax.get("wrong_retrieval", 0)),
        ("WRONG_EXTRACTION", tax.get("wrong_extraction", 0)),
        ("MISSED_BUT_PRESENT", tax.get("false_abstention", 0)),
        ("TRUE_NEGATIVE", true_negs),
        ("HALLUCINATED", tax.get("hallucination", 0)),
    ]:
        m = re.search(rf"^{old_cat}\s+(\d+)\s", old_text, re.MULTILINE)
        check(f"taxonomy {old_cat}", new_val, int(m.group(1)))

    # Per-clause-type table, through the GENERIC by_category mechanism
    table = re.search(
        r"PER CLAUSE TYPE\n-+\n(.*?)\n\n", old_text, re.DOTALL
    ).group(1)
    rows = [re.split(r"\s{2,}", line.strip()) for line in table.splitlines()[2:]]
    check("n categories", len(report.by_category), len(rows))
    for name, n_pres, n_abs, recall, citation, fp, judge in rows:
        cm = report.by_category.get(name)
        if cm is None:
            FAILURES.append(f"category {name!r}: missing from by_category")
            continue
        check(f"[{name}] N pres", cm.n_present, int(n_pres))
        check(f"[{name}] N abs", cm.n_absent, int(n_abs))
        check(f"[{name}] recall", fmt_pct0(cm.retrieval_recall), recall)
        check(f"[{name}] citation", fmt_pct0(cm.grounding_rate), citation)
        check(f"[{name}] fp rate", fmt_pct0(cm.fp_on_absent_rate), fp)
        check(f"[{name}] judge", fmt_pct0(cm.judge_rate), judge)

    # FP breakdown counts per category
    fp_section = re.search(
        r"FALSE-POSITIVE BREAKDOWN.*?\nClause Type\s+FP Count\n[\s-]+\n(.*?)\n\n",
        old_text,
        re.DOTALL,
    ).group(1)
    for line in fp_section.splitlines():
        name, count = re.split(r"\s{2,}", line.strip())
        cm = report.by_category[name]
        fp_n = round(cm.fp_on_absent_rate * cm.n_absent) if cm.fp_on_absent_rate else 0
        check(f"FP breakdown [{name}]", fp_n, int(count))

    if args.md:
        from arh.reports.markdown import render_markdown

        Path(args.md).write_text(render_markdown(report), encoding="utf-8")
        print(f"Markdown report: {args.md}")

    # --- Optional sink: log the run to Phoenix (zero impact when flag absent) ---
    if args.phoenix:
        from arh.integrations.phoenix import log_run_to_phoenix

        log_run_to_phoenix(report, taskset, sources, project_name=args.phoenix_project)

    # --- Verdict ---
    if FAILURES:
        print(f"PARITY FAILED: {len(FAILURES)} mismatches")
        for f in FAILURES[:50]:
            print("  " + f)
        if len(FAILURES) > 50:
            print(f"  ... and {len(FAILURES) - 50} more")
        sys.exit(1)
    print(f"PARITY OK: {len(report.results)} tasks, all per-task fields and all published "
          f"report numbers match at published rounding.")


if __name__ == "__main__":
    main()
