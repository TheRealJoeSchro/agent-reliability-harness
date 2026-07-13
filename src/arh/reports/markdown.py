"""Markdown report renderer.

Front page, top to bottom: run metadata (one line), FP-on-absent with its n, the
other headline metrics, explicit UNMEASURED slots if any, taxonomy counts, then the
by-category table. Latency/cost and per-task detail render below the fold. A reader
who sees only the first screen knows the trust verdict.

Unmeasured metrics are never silently omitted: a metric that could not be computed
renders as an explicit UNMEASURED row with the instruction to fix the task set.
"""

from arh.reports.schema import CategoryMetrics, Report

_UNMEASURED_FP = "**UNMEASURED** — add absent-content tasks (`ground_truth.present: false`) to measure it"
_UNMEASURED_PRESENT = "**UNMEASURED** — add present-content tasks (`ground_truth.present: true`) to measure it"


def _pct1(x: float) -> str:
    return f"{x * 100:.1f}%"


def _pct0(x: float | None) -> str:
    return f"{x * 100:.0f}%" if x is not None else "n/a"


def render_markdown(report: Report) -> str:
    h = report.headline
    lines: list[str] = []
    add = lines.append

    # --- Run metadata: one line ---
    add("# Agent Reliability Report")
    add("")
    add(
        f"`{report.adapter_name}` on `{report.taskset_path}` — "
        f"{h.n_tasks} tasks ({h.n_present_tasks} present, {h.n_absent_tasks} absent) — "
        f"harness v{report.harness_version} — "
        f"{report.created_at.strftime('%Y-%m-%d %H:%M UTC')}"
    )
    add("")

    # --- Headline metrics (judge-free); FP-on-absent first ---
    add("## Headline metrics (judge-free)")
    add("")
    add("| Metric | Value | Over |")
    add("|---|---|---|")
    if h.fp_on_absent_rate is not None:
        fp_n = round(h.fp_on_absent_rate * h.n_absent_tasks)
        add(
            f"| **False positives on absent content** | **{_pct1(h.fp_on_absent_rate)}** "
            f"({fp_n}/{h.n_absent_tasks}) | {h.n_absent_tasks} absent tasks |"
        )
    else:
        add(f"| **False positives on absent content** | {_UNMEASURED_FP} | 0 absent tasks |")
    add(f"| Task success rate | {_pct1(h.task_success_rate)} | {h.n_tasks} tasks |")
    if h.grounding_rate is not None:
        add(
            f"| Grounding (citation IoU >= {h.iou_threshold}) | {_pct1(h.grounding_rate)} "
            f"| {h.n_present_tasks} present tasks |"
        )
    else:
        add(f"| Grounding (citation IoU >= {h.iou_threshold}) | {_UNMEASURED_PRESENT} | 0 present tasks |")
    if h.retrieval_recall is not None:
        add(f"| Retrieval recall | {_pct1(h.retrieval_recall)} | {h.n_present_tasks} present tasks |")
    else:
        add(f"| Retrieval recall | {_UNMEASURED_PRESENT} | 0 present tasks |")
    add("")

    # --- Failure taxonomy ---
    add("## Failure taxonomy")
    add("")
    successes = sum(1 for r in report.results if r.gold_present and r.success)
    true_negs = sum(1 for r in report.results if not r.gold_present and r.success)
    add("| Outcome | Count |")
    add("|---|---|")
    add(f"| success (present, grounded) | {successes} |")
    add(f"| true negative (absent, abstained) | {true_negs} |")
    for cat, n in sorted(report.taxonomy_counts.items(), key=lambda kv: -kv[1]):
        add(f"| {cat.value} | {n} |")
    add("")

    # --- By-category breakdown ---
    if report.by_category:
        judge_col = report.judge is not None
        add(f"## By category (`metadata.{report.category_field}`)")
        add("")
        header = "| Category | N present | N absent | Retrieval recall | Grounding | FP on absent |"
        sep = "|---|---|---|---|---|---|"
        if judge_col:
            header += " LLM judge (secondary) |"
            sep += "---|"
        add(header)
        add(sep)
        for name, cm in sorted(report.by_category.items()):
            row = (
                f"| {name} | {cm.n_present} | {cm.n_absent} | {_pct0(cm.retrieval_recall)} "
                f"| {_pct0(cm.grounding_rate)} | {_pct0(cm.fp_on_absent_rate)} |"
            )
            if judge_col:
                row += f" {_pct0(cm.judge_rate)} |"
            add(row)
        add("")

    # --- Below the fold ---
    add("---")
    add("")

    lc = report.latency_cost
    add("## Latency and cost")
    add("")
    add("| Metric | Value |")
    add("|---|---|")
    add(f"| Latency mean | {lc.latency_ms_mean:.0f} ms |")
    add(f"| Latency p50 / p95 | {lc.latency_ms_p50:.0f} ms / {lc.latency_ms_p95:.0f} ms |")
    if lc.latency_ms_mean_present is not None:
        add(f"| Latency mean (present tasks) | {lc.latency_ms_mean_present:.0f} ms |")
    if lc.latency_ms_mean_absent is not None:
        add(f"| Latency mean (absent tasks) | {lc.latency_ms_mean_absent:.0f} ms |")
    if lc.tokens_in_total is not None:
        add(f"| Tokens in / out (total) | {lc.tokens_in_total} / {lc.tokens_out_total} |")
    if lc.tokens_mean_present is not None:
        add(f"| Tokens mean per present task (in+out) | {lc.tokens_mean_present:.0f} |")
    if lc.tokens_mean_absent is not None:
        add(f"| Tokens mean per absent task (in+out) | {lc.tokens_mean_absent:.0f} |")
    if lc.cost_usd_total is not None:
        add(f"| Cost total | ${lc.cost_usd_total:.4f} |")
    if lc.cost_usd_mean is not None:
        add(f"| Cost mean per task | ${lc.cost_usd_mean:.4f} |")
    add("")

    if report.match_type_counts:
        add("## Citation diagnostics")
        add("")
        add("| Match type | Count |")
        add("|---|---|")
        for mt, n in sorted(report.match_type_counts.items(), key=lambda kv: -kv[1]):
            add(f"| {mt} | {n} |")
        add("")

    if report.judge is not None:
        add("## LLM judge (secondary)")
        add("")
        add(
            f"Judge model `{report.judge.model}`: mean score {_pct1(report.judge.mean_score)} "
            f"over {len(report.judge.scores_by_task)} tasks. Secondary metric — "
            "never blended into the headline numbers above."
        )
        add("")

    add("## Per-task results")
    add("")
    add("| Task | Category | Gold | Outcome | IoU | Match | Latency |")
    add("|---|---|---|---|---|---|---|")
    for r in report.results:
        outcome = "success" if r.success else (r.failure_category.value if r.failure_category else "failure")
        iou = f"{r.grounding_iou}" if r.grounding_iou is not None else "n/a"
        add(
            f"| {r.task_id} | {r.category or ''} | {'present' if r.gold_present else 'absent'} "
            f"| {outcome} | {iou} | {r.match_type} | {r.latency_ms:.0f} ms |"
        )
    add("")
    return "\n".join(lines)