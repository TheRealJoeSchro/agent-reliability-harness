"""Judge-free scoring, ported from cuad-rag-eval's eval/scoring.py + eval/harness.py.

Scoring semantics are preserved exactly for the step-4 parity check (same IoU
thresholds, same rounding, same edge-case handling). See PORTING_NOTES.md for the
old-name -> new-name mapping and the list of intentional changes.

All span operations work in the original source-text coordinate space.
"""

from typing import Mapping, NamedTuple

from arh.adapters.base import AgentAnswer, Citation
from arh.harness.taxonomy import FailureCategory, classify
from arh.reports.schema import CategoryMetrics, HeadlineMetrics, LatencyCostSummary, TaskResult
from arh.tasks.taskset import Span, Task

DEFAULT_IOU_THRESHOLD = 0.5

# Match types (ported): how the cited text was located in the source.
MATCH_EXACT = "exact"
MATCH_WHITESPACE_RESCUED = "whitespace_rescued"
MATCH_NOT_FOUND = "not_found"
MATCH_NA = "n/a"  # grounding not applicable (absent gold, abstention, or no citation text)
MATCH_AGENT_OFFSETS = "agent_offsets"  # new in arh: citation carried offsets but no text


# ---------------------------------------------------------------------------
# Span location: find cited text in raw source text
# ---------------------------------------------------------------------------

def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to a single space.

    Returns (normalized_text, orig_positions) where orig_positions[i] is the index in
    the original text that normalized character i corresponds to.
    """
    orig_positions = []
    normalized = []
    i = 0
    while i < len(text):
        if text[i] in " \t\n\r":
            normalized.append(" ")
            orig_positions.append(i)
            while i < len(text) and text[i] in " \t\n\r":
                i += 1
        else:
            normalized.append(text[i])
            orig_positions.append(i)
            i += 1
    return "".join(normalized), orig_positions


def _find_all_occurrences(haystack: str, needle: str) -> list[tuple[int, int]]:
    """Return all (start, end) positions of needle in haystack."""
    results = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        results.append((idx, idx + len(needle)))
        start = idx + 1
    return results


def _pick_best_occurrence(
    occurrences: list[tuple[int, int]],
    hint_start: int | None,
    hint_end: int | None,
) -> tuple[int, int]:
    """Pick the occurrence overlapping the agent's claimed span (retrieval chunk or
    citation offsets). If no hint or no overlap, take the first occurrence."""
    if len(occurrences) == 1:
        return occurrences[0]

    if hint_start is not None and hint_end is not None:
        for s, e in occurrences:
            if s < hint_end and e > hint_start:
                return (s, e)

    return occurrences[0]


def locate_citation(
    cited_text: str,
    source_text: str,
    hint_start: int | None,
    hint_end: int | None,
) -> tuple[tuple[int, int] | None, str]:
    """Locate cited_text in raw source text.

    Returns ((start, end), match_type) where match_type is one of:
      "exact"              — exact string match
      "whitespace_rescued" — matched after collapsing whitespace
      "not_found"          — no match at all

    Tie-break: pick the occurrence overlapping the agent's claimed span.
    If that doesn't disambiguate, take the first occurrence.
    Never uses ground-truth spans.
    """
    if not cited_text:
        return None, MATCH_NOT_FOUND

    # Phase 1: exact match
    occurrences = _find_all_occurrences(source_text, cited_text)
    if occurrences:
        span = _pick_best_occurrence(occurrences, hint_start, hint_end)
        return span, MATCH_EXACT

    # Phase 2: whitespace-normalized retry
    norm_src, src_map = _normalize_with_map(source_text)
    norm_query, _ = _normalize_with_map(cited_text)

    norm_occurrences = _find_all_occurrences(norm_src, norm_query)
    if norm_occurrences:
        orig_occurrences = []
        for ns, ne in norm_occurrences:
            orig_start = src_map[ns]
            orig_end = src_map[ne - 1] + 1
            orig_occurrences.append((orig_start, orig_end))
        span = _pick_best_occurrence(orig_occurrences, hint_start, hint_end)
        return span, MATCH_WHITESPACE_RESCUED

    # Phase 3: not found
    return None, MATCH_NOT_FOUND


# ---------------------------------------------------------------------------
# IoU computation
# ---------------------------------------------------------------------------

def span_iou(pred: tuple[int, int], gold: tuple[int, int]) -> float:
    """Character-level IoU between two spans."""
    intersection = max(0, min(pred[1], gold[1]) - max(pred[0], gold[0]))
    union = (pred[1] - pred[0]) + (gold[1] - gold[0]) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def max_iou_vs_truth(
    pred_span: tuple[int, int],
    source_id: str,
    truth_spans: list[Span],
) -> float:
    """Max IoU of pred_span against all ground-truth spans in the same source."""
    best = 0.0
    for gs in truth_spans:
        if gs.source_id != source_id:
            continue
        best = max(best, span_iou(pred_span, (gs.start, gs.end)))
    return best


# ---------------------------------------------------------------------------
# Retrieval recall
# ---------------------------------------------------------------------------

def retrieval_hit(answer: AgentAnswer, truth_spans: list[Span]) -> bool:
    """True if any retrieved segment overlaps any ground-truth span (strict overlap).

    Segments without offsets fall back to source_id matching (new in arh; the CUAD
    parity path always carries offsets).
    """
    if not truth_spans:
        return False
    for seg in answer.retrieved:
        for gs in truth_spans:
            if seg.source_id != gs.source_id:
                continue
            if seg.start is None or seg.end is None:
                return True  # id-level fallback
            if seg.start < gs.end and seg.end > gs.start:
                return True
    return False


# ---------------------------------------------------------------------------
# Per-task scoring
# ---------------------------------------------------------------------------

class TaskScore(NamedTuple):
    gold_present: bool
    agent_found: bool
    retrieval_hit: bool | None  # None for absent tasks (not meaningful)
    citation_iou: float  # rounded to 4 decimals (stored value)
    citation_hit: bool  # computed from the UNROUNDED IoU
    match_type: str
    success: bool
    failure_category: FailureCategory | None
    failure_note: str


def _score_citation(
    citation: Citation,
    source_text: str,
    truth_spans: list[Span],
) -> tuple[float, str]:
    """Score one citation: (unrounded IoU vs ground truth, match_type)."""
    if citation.text:
        pred_span, match_type = locate_citation(
            citation.text, source_text, citation.start, citation.end
        )
        if pred_span is None:
            return 0.0, match_type
        return max_iou_vs_truth(pred_span, citation.source_id, truth_spans), match_type
    if citation.start is not None and citation.end is not None:
        # New in arh: agent supplied offsets without quoted text.
        iou = max_iou_vs_truth((citation.start, citation.end), citation.source_id, truth_spans)
        return iou, MATCH_AGENT_OFFSETS
    return 0.0, MATCH_NA


def score_task(
    task: Task,
    answer: AgentAnswer,
    sources: Mapping[str, str],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> TaskScore:
    """Score one task. Ported semantics:

    - Retrieval recall only meaningful for present tasks.
    - Grounding only scored when: gold present AND agent asserted found AND the agent
      provided at least one citation; otherwise match_type is "n/a".
    - citation_hit is computed against the unrounded IoU; the stored IoU is rounded
      to 4 decimals.
    - Success: present task -> citation_hit; absent task -> agent said not-found.
    """
    gold_present = task.ground_truth.present
    truth_spans = task.ground_truth.spans

    recall: bool | None = None
    if gold_present:
        recall = retrieval_hit(answer, truth_spans)

    citation_iou = 0.0
    citation_hit = False
    match_type = MATCH_NA

    if gold_present and answer.found and answer.citations:
        best_iou = 0.0
        best_match_type = MATCH_NA
        for citation in answer.citations:
            source_text = sources.get(citation.source_id, "")
            iou, mt = _score_citation(citation, source_text, truth_spans)
            if best_match_type == MATCH_NA or iou > best_iou:
                best_iou = iou
                best_match_type = mt
        citation_iou = best_iou
        match_type = best_match_type
        citation_hit = citation_iou >= iou_threshold  # hit BEFORE rounding

    category, note = classify(
        gold_present=gold_present,
        agent_found=answer.found,
        retrieval_hit=bool(recall),
        citation_hit=citation_hit,
        match_type=match_type,
        citation_iou=citation_iou,
    )

    return TaskScore(
        gold_present=gold_present,
        agent_found=answer.found,
        retrieval_hit=recall,
        citation_iou=round(citation_iou, 4),
        citation_hit=citation_hit,
        match_type=match_type,
        success=category is None,
        failure_category=category,
        failure_note=note,
    )


# ---------------------------------------------------------------------------
# Aggregation (ported formulas from eval/report.py)
# ---------------------------------------------------------------------------

def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile on a pre-sorted list."""
    if not sorted_values:
        return 0.0
    k = max(0, min(len(sorted_values) - 1, round(pct / 100 * (len(sorted_values) - 1))))
    return sorted_values[k]


def aggregate_headline(
    results: list[TaskResult],
    iou_threshold: float,
) -> tuple[HeadlineMetrics, list[str]]:
    """Compute front-page metrics. Returns (metrics, unmeasured_metric_names).

    Ported formulas — fp_rate over absent tasks, grounding/recall rates over present
    tasks — except that an empty slice yields None + an "unmeasured" flag instead of
    the old 0.0. Silent zeros on unmeasured metrics are the failure mode this tool
    exists to catch.
    """
    present = [r for r in results if r.gold_present]
    absent = [r for r in results if not r.gold_present]
    unmeasured: list[str] = []

    if absent:
        fp_count = sum(1 for r in absent if r.answer.found)
        fp_rate: float | None = fp_count / len(absent)
    else:
        fp_rate = None
        unmeasured.append("fp_on_absent_rate")

    if present:
        grounding_rate: float | None = sum(1 for r in present if r.grounding_hit) / len(present)
        recall_rate: float | None = sum(1 for r in present if r.retrieval_hit) / len(present)
    else:
        grounding_rate = None
        recall_rate = None
        unmeasured.extend(["grounding_rate", "retrieval_recall"])

    success_rate = sum(1 for r in results if r.success) / len(results) if results else 0.0

    metrics = HeadlineMetrics(
        fp_on_absent_rate=fp_rate,
        n_absent_tasks=len(absent),
        task_success_rate=success_rate,
        grounding_rate=grounding_rate,
        iou_threshold=iou_threshold,
        retrieval_recall=recall_rate,
        n_tasks=len(results),
        n_present_tasks=len(present),
    )
    return metrics, unmeasured


def aggregate_latency_cost(results: list[TaskResult]) -> LatencyCostSummary:
    """Latency/cost/token aggregation (ported: overall + present/absent means)."""
    present = [r for r in results if r.gold_present]
    absent = [r for r in results if not r.gold_present]

    latencies = sorted(r.latency_ms for r in results)
    mean = sum(latencies) / len(latencies) if latencies else 0.0

    def _mean_latency(rs: list[TaskResult]) -> float | None:
        return sum(r.latency_ms for r in rs) / len(rs) if rs else None

    tokens_known = [
        r for r in results
        if r.answer.input_tokens is not None and r.answer.output_tokens is not None
    ]
    tokens_in = sum(r.answer.input_tokens for r in tokens_known) if tokens_known else None
    tokens_out = sum(r.answer.output_tokens for r in tokens_known) if tokens_known else None

    def _mean_tokens(rs: list[TaskResult]) -> float | None:
        known = [
            r for r in rs
            if r.answer.input_tokens is not None and r.answer.output_tokens is not None
        ]
        if not known:
            return None
        return sum(r.answer.input_tokens + r.answer.output_tokens for r in known) / len(known)

    costs = [r.cost_usd for r in results if r.cost_usd is not None]

    return LatencyCostSummary(
        latency_ms_mean=mean,
        latency_ms_p50=_percentile(latencies, 50),
        latency_ms_p95=_percentile(latencies, 95),
        latency_ms_mean_present=_mean_latency(present),
        latency_ms_mean_absent=_mean_latency(absent),
        tokens_in_total=tokens_in,
        tokens_out_total=tokens_out,
        tokens_mean_present=_mean_tokens(present),
        tokens_mean_absent=_mean_tokens(absent),
        cost_usd_total=sum(costs) if costs else None,
        cost_usd_mean=sum(costs) / len(costs) if costs else None,
    )


def aggregate_by_category(
    results: list[TaskResult],
    judge_scores: dict[str, float] | None = None,
) -> dict[str, CategoryMetrics]:
    """Per-category breakdown over task.metadata categories (ported per-clause-type
    formulas from eval/report.py). Empty slices yield None ("n/a"), never zero.

    judge_scores maps task_id -> 1.0/0.0 (secondary metric; kept separate from
    headline aggregation)."""
    judge_scores = judge_scores or {}
    by_cat: dict[str, list[TaskResult]] = {}
    for r in results:
        if r.category is not None:
            by_cat.setdefault(r.category, []).append(r)

    out: dict[str, CategoryMetrics] = {}
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        present = [r for r in rs if r.gold_present]
        absent = [r for r in rs if not r.gold_present]
        judged = [r for r in present if r.task_id in judge_scores]
        out[cat] = CategoryMetrics(
            n_present=len(present),
            n_absent=len(absent),
            retrieval_recall=(
                sum(1 for r in present if r.retrieval_hit) / len(present) if present else None
            ),
            grounding_rate=(
                sum(1 for r in present if r.grounding_hit) / len(present) if present else None
            ),
            fp_on_absent_rate=(
                sum(1 for r in absent if r.answer.found) / len(absent) if absent else None
            ),
            judge_rate=(
                sum(judge_scores[r.task_id] for r in judged) / len(judged) if judged else None
            ),
        )
    return out


def taxonomy_counts(results: list[TaskResult]) -> dict[FailureCategory, int]:
    counts: dict[FailureCategory, int] = {}
    for r in results:
        if r.failure_category is not None:
            counts[r.failure_category] = counts.get(r.failure_category, 0) + 1
    return counts