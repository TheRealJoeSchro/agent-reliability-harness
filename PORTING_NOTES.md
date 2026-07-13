# Porting notes: cuad-rag-eval -> agent-reliability-harness

Scoring logic ported from `cuad-rag-eval` (read-only reference; nothing in that repo
was modified). This document maps old names to new so the step-4 parity check is
auditable. Unless listed under "Intentional changes", scoring semantics are preserved
exactly: same IoU threshold handling, same rounding, same edge-case behavior.

## Name mapping

### Concepts

| cuad-rag-eval                    | agent-reliability-harness                  |
|----------------------------------|--------------------------------------------|
| contract / contract_id           | source / `source_id`                       |
| clause / clause_type             | target content (clause_type -> `task.metadata`) |
| (contract_id, clause_type) pair  | task (`Task.id`)                           |
| gold label / gold span           | ground truth / truth span (`GroundTruth.spans`) |
| `gold_is_impossible`             | `not ground_truth.present`                 |
| `agent_is_absent`                | `not AgentAnswer.found`                    |
| `supporting_clause_text`         | `Citation.text`                            |
| `source_citation` (chunk id) -> chunk char range | `Citation.start` / `Citation.end` (tie-break hint) |
| retrieved chunk (char_start/end) | `RetrievedSegment` (source_id, start, end) |
| context (full contract text)     | `sources[source_id]` mapping               |

### Functions (`eval/scoring.py` -> `arh/harness/scoring.py`)

| Old                        | New                     | Notes |
|----------------------------|-------------------------|-------|
| `_normalize_with_map`      | `_normalize_with_map`   | verbatim |
| `_find_all_occurrences`    | `_find_all_occurrences` | verbatim |
| `_pick_best_occurrence`    | `_pick_best_occurrence` | verbatim; params renamed chunk_* -> hint_* |
| `locate_citation`          | `locate_citation`       | verbatim logic; params renamed |
| `span_iou`                 | `span_iou`              | verbatim |
| `max_iou_vs_gold`          | `max_iou_vs_truth`      | gold dicts (`answer_start`, `text`) -> `Span(start, end)`; adds same-source filter (no-op when all spans share one source, as in CUAD) |
| `retrieval_recall`         | `retrieval_hit`         | chunk-id lookup removed: adapter supplies segment offsets directly; same strict-overlap test (`start < g_end and end > g_start`) |
| scoring loop in `eval/harness.py::run_eval` | `score_task` | same gating: grounding scored only when gold present AND agent found AND citation given |
| `count_cross_chunk_spans`  | not ported              | chunking diagnostics are agent-internal, not harness scope |

### Taxonomy (`eval/taxonomy.py` -> `arh/harness/taxonomy.py`)

| Old category         | New                                  |
|----------------------|--------------------------------------|
| `SUCCESS`            | `success=True`, `failure_category=None`, `gold_present=True` |
| `TRUE_NEGATIVE`      | `success=True`, `failure_category=None`, `gold_present=False` |
| `WRONG_RETRIEVED`    | `FailureCategory.WRONG_RETRIEVAL`    |
| `WRONG_EXTRACTION`   | `FailureCategory.WRONG_EXTRACTION`   |
| `MISSED_BUT_PRESENT` | `FailureCategory.FALSE_ABSTENTION`   |
| `HALLUCINATED`       | `FailureCategory.HALLUCINATION`      |

`classify` branch order preserved exactly. Sub-notes preserved with "clause"/"gold
chunk" wording generalized to "source" ("right chunk retrieved" -> "right source
retrieved", etc.).

### Aggregation (`eval/report.py` -> `arh/harness/scoring.py`)

| Old                                   | New                        |
|---------------------------------------|----------------------------|
| `fp_rate = fp_count/len(absent)`      | `HeadlineMetrics.fp_on_absent_rate` (same formula) |
| `citation_rate` (hits/present)        | `HeadlineMetrics.grounding_rate`   |
| `recall_rate` (hits/present)          | `HeadlineMetrics.retrieval_recall` |
| `avg_latency`, per-presence latencies | `LatencyCostSummary.latency_ms_*` (seconds -> milliseconds; divide by 1000 for parity) |
| token totals / per-presence means     | `LatencyCostSummary.tokens_*`      |
| `match_type_counts`                   | `Report.match_type_counts`         |

## Semantics preserved (parity-critical)

- IoU threshold default 0.5; `citation_hit = iou >= threshold` computed on the
  UNROUNDED IoU; the stored value is `round(iou, 4)`.
- Citation location: exact match -> whitespace-collapse rescue -> not_found;
  multi-occurrence tie-break by overlap with the agent's claimed span, else first.
  Never uses ground-truth spans to locate.
- Retrieval recall uses strict-inequality span overlap and is only meaningful for
  present tasks.
- Absent tasks never receive grounding scores (`match_type="n/a"`, IoU 0).
- Rates are raw floats; percentage rounding happens only at render time (old report
  formatted `%.1f` at print).

## Parity verification (step 4)

Verified via `examples/cuad_parity/` (convert_cuad.py + check_parity.py) by REPLAYING
the old repo's frozen `agent_outputs*.jsonl` through the new harness — no live agent
re-run. All three published runs pass:

- `report.txt` (baseline haiku k=5), `sonnet_k5.txt`, `haiku_k10.txt`
- Layer 1 — per-task (410 tasks each): citation_iou (4dp), citation_hit, match_type,
  retrieval_recall, presence flags, all equal to the old `scored_results*.jsonl`.
- Layer 2 — every published number at its published rounding: headline rates with
  raw hit/total counts, latency and token averages, citation match diagnostics,
  all six taxonomy counts, the full per-clause-type table (reproduced through the
  GENERIC `by_category` mechanism with `category_field="category"`), and the
  false-positive breakdown.
- Judge column replayed from old `judge_correct` fields (never re-run).

Fields not compared, with justification:

| Old report field | Reason |
|------------------|--------|
| `Generated` timestamp, config header (models, embedding, k) | run metadata, not scoring output; new harness records its own metadata |
| `Avg latency (s)` | new schema stores milliseconds; parity check compares after /1000 conversion at the old `%.2f` rounding — values match |
| `STRUCTURAL NOTES` (cross-chunk spans) | not ported (change 7 below) |
| `LLM-JUDGE METHOD NOTE` rubric text | prose, not a number |

## Intentional changes

1. **Unmeasured != zero.** Old code reported `fp_rate = 0.0` when the run had no
   absent tasks (and 0.0 rates when no present tasks). New: the metric is `None`,
   listed in `Report.unmeasured_metrics`, and rendered as an explicit UNMEASURED row.
   No effect on CUAD parity (that task set has both slices populated).
2. **Multiple citations.** Old agent emitted exactly one `supporting_clause_text`.
   New: `AgentAnswer.citations` is a list; the task's IoU is the max across citations
   (match_type from the best citation). Reduces to old behavior for single-citation
   adapters (the CUAD adapter).
3. **Offsets-only citations** (`match_type="agent_offsets"`): if a citation carries
   start/end but no text, the offsets are scored directly. New capability; not
   exercised by the CUAD parity path.
4. **Id-level recall fallback** for retrieved segments without offsets. Not exercised
   by the CUAD parity path (adapter supplies chunk offsets).
5. **Combined `task_success_rate`** (present grounding hits + absent true negatives,
   over all tasks) is a new headline metric; the old report only had per-slice rates,
   which are still reported unchanged.
6. **Latency in milliseconds** (old: seconds). Parity check converts.
7. **`count_cross_chunk_spans`** (structural-ceiling diagnostic) was not ported: it
   measures the agent's chunking strategy, which is inside the adapter boundary. The
   CUAD parity report will omit the "STRUCTURAL NOTES" section.