"""Arize Phoenix integration (flagship sink): emit a harness run as native Phoenix
traces + span annotations.

Uses Phoenix's documented ingestion APIs only:
- ``phoenix.otel.register`` + OpenInference span kinds for the task traces
  (one CHAIN span per task, with a RETRIEVER child carrying document attributes);
- ``phoenix.client.Client().spans.log_span_annotations_dataframe`` for eval results,
  so scores render as native Phoenix evals/annotations in the UI, not custom JSON.

Judge-free discipline: headline metrics are logged with ``annotator_kind="CODE"``;
the optional LLM judge is a separate annotation with ``annotator_kind="LLM"``.
They are never merged.

Annotation score conventions (so Phoenix's mean-score aggregates equal the report's
headline numbers):
  task_success   mean == task_success_rate
  grounding_hit  mean == grounding_rate           (all present tasks; no citation = miss)
  fp_on_absent   mean == fp_on_absent_rate        (absent tasks; 1.0 = false positive)
  retrieval_hit  mean == retrieval_recall         (present tasks)
  failure_category / match_type: label-only diagnostics
  llm_judge      mean == judge rate               (SECONDARY, annotator_kind="LLM")

This module is import-safe without the extra; the phoenix imports happen inside
``log_run_to_phoenix``. Install with: pip install "agent-reliability-harness[phoenix]"
"""

import json
import time
from typing import Mapping

from arh.reports.schema import Report
from arh.tasks.taskset import TaskSet

_DOC_CONTENT_MAX = 500  # chars of source text per retrieved document attribute


def log_run_to_phoenix(
    report: Report,
    taskset: TaskSet,
    sources: Mapping[str, str] | None = None,
    *,
    project_name: str = "agent-reliability-harness",
    base_url: str | None = None,
) -> None:
    """Log one harness run to Phoenix: task traces + eval annotations.

    base_url: Phoenix instance root (default: PHOENIX_COLLECTOR_ENDPOINT env var or
    http://localhost:6006).
    """
    try:
        import pandas as pd
        from opentelemetry.trace import Status, StatusCode
        from phoenix.client import Client
        from phoenix.otel import register
    except ImportError as e:
        raise ImportError(
            "The Phoenix integration requires the [phoenix] extra: "
            'pip install "agent-reliability-harness[phoenix]"'
        ) from e

    # --- Traces: one CHAIN span per task, RETRIEVER child for retrieved segments ---
    register_kwargs = dict(
        project_name=project_name,
        batch=False,  # synchronous export: spans are ingested before annotations
        set_global_tracer_provider=False,
        auto_instrument=False,
    )
    if base_url is not None:
        register_kwargs["endpoint"] = f"{base_url.rstrip('/')}/v1/traces"
    tracer_provider = register(**register_kwargs)
    tracer = tracer_provider.get_tracer("arh")

    tasks_by_id = {t.id: t for t in taskset.tasks}
    span_ids: dict[str, str] = {}
    now_ns = time.time_ns()

    for r in report.results:
        task = tasks_by_id[r.task_id]
        end_ns = now_ns
        start_ns = end_ns - int(r.latency_ms * 1e6)  # span duration = task latency

        with tracer.start_as_current_span(
            task.id,
            start_time=start_ns,
            end_on_exit=False,
            openinference_span_kind="chain",
        ) as span:
            span.set_input(task.input)
            span.set_output(r.answer.answer if r.answer.answer is not None else "(abstained)")
            span.set_attribute(
                "metadata",
                json.dumps(
                    {
                        "task_id": task.id,
                        "category": r.category,
                        "gold_present": r.gold_present,
                        "harness_version": report.harness_version,
                        "adapter": report.adapter_name,
                    }
                ),
            )
            if r.answer.retrieved:
                with tracer.start_as_current_span(
                    "retrieval",
                    start_time=start_ns,
                    end_on_exit=False,
                    openinference_span_kind="retriever",
                ) as rspan:
                    rspan.set_input(task.input)
                    for i, seg in enumerate(r.answer.retrieved):
                        prefix = f"retrieval.documents.{i}.document"
                        rspan.set_attribute(f"{prefix}.id", f"{seg.source_id}[{seg.start}:{seg.end}]")
                        if sources and seg.source_id in sources and seg.start is not None:
                            content = sources[seg.source_id][seg.start : seg.end]
                            rspan.set_attribute(f"{prefix}.content", content[:_DOC_CONTENT_MAX])
                    rspan.set_status(Status(StatusCode.OK))
                    rspan.end(end_time=end_ns)
            span.set_status(Status(StatusCode.OK))
            span.end(end_time=end_ns)
        span_ids[r.task_id] = format(span.get_span_context().span_id, "016x")

    tracer_provider.force_flush()

    # --- Annotations: each metric is its own named annotation ---
    success_rows, fp_rows, grounding_rows, recall_rows = [], [], [], []
    category_rows, match_rows = [], []
    for r in report.results:
        sid = span_ids[r.task_id]
        success_rows.append(
            {
                "span_id": sid,
                "label": "success" if r.success else "failure",
                "score": 1.0 if r.success else 0.0,
                "explanation": r.failure_note,
            }
        )
        if not r.gold_present:
            fp = r.answer.found
            fp_rows.append(
                {
                    "span_id": sid,
                    "label": "false_positive" if fp else "true_negative",
                    "score": 1.0 if fp else 0.0,
                    "explanation": "agent asserted content the ground truth marks absent"
                    if fp
                    else "correct abstention on absent content",
                }
            )
        if r.gold_present:
            recall_rows.append(
                {
                    "span_id": sid,
                    "label": "hit" if r.retrieval_hit else "miss",
                    "score": 1.0 if r.retrieval_hit else 0.0,
                }
            )
            # Annotate ALL present tasks so the Phoenix mean equals grounding_rate:
            # a present task without a scoreable citation counts as ungrounded.
            if r.match_type != "n/a":
                explanation = (
                    f"IoU={r.grounding_iou} vs threshold "
                    f"{report.headline.iou_threshold} ({r.match_type})"
                )
                match_rows.append({"span_id": sid, "label": r.match_type})
            elif not r.answer.found:
                explanation = "agent abstained on present content"
            else:
                explanation = "no citation provided"
            grounding_rows.append(
                {
                    "span_id": sid,
                    "label": "grounded" if r.grounding_hit else "ungrounded",
                    "score": 1.0 if r.grounding_hit else 0.0,
                    "explanation": explanation,
                }
            )
        if r.failure_category is not None:
            category_rows.append(
                {
                    "span_id": sid,
                    "label": r.failure_category.value,
                    "explanation": r.failure_note,
                }
            )

    client = Client(base_url=base_url) if base_url else Client()

    def _log(rows: list[dict], name: str, kind: str) -> None:
        if not rows:
            return
        df = pd.DataFrame(rows).set_index("span_id")
        client.spans.log_span_annotations_dataframe(
            dataframe=df, annotation_name=name, annotator_kind=kind
        )

    # Headline / judge-free metrics: annotator_kind="CODE"
    _log(success_rows, "task_success", "CODE")
    _log(fp_rows, "fp_on_absent", "CODE")
    _log(grounding_rows, "grounding_hit", "CODE")
    _log(recall_rows, "retrieval_hit", "CODE")
    _log(category_rows, "failure_category", "CODE")
    _log(match_rows, "match_type", "CODE")

    # Secondary LLM judge: annotator_kind="LLM", never merged with the above
    if report.judge is not None:
        judge_rows = [
            {
                "span_id": span_ids[task_id],
                "label": "correct" if score >= 1.0 else "incorrect",
                "score": score,
                "explanation": f"secondary metric from judge model {report.judge.model}; "
                "never blended into headline numbers",
            }
            for task_id, score in report.judge.scores_by_task.items()
            if task_id in span_ids
        ]
        _log(judge_rows, "llm_judge", "LLM")

    print(
        f"Phoenix: logged {len(report.results)} task traces and "
        f"{sum(map(len, [success_rows, fp_rows, grounding_rows, recall_rows, category_rows, match_rows]))} "
        f"CODE annotations to project {project_name!r}"
        + (f" ({len(report.judge.scores_by_task)} LLM judge annotations)" if report.judge else "")
    )