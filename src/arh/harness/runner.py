"""Run loop: execute a task set against an adapter, score, and assemble a Report."""

import time
from datetime import datetime
from pathlib import Path
from typing import Mapping

from arh import __version__
from arh.adapters.base import AgentAdapter
from arh.harness.scoring import (
    MATCH_NA,
    aggregate_by_category,
    aggregate_headline,
    aggregate_latency_cost,
    score_task,
    taxonomy_counts,
)
from arh.reports.schema import JudgeReport, Report, TaskResult
from arh.tasks.taskset import TaskSet

# Diagnostics counted only when grounding was actually scored (match_type != "n/a").
_COUNTED_MATCH_TYPES = ("exact", "whitespace_rescued", "not_found", "agent_offsets")


def run_taskset(
    adapter: AgentAdapter,
    taskset: TaskSet,
    sources: Mapping[str, str],
    *,
    iou_threshold: float = 0.5,
    category_field: str | None = None,
    taskset_path: str | Path = "",
    judge_report: JudgeReport | None = None,
) -> Report:
    """Run every task through the adapter, score with the ported semantics, and
    return the full Report.

    Latency: adapter-reported latency_s wins (replay adapters); otherwise the wall
    time of run_task is measured. judge_report is attached as-is and its per-task
    scores feed only the per-category judge column — never headline metrics.
    """
    results: list[TaskResult] = []
    match_type_counts = {mt: 0 for mt in _COUNTED_MATCH_TYPES}

    for task in taskset.tasks:
        t0 = time.perf_counter()
        answer = adapter.run_task(task)
        measured_ms = (time.perf_counter() - t0) * 1000
        latency_ms = answer.latency_s * 1000 if answer.latency_s is not None else measured_ms

        score = score_task(task, answer, sources, iou_threshold)
        if score.match_type in match_type_counts:
            match_type_counts[score.match_type] += 1

        category = None
        if category_field is not None:
            value = task.metadata.get(category_field)
            category = str(value) if value is not None else None

        results.append(
            TaskResult(
                task_id=task.id,
                category=category,
                gold_present=score.gold_present,
                success=score.success,
                failure_category=score.failure_category,
                failure_note=score.failure_note,
                grounding_iou=score.citation_iou if score.match_type != MATCH_NA else None,
                grounding_hit=score.citation_hit,
                match_type=score.match_type,
                retrieval_hit=score.retrieval_hit,
                latency_ms=latency_ms,
                cost_usd=answer.cost_usd,
                answer=answer,
            )
        )

    headline, unmeasured = aggregate_headline(results, iou_threshold)
    judge_scores = judge_report.scores_by_task if judge_report else None

    return Report(
        harness_version=__version__,
        adapter_name=adapter.name,
        taskset_path=str(taskset_path),
        created_at=datetime.now(),
        headline=headline,
        unmeasured_metrics=unmeasured,
        taxonomy_counts=taxonomy_counts(results),
        match_type_counts=match_type_counts,
        category_field=category_field,
        by_category=(
            aggregate_by_category(results, judge_scores) if category_field is not None else {}
        ),
        latency_cost=aggregate_latency_cost(results),
        results=results,
        judge=judge_report,
    )
