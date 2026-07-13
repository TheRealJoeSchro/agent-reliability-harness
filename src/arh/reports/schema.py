"""Report schema. FP-on-absent is a front-page (headline) metric.

Headline metrics are judge-free by construction: JudgeReport is a separate, optional
section and is never blended into HeadlineMetrics.

Unmeasured metrics are never silently omitted: a metric that could not be computed
(e.g. fp_on_absent_rate with zero absent tasks) is present with value null AND listed
in Report.unmeasured_metrics; renderers must show it as an explicit UNMEASURED state.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from arh.adapters.base import AgentAnswer
from arh.harness.taxonomy import FailureCategory


class HeadlineMetrics(BaseModel):
    """Front-page, judge-free metrics. None means unmeasured, never zero."""

    model_config = ConfigDict(extra="forbid")

    fp_on_absent_rate: float | None  # None only when the task set has zero absent tasks
    n_absent_tasks: int
    task_success_rate: float  # present: grounding hit; absent: correct abstention
    grounding_rate: float | None  # share of present tasks with citation IoU >= threshold
    iou_threshold: float
    retrieval_recall: float | None  # share of present tasks where retrieval hit a truth span
    n_tasks: int
    n_present_tasks: int


class LatencyCostSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    latency_ms_mean_present: float | None
    latency_ms_mean_absent: float | None
    tokens_in_total: int | None  # None when the adapter reports no token counts
    tokens_out_total: int | None
    tokens_mean_present: float | None  # mean (in+out) per present task
    tokens_mean_absent: float | None
    cost_usd_total: float | None  # None when the adapter reports no costs
    cost_usd_mean: float | None


class CategoryMetrics(BaseModel):
    """Per-category breakdown (generic; category comes from task.metadata).
    None means unmeasured for that category slice, never zero."""

    model_config = ConfigDict(extra="forbid")

    n_present: int
    n_absent: int
    retrieval_recall: float | None
    grounding_rate: float | None
    fp_on_absent_rate: float | None
    judge_rate: float | None = None  # secondary; only when a judge ran


class TaskResult(BaseModel):
    """Scored outcome for a single task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    category: str | None = None  # from task.metadata[category_field], if configured
    gold_present: bool
    success: bool
    failure_category: FailureCategory | None = None  # None iff success
    failure_note: str = ""
    grounding_iou: float | None = None  # rounded to 4 decimals; None when not applicable
    grounding_hit: bool = False  # IoU >= threshold, computed pre-rounding
    match_type: str = "n/a"  # exact | whitespace_rescued | not_found | agent_offsets | n/a
    retrieval_hit: bool | None = None  # None for absent tasks
    latency_ms: float
    cost_usd: float | None = None
    answer: AgentAnswer


class JudgeReport(BaseModel):
    """Optional LLM-as-judge scores. Reported separately; never blended into headline."""

    model_config = ConfigDict(extra="forbid")

    model: str
    mean_score: float
    scores_by_task: dict[str, float] = Field(default_factory=dict)


class Report(BaseModel):
    """Full output of one harness run."""

    model_config = ConfigDict(extra="forbid")

    harness_version: str
    adapter_name: str
    taskset_path: str
    created_at: datetime
    headline: HeadlineMetrics
    unmeasured_metrics: list[str] = Field(default_factory=list)  # explicit, never silent
    taxonomy_counts: dict[FailureCategory, int] = Field(default_factory=dict)
    match_type_counts: dict[str, int] = Field(default_factory=dict)  # citation diagnostics
    category_field: str | None = None  # metadata key used for the breakdown, if any
    by_category: dict[str, CategoryMetrics] = Field(default_factory=dict)
    latency_cost: LatencyCostSummary
    results: list[TaskResult]
    judge: JudgeReport | None = None