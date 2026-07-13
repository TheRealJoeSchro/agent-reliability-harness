"""TaskSet: JSONL task sets with ground truth.

One task per line. The presence flag (``ground_truth.present``) is a REQUIRED,
first-class field: the false-positive-on-absent metric depends on it, and it is the
headline number of this tool. A task without a presence flag fails validation loudly,
with the file path and line number in the error.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class TaskSetError(ValueError):
    """Raised when a task set file is malformed. Message includes path and line number."""


class Span(BaseModel):
    """A character-offset span in a source document (ground-truth evidence)."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_order(self) -> "Span":
        if self.end <= self.start:
            raise ValueError(f"span end ({self.end}) must be > start ({self.start})")
        return self


class GroundTruth(BaseModel):
    """Expected outcome for a task.

    ``present`` is required and has no default: it states whether the target content
    actually exists in the source. Absent tasks (present=false) are what the
    false-positive-on-absent metric is computed over.
    """

    model_config = ConfigDict(extra="forbid")

    present: bool  # REQUIRED, no default — missing field fails validation
    answers: list[str] = Field(default_factory=list)  # acceptable answer strings
    spans: list[Span] = Field(default_factory=list)  # evidence spans in the source(s)

    @model_validator(mode="after")
    def _check_presence_consistency(self) -> "GroundTruth":
        if self.present and not (self.answers or self.spans):
            raise ValueError(
                "ground_truth.present is true but no answers or spans are given; "
                "a present task needs at least one expected answer or evidence span"
            )
        if not self.present and (self.answers or self.spans):
            raise ValueError(
                "ground_truth.present is false but answers/spans are given; "
                "an absent task must not carry expected content"
            )
        return self


class Task(BaseModel):
    """One task: input for the agent plus ground truth to score against."""

    model_config = ConfigDict(extra="forbid")  # typos (e.g. "presence") fail loudly

    id: str
    input: str  # the question / instruction given to the agent
    source_ids: list[str] = Field(default_factory=list)  # sources the task is grounded in
    ground_truth: GroundTruth
    metadata: dict = Field(default_factory=dict)  # free-form; never scored


class TaskSet(BaseModel):
    """A validated collection of tasks."""

    tasks: list[Task]

    @property
    def n_absent(self) -> int:
        return sum(1 for t in self.tasks if not t.ground_truth.present)


def load_taskset(path: str | Path) -> TaskSet:
    """Load and validate a JSONL task set. Raises TaskSetError with path:line on any problem."""
    path = Path(path)
    tasks: list[Task] = []
    seen_ids: set[str] = set()

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise TaskSetError(f"{path}:{lineno}: invalid JSON: {e}") from e
            try:
                task = Task.model_validate(data)
            except ValidationError as e:
                raise TaskSetError(f"{path}:{lineno}: invalid task: {e}") from e
            if task.id in seen_ids:
                raise TaskSetError(f"{path}:{lineno}: duplicate task id {task.id!r}")
            seen_ids.add(task.id)
            tasks.append(task)

    if not tasks:
        raise TaskSetError(f"{path}: task set is empty")
    return TaskSet(tasks=tasks)