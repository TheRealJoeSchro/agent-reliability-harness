"""Agent adapter interface: wrap the agent under test.

Strict boundary: adapters are ONLY for wrapping agents-under-test — one method, task
in, structured answer out. Anything that receives or displays results lives in
``arh.integrations``.
"""

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from arh.tasks.taskset import Task


class Citation(BaseModel):
    """A source span the agent claims supports its answer.

    Offsets enable the span-IoU grounding metric; if the agent can't produce offsets,
    ``text`` alone allows fallback token-overlap scoring.
    """

    model_config = ConfigDict(extra="forbid")

    source_id: str
    start: int | None = None  # character offset in the source, if known
    end: int | None = None
    text: str | None = None  # quoted source text


class RetrievedSegment(BaseModel):
    """A segment the agent's retriever returned. Offsets enable span-overlap recall;
    without offsets, recall falls back to source_id matching."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    start: int | None = None
    end: int | None = None


class AgentAnswer(BaseModel):
    """Structured answer returned by an adapter for one task."""

    model_config = ConfigDict(extra="forbid")

    found: bool  # did the agent assert the target content exists? (drives FP-on-absent)
    answer: str | None = None  # extracted/generated answer; None when found is False
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[RetrievedSegment] = Field(default_factory=list)  # for retrieval recall
    input_tokens: int | None = None  # adapter-reported, for cost aggregation
    output_tokens: int | None = None
    cost_usd: float | None = None  # adapter-reported
    latency_s: float | None = None  # adapter-reported (replay adapters); else runner measures
    raw: dict = Field(default_factory=dict)  # anything the adapter wants kept for debugging


class AgentAdapter(ABC):
    """Wraps an agent under test. Implement exactly one method."""

    name: str = "agent"  # used in reports and Phoenix runs

    @abstractmethod
    def run_task(self, task: Task) -> AgentAnswer:
        """Execute one task and return a structured answer."""