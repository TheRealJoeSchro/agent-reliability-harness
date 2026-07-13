"""Replay adapter: serves saved per-task answers keyed by task id.

Used for parity checks and regression testing — the scoring runs on frozen agent
outputs, so a scoring change (not an agent change) is the only thing that can move
the numbers.

JSONL format, one record per line: {"task_id": "...", "answer": {<AgentAnswer>}}
"""

import json
from pathlib import Path

from arh.adapters.base import AgentAdapter, AgentAnswer
from arh.tasks.taskset import Task


class ReplayAdapter(AgentAdapter):
    def __init__(self, answers: dict[str, AgentAnswer], name: str = "replay"):
        self.name = name
        self._answers = answers

    @classmethod
    def from_jsonl(cls, path: str | Path, name: str = "replay") -> "ReplayAdapter":
        answers: dict[str, AgentAnswer] = {}
        with Path(path).open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                task_id = rec["task_id"]
                if task_id in answers:
                    raise ValueError(f"{path}:{lineno}: duplicate task_id {task_id!r}")
                answers[task_id] = AgentAnswer.model_validate(rec["answer"])
        return cls(answers, name=name)

    def run_task(self, task: Task) -> AgentAnswer:
        try:
            return self._answers[task.id]
        except KeyError:
            raise KeyError(
                f"replay file has no answer for task {task.id!r}; "
                "the task set and replay file must cover the same tasks"
            ) from None