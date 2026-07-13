"""Run the SQuAD 2.0 demo: a naive deterministic baseline agent through the harness.

The baseline is INTENTIONALLY WEAK. It exists to exercise the harness end to end in
a second domain — no LLM, no API keys, no network, fully deterministic. Expect
mediocre grounding and a real false-positive rate; that is the point: the report
shows how the harness characterizes an unreliable agent.

Baseline behavior:
- retrieval: rank all source paragraphs by content-word overlap with the question,
  take the top 3
- extraction: from the best paragraph, cite the sentence with the highest overlap
- presence heuristic: assert "found" when the best sentence shares >= 2 content
  words with the question (naive on purpose — it hallucinates on absent tasks)

Usage:
  python run_demo.py [--out report.json] [--phoenix]
"""

import argparse
import json
import re
from pathlib import Path

from arh.adapters.base import AgentAdapter, AgentAnswer, Citation, RetrievedSegment
from arh.harness.runner import run_taskset
from arh.reports.markdown import render_markdown
from arh.tasks.taskset import Task, load_taskset

DATA_DIR = Path(__file__).parent / "data"

_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its of on "
    "or that the their there these this to was were what when where which who whom why "
    "will with".split()
)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS}


class NaiveOverlapAgent(AgentAdapter):
    """Deterministic word-overlap retrieval + sentence extraction. Intentionally weak."""

    name = "naive-overlap-baseline"

    def __init__(self, sources: dict[str, str], top_k: int = 3, found_threshold: int = 2):
        self._sources = sources
        self._top_k = top_k
        self._found_threshold = found_threshold

    def run_task(self, task: Task) -> AgentAnswer:
        q_words = content_words(task.input)

        ranked = sorted(
            self._sources.items(),
            key=lambda kv: (-len(q_words & content_words(kv[1])), kv[0]),
        )[: self._top_k]
        retrieved = [
            RetrievedSegment(source_id=sid, start=0, end=len(text)) for sid, text in ranked
        ]

        best_sid, best_text = ranked[0]
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", best_text) if s.strip()]
        best_sentence = max(sentences, key=lambda s: len(q_words & content_words(s)))
        overlap = len(q_words & content_words(best_sentence))

        if overlap < self._found_threshold:
            return AgentAnswer(found=False, retrieved=retrieved)

        start = best_text.find(best_sentence)
        return AgentAnswer(
            found=True,
            answer=best_sentence,
            citations=[
                Citation(
                    source_id=best_sid,
                    text=best_sentence,
                    start=start,
                    end=start + len(best_sentence),
                )
            ],
            retrieved=retrieved,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="squad_report.json")
    ap.add_argument("--md", default="squad_report.md", help="Markdown report output path")
    ap.add_argument("--phoenix", action="store_true", help="Also log the run to Arize Phoenix")
    ap.add_argument("--phoenix-project", default="squad-naive-baseline")
    args = ap.parse_args()

    taskset = load_taskset(DATA_DIR / "taskset.jsonl")
    sources = json.loads((DATA_DIR / "sources.json").read_text(encoding="utf-8"))
    agent = NaiveOverlapAgent(sources)

    report = run_taskset(
        agent,
        taskset,
        sources,
        category_field="category",
        taskset_path=DATA_DIR / "taskset.jsonl",
    )

    h = report.headline
    print("=" * 60)
    print("AGENT RELIABILITY REPORT — naive baseline on SQuAD 2.0 slice")
    print("=" * 60)
    if h.fp_on_absent_rate is not None:
        print(f"  FP on absent content:  {h.fp_on_absent_rate * 100:5.1f}%  "
              f"(over {h.n_absent_tasks} absent tasks)")
    else:
        print("  FP on absent content:  UNMEASURED — add absent-content tasks to measure it")
    print(f"  Task success rate:     {h.task_success_rate * 100:5.1f}%  ({h.n_tasks} tasks)")
    if h.grounding_rate is not None:
        print(f"  Grounding (IoU>={h.iou_threshold}):   {h.grounding_rate * 100:5.1f}%  "
              f"(over {h.n_present_tasks} present tasks)")
    if h.retrieval_recall is not None:
        print(f"  Retrieval recall:      {h.retrieval_recall * 100:5.1f}%")
    print("  Failure taxonomy:     ",
          {k.value: v for k, v in sorted(report.taxonomy_counts.items(), key=lambda kv: -kv[1])})

    Path(args.out).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    Path(args.md).write_text(render_markdown(report), encoding="utf-8")
    print(f"\nFull report: {args.out}  |  markdown: {args.md}")

    if args.phoenix:
        from arh.integrations.phoenix import log_run_to_phoenix

        log_run_to_phoenix(report, taskset, sources, project_name=args.phoenix_project)


if __name__ == "__main__":
    main()