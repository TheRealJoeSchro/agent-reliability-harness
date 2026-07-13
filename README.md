# Agent Reliability Harness

Agent Reliability Harness scores any retrieval-grounded or task-based LLM agent against
ground truth and produces a reliability report — with the **false-positive rate on absent
content** on the front page. (`arh` is the CLI command; the project's name is Agent
Reliability Harness.)

Extracted and generalized from [cuad-rag-eval](https://github.com/TheRealJoeSchro/cuad-rag-eval).

## What it measures

- **Task success rate** against ground truth
- **Grounding / citation correctness** where the agent claims sources (judge-free
  headline metric: span/token overlap)
- **False-positive rate on absent content** — does the agent assert things the ground
  truth says aren't there? First-class, front-page metric.
- **Failure taxonomy**: wrong retrieval; right retrieval, wrong extraction;
  hallucination; abstention errors
- **Latency and cost** per task
- Optional **LLM-as-judge** secondary scoring — always reported separately, never
  blended into headline numbers

## What it does NOT measure

- Answer style, helpfulness, or tone
- Anything without ground truth — this harness requires labeled task sets
- Safety / jailbreak robustness

## Quickstart

```bash
pip install -e .
arh run --adapter <adapter> --tasks tasks.jsonl --out report.md
```

(Not functional yet — scaffold in progress.)

## Replay adapters for regression testing

`ReplayAdapter` serves frozen per-task outputs (JSONL of task_id -> answer) through
the same scoring path as a live agent. Freeze one run's outputs, then re-score them
after any harness or task-set change: if the numbers move, the scoring moved — not
the agent. This is how the CUAD parity check works (`examples/cuad_parity/`), and it
doubles as cheap regression testing for your own agents: no API calls, deterministic,
CI-friendly.

## Integrations

- **Arize Phoenix** (flagship): eval runs are logged to Phoenix as traces + eval
  results, viewable natively in the Phoenix UI.

## Roadmap (post-v1)

- **Format importers** (`arh import`) for common benchmark formats — SQuAD-style QA,
  CUAD, HuggingFace datasets — so users can convert existing labeled datasets into the
  TaskSet schema without hand-formatting.

## Non-goals

- **Automatic discovery or verification of ground-truth datasets.** The validity of a
  report depends on a human judging that the task set represents the real workload;
  automating that choice would undermine the tool's core claim. Ground truth is where
  verification stops, by definition.

## License

MIT
