# Agent Reliability Harness

Agent Reliability Harness scores any retrieval-grounded or task-based LLM agent against
ground truth and produces a reliability report — with the **false-positive rate on absent
content** on the front page. (`arh` is the Python package name; the project's name is
Agent Reliability Harness.)

Extracted and generalized from [cuad-rag-eval](https://github.com/TheRealJoeSchro/cuad-rag-eval).

## Quickstart

Run the SQuAD 2.0 demo — no API keys, no network, fully deterministic. It scores an
intentionally weak baseline agent (word-overlap retrieval + sentence extraction) on a
120-task slice of SQuAD 2.0 (60 answerable, 60 unanswerable), so every headline metric
is measured, including FP-on-absent:

```bash
git clone https://github.com/TheRealJoeSchro/agent-reliability-harness.git && cd agent-reliability-harness
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python examples/squad_demo/run_demo.py --out squad_report.json
```

Expected output — a real characterization of an unreliable agent, which is the point:

```
============================================================
AGENT RELIABILITY REPORT — naive baseline on SQuAD 2.0 slice
============================================================
  FP on absent content:   80.0%  (over 60 absent tasks)
  Task success rate:      10.0%  (120 tasks)
  Grounding (IoU>=0.5):     0.0%  (over 60 present tasks)
  Retrieval recall:       85.0%
  Failure taxonomy:      {'wrong_extraction': 48, 'hallucination': 48, ...}
```

The baseline asserts an answer whenever it finds superficial word overlap, so it
hallucinates on 80% of unanswerable questions — exactly the failure mode the harness
puts on the front page. The full report lands in `squad_report.json` (machine-readable,
per-task detail) and `squad_report.md` (front page: headline metrics, failure taxonomy,
per-article category breakdown). To adapt this to your own agent, implement
`AgentAdapter.run_task(task) -> AgentAnswer` (see
`examples/squad_demo/run_demo.py`) and point it at a task set in the JSONL schema
(`examples/squad_demo/data/taskset.jsonl` is a working example; regenerate or resize
it with `examples/squad_demo/build_taskset.py`).

The demo data is a slice of the [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)
dev set (Rajpurkar, Jia & Liang, 2018), used under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); see
`examples/squad_demo/data/NOTICE`. The harness code itself is MIT.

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

## Replay adapters for regression testing

`ReplayAdapter` serves frozen per-task outputs (JSONL of task_id -> answer) through
the same scoring path as a live agent. Freeze one run's outputs, then re-score them
after any harness or task-set change: if the numbers move, the scoring moved — not
the agent. This is how the CUAD parity check works (`examples/cuad_parity/`), and it
doubles as cheap regression testing for your own agents: no API calls, deterministic,
CI-friendly.

## Integrations

### Arize Phoenix (flagship)

Harness runs are logged to Phoenix using its native concepts — no custom JSON blobs:

- one OpenInference **CHAIN span per task** (input/output, duration = task latency)
  with a **RETRIEVER child span** carrying the retrieved segments as document
  attributes;
- every metric is a **span annotation**: `task_success`, `fp_on_absent`,
  `grounding_hit`, `retrieval_hit`, `failure_category`, `match_type` land with
  `annotator_kind="CODE"`; the optional LLM judge lands as a separate `llm_judge`
  annotation with `annotator_kind="LLM"` — headline and judge scores are never merged;
- score conventions are chosen so Phoenix's mean-score aggregates equal the report's
  headline numbers (e.g. mean of `fp_on_absent` == the FP-on-absent rate).

The integration is a sink behind a `--phoenix` flag: fully optional, zero impact on
core runs, and `arize-phoenix` is never imported unless you install the extra.

#### Local demo (CUAD replay -> Phoenix)

```bash
git clone https://github.com/TheRealJoeSchro/agent-reliability-harness.git && cd agent-reliability-harness
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[phoenix]" arize-phoenix

# Terminal 1: local Phoenix
phoenix serve                      # UI at http://localhost:6006

# Terminal 2: convert the frozen CUAD outputs and replay them with --phoenix
source .venv/bin/activate
python examples/cuad_parity/convert_cuad.py \
    --cuad /path/to/cuad-rag-eval --out examples/cuad_parity/out
python examples/cuad_parity/check_parity.py \
    --cuad /path/to/cuad-rag-eval --converted examples/cuad_parity/out --phoenix
```

Open http://localhost:6006 and select the `cuad-replay-parity` project: 410 task
traces, each with its retrieval child span, and the per-span annotations in the
feedback column. Annotation ingestion is asynchronous — give it ~15 seconds before
checking aggregate scores. Phoenix persists data under `~/.phoenix`, so re-running
the demo into the same project name accumulates spans; pass
`--phoenix-project <name>` for a fresh project.

## Roadmap (post-v1)

- **`arh run` CLI entry point** — single-command runs (`arh run --adapter ... --tasks
  ... --out report.md`) with dynamic adapter loading. The CLI is currently a stub;
  today the entry points are the example scripts and the `run_taskset` /
  `render_markdown` APIs.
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
