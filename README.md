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
git clone <this-repo> && cd agent-reliability-harness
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
