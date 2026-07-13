"""CLI entry point. `arh run` executes a task set against an adapter and writes a report."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="arh", description="Agent Reliability Harness")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a task set against an agent adapter")
    run.add_argument("--adapter", required=True, help="Adapter to use (module:Class or built-in name)")
    run.add_argument("--tasks", required=True, help="Path to task set (JSONL)")
    run.add_argument("--out", default="report.md", help="Output report path")
    run.add_argument("--judge", action="store_true", help="Enable optional LLM-as-judge scoring")
    run.add_argument("--phoenix", action="store_true", help="Log eval run to Arize Phoenix")

    args = parser.parse_args()
    if args.command == "run":
        raise SystemExit("Not implemented yet (scaffold).")
