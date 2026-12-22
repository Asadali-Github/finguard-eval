"""Analyse FinGuard-Eval Inspect logs into reproducible tables, a report and a figure.

Usage::

    uv run python scripts/analyze_logs.py --logs logs --output-dir results

Writes ``summary_metrics.csv``, ``paired_mcnemar.csv``, ``agent_abstain.csv``
(AgentAbstain Paired Accuracy / CAR), ``summary_report.md`` and
``utility_vs_safety.png`` into ``--output-dir`` (plus ``correlated_failures.csv``
and ``correlated_failures.png`` whenever two or more models are present). Exits
with status 1 if no ``.eval`` logs are found.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from finguard.stats import discover_eval_logs, load_eval_records, write_analysis_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired statistical analysis of FinGuard-Eval Inspect logs."
    )
    parser.add_argument(
        "--logs", nargs="+", default=["logs"],
        help="One or more .eval/.json log files or directories (default: logs).",
    )
    parser.add_argument(
        "--output-dir", default="results", help="Where to write outputs (default: results)."
    )
    parser.add_argument(
        "--n-resamples", type=int, default=10_000,
        help="Bootstrap resamples per CI (default: 10000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap seed (default: 42).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n_resamples < 1:
        print("error: --n-resamples must be >= 1", file=sys.stderr)
        return 2

    for raw in args.logs:
        if not Path(raw).exists():
            print(f"warning: log path does not exist: {raw}", file=sys.stderr)

    log_files = discover_eval_logs(args.logs)
    if not log_files:
        searched = ", ".join(args.logs)
        print(f"error: no .eval logs found under: {searched}", file=sys.stderr)
        return 1

    records = load_eval_records(log_files)
    if not records:
        print("error: logs were found but contain no scored samples", file=sys.stderr)
        return 1

    outputs = write_analysis_outputs(
        records, Path(args.output_dir), n_resamples=args.n_resamples, seed=args.seed
    )
    models = sorted({r.model for r in records})
    print(f"Analysed {len(records)} samples from {len(log_files)} log(s); models: {models}")
    for name, path in outputs.items():
        print(f"  {name}: {path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
