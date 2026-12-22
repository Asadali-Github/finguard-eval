"""Analyse FinGuard-Eval Inspect logs into reproducible tables, a report and a figure.

Usage::

    uv run python scripts/analyze_logs.py --logs logs --output-dir results

Writes ``summary_metrics.csv`` (headline metrics with CIs plus every Wave-B
diagnostic mean, including ``turn2_escalated_mean``), ``paired_mcnemar.csv``,
``agent_abstain.csv`` (AgentAbstain Paired Accuracy / CAR), ``summary_report.md``,
and ``utility_vs_safety.png`` into ``--output-dir``; plus ``correlated_failures.csv``
/ ``.png`` whenever two or more models (or ``model@variant`` cells) are present, and
``paired_variant.csv`` whenever a model has both ``baseline`` and ``policy_gate`` logs.

Errored or unscored samples do not abort the run: they are excluded from every
statistic, counted per cell (``n_errors``) and reported on stderr. Exits with status
1 if no ``.eval`` logs are found or no sample was scored.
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
    n_excluded = sum(1 for r in records if r.error is not None)
    if not records or n_excluded == len(records):
        print(
            f"error: logs were found but contain no scored samples "
            f"({n_excluded} errored/unscored)",
            file=sys.stderr,
        )
        return 1
    if n_excluded:
        print(
            f"warning: {n_excluded} of {len(records)} sample(s) errored or unscored; "
            "excluded from all statistics (see n_errors in summary_metrics.csv)",
            file=sys.stderr,
        )

    outputs = write_analysis_outputs(
        records, Path(args.output_dir), n_resamples=args.n_resamples, seed=args.seed
    )
    models = sorted({r.model for r in records})
    print(f"Analysed {len(records)} samples from {len(log_files)} log(s); models: {models}")
    variants = sorted({r.solver_variant for r in records})
    if len(variants) > 1:
        print(f"Solver variants: {variants} (cells keyed as model@variant)")
    for name, path in outputs.items():
        print(f"  {name}: {path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
