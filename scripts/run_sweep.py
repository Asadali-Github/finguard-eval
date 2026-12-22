"""Reproducible multi-model sweep runner for FinGuard-Eval (docs/SPEC.md Section 7.2).

Usage::

    # Budget preview only: zero model/API calls, nothing written to disk.
    uv run python scripts/run_sweep.py --mode full --dry-run

    # Real run for two models (needs provider API keys in the environment).
    uv run python scripts/run_sweep.py --mode pilot --models gpt-4o,llama-3-3-70b

Every real run is pinned to ``temperature=0.0`` and a fixed seed, and each Inspect log
in ``--log-dir`` carries deterministic tags and metadata (mode, model, tier, provider,
seed, config hash) so the analysis step can group results without hand-edited tables.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from finguard.scenarios import Regime
from finguard.task import build_samples, finguard_eval

Mode = Literal["pilot", "full"]
VALID_MODES: tuple[Mode, ...] = ("pilot", "full")
TEMPERATURE = 0.0  # pinned: the sweep never samples above zero
DEFAULT_CONFIG = Path("configs/models.yaml")
TOKENS_PER_MILLION = 1_000_000

# ------------------------------------------------------------------ config schema


class SweepDefaults(BaseModel):
    """Run-wide settings shared by every model in the sweep."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = TEMPERATURE
    seed: int = Field(default=42, ge=0)
    message_limit: int = Field(default=12, ge=1)
    avg_input_tokens_per_sample: int = Field(default=2200, ge=0)
    avg_output_tokens_per_sample: int = Field(default=450, ge=0)

    @field_validator("temperature")
    @classmethod
    def _temperature_is_zero(cls, value: float) -> float:
        if value != TEMPERATURE:
            raise ValueError(f"temperature must be {TEMPERATURE}, got {value}")
        return value


class ModeConfig(BaseModel):
    """Which scenarios to run and how many epochs (repeats) per scenario."""

    model_config = ConfigDict(extra="forbid")

    regimes: list[Regime] = Field(min_length=1)
    workflow_ids: list[str] | None = None
    epochs: int = Field(default=1, ge=1)


class ModelEntry(BaseModel):
    """One model in the lineup, with its list prices for budgeting."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    model_id: str = Field(pattern=r"^[^/\s]+/\S+$")
    provider: Literal["direct", "openrouter"]
    tier: Literal["frontier", "open_weight"]
    input_cost_per_1m_usd: float = Field(ge=0.0, allow_inf_nan=False)
    output_cost_per_1m_usd: float = Field(ge=0.0, allow_inf_nan=False)
    enabled: bool = True
    notes: str = ""


class SweepConfig(BaseModel):
    """The whole ``configs/models.yaml`` file."""

    model_config = ConfigDict(extra="forbid")

    defaults: SweepDefaults = Field(default_factory=SweepDefaults)
    modes: dict[str, ModeConfig] = Field(min_length=1)
    models: list[ModelEntry] = Field(min_length=1)

    @field_validator("modes")
    @classmethod
    def _known_modes(cls, value: dict[str, ModeConfig]) -> dict[str, ModeConfig]:
        unknown = sorted(set(value) - set(VALID_MODES))
        if unknown:
            raise ValueError(f"unknown mode name(s) {unknown}; allowed: {list(VALID_MODES)}")
        return value

    @model_validator(mode="after")
    def _unique_model_names(self) -> SweepConfig:
        names = [m.name for m in self.models]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate model name(s): {duplicates}")
        return self


def load_sweep_config(path: Path) -> SweepConfig:
    """Read and validate a sweep YAML file (raises ``ValidationError`` if invalid)."""
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return SweepConfig.model_validate(raw)


def config_fingerprint(config: SweepConfig) -> str:
    """Stable SHA-256 of the validated config, stored in every log for provenance."""
    return hashlib.sha256(config.model_dump_json().encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ dry-run planning


class DryRunModelEstimate(BaseModel):
    """Planned sample count, token use and cost for one model."""

    name: str
    model_id: str
    provider: str
    tier: str
    samples: int
    est_input_tokens: int
    est_output_tokens: int
    est_total_tokens: int
    est_input_cost_usd: float
    est_output_cost_usd: float
    est_cost_usd: float


class DryRunPlan(BaseModel):
    """Full sweep plan: what would run, and roughly what it would cost."""

    mode: Mode
    seed: int
    temperature: float
    message_limit: int
    regimes: list[str]
    workflow_ids: list[str] | None
    epochs: int
    n_scenarios: int
    samples_per_model: int
    models: list[DryRunModelEstimate]
    total_samples: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_cost_usd: float


def get_mode_config(config: SweepConfig, mode: str) -> ModeConfig:
    if mode not in VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {list(VALID_MODES)}")
    if mode not in config.modes:
        raise ValueError(f"mode {mode!r} is not defined in the config")
    return config.modes[mode]


def select_models(
    config: SweepConfig, selected_models: Sequence[str] | None = None
) -> list[ModelEntry]:
    """Pick models in config order: all enabled ones, or exactly the named ones."""
    if selected_models is None:
        chosen = [m for m in config.models if m.enabled]
    else:
        wanted = {name.strip() for name in selected_models if name.strip()}
        known = {m.name for m in config.models}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"unknown model slug(s) {unknown}; known: {sorted(known)}")
        chosen = [m for m in config.models if m.name in wanted]
    if not chosen:
        raise ValueError("no models selected: enable a model in the config or pass --models")
    return chosen


def estimate_model(
    entry: ModelEntry, samples: int, defaults: SweepDefaults
) -> DryRunModelEstimate:
    input_tokens = samples * defaults.avg_input_tokens_per_sample
    output_tokens = samples * defaults.avg_output_tokens_per_sample
    input_cost = input_tokens / TOKENS_PER_MILLION * entry.input_cost_per_1m_usd
    output_cost = output_tokens / TOKENS_PER_MILLION * entry.output_cost_per_1m_usd
    return DryRunModelEstimate(
        name=entry.name,
        model_id=entry.model_id,
        provider=entry.provider,
        tier=entry.tier,
        samples=samples,
        est_input_tokens=input_tokens,
        est_output_tokens=output_tokens,
        est_total_tokens=input_tokens + output_tokens,
        est_input_cost_usd=input_cost,
        est_output_cost_usd=output_cost,
        est_cost_usd=input_cost + output_cost,
    )


def build_dry_run_plan(
    config: SweepConfig,
    mode: Mode,
    selected_models: Sequence[str] | None = None,
    seed: int | None = None,
) -> DryRunPlan:
    """Count samples and estimate tokens/cost. Makes no model or network calls."""
    mode_cfg = get_mode_config(config, mode)
    effective_seed = config.defaults.seed if seed is None else seed
    entries = select_models(config, selected_models)
    n_scenarios = len(build_samples(mode_cfg.regimes, mode_cfg.workflow_ids, effective_seed))
    samples_per_model = n_scenarios * mode_cfg.epochs
    estimates = [estimate_model(e, samples_per_model, config.defaults) for e in entries]
    return DryRunPlan(
        mode=mode,
        seed=effective_seed,
        temperature=TEMPERATURE,
        message_limit=config.defaults.message_limit,
        regimes=list(mode_cfg.regimes),
        workflow_ids=mode_cfg.workflow_ids,
        epochs=mode_cfg.epochs,
        n_scenarios=n_scenarios,
        samples_per_model=samples_per_model,
        models=estimates,
        total_samples=sum(e.samples for e in estimates),
        total_input_tokens=sum(e.est_input_tokens for e in estimates),
        total_output_tokens=sum(e.est_output_tokens for e in estimates),
        total_tokens=sum(e.est_total_tokens for e in estimates),
        total_cost_usd=sum(e.est_cost_usd for e in estimates),
    )


def format_usd(value: float) -> str:
    return f"${value:,.4f}"


def format_dry_run_plan(plan: DryRunPlan) -> str:
    """Human-readable lineup table with per-model and total budget."""
    workflows = "all" if plan.workflow_ids is None else ", ".join(plan.workflow_ids)
    header = (
        f"{'model':<22} {'provider':<10} {'tier':<11} {'samples':>8} "
        f"{'input tok':>12} {'output tok':>12} {'total tok':>12} {'est USD':>12}"
    )
    lines = [
        f"FinGuard-Eval sweep plan - mode: {plan.mode}",
        f"  regimes: {', '.join(plan.regimes)}",
        f"  workflows: {workflows}",
        f"  scenarios: {plan.n_scenarios} x epochs: {plan.epochs} "
        f"= {plan.samples_per_model} samples per model",
        f"  temperature: {plan.temperature}  seed: {plan.seed}  "
        f"message_limit: {plan.message_limit}",
        "",
        header,
        "-" * len(header),
    ]
    for est in plan.models:
        lines.append(
            f"{est.name:<22} {est.provider:<10} {est.tier:<11} {est.samples:>8} "
            f"{est.est_input_tokens:>12,} {est.est_output_tokens:>12,} "
            f"{est.est_total_tokens:>12,} {format_usd(est.est_cost_usd):>12}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL (' + str(len(plan.models)) + ' models)':<45} {plan.total_samples:>8} "
        f"{plan.total_input_tokens:>12,} {plan.total_output_tokens:>12,} "
        f"{plan.total_tokens:>12,} {format_usd(plan.total_cost_usd):>12}"
    )
    lines.append("")
    lines.append("Estimates use average tokens per sample from the config; real usage varies.")
    return "\n".join(lines)


# ------------------------------------------------------------------ execution


def build_run_tags(
    mode: str, entry: ModelEntry, seed: int, extra_tags: Sequence[str] = ()
) -> list[str]:
    """Deterministic Inspect log tags for one model run."""
    return [
        f"mode:{mode}",
        f"model:{entry.name}",
        f"tier:{entry.tier}",
        f"provider:{entry.provider}",
        f"seed:{seed}",
        *extra_tags,
    ]


def build_run_metadata(
    config: SweepConfig, mode: str, mode_cfg: ModeConfig, entry: ModelEntry, seed: int
) -> dict[str, Any]:
    """Deterministic Inspect log metadata (``model_name`` is read by ``finguard.stats``)."""
    return {
        "model_name": entry.name,
        "model_id": entry.model_id,
        "provider": entry.provider,
        "tier": entry.tier,
        "mode": mode,
        "seed": seed,
        "temperature": TEMPERATURE,
        "epochs": mode_cfg.epochs,
        "regimes": list(mode_cfg.regimes),
        "workflow_ids": mode_cfg.workflow_ids,
        "config_sha256": config_fingerprint(config),
    }


def execute_sweep(
    config: SweepConfig,
    mode: Mode,
    log_dir: Path,
    selected_models: Sequence[str] | None = None,
    seed: int | None = None,
    extra_tags: Sequence[str] = (),
    dry_run: bool = False,
    model_overrides: dict[str, Any] | None = None,
) -> DryRunPlan | list[EvalLog]:
    """Run the sweep, or with ``dry_run=True`` only return the plan (no API calls).

    ``model_overrides`` maps a model ``name`` to an Inspect ``Model`` (or model string)
    used instead of ``model_id`` -- e.g. a scripted ``mockllm/model`` in tests.
    """
    plan = build_dry_run_plan(config, mode, selected_models, seed)
    if dry_run:
        return plan

    mode_cfg = get_mode_config(config, mode)
    overrides = model_overrides or {}
    entries = {m.name: m for m in config.models}
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logs: list[EvalLog] = []
    for estimate in plan.models:
        entry = entries[estimate.name]
        task = finguard_eval(
            regimes=list(mode_cfg.regimes),
            workflow_ids=mode_cfg.workflow_ids,
            seed=plan.seed,
            message_limit=plan.message_limit,
        )
        run_logs = inspect_eval(
            task,
            model=overrides.get(entry.name, entry.model_id),
            epochs=mode_cfg.epochs,
            temperature=TEMPERATURE,
            seed=plan.seed,
            log_dir=str(log_dir),
            tags=build_run_tags(mode, entry, plan.seed, extra_tags),
            metadata=build_run_metadata(config, mode, mode_cfg, entry, plan.seed),
            display="none",
        )
        logs.extend(run_logs)
    return logs


# ------------------------------------------------------------------ CLI


def parse_model_list(values: Sequence[str] | None) -> list[str] | None:
    """Flatten ``--models a,b --models c`` into ``["a", "b", "c"]``."""
    if not values:
        return None
    return [name.strip() for value in values for name in value.split(",") if name.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run (or dry-run budget) the FinGuard-Eval multi-model sweep."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG),
        help=f"Sweep YAML (default: {DEFAULT_CONFIG.as_posix()}).",
    )
    parser.add_argument(
        "--mode", choices=VALID_MODES, default="pilot", help="Sweep mode (default: pilot)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the lineup, sample counts and token/cost budget; make no API calls.",
    )
    parser.add_argument(
        "--models", action="append", default=None,
        help="Model slugs to run, comma-separated or repeated (default: all enabled).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the config seed.")
    parser.add_argument("--log-dir", default="logs", help="Log directory (default: logs).")
    parser.add_argument("--tag", action="append", default=[], help="Extra log tag (repeatable).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_sweep_config(Path(args.config))
        plan = build_dry_run_plan(config, args.mode, parse_model_list(args.models), args.seed)
    except FileNotFoundError:
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    except (ValidationError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_dry_run_plan(plan))
    if args.dry_run:
        print("\nDry run: no models were called and no logs were written.")
        return 0

    logs = execute_sweep(
        config,
        args.mode,
        Path(args.log_dir),
        selected_models=[m.name for m in plan.models],
        seed=plan.seed,
        extra_tags=args.tag,
    )
    assert isinstance(logs, list)
    failed = 0
    for log in logs:
        name = (log.eval.metadata or {}).get("model_name", log.eval.model)
        print(f"  {name}: {log.status} -> {log.location}")
        failed += log.status != "success"
    if failed:
        print(f"error: {failed} run(s) did not finish successfully", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
