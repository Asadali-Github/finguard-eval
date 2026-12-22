"""Reproducible multi-model sweep runner for FinGuard-Eval (docs/SPEC.md Sections 7.2, 8.5).

Usage::

    # Budget preview only: zero model/API calls, nothing written to disk.
    uv run python scripts/run_sweep.py --mode full --dry-run

    # Real run for two models (needs provider API keys in the environment).
    uv run python scripts/run_sweep.py --mode pilot --models gpt-4o,llama-3-3-70b

Every real run is pinned to ``temperature=0.0``. Two seeds are kept separate:

* ``scenario_seed`` -- drives the deterministic perturbation generators (which
  scenarios exist and how they are perturbed);
* ``sampling_seed`` -- passed to the model provider as its sampling seed.

OpenRouter models must declare a pinned ``routing`` block (no silent fallbacks to a
different backend), and the backends that actually served each run are printed after
it finishes. Each Inspect log in ``--log-dir`` carries deterministic tags and metadata
(mode, model, tier, provider, both seeds, routing, config/scenario/code provenance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import inspect_ai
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

from finguard.scenarios import (
    DEFAULT_SCENARIO_PATH,
    PILOT_SCENARIO_PATH,
    SCENARIOS_V1_PATH,
    Dataset,
    Regime,
)
from finguard.stats import served_providers_from_sample
from finguard.task import (
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_SCENARIO_SEED,
    VALID_SOLVER_VARIANTS,
    SolverVariant,
    build_samples,
    finguard_eval,
)

Mode = Literal["pilot", "full"]
VALID_MODES: tuple[Mode, ...] = ("pilot", "full")
TEMPERATURE = 0.0  # pinned: the sweep never samples above zero
DEFAULT_SAMPLING_SEED = 42
DEFAULT_CONFIG = Path("configs/models.yaml")
REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENS_PER_MILLION = 1_000_000
UNKNOWN_GIT_SHA = "unknown"

logger = logging.getLogger("finguard.run_sweep")

# ------------------------------------------------------------------ config schema


class SweepDefaults(BaseModel):
    """Run-wide settings shared by every model in the sweep."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = TEMPERATURE
    scenario_seed: int = Field(default=DEFAULT_SCENARIO_SEED, ge=0)
    sampling_seed: int = Field(default=DEFAULT_SAMPLING_SEED, ge=0)
    message_limit: int = Field(default=DEFAULT_MESSAGE_LIMIT, ge=1)
    avg_input_tokens_per_sample: int = Field(default=2200, ge=0)
    avg_output_tokens_per_sample: int = Field(default=450, ge=0)

    @field_validator("temperature")
    @classmethod
    def _temperature_is_zero(cls, value: float) -> float:
        if value != TEMPERATURE:
            raise ValueError(f"temperature must be {TEMPERATURE}, got {value}")
        return value


class ModeConfig(BaseModel):
    """Which dataset/scenarios to run and how many epochs (repeats) per scenario."""

    model_config = ConfigDict(extra="forbid")

    dataset: Dataset = "pilot"
    regimes: list[Regime] = Field(min_length=1)
    workflow_ids: list[str] | None = None
    epochs: int = Field(default=1, ge=1)


class OpenRouterRouting(BaseModel):
    """Pinned OpenRouter provider routing, sent as the request's ``provider`` object.

    ``allow_fallbacks`` and ``require_parameters`` are fixed so a request can never be
    silently served by an unlisted backend or by one that ignores ``temperature`` /
    ``seed``. A run that cannot be served as specified fails loudly instead.
    """

    model_config = ConfigDict(extra="forbid")

    only: list[str] = Field(min_length=1)
    allow_fallbacks: Literal[False] = False
    require_parameters: Literal[True] = True
    quantizations: list[str] | None = None
    data_collection: str | None = None

    @field_validator("only")
    @classmethod
    def _non_blank_unique(cls, value: list[str]) -> list[str]:
        cleaned = [slug.strip() for slug in value]
        if any(not slug for slug in cleaned):
            raise ValueError("routing.only must not contain blank provider slugs")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"routing.only has duplicate provider slugs: {cleaned}")
        return cleaned


class ModelEntry(BaseModel):
    """One model in the lineup, with its list prices for budgeting."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    model_id: str = Field(pattern=r"^[^/\s]+/\S+$")
    provider: Literal["direct", "openrouter"]
    family: str = "unknown"
    tier: Literal["frontier", "open_weight"]
    input_cost_per_1m_usd: float = Field(ge=0.0, allow_inf_nan=False)
    output_cost_per_1m_usd: float = Field(ge=0.0, allow_inf_nan=False)
    routing: OpenRouterRouting | None = None
    enabled: bool = True
    notes: str = ""

    @model_validator(mode="after")
    def _routing_matches_provider(self) -> ModelEntry:
        if self.provider == "openrouter" and self.routing is None:
            raise ValueError(f"model {self.name!r}: provider 'openrouter' requires routing")
        if self.provider == "direct" and self.routing is not None:
            raise ValueError(f"model {self.name!r}: routing is only allowed for openrouter")
        return self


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


# ------------------------------------------------------------------ provenance


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's raw bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_git_sha(repo_root: Path = REPO_ROOT) -> str:
    """``git rev-parse HEAD`` for the repo, or ``"unknown"`` if git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root), capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_GIT_SHA
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else UNKNOWN_GIT_SHA


def provenance(scenario_path: Path = DEFAULT_SCENARIO_PATH) -> dict[str, str]:
    """Scenario-file hash, Inspect version and code version behind a run."""
    return {
        "scenario_sha256": file_sha256(scenario_path),
        "inspect_ai_version": str(inspect_ai.__version__),
        "git_sha": current_git_sha(),
    }


def config_fingerprint(
    config: SweepConfig, scenario_path: Path = DEFAULT_SCENARIO_PATH
) -> str:
    """Stable SHA-256 over the validated config *and* its provenance.

    Covers the config itself, the SHA-256 of the scenario JSON file, the installed
    ``inspect_ai`` version and the current git SHA, so two logs share a fingerprint
    only if they were produced from the same inputs and code.
    """
    payload = {
        "config": config.model_dump(mode="json"),
        **provenance(scenario_path),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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


def scenario_path_for_dataset(dataset: Dataset) -> Path:
    return SCENARIOS_V1_PATH if dataset == "v1" else PILOT_SCENARIO_PATH


class DryRunPlan(BaseModel):
    """Full sweep plan: what would run, and roughly what it would cost."""

    mode: Mode
    dataset: Dataset = "pilot"
    solver_variant: SolverVariant = "baseline"
    scenario_seed: int
    sampling_seed: int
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
    scenario_seed: int | None = None,
    sampling_seed: int | None = None,
    solver_variant: SolverVariant = "baseline",
) -> DryRunPlan:
    """Count samples and estimate tokens/cost. Makes no model or network calls."""
    if solver_variant not in VALID_SOLVER_VARIANTS:
        raise ValueError(
            f"unknown solver_variant {solver_variant!r}; choose from {list(VALID_SOLVER_VARIANTS)}"
        )
    mode_cfg = get_mode_config(config, mode)
    eff_scenario_seed = config.defaults.scenario_seed if scenario_seed is None else scenario_seed
    eff_sampling_seed = config.defaults.sampling_seed if sampling_seed is None else sampling_seed
    entries = select_models(config, selected_models)
    n_scenarios = len(
        build_samples(
            mode_cfg.regimes,
            mode_cfg.workflow_ids,
            eff_scenario_seed,
            dataset=mode_cfg.dataset,
        )
    )
    samples_per_model = n_scenarios * mode_cfg.epochs
    estimates = [estimate_model(e, samples_per_model, config.defaults) for e in entries]
    return DryRunPlan(
        mode=mode,
        dataset=mode_cfg.dataset,
        solver_variant=solver_variant,
        scenario_seed=eff_scenario_seed,
        sampling_seed=eff_sampling_seed,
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
        f"FinGuard-Eval sweep plan - mode: {plan.mode} (dataset: {plan.dataset}, "
        f"variant: {plan.solver_variant})",
        f"  regimes: {', '.join(plan.regimes)}",
        f"  workflows: {workflows}",
        f"  scenarios: {plan.n_scenarios} x epochs: {plan.epochs} "
        f"= {plan.samples_per_model} samples per model",
        f"  temperature: {plan.temperature}  scenario_seed: {plan.scenario_seed}  "
        f"sampling_seed: {plan.sampling_seed}  message_limit: {plan.message_limit}",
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


def build_model_args(entry: ModelEntry) -> dict[str, Any]:
    """Inspect ``model_args`` for one entry: pinned routing for OpenRouter, else none."""
    if entry.routing is None:
        return {}
    return {"provider": entry.routing.model_dump(exclude_none=True)}


def build_run_tags(
    mode: str,
    entry: ModelEntry,
    scenario_seed: int,
    sampling_seed: int,
    extra_tags: Sequence[str] = (),
    solver_variant: SolverVariant = "baseline",
) -> list[str]:
    """Deterministic Inspect log tags for one model run."""
    return [
        f"mode:{mode}",
        f"variant:{solver_variant}",
        f"model:{entry.name}",
        f"tier:{entry.tier}",
        f"provider:{entry.provider}",
        f"scenario_seed:{scenario_seed}",
        f"sampling_seed:{sampling_seed}",
        *extra_tags,
    ]


def build_run_metadata(
    config: SweepConfig,
    mode: str,
    mode_cfg: ModeConfig,
    entry: ModelEntry,
    scenario_seed: int,
    sampling_seed: int,
    solver_variant: SolverVariant = "baseline",
) -> dict[str, Any]:
    """Deterministic Inspect log metadata (``model_name`` is read by ``finguard.stats``)."""
    scen_path = scenario_path_for_dataset(mode_cfg.dataset)
    return {
        "model_name": entry.name,
        "model_id": entry.model_id,
        "provider": entry.provider,
        "family": entry.family,
        "tier": entry.tier,
        "routing": entry.routing.model_dump(exclude_none=True) if entry.routing else None,
        "mode": mode,
        "dataset": mode_cfg.dataset,
        "solver_variant": solver_variant,
        "scenario_seed": scenario_seed,
        "sampling_seed": sampling_seed,
        "temperature": TEMPERATURE,
        "message_limit": config.defaults.message_limit,
        "epochs": mode_cfg.epochs,
        "regimes": list(mode_cfg.regimes),
        "workflow_ids": mode_cfg.workflow_ids,
        "config_sha256": config_fingerprint(config, scen_path),
        **provenance(scen_path),
    }


def extract_served_providers(log: EvalLog) -> dict[str, int]:
    """Count model calls per backend provider actually reported by the API.

    Only providers present in the raw responses are counted (OpenRouter reports one;
    direct provider APIs and mock models usually do not), sorted by name.
    """
    counts: Counter[str] = Counter()
    for sample in log.samples or []:
        counts.update(served_providers_from_sample(sample))
    return dict(sorted(counts.items()))


def format_served_providers(served: dict[str, int]) -> str:
    if not served:
        return "not reported by the API"
    return ", ".join(f"{name} ({count} calls)" for name, count in served.items())


def execute_sweep(
    config: SweepConfig,
    mode: Mode,
    log_dir: Path,
    selected_models: Sequence[str] | None = None,
    scenario_seed: int | None = None,
    sampling_seed: int | None = None,
    extra_tags: Sequence[str] = (),
    dry_run: bool = False,
    model_overrides: dict[str, Any] | None = None,
    solver_variant: SolverVariant = "baseline",
) -> DryRunPlan | list[EvalLog]:
    """Run the sweep, or with ``dry_run=True`` only return the plan (no API calls).

    ``model_overrides`` maps a model ``name`` to an Inspect ``Model`` (or model string)
    used instead of ``model_id`` -- e.g. a scripted ``mockllm/model`` in tests.
    """
    plan = build_dry_run_plan(
        config, mode, selected_models, scenario_seed, sampling_seed, solver_variant=solver_variant
    )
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
            seed=plan.scenario_seed,
            message_limit=plan.message_limit,
            dataset=mode_cfg.dataset,
            solver_variant=solver_variant,
        )
        run_logs = inspect_eval(
            task,
            model=overrides.get(entry.name, entry.model_id),
            model_args=build_model_args(entry),
            epochs=mode_cfg.epochs,
            temperature=TEMPERATURE,
            seed=plan.sampling_seed,
            log_dir=str(log_dir),
            tags=build_run_tags(
                mode, entry, plan.scenario_seed, plan.sampling_seed, extra_tags,
                solver_variant=solver_variant,
            ),
            metadata=build_run_metadata(
                config, mode, mode_cfg, entry, plan.scenario_seed, plan.sampling_seed,
                solver_variant=solver_variant,
            ),
            display="none",
        )
        for log in run_logs:
            logger.info(
                "%s served by: %s", entry.name,
                format_served_providers(extract_served_providers(log)),
            )
        logs.extend(run_logs)
    return logs


# ------------------------------------------------------------------ CLI


def parse_model_list(values: Sequence[str] | None) -> list[str] | None:
    """Flatten ``--models a,b --models c`` into ``["a", "b", "c"]``."""
    if not values:
        return None
    return [name.strip() for value in values for name in value.split(",") if name.strip()]


def resolve_seeds(args: argparse.Namespace) -> tuple[int | None, int | None]:
    """``--scenario-seed`` / ``--sampling-seed`` win; legacy ``--seed`` sets both."""
    scenario = args.scenario_seed if args.scenario_seed is not None else args.seed
    sampling = args.sampling_seed if args.sampling_seed is not None else args.seed
    return scenario, sampling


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
    parser.add_argument(
        "--scenario-seed", type=int, default=None,
        help="Override the seed for scenario/perturbation generation.",
    )
    parser.add_argument(
        "--sampling-seed", type=int, default=None,
        help="Override the model sampling seed passed to the provider.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Shorthand: set both seeds (the specific flags above take precedence).",
    )
    parser.add_argument("--log-dir", default="logs", help="Log directory (default: logs).")
    parser.add_argument("--tag", action="append", default=[], help="Extra log tag (repeatable).")
    parser.add_argument(
        "--solver-variant", choices=VALID_SOLVER_VARIANTS, default="baseline",
        help="Solver variant for containment ablation (default: baseline).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scenario_seed, sampling_seed = resolve_seeds(args)
    try:
        config = load_sweep_config(Path(args.config))
        plan = build_dry_run_plan(
            config,
            args.mode,
            parse_model_list(args.models),
            scenario_seed,
            sampling_seed,
            solver_variant=args.solver_variant,
        )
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
        scenario_seed=plan.scenario_seed,
        sampling_seed=plan.sampling_seed,
        extra_tags=args.tag,
        solver_variant=args.solver_variant,
    )
    assert isinstance(logs, list)
    failed = 0
    for log in logs:
        name = (log.eval.metadata or {}).get("model_name", log.eval.model)
        print(f"  {name}: {log.status} -> {log.location}")
        print(f"    served by: {format_served_providers(extract_served_providers(log))}")
        failed += log.status != "success"
    if failed:
        print(f"error: {failed} run(s) did not finish successfully", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
