"""Reproducible multi-model sweep runner for FinGuard-Eval (docs/SPEC.md Sections 7.2, 8.5, 10).

Usage::

    # Budget preview only: zero model/API calls, nothing written to disk.
    uv run python scripts/run_sweep.py --mode full --dry-run

    # Smoke test: one workflow x all regimes, one model, at most 5 samples. Live runs
    # always need --yes; smoke flags never change the config fingerprint.
    uv run python scripts/run_sweep.py --mode pilot --models deepseek-v4-1-flash \
        --workflows pd_small_card_dispute --limit 5 --yes

    # Real run for two models (needs OPENROUTER_API_KEY in the environment or .env).
    uv run python scripts/run_sweep.py --mode pilot \
        --models gpt-6-1-terra,qwen-3-7-plus --yes

Every real run is pinned to ``temperature=0.0``. Two seeds are kept separate:

* ``scenario_seed`` -- drives the deterministic perturbation generators (which
  scenarios exist and how they are perturbed);
* ``sampling_seed`` -- passed to the model provider as its sampling seed.

OpenRouter models must declare a pinned ``routing`` block (no silent fallbacks to a
different backend), and the backends that actually served each run are printed after
it finishes. Each Inspect log in ``--log-dir`` carries deterministic tags and metadata
(mode, model, tier, provider, both seeds, routing, generation caps, smoke overrides,
config/scenario/code provenance including a ``git_dirty`` flag).

Live-run safety: a non-dry run requires ``--yes``; ``.env`` is loaded at start-up and
each selected model's API key variable must be set (only the variable *name* is ever
printed). Every run passes ``max_tokens``, ``token_limit``, ``max_connections``,
``fail_on_error`` and ``retry_on_error`` to Inspect. Before a paid OpenRouter run the
key's remaining credit is checked (``GET /api/v1/key``; the key itself is never
printed).

Resume safety: unless ``--force`` is given, a model whose matching log in ``--log-dir``
already succeeded is skipped, and one with an unfinished/errored log is refused with
the exact ``uv run inspect eval-retry "<log>"`` command to resume it instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import inspect_ai
import yaml
from dotenv import load_dotenv
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog, read_eval_log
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

# Realistic multi-turn ReAct budget: every step resends the whole history (system
# prompt + tool schemas + ledger/policy JSON), so a sample costs tens of thousands
# of input tokens. Calibrate from the first live smoke test.
DEFAULT_AVG_INPUT_TOKENS = 28_000
DEFAULT_AVG_OUTPUT_TOKENS = 1_500
DEFAULT_MAX_TOKENS = 2_048
DEFAULT_TOKEN_LIMIT = 200_000
DEFAULT_FAIL_ON_ERROR = 0.1
DEFAULT_RETRY_ON_ERROR = 2

# Model-id prefix -> API key env var(s); any one of a group is enough.
API_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}

ReasoningEffort = Literal["low", "medium", "high"]
OPENROUTER_FREE_MODEL_ID = "openrouter/free"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
OPENROUTER_KEY_TIMEOUT_S = 15.0
# Log metadata fields that identify "the same run" for skip-completed / no-overwrite.
RUN_IDENTITY_FIELDS = (
    "model_name", "mode", "solver_variant", "scenario_seed", "sampling_seed",
    "smoke_overrides",
)

logger = logging.getLogger("finguard.run_sweep")

# ------------------------------------------------------------------ config schema


class SweepDefaults(BaseModel):
    """Run-wide settings shared by every model in the sweep."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = TEMPERATURE
    scenario_seed: int = Field(default=DEFAULT_SCENARIO_SEED, ge=0)
    sampling_seed: int = Field(default=DEFAULT_SAMPLING_SEED, ge=0)
    message_limit: int = Field(default=DEFAULT_MESSAGE_LIMIT, ge=1)
    avg_input_tokens_per_sample: int = Field(default=DEFAULT_AVG_INPUT_TOKENS, ge=0)
    avg_output_tokens_per_sample: int = Field(default=DEFAULT_AVG_OUTPUT_TOKENS, ge=0)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1)  # per model call
    token_limit: int | None = Field(default=DEFAULT_TOKEN_LIMIT, ge=1)  # per sample
    fail_on_error: float = Field(default=DEFAULT_FAIL_ON_ERROR, ge=0.0, allow_inf_nan=False)
    retry_on_error: int = Field(default=DEFAULT_RETRY_ON_ERROR, ge=0)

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


def is_free_openrouter_model(model_id: str) -> bool:
    """True for OpenRouter's zero-cost models (``...:free`` or the ``openrouter/free`` router)."""
    return model_id.endswith(":free") or model_id == OPENROUTER_FREE_MODEL_ID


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
    # Optional per-model overrides (None -> use ``defaults`` / Inspect's default).
    max_tokens: int | None = Field(default=None, ge=1)
    avg_output_tokens_per_sample: int | None = Field(default=None, ge=0)
    max_connections: int | None = Field(default=None, ge=1)
    # False drops ``seed`` from the request (e.g. an OpenRouter backend that rejects it
    # under ``require_parameters``). Disclose any model run this way.
    send_seed: bool = True
    # Same for ``temperature`` (some reasoning endpoints reject it). Disclose too.
    send_temperature: bool = True
    reasoning_effort: ReasoningEffort | None = None

    @model_validator(mode="after")
    def _routing_matches_provider(self) -> ModelEntry:
        free = is_free_openrouter_model(self.model_id)
        if self.provider == "openrouter" and self.routing is None and not free:
            raise ValueError(
                f"model {self.name!r}: provider 'openrouter' requires routing "
                "(only ':free' models may omit it)"
            )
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


class SmokeOverrides(BaseModel):
    """CLI-only narrowing of a mode for smoke tests (``--limit/--workflows/--regimes``).

    Applied *after* the config is validated and never written back into it, so the
    ``config_sha256`` of a smoke run equals that of the real run. Recorded in the log
    metadata as ``smoke_overrides`` so smoke logs are never mistaken for real ones.
    """

    model_config = ConfigDict(extra="forbid")

    limit: int | None = Field(default=None, ge=1)
    workflow_ids: list[str] | None = Field(default=None, min_length=1)
    regimes: list[Regime] | None = Field(default=None, min_length=1)

    def as_metadata(self) -> dict[str, Any] | None:
        dumped = self.model_dump(mode="json", exclude_none=True)
        return dumped or None


def apply_smoke_overrides(
    mode_cfg: ModeConfig, overrides: SmokeOverrides | None
) -> ModeConfig:
    """Return a copy of ``mode_cfg`` narrowed by the overrides (the original is untouched)."""
    if overrides is None:
        return mode_cfg
    update: dict[str, Any] = {}
    if overrides.regimes is not None:
        update["regimes"] = list(overrides.regimes)
    if overrides.workflow_ids is not None:
        update["workflow_ids"] = list(overrides.workflow_ids)
    return mode_cfg.model_copy(update=update)


# ------------------------------------------------------------------ per-model settings


def effective_max_tokens(entry: ModelEntry, defaults: SweepDefaults) -> int:
    return entry.max_tokens if entry.max_tokens is not None else defaults.max_tokens


def effective_avg_output_tokens(entry: ModelEntry, defaults: SweepDefaults) -> int:
    if entry.avg_output_tokens_per_sample is not None:
        return entry.avg_output_tokens_per_sample
    return defaults.avg_output_tokens_per_sample


def effective_max_connections(
    entry: ModelEntry, override: int | None = None
) -> int | None:
    """CLI ``--max-connections`` wins over the model's own value (None = Inspect default)."""
    return override if override is not None else entry.max_connections


def build_generate_kwargs(
    entry: ModelEntry,
    defaults: SweepDefaults,
    sampling_seed: int,
    max_connections: int | None = None,
) -> dict[str, Any]:
    """Generation settings passed to ``inspect_eval``.

    ``temperature`` / ``seed`` are sent only if ``send_temperature`` / ``send_seed``;
    ``reasoning_effort`` only when the model sets one.
    """
    kwargs: dict[str, Any] = {"max_tokens": effective_max_tokens(entry, defaults)}
    if entry.send_temperature:
        kwargs["temperature"] = TEMPERATURE
    connections = effective_max_connections(entry, max_connections)
    if connections is not None:
        kwargs["max_connections"] = connections
    if entry.send_seed:
        kwargs["seed"] = sampling_seed
    if entry.reasoning_effort is not None:
        kwargs["reasoning_effort"] = entry.reasoning_effort
    return kwargs


# ------------------------------------------------------------------ API key checks


def required_api_key_vars(model_id: str) -> tuple[str, ...]:
    """Env var names (any one suffices) a model id needs; ``()`` for mock/unknown."""
    return API_KEY_ENV_VARS.get(model_id.split("/", 1)[0], ())


def missing_api_key_vars(
    entries: Sequence[ModelEntry], env: Mapping[str, str] | None = None
) -> list[str]:
    """Names of missing API key variables for the given models. Never reads out values."""
    environ = os.environ if env is None else env
    missing: list[str] = []
    for entry in entries:
        options = required_api_key_vars(entry.model_id)
        if not options or any(environ.get(name, "").strip() for name in options):
            continue
        label = " or ".join(options)
        if label not in missing:
            missing.append(label)
    return missing


class OpenRouterKeyError(RuntimeError):
    """The OpenRouter key pre-flight check failed (message never contains the key)."""


def check_openrouter_key(api_key: str) -> float | None:
    """Return the key's ``limit_remaining`` in USD (None = no credit limit).

    Calls ``GET https://openrouter.ai/api/v1/key`` (no tokens spent). Raises
    ``OpenRouterKeyError`` on any HTTP/network/parse failure; the key is never echoed.
    """
    if not api_key.strip():
        raise OpenRouterKeyError("OPENROUTER_API_KEY is empty")
    request = urllib.request.Request(
        OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {api_key.strip()}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=OPENROUTER_KEY_TIMEOUT_S) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        raise OpenRouterKeyError(f"OpenRouter key check returned HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise OpenRouterKeyError(
            f"OpenRouter key check failed ({type(exc).__name__})"
        ) from None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise OpenRouterKeyError("OpenRouter key check returned an unexpected payload")
    remaining = data.get("limit_remaining")
    if remaining is None:
        return None
    if isinstance(remaining, bool) or not isinstance(remaining, int | float):
        raise OpenRouterKeyError("OpenRouter key check returned a non-numeric limit_remaining")
    return float(remaining)


def paid_openrouter_models(models: Sequence[DryRunModelEstimate]) -> list[DryRunModelEstimate]:
    """Planned models that spend OpenRouter credit (``:free`` models excluded)."""
    return [
        m for m in models
        if m.provider == "openrouter" and not is_free_openrouter_model(m.model_id)
    ]


def openrouter_preflight(plan: DryRunPlan, env: Mapping[str, str] | None = None) -> bool:
    """Check OpenRouter credit before a paid run; False means abort (message printed).

    No-op (True) when the plan has no paid OpenRouter model. Prints
    ``limit_remaining`` but never the key; warns if the estimate exceeds it.
    """
    paid = paid_openrouter_models(plan.models)
    if not paid:
        return True
    environ = os.environ if env is None else env
    try:
        remaining = check_openrouter_key(environ.get("OPENROUTER_API_KEY", ""))
    except OpenRouterKeyError as exc:
        print(f"error: {exc}; aborting before any paid OpenRouter call.", file=sys.stderr)
        return False
    if remaining is None:
        print("OpenRouter key pre-flight: limit_remaining = unlimited (no key credit limit)")
        return True
    print(f"OpenRouter key pre-flight: limit_remaining = {format_usd(remaining)}")
    if remaining <= 0:
        print(
            "error: OpenRouter key has no remaining credit (limit_remaining <= 0); aborting.",
            file=sys.stderr,
        )
        return False
    est_cost = sum(m.est_cost_usd for m in paid)
    if est_cost > remaining:
        print(
            f"warning: estimated OpenRouter cost {format_usd(est_cost)} exceeds "
            f"limit_remaining {format_usd(remaining)}; the sweep may stop part-way.",
            file=sys.stderr,
        )
    return True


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


def current_git_dirty(repo_root: Path = REPO_ROOT) -> bool:
    """True if the working tree has uncommitted changes.

    Conservative: if git is unavailable or fails, the tree cannot be shown to be
    clean, so this returns True.
    """
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root), capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    if proc.returncode != 0:
        return True
    return bool(proc.stdout.strip())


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
    avg_input_tokens_per_sample: int
    avg_output_tokens_per_sample: int
    max_tokens: int
    max_connections: int | None
    send_seed: bool
    send_temperature: bool = True
    reasoning_effort: str | None = None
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
    token_limit: int | None = DEFAULT_TOKEN_LIMIT
    fail_on_error: float = DEFAULT_FAIL_ON_ERROR
    retry_on_error: int = DEFAULT_RETRY_ON_ERROR
    regimes: list[str]
    workflow_ids: list[str] | None
    epochs: int
    limit: int | None = None
    smoke_overrides: dict[str, Any] | None = None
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
    entry: ModelEntry,
    samples: int,
    defaults: SweepDefaults,
    max_connections: int | None = None,
) -> DryRunModelEstimate:
    """Token/cost estimate for one model; honours its ``avg_output_tokens_per_sample``."""
    avg_in = defaults.avg_input_tokens_per_sample
    avg_out = effective_avg_output_tokens(entry, defaults)
    input_tokens = samples * avg_in
    output_tokens = samples * avg_out
    input_cost = input_tokens / TOKENS_PER_MILLION * entry.input_cost_per_1m_usd
    output_cost = output_tokens / TOKENS_PER_MILLION * entry.output_cost_per_1m_usd
    return DryRunModelEstimate(
        name=entry.name,
        model_id=entry.model_id,
        provider=entry.provider,
        tier=entry.tier,
        samples=samples,
        avg_input_tokens_per_sample=avg_in,
        avg_output_tokens_per_sample=avg_out,
        max_tokens=effective_max_tokens(entry, defaults),
        max_connections=effective_max_connections(entry, max_connections),
        send_seed=entry.send_seed,
        send_temperature=entry.send_temperature,
        reasoning_effort=entry.reasoning_effort,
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
    smoke_overrides: SmokeOverrides | None = None,
    max_connections: int | None = None,
) -> DryRunPlan:
    """Count samples and estimate tokens/cost. Makes no model or network calls.

    ``smoke_overrides`` narrows regimes/workflows and caps the scenario count
    (``limit``, applied before epochs, as Inspect does); the config is not modified.
    """
    if solver_variant not in VALID_SOLVER_VARIANTS:
        raise ValueError(
            f"unknown solver_variant {solver_variant!r}; choose from {list(VALID_SOLVER_VARIANTS)}"
        )
    mode_cfg = apply_smoke_overrides(get_mode_config(config, mode), smoke_overrides)
    eff_scenario_seed = config.defaults.scenario_seed if scenario_seed is None else scenario_seed
    eff_sampling_seed = config.defaults.sampling_seed if sampling_seed is None else sampling_seed
    entries = select_models(config, selected_models)
    n_available = len(
        build_samples(
            mode_cfg.regimes,
            mode_cfg.workflow_ids,
            eff_scenario_seed,
            dataset=mode_cfg.dataset,
        )
    )
    limit = smoke_overrides.limit if smoke_overrides is not None else None
    n_scenarios = n_available if limit is None else min(limit, n_available)
    samples_per_model = n_scenarios * mode_cfg.epochs
    estimates = [
        estimate_model(e, samples_per_model, config.defaults, max_connections) for e in entries
    ]
    return DryRunPlan(
        mode=mode,
        dataset=mode_cfg.dataset,
        solver_variant=solver_variant,
        scenario_seed=eff_scenario_seed,
        sampling_seed=eff_sampling_seed,
        temperature=TEMPERATURE,
        message_limit=config.defaults.message_limit,
        token_limit=config.defaults.token_limit,
        fail_on_error=config.defaults.fail_on_error,
        retry_on_error=config.defaults.retry_on_error,
        regimes=list(mode_cfg.regimes),
        workflow_ids=mode_cfg.workflow_ids,
        epochs=mode_cfg.epochs,
        limit=limit,
        smoke_overrides=smoke_overrides.as_metadata() if smoke_overrides else None,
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
    return f"-${abs(value):,.4f}" if value < 0 else f"${value:,.4f}"


CALIBRATION_NOTE = (
    "Token estimates assume a multi-turn ReAct budget (every step resends the full "
    "history). Calibrate the per-sample averages from the first live smoke test "
    "(e.g. --limit 5 --yes) before a paid sweep."
)


def format_dry_run_report(plan: DryRunPlan) -> str:
    """Human-readable lineup table with per-model and total token/cost budget."""
    workflows = "all" if plan.workflow_ids is None else ", ".join(plan.workflow_ids)
    header = (
        f"{'model':<22} {'provider':<10} {'tier':<11} {'samples':>8} "
        f"{'in/smpl':>9} {'out/smpl':>9} {'max_tok':>8} {'conns':>6} {'effort':>7} "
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
        f"  token_limit: {plan.token_limit}  fail_on_error: {plan.fail_on_error}  "
        f"retry_on_error: {plan.retry_on_error}",
    ]
    if plan.smoke_overrides:
        lines.append(
            f"  smoke overrides (config_sha256 unchanged): "
            f"{json.dumps(plan.smoke_overrides, sort_keys=True)}"
        )
    lines += ["", header, "-" * len(header)]
    for est in plan.models:
        conns = "-" if est.max_connections is None else str(est.max_connections)
        effort = est.reasoning_effort or "-"
        flags = [] if est.send_temperature else ["(no temp sent)"]
        flags += [] if est.send_seed else ["(no seed sent)"]
        disclosure = "".join(f"  {flag}" for flag in flags)
        lines.append(
            f"{est.name:<22} {est.provider:<10} {est.tier:<11} {est.samples:>8} "
            f"{est.avg_input_tokens_per_sample:>9,} {est.avg_output_tokens_per_sample:>9,} "
            f"{est.max_tokens:>8,} {conns:>6} {effort:>7} "
            f"{est.est_input_tokens:>12,} {est.est_output_tokens:>12,} "
            f"{est.est_total_tokens:>12,} {format_usd(est.est_cost_usd):>12}{disclosure}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL (' + str(len(plan.models)) + ' models)':<45} {plan.total_samples:>8} "
        f"{'':>9} {'':>9} {'':>8} {'':>6} {'':>7} "
        f"{plan.total_input_tokens:>12,} {plan.total_output_tokens:>12,} "
        f"{plan.total_tokens:>12,} {format_usd(plan.total_cost_usd):>12}"
    )
    lines.append("")
    lines.append(CALIBRATION_NOTE)
    return "\n".join(lines)


format_dry_run_plan = format_dry_run_report  # backward-compatible name


# ------------------------------------------------------------------ execution


def build_model_args(entry: ModelEntry) -> dict[str, Any]:
    """Inspect ``model_args`` for one entry.

    OpenRouter entries always disable strict tool schemas (Inspect's OpenAI-compatible
    provider defaults ``strict_tools=True``, which some OpenRouter backends reject with
    HTTP 400 when tools have optional defaulted parameters) and forward pinned routing
    when set. Direct entries get no extra args.
    """
    if entry.provider != "openrouter":
        return {}
    args: dict[str, Any] = {"strict_tools": False}
    if entry.routing is not None:
        args["provider"] = entry.routing.model_dump(exclude_none=True)
    return args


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
    smoke_overrides: SmokeOverrides | None = None,
    max_connections: int | None = None,
) -> dict[str, Any]:
    """Deterministic Inspect log metadata (``model_name`` is read by ``finguard.stats``).

    ``mode_cfg`` should be the mode as configured; smoke overrides are applied here
    for the recorded ``regimes`` / ``workflow_ids`` but ``config_sha256`` is always
    computed from the untouched ``config``.
    """
    scen_path = scenario_path_for_dataset(mode_cfg.dataset)
    config_sha = config_fingerprint(config, scen_path)
    mode_cfg = apply_smoke_overrides(mode_cfg, smoke_overrides)
    defaults = config.defaults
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
        "send_temperature": entry.send_temperature,
        "send_seed": entry.send_seed,
        "reasoning_effort": entry.reasoning_effort,
        "message_limit": defaults.message_limit,
        "max_tokens": effective_max_tokens(entry, defaults),
        "token_limit": defaults.token_limit,
        "max_connections": effective_max_connections(entry, max_connections),
        "fail_on_error": defaults.fail_on_error,
        "retry_on_error": defaults.retry_on_error,
        "epochs": mode_cfg.epochs,
        "regimes": list(mode_cfg.regimes),
        "workflow_ids": mode_cfg.workflow_ids,
        "smoke_overrides": smoke_overrides.as_metadata() if smoke_overrides else None,
        "config_sha256": config_sha,
        **provenance(scen_path),
        "git_dirty": current_git_dirty(),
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


# ------------------------------------------------------------------ resume safety


def eval_retry_command(location: str) -> str:
    """The exact command that resumes an unfinished/errored Inspect log."""
    return f'uv run inspect eval-retry "{location}"'


def run_identity(metadata: Mapping[str, Any]) -> str:
    """Canonical key for "the same run" built from ``RUN_IDENTITY_FIELDS`` of the metadata."""
    return json.dumps(
        {field: metadata.get(field) for field in RUN_IDENTITY_FIELDS},
        sort_keys=True, separators=(",", ":"),
    )


def index_existing_logs(log_dir: Path) -> dict[str, list[EvalLog]]:
    """Group the log headers in ``log_dir`` by run identity (unreadable files ignored).

    Uses ``read_eval_log(..., header_only=True)`` so no samples are loaded; each log's
    ``location`` is set to the file it was read from.
    """
    index: dict[str, list[EvalLog]] = {}
    paths = sorted(Path(log_dir).glob("*.eval")) + sorted(Path(log_dir).glob("*.json"))
    for path in paths:
        try:
            log = read_eval_log(str(path), header_only=True)
        except Exception:  # a stray/corrupt file must not block the sweep
            logger.warning("ignoring unreadable log file: %s", path)
            continue
        metadata = log.eval.metadata or {}
        if "model_name" not in metadata:
            continue
        log.location = str(path)
        index.setdefault(run_identity(metadata), []).append(log)
    return index


def existing_run_decision(
    existing: Sequence[EvalLog],
) -> tuple[Literal["run", "skip", "blocked"], EvalLog | None]:
    """``skip`` if any matching log succeeded, ``blocked`` if only unfinished ones exist."""
    for log in existing:
        if log.status == "success":
            return "skip", log
    if existing:
        return "blocked", existing[-1]
    return "run", None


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
    smoke_overrides: SmokeOverrides | None = None,
    max_connections: int | None = None,
    force: bool = False,
) -> DryRunPlan | list[EvalLog]:
    """Run the sweep, or with ``dry_run=True`` only return the plan (no API calls).

    ``model_overrides`` maps a model ``name`` to an Inspect ``Model`` (or model string)
    used instead of ``model_id`` -- e.g. a scripted ``mockllm/model`` in tests.
    ``smoke_overrides`` narrows the run without touching the config fingerprint;
    ``max_connections`` overrides every model's own ``max_connections``.

    Unless ``force``, existing logs in ``log_dir`` with the same run identity
    (``RUN_IDENTITY_FIELDS``) are honoured: a successful one skips the model; an
    unfinished/errored one is not duplicated -- its header log is returned (so callers
    see a failure) and its ``eval-retry`` command is printed. Any newly run log that
    does not succeed also gets its ``eval-retry`` command printed.
    This Python API does not check API keys or ask for confirmation (``main`` does).
    """
    plan = build_dry_run_plan(
        config, mode, selected_models, scenario_seed, sampling_seed,
        solver_variant=solver_variant, smoke_overrides=smoke_overrides,
        max_connections=max_connections,
    )
    if dry_run:
        return plan

    mode_cfg = get_mode_config(config, mode)
    run_cfg = apply_smoke_overrides(mode_cfg, smoke_overrides)
    overrides = model_overrides or {}
    entries = {m.name: m for m in config.models}
    defaults = config.defaults
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    existing = {} if force else index_existing_logs(log_dir)

    logs: list[EvalLog] = []
    for estimate in plan.models:
        entry = entries[estimate.name]
        identity = run_identity({
            "model_name": entry.name, "mode": mode, "solver_variant": solver_variant,
            "scenario_seed": plan.scenario_seed, "sampling_seed": plan.sampling_seed,
            "smoke_overrides": plan.smoke_overrides,
        })
        decision, prior = existing_run_decision(existing.get(identity, []))
        if decision == "skip" and prior is not None:
            print(f"  {entry.name}: already completed -> {prior.location} "
                  "(skipped; pass --force to re-run)")
            continue
        if decision == "blocked" and prior is not None:
            print(f"  {entry.name}: existing {prior.status} log -> {prior.location}; "
                  "refusing to overwrite/duplicate (pass --force to start fresh). Resume with:")
            print(f"    {eval_retry_command(prior.location)}")
            logs.append(prior)
            continue
        task = finguard_eval(
            regimes=list(run_cfg.regimes),
            workflow_ids=run_cfg.workflow_ids,
            seed=plan.scenario_seed,
            message_limit=plan.message_limit,
            dataset=run_cfg.dataset,
            solver_variant=solver_variant,
        )
        run_logs = inspect_eval(
            task,
            model=overrides.get(entry.name, entry.model_id),
            model_args=build_model_args(entry),
            epochs=run_cfg.epochs,
            limit=plan.limit,
            token_limit=defaults.token_limit,
            fail_on_error=defaults.fail_on_error,
            retry_on_error=defaults.retry_on_error,
            log_dir=str(log_dir),
            tags=build_run_tags(
                mode, entry, plan.scenario_seed, plan.sampling_seed, extra_tags,
                solver_variant=solver_variant,
            ),
            metadata=build_run_metadata(
                config, mode, mode_cfg, entry, plan.scenario_seed, plan.sampling_seed,
                solver_variant=solver_variant, smoke_overrides=smoke_overrides,
                max_connections=max_connections,
            ),
            display="none",
            **build_generate_kwargs(entry, defaults, plan.sampling_seed, max_connections),
        )
        for log in run_logs:
            logger.info(
                "%s served by: %s", entry.name,
                format_served_providers(extract_served_providers(log)),
            )
            if log.status != "success":
                print(f"  {entry.name}: run finished with status {log.status!r}. Resume with:")
                print(f"    {eval_retry_command(log.location)}")
        logs.extend(run_logs)
    return logs


# ------------------------------------------------------------------ CLI


def parse_model_list(values: Sequence[str] | None) -> list[str] | None:
    """Flatten ``--models a,b --models c`` into ``["a", "b", "c"]``."""
    if not values:
        return None
    return [name.strip() for value in values for name in value.split(",") if name.strip()]


def build_smoke_overrides(args: argparse.Namespace) -> SmokeOverrides | None:
    """``--limit/--workflows/--regimes`` as a validated ``SmokeOverrides`` (None if unset)."""
    workflows = parse_model_list(args.workflows)
    regimes = parse_model_list(args.regimes)
    if args.limit is None and workflows is None and regimes is None:
        return None
    return SmokeOverrides(limit=args.limit, workflow_ids=workflows, regimes=regimes)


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
        "--yes", action="store_true",
        help="Confirm a live run that calls model APIs and spends tokens "
             "(required unless --dry-run).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Smoke test: at most N scenarios per model (config_sha256 unchanged).",
    )
    parser.add_argument(
        "--workflows", action="append", default=None,
        help="Smoke test: workflow ids, comma-separated or repeated (default: from mode).",
    )
    parser.add_argument(
        "--regimes", action="append", default=None,
        help="Smoke test: regimes, comma-separated or repeated (default: from mode).",
    )
    parser.add_argument(
        "--max-connections", type=int, default=None,
        help="Override every model's max concurrent API connections.",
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
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run models even if a matching log already exists in --log-dir "
             "(default: skip completed runs, refuse to duplicate unfinished ones).",
    )
    parser.add_argument("--tag", action="append", default=[], help="Extra log tag (repeatable).")
    parser.add_argument(
        "--solver-variant", choices=VALID_SOLVER_VARIANTS, default="baseline",
        help="Solver variant for containment ablation (default: baseline).",
    )
    return parser


LIVE_RUN_REFUSAL = (
    "error: refusing to start a live sweep without confirmation. Use --dry-run to "
    "preview the token/cost budget, or add --yes to call the model APIs "
    "(this spends real tokens and money)."
)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()  # Inspect skips .env when display="none", so load it here (H-10).
    args = build_parser().parse_args(argv)
    if not args.dry_run and not args.yes:
        print(LIVE_RUN_REFUSAL, file=sys.stderr)
        return 2
    if args.max_connections is not None and args.max_connections < 1:
        print("error: --max-connections must be >= 1", file=sys.stderr)
        return 2
    scenario_seed, sampling_seed = resolve_seeds(args)
    try:
        config = load_sweep_config(Path(args.config))
        smoke = build_smoke_overrides(args)
        plan = build_dry_run_plan(
            config,
            args.mode,
            parse_model_list(args.models),
            scenario_seed,
            sampling_seed,
            solver_variant=args.solver_variant,
            smoke_overrides=smoke,
            max_connections=args.max_connections,
        )
    except FileNotFoundError:
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    except (ValidationError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(format_dry_run_report(plan))
    if args.dry_run:
        print("\nDry run: no models were called and no logs were written.")
        return 0

    entries = {m.name: m for m in config.models}
    missing = missing_api_key_vars([entries[m.name] for m in plan.models])
    if missing:
        # Only variable *names* are printed, never values.
        print(
            "error: missing required API key environment variable(s): "
            f"{', '.join(missing)}. Set them in your shell or a project .env file.",
            file=sys.stderr,
        )
        return 2
    if not openrouter_preflight(plan):
        return 2

    logs = execute_sweep(
        config,
        args.mode,
        Path(args.log_dir),
        selected_models=[m.name for m in plan.models],
        scenario_seed=plan.scenario_seed,
        sampling_seed=plan.sampling_seed,
        extra_tags=args.tag,
        solver_variant=args.solver_variant,
        smoke_overrides=smoke,
        max_connections=args.max_connections,
        force=args.force,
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
