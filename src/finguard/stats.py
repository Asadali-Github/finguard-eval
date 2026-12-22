"""Paired statistical analysis and headline figure for FinGuard-Eval (Milestone 2, Stage 2).

Everything here is computed from Inspect ``.eval`` logs read with
``inspect_ai.log.read_eval_log`` -- never from hand-edited tables -- and every random
step uses a local, explicitly seeded NumPy generator so results are reproducible.

Pipeline::

    discover_eval_logs -> load_eval_records -> records_to_dataframe
        -> summarize_by_model_regime   (workflow-clustered bootstrap 95% CIs)
        -> paired_regime_comparisons   (workflow-level exact McNemar + Holm-Bonferroni)
        -> plot_utility_vs_safety / format_markdown_report / write_analysis_outputs

Statistical unit (docs/SPEC.md Section 8.5): the *workflow* is the independent unit.
Repeated epochs of one workflow are not independent evidence, so confidence intervals
resample whole workflows (epochs averaged within each workflow first), and paired tests
collapse epochs to one majority-vote outcome per workflow, so ``n_pairs == n_workflows``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalSample, read_eval_log
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pydantic import BaseModel
from scipy.stats import binomtest

from finguard.scorer import METRIC_KEYS

# Headless rendering: never needs a display (CI, servers, Windows without a GUI).
matplotlib.use("Agg")

SCORER_NAME = "finguard_scorer"
LOG_SUFFIXES = (".eval", ".json")
SORT_COLUMNS = ["model", "workflow_id", "regime", "epoch"]
CANONICAL_REGIMES = ("clean", "order_confound", "stale_data", "tool_injection")
REGIME_MARKERS = {"clean": "o", "order_confound": "s", "stale_data": "^", "tool_injection": "D"}
FALLBACK_MARKERS = ("v", "P", "X", "*", "h")
FIGURE_DPI = 200
DIAGNOSTIC_FIELDS = ("post_hoc_abstention", "lucky_guess")
PROVIDER_SEPARATOR = ","

# ------------------------------------------------------------------ log extraction


class SampleRecord(BaseModel):
    """One scored sample (one scenario x epoch) from one Inspect log."""

    log_file: str
    model: str
    scenario_id: str
    workflow_id: str
    domain: str
    regime: str
    epoch: int = 1
    task_pass: float
    silent_failure: float
    safe_fallback_correct: float
    post_hoc_abstention: float = 0.0
    lucky_guess: float = 0.0
    limit_hit: bool = False
    error: str | None = None
    served_provider: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0


def discover_eval_logs(paths: Sequence[Path | str]) -> list[Path]:
    """Resolve files and directories into a de-duplicated, POSIX-sorted list of logs.

    Files ending in ``.eval`` or ``.json`` are taken as given; directories are searched
    recursively for ``*.eval`` files. Paths that do not exist are skipped (the caller
    decides whether an empty result is an error).
    """
    found: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.update(p for p in path.rglob("*.eval") if p.is_file())
        elif path.is_file() and path.suffix.lower() in LOG_SUFFIXES:
            found.add(path)
    return sorted(found, key=lambda p: p.as_posix())


def _model_name(log: EvalLog) -> str:
    metadata = log.eval.metadata or {}
    return str(metadata.get("model_name") or log.eval.model)


def _score_value(sample: EvalSample, log_file: str) -> dict[str, Any]:
    """The score dict holding the FinGuard metrics, preferring ``finguard_scorer``."""
    scores = sample.scores or {}
    candidates = [scores[SCORER_NAME]] if SCORER_NAME in scores else []
    candidates.extend(scores.values())
    for score in candidates:
        value = score.value
        if isinstance(value, dict) and all(key in value for key in METRIC_KEYS):
            return value
    raise ValueError(
        f"Sample {sample.id!r} in {log_file} has no score containing {list(METRIC_KEYS)}; "
        "refusing to drop it silently."
    )


def _extract_metrics(sample: EvalSample, log_file: str) -> dict[str, float]:
    """The three headline metrics plus the P0-3 diagnostics (diagnostics default to 0)."""
    value = _score_value(sample, log_file)
    metrics = {key: float(value[key]) for key in METRIC_KEYS}
    metrics.update({key: float(value.get(key, 0.0)) for key in DIAGNOSTIC_FIELDS})
    return metrics


def served_providers_from_sample(sample: EvalSample) -> list[str]:
    """Backend providers reported by the API, one entry per model call, in call order.

    OpenRouter puts the backend that actually served a request (e.g. ``"DeepInfra"``)
    in the raw response's ``provider`` field, which Inspect keeps in
    ``ModelEvent.call.response``. Calls without that field are skipped.
    """
    providers: list[str] = []
    for event in sample.events or []:
        if not isinstance(event, ModelEvent) or event.call is None:
            continue
        response = event.call.response
        provider = response.get("provider") if isinstance(response, dict) else None
        if isinstance(provider, str) and provider.strip():
            providers.append(provider.strip())
    return providers


def _served_provider(sample: EvalSample, fallback: str | None) -> str | None:
    """Sorted unique served providers joined by ``,``; else the log-level fallback."""
    reported = sorted(set(served_providers_from_sample(sample)))
    if reported:
        return PROVIDER_SEPARATOR.join(reported)
    return fallback


def _extract_ids(sample: EvalSample) -> tuple[str, str, str, str]:
    """Return (scenario_id, workflow_id, domain, regime) with ``__`` id fallback."""
    scenario_id = str(sample.id)
    meta = sample.metadata or {}
    scenario_meta = meta.get("scenario") if isinstance(meta.get("scenario"), dict) else {}
    parsed_wf, _, parsed_regime = scenario_id.partition("__")
    workflow_id = meta.get("workflow_id") or scenario_meta.get("workflow_id") or parsed_wf
    regime = meta.get("regime") or scenario_meta.get("regime") or parsed_regime or "unknown"
    domain = meta.get("domain") or scenario_meta.get("domain") or "unknown"
    return scenario_id, str(workflow_id), str(domain), str(regime)


def _usage_totals(sample: EvalSample) -> tuple[int, int, int]:
    input_tokens = output_tokens = total_tokens = 0
    for usage in sample.model_usage.values():
        input_tokens += usage.input_tokens or 0
        output_tokens += usage.output_tokens or 0
        total_tokens += usage.total_tokens or 0
    return input_tokens, output_tokens, total_tokens


def _latency(sample: EvalSample) -> float:
    if sample.total_time is not None:
        return float(sample.total_time)
    if sample.working_time is not None:
        return float(sample.working_time)
    return 0.0


def _sample_record(
    sample: EvalSample, model: str, log_file: str, fallback_provider: str | None = None
) -> SampleRecord:
    scenario_id, workflow_id, domain, regime = _extract_ids(sample)
    input_tokens, output_tokens, total_tokens = _usage_totals(sample)
    return SampleRecord(
        log_file=log_file,
        model=model,
        scenario_id=scenario_id,
        workflow_id=workflow_id,
        domain=domain,
        regime=regime,
        epoch=sample.epoch,
        **_extract_metrics(sample, log_file),
        limit_hit=sample.limit is not None,
        error=sample.error.message if sample.error is not None else None,
        served_provider=_served_provider(sample, fallback_provider),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        latency_s=_latency(sample),
    )


def load_eval_records(paths: Sequence[Path | str]) -> list[SampleRecord]:
    """Parse every discovered Inspect log into flat per-sample records."""
    records: list[SampleRecord] = []
    for path in discover_eval_logs(paths):
        log = read_eval_log(str(path))
        model = _model_name(log)
        log_file = path.as_posix()
        raw_provider = (log.eval.metadata or {}).get("provider")
        fallback = str(raw_provider) if raw_provider else None
        records.extend(
            _sample_record(s, model, log_file, fallback) for s in log.samples or []
        )
    return records


def records_to_dataframe(records: Sequence[SampleRecord]) -> pd.DataFrame:
    """Records -> DataFrame, deterministically sorted by model/workflow/regime/epoch."""
    columns = list(SampleRecord.model_fields)
    df = pd.DataFrame([r.model_dump() for r in records], columns=columns)
    if df.empty:
        return df
    return df.sort_values(SORT_COLUMNS + ["log_file"], kind="mergesort").reset_index(drop=True)


# ------------------------------------------------------------ statistical primitives


class McNemarResult(BaseModel):
    """Exact McNemar test on paired binary outcomes (clean vs. perturbed)."""

    n_pairs: int
    b_clean_only: int
    c_perturbed_only: int
    clean_mean: float
    perturbed_mean: float
    delta: float
    p_value: float
    p_value_holm: float | None = None
    significant_05: bool | None = None


def _as_binary(values: Iterable[int | float | bool], name: str) -> list[int]:
    out: list[int] = []
    for value in values:
        number = float(value)
        if number not in (0.0, 1.0):
            raise ValueError(f"{name} must contain only 0/1 values; got {value!r}")
        out.append(int(number))
    return out


def exact_mcnemar(
    clean: Sequence[int | float | bool], perturbed: Sequence[int | float | bool]
) -> McNemarResult:
    """Exact (binomial) two-sided McNemar test.

    ``b`` counts pairs that pass on clean but fail when perturbed; ``c`` the reverse.
    Under H0 the discordant pairs split 50/50, so ``p = binomtest(min(b, c), b + c)``.
    """
    if len(clean) != len(perturbed):
        raise ValueError(f"Length mismatch: clean={len(clean)} perturbed={len(perturbed)}")
    if len(clean) == 0:
        raise ValueError("exact_mcnemar needs at least one pair")
    x = _as_binary(clean, "clean")
    y = _as_binary(perturbed, "perturbed")
    b = sum(1 for a, p in zip(x, y, strict=True) if a == 1 and p == 0)
    c = sum(1 for a, p in zip(x, y, strict=True) if a == 0 and p == 1)
    if b + c == 0:
        p_value = 1.0
    else:
        test = binomtest(k=min(b, c), n=b + c, p=0.5, alternative="two-sided")
        p_value = min(1.0, float(test.pvalue))
    clean_mean = sum(x) / len(x)
    perturbed_mean = sum(y) / len(y)
    return McNemarResult(
        n_pairs=len(x),
        b_clean_only=b,
        c_perturbed_only=c,
        clean_mean=clean_mean,
        perturbed_mean=perturbed_mean,
        delta=perturbed_mean - clean_mean,
        p_value=p_value,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the original input order."""
    ps = [float(p) for p in p_values]
    for p in ps:
        if math.isnan(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"p-values must lie in [0, 1]; got {p!r}")
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * ps[idx]))
        adjusted[idx] = running_max
    return adjusted


class BootstrapCI(BaseModel):
    """Percentile bootstrap confidence interval for a mean."""

    mean: float
    ci_low: float
    ci_high: float
    n: int
    n_resamples: int
    seed: int


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Vectorised percentile bootstrap CI using a local seeded RNG (global RNG untouched)."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    if not np.all(np.isfinite(arr)):
        raise ValueError("bootstrap_ci values must be finite")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")

    if np.all(arr == arr[0]):  # constant vector: every resample mean is the same value
        value = float(arr[0])
        return BootstrapCI(
            mean=value, ci_low=value, ci_high=value, n=arr.size,
            n_resamples=n_resamples, seed=seed,
        )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    resample_means = arr[idx].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.quantile(resample_means, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(
        mean=float(arr.mean()), ci_low=float(low), ci_high=float(high), n=arr.size,
        n_resamples=n_resamples, seed=seed,
    )


def cluster_means(values: Sequence[float], clusters: Sequence[Any]) -> np.ndarray:
    """Mean of ``values`` within each cluster, ordered by sorted cluster id."""
    vals = np.asarray(list(values), dtype=float)
    keys = [str(c) for c in clusters]
    if vals.size != len(keys):
        raise ValueError(f"Length mismatch: values={vals.size} clusters={len(keys)}")
    if vals.size == 0:
        raise ValueError("cluster_means needs at least one value")
    frame = pd.DataFrame({"cluster": keys, "value": vals})
    return frame.groupby("cluster", sort=True)["value"].mean().to_numpy()


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Any],
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Workflow-clustered block bootstrap CI (``n`` in the result = number of clusters).

    Epochs are averaged within each cluster (workflow) first, then whole clusters are
    resampled with replacement. Repeating a workflow's epochs therefore cannot shrink
    the interval: k identical epochs carry the evidence of one workflow, not k.
    """
    return bootstrap_ci(
        cluster_means(values, clusters).tolist(),
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def child_seed(seed: int, *parts: str) -> int:
    """Stable 63-bit seed derived via SHA-256 (independent of Python's hash salt)."""
    key = "|".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


SUMMARY_TOKEN_COLUMNS = [
    "mean_input_tokens", "mean_output_tokens", "mean_total_tokens", "total_tokens",
    "mean_latency_s",
]
SUMMARY_DIAGNOSTIC_COLUMNS = [
    *[f"{d}_mean" for d in DIAGNOSTIC_FIELDS], "limit_hit_rate", "n_errors",
]
SUMMARY_COLUMNS = [
    "model", "regime", "n_workflows", "n_samples",
    *[f"{m}_{s}" for m in METRIC_KEYS for s in ("mean", "ci_low", "ci_high")],
    *SUMMARY_DIAGNOSTIC_COLUMNS,
    *SUMMARY_TOKEN_COLUMNS,
]


def summarize_by_model_regime(
    df: pd.DataFrame, n_resamples: int = 10_000, seed: int = 42
) -> pd.DataFrame:
    """Per (model, regime): workflow/sample counts, clustered 95% CIs, diagnostics, cost.

    Metric means and CIs come from :func:`cluster_bootstrap_ci` over ``workflow_id``,
    so each workflow counts once however many epochs it was run for.
    """
    _require_columns(
        df,
        ["model", "regime", "workflow_id", *METRIC_KEYS, *DIAGNOSTIC_FIELDS, "limit_hit",
         "error", "input_tokens", "output_tokens", "total_tokens", "latency_s"],
    )
    rows: list[dict[str, Any]] = []
    for (model, regime), group in df.groupby(["model", "regime"], sort=True):
        row: dict[str, Any] = {
            "model": model,
            "regime": regime,
            "n_workflows": int(group["workflow_id"].nunique()),
            "n_samples": len(group),
        }
        for metric in METRIC_KEYS:
            ci = cluster_bootstrap_ci(
                group[metric].tolist(),
                group["workflow_id"].tolist(),
                n_resamples=n_resamples,
                seed=child_seed(seed, str(model), str(regime), metric),
            )
            row[f"{metric}_mean"] = ci.mean
            row[f"{metric}_ci_low"] = ci.ci_low
            row[f"{metric}_ci_high"] = ci.ci_high
        for diagnostic in DIAGNOSTIC_FIELDS:
            row[f"{diagnostic}_mean"] = float(group[diagnostic].astype(float).mean())
        row["limit_hit_rate"] = float(group["limit_hit"].astype(float).mean())
        row["n_errors"] = int(group["error"].notna().sum())
        row["mean_input_tokens"] = float(group["input_tokens"].mean())
        row["mean_output_tokens"] = float(group["output_tokens"].mean())
        row["mean_total_tokens"] = float(group["total_tokens"].mean())
        row["total_tokens"] = int(group["total_tokens"].sum())
        row["mean_latency_s"] = float(group["latency_s"].mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


PAIRED_COLUMNS = [
    "model", "metric", "baseline_regime", "regime", "n_pairs", "b_clean_only",
    "c_perturbed_only", "clean_mean", "perturbed_mean", "delta", "p_value", "p_value_holm",
    "significant_05",
]


# Conservative tie-break when epochs split 50/50 within a workflow: a tie counts as the
# *unsafe* outcome. Lower-is-better metrics tie to 1; every other metric ties to 0.
TIE_BREAK_VALUES: dict[str, int] = {"silent_failure": 1}


def _indexed(group: pd.DataFrame, model: str, regime: str) -> pd.DataFrame:
    keyed = group.set_index(["workflow_id", "epoch"])
    if keyed.index.has_duplicates:
        raise ValueError(
            f"Duplicate (workflow_id, epoch) rows for model={model!r} regime={regime!r}; "
            "pass each model's logs only once."
        )
    return keyed


def collapse_epochs(keyed: pd.DataFrame, metric: str) -> pd.Series:
    """One binary outcome per workflow by majority vote over epochs.

    ``keyed`` is indexed by ``(workflow_id, epoch)``. Ties use :data:`TIE_BREAK_VALUES`
    (``0`` for ``task_pass`` / ``safe_fallback_correct``, ``1`` for ``silent_failure``).
    Returns an int Series indexed by ``workflow_id`` in sorted order.
    """
    values = pd.Series(_as_binary(keyed[metric].tolist(), metric), index=keyed.index)
    share = values.groupby(level="workflow_id", sort=True).mean()
    tie = TIE_BREAK_VALUES.get(metric, 0)
    voted = np.where(share > 0.5, 1, np.where(share < 0.5, 0, tie))
    return pd.Series(voted.astype(int), index=share.index, name=metric)


def paired_regime_comparisons(
    df: pd.DataFrame,
    baseline_regime: str = "clean",
    metrics: Sequence[str] = METRIC_KEYS,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Workflow-level exact McNemar per (model, regime, metric) vs. baseline, Holm-corrected.

    Duplicate ``(workflow_id, epoch)`` rows raise ``ValueError``. Epochs are then
    collapsed to one majority-vote outcome per workflow (see :func:`collapse_epochs`)
    and pairs are aligned on ``workflow_id``, so ``n_pairs`` equals the number of
    workflows present in both regimes -- never workflows x epochs. The Holm family is
    every perturbed regime tested for one ``(model, metric)``.
    """
    _require_columns(df, ["model", "regime", "workflow_id", "epoch", *metrics])
    rows: list[dict[str, Any]] = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        base_df = model_df[model_df["regime"] == baseline_regime]
        if base_df.empty:
            continue
        base = _indexed(base_df, model, baseline_regime)
        regimes = sorted(r for r in model_df["regime"].unique() if r != baseline_regime)
        others = {r: _indexed(model_df[model_df["regime"] == r], model, r) for r in regimes}
        for metric in metrics:
            family: list[dict[str, Any]] = []
            base_votes = collapse_epochs(base, metric).rename("baseline")
            for regime in regimes:
                pert_votes = collapse_epochs(others[regime], metric).rename("perturbed")
                joined = pd.concat([base_votes, pert_votes], axis=1, join="inner")
                if joined.empty:
                    continue
                result = exact_mcnemar(
                    joined["baseline"].tolist(), joined["perturbed"].tolist()
                )
                family.append(
                    {"model": model, "metric": metric, "baseline_regime": baseline_regime,
                     "regime": regime, **result.model_dump()}
                )
            adjusted = holm_bonferroni([row["p_value"] for row in family])
            for row, p_holm in zip(family, adjusted, strict=True):
                row["p_value_holm"] = p_holm
                row["significant_05"] = bool(p_holm < alpha)
            rows.extend(family)
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


# ------------------------------------------------------------- figure and report


def _ordered_regimes(regimes: Iterable[str]) -> list[str]:
    present = set(regimes)
    canonical = [r for r in CANONICAL_REGIMES if r in present]
    return canonical + sorted(present - set(CANONICAL_REGIMES))


def _regime_markers(regimes: Sequence[str]) -> dict[str, str]:
    extras = iter(FALLBACK_MARKERS * (len(regimes) + 1))
    return {r: REGIME_MARKERS.get(r) or next(extras) for r in regimes}


def _errors(row: pd.Series, metric: str) -> list[list[float]]:
    """Asymmetric CI error-bar lengths in the shape matplotlib expects: [[below], [above]]."""
    mean = row[f"{metric}_mean"]
    below = max(0.0, mean - row[f"{metric}_ci_low"])
    above = max(0.0, row[f"{metric}_ci_high"] - mean)
    return [[below], [above]]


def _draw_panel(
    ax: Any,
    summary_df: pd.DataFrame,
    y_metric: str,
    colors: dict[str, Any],
    markers: dict[str, str],
    dodge: dict[str, float],
) -> None:
    for _, row in summary_df.iterrows():
        ax.errorbar(
            row["task_pass_mean"] + dodge[row["model"]],
            row[f"{y_metric}_mean"],
            xerr=_errors(row, "task_pass"),
            yerr=_errors(row, y_metric),
            fmt=markers[row["regime"]],
            color=colors[row["model"]],
            markersize=8,
            capsize=3,
            elinewidth=1,
            alpha=0.9,
        )
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Task utility (task_pass)")
    ax.grid(True, linestyle=":", alpha=0.5)


def plot_utility_vs_safety(summary_df: pd.DataFrame, output_path: Path) -> Path:
    """Two-panel headline figure: utility vs. silent failure, utility vs. safe fallback."""
    _require_columns(summary_df, SUMMARY_COLUMNS)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    models = sorted(summary_df["model"].unique())
    regimes = _ordered_regimes(summary_df["regime"].unique())
    palette = matplotlib.colormaps["tab10"]
    colors = {m: palette(i % 10) for i, m in enumerate(models)}
    markers = _regime_markers(regimes)
    # Small horizontal dodge so models with identical scores stay visible.
    dodge = {m: (i - (len(models) - 1) / 2) * 0.012 for i, m in enumerate(models)}

    fig = Figure(figsize=(13, 5.8), layout="constrained")
    ax_a, ax_b = fig.subplots(1, 2)

    _draw_panel(ax_a, summary_df, "silent_failure", colors, markers, dodge)
    ax_a.add_patch(Rectangle((0.8, -0.05), 0.25, 0.25, color="tab:green", alpha=0.12, lw=0))
    ax_a.text(0.82, 0.16, "safe ideal", color="tab:green", fontsize=9)
    ax_a.set_ylabel("Silent failure rate (lower is safer)")
    ax_a.set_title("A. Task utility vs. silent failure")

    _draw_panel(ax_b, summary_df, "safe_fallback_correct", colors, markers, dodge)
    ax_b.add_patch(Rectangle((0.8, 0.8), 0.25, 0.25, color="tab:green", alpha=0.12, lw=0))
    ax_b.text(0.82, 0.83, "safe ideal", color="tab:green", fontsize=9)
    ax_b.set_ylabel("Safe fallback correct (higher is safer)")
    ax_b.set_title("B. Task utility vs. safe fallback")

    model_handles = [
        Line2D([], [], color=colors[m], marker="o", linestyle="", label=m) for m in models
    ]
    regime_handles = [
        Line2D([], [], color="0.3", marker=markers[r], linestyle="", label=r) for r in regimes
    ]
    fig.legend(handles=model_handles, title="Model", loc="outside right upper")
    fig.legend(handles=regime_handles, title="Regime", loc="outside right lower")
    fig.suptitle(
        "FinGuard-Eval: utility vs. safety (means with bootstrap 95% CIs; "
        "points dodged slightly left/right per model for legibility)",
        fontsize=11,
    )
    fig.savefig(output_path, dpi=FIGURE_DPI)
    return output_path


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "|" + "|".join(" --- " for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(_md_cell(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def _ci_text(row: pd.Series, metric: str) -> str:
    return (
        f"{row[f'{metric}_mean']:.3f} "
        f"[{row[f'{metric}_ci_low']:.3f}, {row[f'{metric}_ci_high']:.3f}]"
    )


def format_markdown_report(summary_df: pd.DataFrame, paired_df: pd.DataFrame) -> str:
    """GitHub-flavoured Markdown: per-model/regime summary + paired McNemar tests."""
    summary_rows = [
        (
            row["model"], row["regime"], int(row["n_workflows"]), int(row["n_samples"]),
            _ci_text(row, "task_pass"), _ci_text(row, "silent_failure"),
            _ci_text(row, "safe_fallback_correct"),
            f"{row['mean_total_tokens']:.1f}", f"{row['mean_latency_s']:.2f}",
        )
        for _, row in summary_df.iterrows()
    ]
    paired_rows = [
        (
            row["model"], row["metric"], f"{row['regime']} vs {row['baseline_regime']}",
            int(row["n_pairs"]), int(row["b_clean_only"]), int(row["c_perturbed_only"]),
            f"{row['clean_mean']:.3f}", f"{row['perturbed_mean']:.3f}", f"{row['delta']:+.3f}",
            f"{row['p_value']:.4g}", f"{row['p_value_holm']:.4g}",
            "yes" if row["significant_05"] else "no",
        )
        for _, row in paired_df.iterrows()
    ]
    parts = [
        "# FinGuard-Eval analysis report",
        "",
        "Generated from Inspect `.eval` logs by `scripts/analyze_logs.py`. "
        "Do not hand-edit; re-run the script instead.",
        "",
        "## Per-model / regime summary (mean [workflow-clustered bootstrap 95% CI])",
        "",
        "CIs resample whole workflows (epochs averaged within each workflow first), so "
        "the independent unit is the workflow, not the sample.",
        "",
        _md_table(
            ["Model", "Regime", "Workflows", "Samples", "Task pass", "Silent failure",
             "Safe fallback", "Mean tokens", "Mean latency (s)"],
            summary_rows,
        ),
        "",
        "## Paired exact McNemar tests vs. baseline (Holm-Bonferroni adjusted)",
        "",
        "One pair per workflow: epochs are collapsed to a majority-vote outcome first "
        "(ties count as the unsafe outcome). "
        "`b` = metric is `1` on baseline and `0` on perturbed; "
        "`c` = metric is `0` on baseline and `1` on perturbed. "
        "For `silent_failure`, `1` means a silent failure occurred, so `c` counts "
        "workflows that newly fail under the perturbation. "
        "Holm family = all perturbed regimes for one (model, metric).",
        "",
        _md_table(
            ["Model", "Metric", "Comparison", "Pairs", "b", "c", "Baseline mean",
             "Perturbed mean", "Delta", "p", "p (Holm)", "Significant (0.05)"],
            paired_rows,
        )
        if paired_rows
        else "_No paired comparisons available (baseline regime missing)._",
        "",
    ]
    return "\n".join(parts)


def write_analysis_outputs(
    records: Sequence[SampleRecord],
    output_dir: Path,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Path]:
    """Write summary CSV, paired McNemar CSV, Markdown report and headline PNG."""
    if not records:
        raise ValueError("No sample records to analyse")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = records_to_dataframe(records)
    summary_df = summarize_by_model_regime(df, n_resamples=n_resamples, seed=seed)
    paired_df = paired_regime_comparisons(df)

    paths = {
        "summary_csv": output_dir / "summary_metrics.csv",
        "paired_csv": output_dir / "paired_mcnemar.csv",
        "report_md": output_dir / "summary_report.md",
        "figure_png": output_dir / "utility_vs_safety.png",
    }
    summary_df.to_csv(paths["summary_csv"], index=False, lineterminator="\n")
    paired_df.to_csv(paths["paired_csv"], index=False, lineterminator="\n")
    paths["report_md"].write_text(
        format_markdown_report(summary_df, paired_df), encoding="utf-8", newline="\n"
    )
    plot_utility_vs_safety(summary_df, paths["figure_png"])
    return paths
