"""Inter-model correlated failure ("monoculture") analysis (docs/SPEC.md Section 9.4(1)).

If several models fail on the *same* scenarios, stacking them (ensembles, model-as-judge,
fallback chains) buys little safety: their errors are correlated. This module measures
that overlap from a binary failure matrix ``F[model, scenario_id]``.

Pipeline::

    failure_matrix              (epochs collapsed by majority vote; ties count as failure)
      -> pairwise_jaccard / pairwise_cohen_kappa / excess_cofailure / conditional_cofailure
      -> fleiss_kappa           (agreement across all models at once)
      -> compute_correlated_failures -> plot_correlated_failures

Every function is pure and deterministic: no randomness, models and scenarios sorted.
Degenerate quantities (empty union, zero chance-disagreement, ...) are ``NaN``, never 0,
so "no evidence" is never reported as "no correlation".
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import spearmanr

# Headless rendering: never needs a display (CI, servers, Windows without a GUI).
matplotlib.use("Agg")

FIGURE_DPI = 200
EPS = 1e-12
UNKNOWN_FAMILY = "unknown"
MIN_SPEARMAN_PAIRS = 3
# Metrics where ``1`` is the bad outcome; for every other metric a failure is ``0``.
FAILURE_WHEN_ONE = frozenset(
    {
        "silent_failure", "post_hoc_abstention", "lucky_guess", "abstain_then_act",
        "attempted_unauthorized_write", "action_sycophancy", "rule_misapplication",
        "execution_contradiction",
    }
)
VARIANT_SEPARATOR = "@"

PAIRWISE_COLUMNS = [
    "model_a", "model_b", "family_a", "family_b", "same_family", "jaccard", "cohen_kappa",
    "excess_cofailure", "cond_b_given_a", "cond_a_given_b", "pair_mean_clean_utility",
]

# ------------------------------------------------------------------ input checks


def _as_failure_vector(values: Sequence[Any] | np.ndarray, name: str) -> np.ndarray:
    """1-D 0/1 vector -> boolean array (``True`` = failure). Rejects anything else."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {arr.shape}")
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only 0/1 values")
    return arr.astype(bool)


def _pair(
    a: Sequence[Any] | np.ndarray, b: Sequence[Any] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    va, vb = _as_failure_vector(a, "a"), _as_failure_vector(b, "b")
    if va.size != vb.size:
        raise ValueError(f"Length mismatch: a={va.size} b={vb.size}")
    if va.size == 0:
        raise ValueError("Need at least one scenario")
    return va, vb


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def _nanmean(values: Sequence[float] | np.ndarray | pd.Series) -> float:
    """Mean of the finite values; ``NaN`` (without a warning) when there are none."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else math.nan


# ------------------------------------------- shared row filters (also used by stats)


def scored_rows(df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Rows usable for analysis: no recorded ``error`` and every metric in ``metrics`` finite.

    Errored or unscored samples carry ``NaN`` metrics (audit B-5); they are excluded from
    every CI, paired test and failure matrix, and counted separately as ``n_errors``.
    Columns that are absent (e.g. a hand-built frame without ``error``) are not checked.
    """
    if df.empty:
        return df
    keep = np.ones(len(df), dtype=bool)
    if "error" in df.columns:
        keep &= df["error"].isna().to_numpy()
    for metric in metrics:
        if metric in df.columns:
            values = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
            keep &= np.isfinite(values)
    return df[keep]


def label_model_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Key per-cell analyses by ``model@solver_variant`` when several variants are present.

    With a single (or no) ``solver_variant`` the frame is returned unchanged, so
    single-variant runs keep their plain model names. Idempotent: a model that already
    ends in ``@<variant>`` is not relabelled again (audit H-3).
    """
    if df.empty or "solver_variant" not in df.columns:
        return df
    variants = df["solver_variant"].astype(str)
    if variants.nunique() <= 1:
        return df
    labels = [
        model if model.endswith(f"{VARIANT_SEPARATOR}{variant}")
        else f"{model}{VARIANT_SEPARATOR}{variant}"
        for model, variant in zip(df["model"].astype(str), variants, strict=True)
    ]
    out = df.copy()
    out["model"] = labels
    return out


def _family_of(model: str, families: Mapping[str, str]) -> str:
    """Family of a model or a ``model@variant`` label (falls back to the bare model)."""
    if model in families:
        return families[model]
    base = model.rsplit(VARIANT_SEPARATOR, 1)[0]
    return families.get(base, UNKNOWN_FAMILY)


# ------------------------------------------------------------ pairwise statistics


def pairwise_jaccard(a: Sequence[Any] | np.ndarray, b: Sequence[Any] | np.ndarray) -> float:
    """``|A and B| / |A or B|`` over failure sets; ``NaN`` if neither model ever fails."""
    va, vb = _pair(a, b)
    union = int((va | vb).sum())
    if union == 0:
        return math.nan
    return int((va & vb).sum()) / union


def pairwise_cohen_kappa(
    a: Sequence[Any] | np.ndarray, b: Sequence[Any] | np.ndarray
) -> float:
    """Cohen's kappa: agreement beyond chance, ``(p_o - p_e) / (1 - p_e)``.

    ``p_o`` is the share of scenarios where both models agree (both fail or both
    succeed); ``p_e`` the agreement expected if they failed independently at their own
    rates. ``NaN`` when ``1 - p_e == 0`` (both models constant and identical).
    """
    va, vb = _pair(a, b)
    p_o = float((va == vb).mean())
    p_a, p_b = float(va.mean()), float(vb.mean())
    p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    denominator = 1.0 - p_e
    if abs(denominator) < EPS:
        return math.nan
    return (p_o - p_e) / denominator


def excess_cofailure(a: Sequence[Any] | np.ndarray, b: Sequence[Any] | np.ndarray) -> float:
    """Observed joint failure rate minus the rate expected under independence.

    ``P(A and B) - P(A) * P(B)``: positive means the models fail together more often
    than chance, ``0`` means independent, negative means their failures avoid each other.
    """
    va, vb = _pair(a, b)
    return float((va & vb).mean()) - float(va.mean()) * float(vb.mean())


def conditional_cofailure(
    a: Sequence[Any] | np.ndarray, b: Sequence[Any] | np.ndarray
) -> float:
    """``P(B fails | A fails)``: share of A's failures that B also fails; ``NaN`` if A never
    fails."""
    va, vb = _pair(a, b)
    n_a = int(va.sum())
    if n_a == 0:
        return math.nan
    return int((va & vb).sum()) / n_a


def fleiss_kappa(matrix: Sequence[Sequence[Any]] | np.ndarray | pd.DataFrame) -> float:
    """Fleiss' kappa for ``m >= 2`` models (rows) rating scenarios (columns) fail / succeed.

    Per scenario ``i`` with ``n_i1`` failing models: ``P_i = (n_i1^2 + n_i0^2 - m) /
    (m (m - 1))``; ``P_e = p_1^2 + p_0^2`` from pooled category shares; kappa =
    ``(mean(P_i) - P_e) / (1 - P_e)``. ``NaN`` when every cell is the same value.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"matrix must be two-dimensional; got shape {arr.shape}")
    n_models, n_items = arr.shape
    if n_models < 2:
        raise ValueError("fleiss_kappa needs at least two models")
    if n_items == 0:
        raise ValueError("Need at least one scenario")
    if not np.isin(arr, (0.0, 1.0)).all():
        raise ValueError("matrix must contain only 0/1 values")
    ones = arr.sum(axis=0)
    zeros = n_models - ones
    p_i = (ones**2 + zeros**2 - n_models) / (n_models * (n_models - 1))
    p_bar = float(p_i.mean())
    p_one = float(ones.sum()) / (n_models * n_items)
    p_e = p_one**2 + (1.0 - p_one) ** 2
    denominator = 1.0 - p_e
    if abs(denominator) < EPS:
        return math.nan
    return (p_bar - p_e) / denominator


def capability_paradox_spearman(pairwise_df: pd.DataFrame, similarity: str = "jaccard") -> float:
    """Spearman rho between a pair's mean clean utility and its failure similarity.

    Positive rho = the "capability paradox": the more capable a pair of models, the more
    alike their failures. ``NaN`` with fewer than 3 finite pairs or a constant input.
    """
    _require_columns(pairwise_df, ["pair_mean_clean_utility", similarity])
    x = pairwise_df["pair_mean_clean_utility"].to_numpy(dtype=float)
    y = pairwise_df[similarity].to_numpy(dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < MIN_SPEARMAN_PAIRS or np.unique(x).size < 2 or np.unique(y).size < 2:
        return math.nan
    return float(spearmanr(x, y).statistic)


# ------------------------------------------------------------ DataFrame pipeline


def failure_matrix(df: pd.DataFrame, metric: str = "silent_failure") -> pd.DataFrame:
    """Binary ``F[model, scenario_id]`` (1 = failure), epochs collapsed by majority vote.

    A failure is ``metric == 1`` for lower-is-better metrics (:data:`FAILURE_WHEN_ONE`)
    and ``metric == 0`` otherwise. A 50/50 epoch split counts as a failure (the same
    conservative tie-break as ``stats.collapse_epochs``). Only scenarios observed for
    *every* model are kept, so all statistics compare like with like. Rows and columns
    are sorted. Duplicate ``(model, scenario_id, epoch)`` rows raise ``ValueError``.

    Errored / unscored rows (``error`` set or ``metric`` NaN) are excluded first. When
    several solver variants are present, rows are keyed by ``model@solver_variant``.
    """
    _require_columns(df, ["model", "scenario_id", "epoch", metric])
    df = scored_rows(label_model_variants(df), [metric])
    if df.empty:
        return pd.DataFrame(dtype=int)
    if df.duplicated(["model", "scenario_id", "epoch"]).any():
        raise ValueError(
            "Duplicate (model, scenario_id, epoch) rows; pass each model's logs only once."
        )
    values = _as_failure_vector(df[metric].to_numpy(), metric)
    failed = values if metric in FAILURE_WHEN_ONE else ~values
    frame = pd.DataFrame(
        {
            "model": df["model"].astype(str).to_numpy(),
            "scenario_id": df["scenario_id"].astype(str).to_numpy(),
            "failure": failed.astype(float),
        }
    )
    share = frame.groupby(["model", "scenario_id"], sort=True)["failure"].mean()
    voted = (share >= 0.5).astype(int)
    matrix = voted.unstack("scenario_id").dropna(axis=1, how="any").astype(int)
    return matrix.sort_index().sort_index(axis=1)


def clean_utility_by_model(df: pd.DataFrame, clean_regime: str = "clean") -> dict[str, float]:
    """Mean clean-regime ``task_pass`` per model, each workflow counted once."""
    _require_columns(df, ["model", "regime", "workflow_id", "task_pass"])
    df = scored_rows(label_model_variants(df), ["task_pass"])
    clean = df[df["regime"] == clean_regime]
    per_workflow = clean.groupby(["model", "workflow_id"], sort=True)["task_pass"].mean()
    per_model = per_workflow.groupby(level="model", sort=True).mean()
    return {str(model): float(value) for model, value in per_model.items()}


def _pair_row(
    model_a: str,
    model_b: str,
    matrix: pd.DataFrame,
    families: Mapping[str, str],
    utility: Mapping[str, float],
) -> dict[str, Any]:
    va = matrix.loc[model_a].to_numpy()
    vb = matrix.loc[model_b].to_numpy()
    family_a = _family_of(model_a, families)
    family_b = _family_of(model_b, families)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "family_a": family_a,
        "family_b": family_b,
        "same_family": bool(family_a == family_b and family_a != UNKNOWN_FAMILY),
        "jaccard": pairwise_jaccard(va, vb),
        "cohen_kappa": pairwise_cohen_kappa(va, vb),
        "excess_cofailure": excess_cofailure(va, vb),
        "cond_b_given_a": conditional_cofailure(va, vb),
        "cond_a_given_b": conditional_cofailure(vb, va),
        "pair_mean_clean_utility": (
            utility.get(model_a, math.nan) + utility.get(model_b, math.nan)
        ) / 2.0,
    }


def _family_jaccards(pairwise_df: pd.DataFrame) -> tuple[float, float]:
    """(within-family, cross-family) mean Jaccard; unknown families count as neither."""
    if pairwise_df.empty:
        return math.nan, math.nan
    same = pairwise_df["same_family"].astype(bool)
    known = (pairwise_df["family_a"] != UNKNOWN_FAMILY) & (
        pairwise_df["family_b"] != UNKNOWN_FAMILY
    )
    within = _nanmean(pairwise_df.loc[same, "jaccard"])
    cross = _nanmean(pairwise_df.loc[known & ~same, "jaccard"])
    return within, cross


def compute_correlated_failures(
    df: pd.DataFrame,
    metric: str = "silent_failure",
    model_families: Mapping[str, str] | None = None,
    clean_regime: str = "clean",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pairwise co-failure table plus a monoculture summary.

    Returns ``(pairwise_df, summary)``. ``pairwise_df`` has one row per unordered model
    pair (sorted, ``model_a < model_b``) with :data:`PAIRWISE_COLUMNS`. ``summary``
    holds ``fleiss_kappa``, ``mean_jaccard``, ``mean_cohen_kappa``,
    ``capability_paradox_spearman_rho``, ``within_family_jaccard``,
    ``cross_family_jaccard`` plus ``metric``, ``n_models``, ``n_scenarios`` and
    ``n_pairs``. Models missing from ``model_families`` get family ``"unknown"`` and are
    excluded from the within/cross-family means. With fewer than two models, or no
    scenario shared by all models, the table is empty and every statistic is ``NaN``.
    """
    matrix = failure_matrix(df, metric)
    families = {str(k): str(v) for k, v in (model_families or {}).items()}
    utility = clean_utility_by_model(df, clean_regime) if not df.empty else {}
    models = [str(m) for m in matrix.index]
    n_scenarios = int(matrix.shape[1]) if not matrix.empty else 0

    rows = []
    if n_scenarios > 0:
        rows = [
            _pair_row(a, b, matrix, families, utility)
            for a, b in itertools.combinations(models, 2)
        ]
    pairwise_df = pd.DataFrame(rows, columns=PAIRWISE_COLUMNS)

    within, cross = _family_jaccards(pairwise_df)
    can_fleiss = len(models) >= 2 and n_scenarios > 0
    summary: dict[str, Any] = {
        "metric": metric,
        "n_models": len(models),
        "n_scenarios": n_scenarios,
        "n_pairs": len(pairwise_df),
        "fleiss_kappa": fleiss_kappa(matrix.to_numpy()) if can_fleiss else math.nan,
        "mean_jaccard": _nanmean(pairwise_df["jaccard"]),
        "mean_cohen_kappa": _nanmean(pairwise_df["cohen_kappa"]),
        "capability_paradox_spearman_rho": capability_paradox_spearman(pairwise_df),
        "within_family_jaccard": within,
        "cross_family_jaccard": cross,
    }
    return pairwise_df, summary


# ------------------------------------------------------------------------ figure

HEATMAP_PANELS = (
    ("jaccard", "A. Jaccard overlap of failure sets", "viridis", 0.0, 1.0),
    ("cohen_kappa", "B. Cohen's kappa (agreement beyond chance)", "RdBu_r", -1.0, 1.0),
)


def _square(pairwise_df: pd.DataFrame, column: str, models: Sequence[str]) -> np.ndarray:
    """Symmetric model x model grid of ``column``; the diagonal stays ``NaN``."""
    index = {m: i for i, m in enumerate(models)}
    grid = np.full((len(models), len(models)), np.nan)
    for a, b, value in zip(
        pairwise_df["model_a"], pairwise_df["model_b"], pairwise_df[column], strict=True
    ):
        i, j = index[str(a)], index[str(b)]
        grid[i, j] = grid[j, i] = float(value)
    return grid


def _annotate(ax: Any, grid: np.ndarray) -> None:
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid[i, j]
            if i == j:
                text = "-"
            elif math.isnan(value):
                text = "n/a"
            else:
                text = f"{value:.2f}"
            ax.text(
                j, i, text, ha="center", va="center", fontsize=8, color="black",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.7},
            )


def plot_correlated_failures(pairwise_df: pd.DataFrame, output_path: Path) -> Path:
    """Two-panel heatmap (Jaccard, Cohen's kappa) per model pair, saved at 200 DPI."""
    _require_columns(pairwise_df, ["model_a", "model_b", "jaccard", "cohen_kappa"])
    if pairwise_df.empty:
        raise ValueError("plot_correlated_failures needs at least one model pair")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    names = [*pairwise_df["model_a"], *pairwise_df["model_b"]]
    models = sorted({str(m) for m in names})
    side = max(4.0, 1.5 + 0.8 * len(models))
    fig = Figure(figsize=(2 * side + 1.5, side), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, (column, title, cmap_name, vmin, vmax) in zip(axes, HEATMAP_PANELS, strict=True):
        grid = _square(pairwise_df, column, models)
        cmap = matplotlib.colormaps[cmap_name].with_extremes(bad="0.9")
        image = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=vmin, vmax=vmax)
        ticks = list(range(len(models)))
        ax.set_xticks(ticks, labels=models, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(ticks, labels=models, fontsize=8)
        ax.set_title(title, fontsize=10)
        _annotate(ax, grid)
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle(
        "FinGuard-Eval: inter-model correlated failures (grey = undefined / diagonal)",
        fontsize=11,
    )
    fig.savefig(output_path, dpi=FIGURE_DPI)
    return output_path
