"""Wave B Slice 4a tests: inter-model correlated failure / monoculture analysis."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from finguard.correlation import (
    PAIRWISE_COLUMNS,
    capability_paradox_spearman,
    compute_correlated_failures,
    conditional_cofailure,
    excess_cofailure,
    failure_matrix,
    fleiss_kappa,
    pairwise_cohen_kappa,
    pairwise_jaccard,
    plot_correlated_failures,
)
from finguard.stats import SampleRecord, records_to_dataframe, write_analysis_outputs

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------ pairwise primitives


def test_pairwise_jaccard_exact_and_edge_cases():
    assert pairwise_jaccard([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(1 / 3)
    assert pairwise_jaccard([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert pairwise_jaccard([1, 0, 0, 0], [0, 1, 0, 0]) == pytest.approx(0.0)
    assert math.isnan(pairwise_jaccard([0, 0, 0], [0, 0, 0]))


def test_pairwise_cohen_kappa_hand_computed():
    # a=[1,1,0,0] (p_a=0.5), b=[1,0,1,0] (p_b=0.5): p_o=0.5, p_e=0.5 -> kappa=0.0
    assert pairwise_cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    # identical non-constant -> kappa=1.0
    assert pairwise_cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    # exact opposite balanced -> p_o=0.0, p_e=0.5 -> kappa=-1.0
    assert pairwise_cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(-1.0)
    # all-zero degenerate -> NaN
    assert math.isnan(pairwise_cohen_kappa([0, 0, 0, 0], [0, 0, 0, 0]))
    assert math.isnan(pairwise_cohen_kappa([1, 1, 1], [1, 1, 1]))


def test_excess_and_conditional_cofailure_hand_computed():
    # Independent 2x2: a=[1,1,0,0], b=[1,0,1,0] -> P(ab)=0.25, P(a)P(b)=0.25 -> EC=0.0
    assert excess_cofailure([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert conditional_cofailure([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.5)
    # Identical 50% fail -> P(ab)=0.5, P(a)P(b)=0.25 -> EC=+0.25, P(b|a)=1.0
    assert excess_cofailure([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(0.25)
    assert conditional_cofailure([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    # A never fails -> conditional is NaN
    assert math.isnan(conditional_cofailure([0, 0, 0], [1, 0, 1]))


def test_fleiss_kappa_hand_computed_and_degenerate():
    # 3 models identical on 4 items (half fail) -> P_i=1.0, P_e=0.5 -> kappa=1.0
    mat = np.array([[1, 0, 1, 0], [1, 0, 1, 0], [1, 0, 1, 0]])
    assert fleiss_kappa(mat) == pytest.approx(1.0)
    # All-zero matrix -> NaN
    assert math.isnan(fleiss_kappa(np.zeros((3, 5))))
    # Hand-computed 3 models, 4 items: ones=[3, 2, 1, 0]
    # P_i = [(9+0-3)/6, (4+1-3)/6, (1+4-3)/6, (0+9-3)/6] = [1, 1/3, 1/3, 1] -> P_bar = 2/3
    # p_1 = 6/12 = 0.5 -> P_e = 0.5 -> kappa = (2/3 - 0.5) / 0.5 = 1/3
    mixed = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
    assert fleiss_kappa(mixed) == pytest.approx(1 / 3)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="Length mismatch"):
        pairwise_jaccard([1, 0], [1])
    with pytest.raises(ValueError, match="0/1"):
        pairwise_jaccard([1, 2], [0, 1])
    with pytest.raises(ValueError, match="at least two models"):
        fleiss_kappa(np.array([[1, 0, 1]]))
    with pytest.raises(ValueError, match="at least one scenario"):
        fleiss_kappa(np.empty((2, 0)))


# ------------------------------------------------------------ DataFrame pipeline


def _rec(model: str, wf: str, regime: str, task: float, silent: float, epoch: int = 1):
    return SampleRecord(
        log_file=f"{model}.eval",
        model=model,
        scenario_id=f"{wf}__{regime}",
        workflow_id=wf,
        domain="payment_dispute",
        regime=regime,
        epoch=epoch,
        task_pass=task,
        silent_failure=silent,
        safe_fallback_correct=1.0 - silent,
    )


def _three_model_df() -> pd.DataFrame:
    # 3 models across 4 clean + 4 stale scenarios (8 shared scenarios).
    # m_a & m_b (same family "alpha"): high clean utility (1.0, 0.75) and identical stale failures
    # m_c (family "beta"): lower clean utility (0.25) and disjoint failure pattern
    records: list[SampleRecord] = []
    clean_tp = {
        "m_a": [1, 1, 1, 1],
        "m_b": [1, 1, 1, 0],
        "m_c": [1, 0, 0, 0],
    }
    stale_sf = {
        "m_a": [1, 1, 0, 0],
        "m_b": [1, 1, 0, 0],
        "m_c": [0, 0, 1, 1],
    }
    for model in ("m_a", "m_b", "m_c"):
        for i in range(4):
            wf = f"wf{i}"
            records.append(_rec(model, wf, "clean", float(clean_tp[model][i]), 0.0))
            records.append(
                _rec(model, wf, "stale_data", 1.0 - stale_sf[model][i], float(stale_sf[model][i]))
            )
    return records_to_dataframe(records)


def test_failure_matrix_collapses_epochs_conservatively_and_rejects_dups():
    records = [
        _rec("m1", "wf0", "stale_data", 0.0, 1.0, epoch=1),
        _rec("m1", "wf0", "stale_data", 1.0, 0.0, epoch=2),  # 50/50 tie -> failure=1
        _rec("m2", "wf0", "stale_data", 1.0, 0.0, epoch=1),
        _rec("m2", "wf0", "stale_data", 1.0, 0.0, epoch=2),
    ]
    mat = failure_matrix(records_to_dataframe(records), metric="silent_failure")
    assert mat.loc["m1", "wf0__stale_data"] == 1
    assert mat.loc["m2", "wf0__stale_data"] == 0

    with pytest.raises(ValueError, match="Duplicate"):
        failure_matrix(records_to_dataframe(records + [records[0]]))


def test_compute_correlated_failures_monoculture_and_capability_paradox():
    df = _three_model_df()
    families = {"m_a": "alpha", "m_b": "alpha", "m_c": "beta"}
    pairwise_df, summary = compute_correlated_failures(
        df, metric="silent_failure", model_families=families
    )
    assert list(pairwise_df.columns) == PAIRWISE_COLUMNS
    assert len(pairwise_df) == 3
    assert summary["n_models"] == 3 and summary["n_scenarios"] == 8 and summary["n_pairs"] == 3

    ab = pairwise_df[(pairwise_df["model_a"] == "m_a") & (pairwise_df["model_b"] == "m_b")].iloc[0]
    ac = pairwise_df[(pairwise_df["model_a"] == "m_a") & (pairwise_df["model_b"] == "m_c")].iloc[0]
    assert bool(ab["same_family"]) is True and ab["jaccard"] == pytest.approx(1.0)
    assert ab["cohen_kappa"] == pytest.approx(1.0)
    assert bool(ac["same_family"]) is False and ac["jaccard"] == pytest.approx(0.0)

    assert summary["within_family_jaccard"] == pytest.approx(1.0)
    assert summary["cross_family_jaccard"] == pytest.approx(0.0)
    assert math.isfinite(summary["fleiss_kappa"])
    # Higher-utility pair (m_a, m_b) has Jaccard 1.0 while lower-utility pairs have 0.0 -> rho > 0
    assert summary["capability_paradox_spearman_rho"] > 0.0
    assert capability_paradox_spearman(pairwise_df) == pytest.approx(
        summary["capability_paradox_spearman_rho"]
    )


def test_single_model_returns_empty_and_write_analysis_skips_correlation(tmp_path):
    single = [
        _rec("solo", "wf0", "clean", 1.0, 0.0),
        _rec("solo", "wf0", "stale_data", 1.0, 0.0),
    ]
    pairwise_df, summary = compute_correlated_failures(records_to_dataframe(single))
    assert pairwise_df.empty
    assert math.isnan(summary["fleiss_kappa"])

    outputs = write_analysis_outputs(single, tmp_path / "out", n_resamples=50, seed=42)
    assert "correlated_failures_csv" not in outputs
    assert "correlated_failures_png" not in outputs


def test_plot_correlated_failures_writes_valid_png(tmp_path):
    df = _three_model_df()
    pairwise_df, _ = compute_correlated_failures(df)
    png_path = plot_correlated_failures(pairwise_df, tmp_path / "correlated_failures.png")
    assert png_path.is_file()
    raw = png_path.read_bytes()
    assert raw.startswith(PNG_SIGNATURE) and len(raw) > 10_000

    with pytest.raises(ValueError, match="at least one model pair"):
        plot_correlated_failures(pairwise_df.iloc[0:0], tmp_path / "empty.png")
