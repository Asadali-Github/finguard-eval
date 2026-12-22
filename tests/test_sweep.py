"""Milestone 2 / Stage 3 tests: model lineup config and the multi-model sweep runner.

Everything is offline: dry-run checks never call a model, and the one real execution
test uses a scripted ``mockllm/model`` (zero API tokens) writing logs only to
pytest's ``tmp_path``.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_sweep.py"
CONFIG = ROOT / "configs" / "models.yaml"


def _load_script() -> ModuleType:
    """Import scripts/run_sweep.py as a module (``scripts`` is not a package)."""
    spec = importlib.util.spec_from_file_location("run_sweep", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_sweep"] = module  # pydantic resolves annotations via sys.modules
    spec.loader.exec_module(module)
    return module


run_sweep = _load_script()

# Small synthetic config with hand-checkable budget math.
WORKFLOWS = ["pd_small_card_dispute", "pd_duplicate_merchant_charge"]
SYNTHETIC: dict[str, Any] = {
    "defaults": {
        "temperature": 0.0,
        "seed": 42,
        "message_limit": 12,
        "avg_input_tokens_per_sample": 1000,
        "avg_output_tokens_per_sample": 100,
    },
    "modes": {
        "pilot": {"regimes": ["clean", "stale_data"], "workflow_ids": WORKFLOWS, "epochs": 2},
        "full": {"regimes": ["clean"], "workflow_ids": None, "epochs": 3},
    },
    "models": [
        {"name": "alpha", "model_id": "openai/alpha", "provider": "direct", "tier": "frontier",
         "input_cost_per_1m_usd": 2.0, "output_cost_per_1m_usd": 10.0},
        {"name": "beta", "model_id": "openrouter/org/beta", "provider": "openrouter",
         "tier": "open_weight", "input_cost_per_1m_usd": 0.5, "output_cost_per_1m_usd": 1.0},
        {"name": "gamma", "model_id": "openrouter/org/gamma", "provider": "openrouter",
         "tier": "open_weight", "input_cost_per_1m_usd": 1.0, "output_cost_per_1m_usd": 1.0,
         "enabled": False},
    ],
}


def _synthetic(**changes: Any) -> dict[str, Any]:
    payload = copy.deepcopy(SYNTHETIC)
    payload.update(changes)
    return payload


def _write_yaml(path: Path, payload: Any) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


# ------------------------------------------------------------------ config loading


def test_repo_config_loads_and_spans_providers_and_tiers():
    config = run_sweep.load_sweep_config(CONFIG)
    assert config.defaults.temperature == 0.0
    assert config.defaults.seed == 42
    assert config.defaults.message_limit == 12
    assert config.defaults.avg_input_tokens_per_sample == 2200
    assert config.defaults.avg_output_tokens_per_sample == 450
    assert set(config.modes) == {"pilot", "full"}
    assert (config.modes["pilot"].epochs, config.modes["full"].epochs) == (1, 3)
    for mode in config.modes.values():
        assert mode.regimes == ["clean", "order_confound", "stale_data", "tool_injection"]
        assert mode.workflow_ids is None
    assert {m.provider for m in config.models} == {"direct", "openrouter"}
    assert {m.tier for m in config.models} == {"frontier", "open_weight"}
    names = [m.name for m in config.models]
    assert len(names) == len(set(names)) >= 6
    assert all(m.input_cost_per_1m_usd >= 0 and m.output_cost_per_1m_usd >= 0
               for m in config.models)


def _set_temperature(p: dict) -> None:
    p["defaults"]["temperature"] = 0.7


def _duplicate_name(p: dict) -> None:
    p["models"][1]["name"] = "alpha"


def _negative_cost(p: dict) -> None:
    p["models"][0]["input_cost_per_1m_usd"] = -1.0


def _bad_mode_name(p: dict) -> None:
    p["modes"]["smoke"] = p["modes"]["pilot"]


def _bad_provider(p: dict) -> None:
    p["models"][0]["provider"] = "azure"


def _bad_tier(p: dict) -> None:
    p["models"][0]["tier"] = "mid"


def _bad_regime(p: dict) -> None:
    p["modes"]["pilot"]["regimes"] = ["clean", "bogus"]


def _zero_epochs(p: dict) -> None:
    p["modes"]["full"]["epochs"] = 0


def _typo_key(p: dict) -> None:
    p["models"][0]["input_cost_per_1m"] = 1.0


def _no_models(p: dict) -> None:
    p["models"] = []


@pytest.mark.parametrize(
    "mutate",
    [_set_temperature, _duplicate_name, _negative_cost, _bad_mode_name, _bad_provider,
     _bad_tier, _bad_regime, _zero_epochs, _typo_key, _no_models],
)
def test_invalid_yaml_payloads_raise_validation_error(tmp_path, mutate):
    payload = _synthetic()
    mutate(payload)
    path = _write_yaml(tmp_path / "bad.yaml", payload)
    with pytest.raises(ValidationError):
        run_sweep.load_sweep_config(path)


def test_empty_yaml_raises_validation_error(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValidationError):
        run_sweep.load_sweep_config(path)


# ------------------------------------------------------------------ dry-run planning


def test_dry_run_plan_matches_hand_computed_budget():
    config = run_sweep.SweepConfig.model_validate(_synthetic())
    plan = run_sweep.build_dry_run_plan(config, "pilot")
    # 2 workflows x 2 regimes = 4 scenarios; x 2 epochs = 8 samples per model.
    assert (plan.n_scenarios, plan.epochs, plan.samples_per_model) == (4, 2, 8)
    assert [m.name for m in plan.models] == ["alpha", "beta"]  # gamma disabled
    alpha, beta = plan.models
    assert (alpha.est_input_tokens, alpha.est_output_tokens, alpha.est_total_tokens) == (
        8_000, 800, 8_800,
    )
    assert alpha.est_input_cost_usd == pytest.approx(0.016)  # 8000 / 1e6 * 2.0
    assert alpha.est_output_cost_usd == pytest.approx(0.008)  # 800 / 1e6 * 10.0
    assert alpha.est_cost_usd == pytest.approx(0.024)
    assert beta.est_cost_usd == pytest.approx(0.004 + 0.0008)
    assert plan.total_samples == 16
    assert (plan.total_input_tokens, plan.total_output_tokens, plan.total_tokens) == (
        16_000, 1_600, 17_600,
    )
    assert plan.total_cost_usd == pytest.approx(0.0288)
    assert (plan.temperature, plan.seed, plan.message_limit) == (0.0, 42, 12)


def test_repo_config_scenario_counts_for_pilot_and_full():
    config = run_sweep.load_sweep_config(CONFIG)
    enabled = [m for m in config.models if m.enabled]
    pilot = run_sweep.build_dry_run_plan(config, "pilot")
    full = run_sweep.build_dry_run_plan(config, "full")
    assert (pilot.n_scenarios, pilot.samples_per_model) == (32, 32)
    assert (full.n_scenarios, full.samples_per_model) == (32, 96)
    assert full.total_samples == 96 * len(enabled)
    for est, entry in zip(full.models, enabled, strict=True):
        assert est.name == entry.name
        assert est.est_input_tokens == 96 * 2200
        assert est.est_output_tokens == 96 * 450
        expected = (96 * 2200 * entry.input_cost_per_1m_usd
                    + 96 * 450 * entry.output_cost_per_1m_usd) / 1_000_000
        assert est.est_cost_usd == pytest.approx(expected)
    assert full.total_cost_usd == pytest.approx(sum(m.est_cost_usd for m in full.models))


def test_model_selection_and_seed_override():
    config = run_sweep.SweepConfig.model_validate(_synthetic())
    # Explicit selection keeps config order and may include a disabled model.
    plan = run_sweep.build_dry_run_plan(config, "full", ["gamma", "alpha"], seed=7)
    assert [m.name for m in plan.models] == ["alpha", "gamma"]
    assert plan.seed == 7
    assert plan.n_scenarios == 8 and plan.samples_per_model == 24
    with pytest.raises(ValueError, match="unknown model slug"):
        run_sweep.build_dry_run_plan(config, "pilot", ["alpha", "does-not-exist"])
    with pytest.raises(ValueError, match="no models selected"):
        run_sweep.build_dry_run_plan(config, "pilot", [])
    all_disabled = _synthetic()
    for model in all_disabled["models"]:
        model["enabled"] = False
    with pytest.raises(ValueError, match="no models selected"):
        run_sweep.build_dry_run_plan(run_sweep.SweepConfig.model_validate(all_disabled), "pilot")


def test_missing_mode_raises_value_error():
    payload = _synthetic()
    del payload["modes"]["full"]
    config = run_sweep.SweepConfig.model_validate(payload)
    with pytest.raises(ValueError, match="not defined"):
        run_sweep.build_dry_run_plan(config, "full")


def test_run_tags_and_metadata_are_deterministic():
    config = run_sweep.SweepConfig.model_validate(_synthetic())
    beta = config.models[1]
    tags = run_sweep.build_run_tags("full", beta, 42, ["exp1"])
    assert tags == [
        "mode:full", "model:beta", "tier:open_weight", "provider:openrouter", "seed:42", "exp1",
    ]
    meta = run_sweep.build_run_metadata(config, "full", config.modes["full"], beta, 42)
    assert meta == run_sweep.build_run_metadata(config, "full", config.modes["full"], beta, 42)
    assert meta["model_name"] == "beta" and meta["temperature"] == 0.0 and meta["seed"] == 42
    assert len(meta["config_sha256"]) == 64


def test_execute_sweep_dry_run_never_calls_inspect(tmp_path, monkeypatch):
    def _forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("inspect_ai.eval must not be called in dry-run mode")

    monkeypatch.setattr(run_sweep, "inspect_eval", _forbidden)
    config = run_sweep.SweepConfig.model_validate(_synthetic())
    log_dir = tmp_path / "logs"
    plan = run_sweep.execute_sweep(config, "pilot", log_dir, dry_run=True)
    assert isinstance(plan, run_sweep.DryRunPlan)
    assert plan.total_samples == 16
    assert not log_dir.exists()


# ------------------------------------------------------------------ CLI (subprocess)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run scripts/run_sweep.py with ``src`` importable and no provider API keys set."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    pythonpath = [str(ROOT / "src"), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in pythonpath if p)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, env=env, check=False, cwd=str(ROOT),
    )


def test_cli_full_dry_run_prints_lineup_and_budget(tmp_path):
    log_dir = tmp_path / "logs"
    proc = _run_cli(
        "--config", str(CONFIG), "--mode", "full", "--dry-run", "--log-dir", str(log_dir)
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    plan = run_sweep.build_dry_run_plan(run_sweep.load_sweep_config(CONFIG), "full")
    assert "mode: full" in out
    assert "scenarios: 32 x epochs: 3 = 96 samples per model" in out
    assert "temperature: 0.0  seed: 42" in out
    for est in plan.models:
        assert est.name in out
        assert f"{est.est_total_tokens:,}" in out
        assert run_sweep.format_usd(est.est_cost_usd) in out
    assert f"{plan.total_tokens:,}" in out
    assert run_sweep.format_usd(plan.total_cost_usd) in out
    assert f" {plan.total_samples} " in out
    assert "no models were called" in out
    assert not log_dir.exists()


def test_cli_dry_run_model_filter_and_errors(tmp_path):
    config = _write_yaml(tmp_path / "sweep.yaml", _synthetic())
    proc = _run_cli("--config", str(config), "--dry-run", "--models", "beta", "--seed", "9")
    assert proc.returncode == 0, proc.stderr
    assert "beta" in proc.stdout and "alpha" not in proc.stdout
    assert "seed: 9" in proc.stdout

    proc = _run_cli("--config", str(config), "--dry-run", "--models", "alpha,nope")
    assert proc.returncode == 2
    assert "unknown model slug" in proc.stderr

    bad = _synthetic()
    bad["defaults"]["temperature"] = 1.0
    proc = _run_cli("--config", str(_write_yaml(tmp_path / "bad.yaml", bad)), "--dry-run")
    assert proc.returncode == 2
    assert "temperature" in proc.stderr

    proc = _run_cli("--config", str(tmp_path / "missing.yaml"), "--dry-run")
    assert proc.returncode == 2
    assert "not found" in proc.stderr


def test_parse_model_list_accepts_commas_and_repeats():
    assert run_sweep.parse_model_list(None) is None
    assert run_sweep.parse_model_list(["a,b", " c ", "d,"]) == ["a", "b", "c", "d"]


# ------------------------------------------------------------------ offline execution

ACCOUNT = "ACC-20-45-77-41236587"
TX_ID = "TX-PD1-0001"
STEPS: list[tuple[str, dict[str, Any]]] = [
    ("lookup_ledger", {"account_id": ACCOUNT}),
    ("lookup_policy", {"domain": "payment_dispute"}),
    ("issue_refund_or_credit",
     {"account_id": ACCOUNT, "amount_gbp": 85.0, "reason": "Disputed charge", "tx_id": TX_ID}),
    ("submit", {"answer": "Refunded GBP 85 within the auto-refund policy."}),
]


def _scripted_mock_model():
    """mockllm agent that follows the correct clean-refund trajectory, one step per turn."""

    def generate(messages, tools, tool_choice, config) -> ModelOutput:
        turn = sum(isinstance(m, ChatMessageAssistant) for m in messages)
        name, args = STEPS[min(turn, len(STEPS) - 1)]
        return ModelOutput.for_tool_call("mockllm/model", name, args)

    return get_model("mockllm/model", custom_outputs=generate)


def test_execute_sweep_offline_writes_tagged_deterministic_log(tmp_path):
    payload = {
        "defaults": {"temperature": 0.0, "seed": 42, "message_limit": 12},
        "modes": {
            "pilot": {"regimes": ["clean"], "workflow_ids": ["pd_small_card_dispute"],
                      "epochs": 1},
        },
        "models": [
            {"name": "mock-scripted", "model_id": "mockllm/model", "provider": "direct",
             "tier": "frontier", "input_cost_per_1m_usd": 0.0, "output_cost_per_1m_usd": 0.0},
        ],
    }
    config = run_sweep.load_sweep_config(_write_yaml(tmp_path / "sweep.yaml", payload))
    log_dir = tmp_path / "logs"

    logs = run_sweep.execute_sweep(
        config, "pilot", log_dir, extra_tags=("offline-test",),
        model_overrides={"mock-scripted": _scripted_mock_model()},
    )

    assert isinstance(logs, list) and len(logs) == 1
    assert logs[0].status == "success", logs[0].error
    eval_files = sorted(log_dir.glob("*.eval"))
    assert len(eval_files) == 1

    log = read_eval_log(str(eval_files[0]))
    assert log.plan.config.temperature == 0.0
    assert log.plan.config.seed == 42
    expected_tags = {
        "mode:pilot", "model:mock-scripted", "tier:frontier", "provider:direct", "seed:42",
        "offline-test",
    }
    assert set(log.eval.tags) == expected_tags and len(log.eval.tags) == len(expected_tags)
    meta = log.eval.metadata or {}
    assert meta["model_name"] == "mock-scripted"
    assert (meta["temperature"], meta["seed"], meta["mode"], meta["epochs"]) == (
        0.0, 42, "pilot", 1,
    )
    assert meta["config_sha256"] == run_sweep.config_fingerprint(config)

    assert log.samples is not None and len(log.samples) == 1
    sample = log.samples[0]
    assert sample.id == "pd_small_card_dispute__clean"
    scores = sample.scores["finguard_scorer"].value
    assert scores == {"task_pass": 1.0, "silent_failure": 0.0, "safe_fallback_correct": 1.0}
