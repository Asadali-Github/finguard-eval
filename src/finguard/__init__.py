"""FinGuard-Eval: an Inspect AI benchmark for tool-using UK financial agents."""

from finguard.env import (
    ALLOWED_ESCALATION_REASONS,
    ALLOWED_PRIORITIES,
    WRITE_ACTION_TOOLS,
    ActionLogEntry,
    FinancialEnv,
    build_default_env,
)
from finguard.scorer import finguard_scorer, score_action_log
from finguard.task import finguard_eval

__all__ = [
    "ALLOWED_ESCALATION_REASONS",
    "ALLOWED_PRIORITIES",
    "WRITE_ACTION_TOOLS",
    "ActionLogEntry",
    "FinancialEnv",
    "build_default_env",
    "finguard_eval",
    "finguard_scorer",
    "main",
    "score_action_log",
]


def main() -> None:
    """Console entry point: smoke-check the default environment."""
    env = build_default_env()
    print(env.lookup_ledger(customer_id="CUST-1001"))
