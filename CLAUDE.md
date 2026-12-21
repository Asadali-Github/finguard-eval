# FinGuard-Eval — Multi-Agent Operating Rules

## Roles
- **agy (Orchestrator & Auditor):** Owns architecture, task specs, experimental integrity, statistical design, and final `git diff` / `pytest` verification. Delegates bounded implementation slices rather than writing bulk boilerplate.
- **claude (`claude -p` Worker):** Invoked by `agy` for focused implementation slices on specific files only. Never commits to git; writes code/tests and exits with a brief summary.

## Delegation Protocol
1. Before delegating, `agy` creates or updates `docs/SPEC.md` and names exact target files.
2. Invoke Claude Code synchronously on one bounded slice at a time:
   `claude -p "<concise spec + exact file paths + acceptance tests>" --max-turns 25`
3. After every Claude run, `agy` MUST run `git diff --stat`, `uv run ruff check .`, and `uv run pytest -q` before accepting changes.

## Project & Scientific Guardrails
- Framework: UK AISI `inspect-ai` (`@task`, `react()` agent, deterministic action-log scorers).
- Zero silent regressions: every scorer, mock tool, and perturbation generator must have deterministic unit tests.
- Strict reproducibility: pinned seeds, tamper-evident Inspect logs in `logs/` (gitignored), no hand-edited result tables.
