# Project instructions

## Report management
- Store Codex reports only under `reports/codex/sprint_XX/`; maintain one primary `SPRINT_REPORT.md` per sprint.
- After every user prompt that causes work, update the current sprint's shared `reports/codex/sprint_XX/SPRINT_REPORT.md` with what was done, current state, evidence, blockers, and next handoff action so another AI can continue if the session ends or token budget is exhausted.
- Store Antigravity reports only under `reports/antigravity/sprint_XX/`. Store joint integration/acceptance reports under `reports/integration/`. Move obsolete reports to `reports/archive/` after checking references and avoiding overwrite.
- Keep official technical documentation (contracts, UI specifications, user/training guides) in `docs/`. Store dataset outputs and experimental artifacts in `datasets/` or `artifacts/`, never in reports.
- Do not scatter progress logs, test reports, analysis reports, or AI journals in source, app, notebooks, docs, or repository root.

## Ownership boundaries
- Codex may edit `src/`, ML-related `notebooks/`, `configs/`, ML tests in `tests/`, and technical ML docs as authorized by the task.
- Antigravity owns `app/` and `docs/UI_SPEC.md`; do not edit these. Respect any narrower ownership instructions supplied for a task.
- Do not edit `README.md`, `requirements.txt`, or `.gitignore` while Antigravity is running. Suggest required changes in the Codex sprint report.
- Do not commit or push unless explicitly requested. Do not download large datasets or run long training without explicit authorization.
