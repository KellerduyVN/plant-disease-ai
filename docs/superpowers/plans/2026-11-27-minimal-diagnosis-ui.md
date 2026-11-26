# Minimal Diagnosis UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Simplify the Streamlit experience to one diagnosis screen containing only model selection, image upload/preview, disease diagnosis, and plant type.

**Architecture:** Keep the existing inference adapter, predictor, artifact gate, model builders, and preprocessing unchanged. Replace multi-page routing/navigation with direct rendering of the detection page and reduce detection output to the approved model result plus minimal technical readiness messaging.

**Tech Stack:** Python, Streamlit 1.66.1, existing CSS, pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-minimal-diagnosis-ui-design.md`

## Global Constraints

- Do not modify `src/models/`, dataset metadata, model artifacts, or inference preprocessing.
- Do not expose treatment advice, botanical details, dataset analysis, or model comparison in the user-facing diagnosis flow.
- Preserve fail-closed behavior when no approved checkpoint exists.
- Respect `AGENTS.md`: app ownership is narrow, no commit/push, and update the shared sprint report after this work.

## Review Focus

- Missing approved checkpoint must show a safe status and no fabricated diagnosis; test existing adapter/readiness behavior.
- Invalid/corrupt upload must remain rejected; retain existing upload validation tests.
- Model choice must map to `cnn` or `mobilenetv2` and preserve model-specific preprocessing; test model selector wiring.
- Empty state must be clear and must not show stale result from a prior upload; test session-state reset behavior.
- Removed page imports must not break Streamlit startup; run import/compile and full pytest.

### Task 1: Lock minimal UI behavior with tests

**Files:**
- Create/modify: `tests/test_minimal_ui.py`
- Test: existing `tests/test_inference.py`, `tests/test_inference_inputs.py`

- [ ] Write tests asserting the minimal page configuration exposes only the detection page and the diagnosis copy does not contain treatment/botanical advice.
- [ ] Run the focused tests and verify they fail because the current page registry still exposes multiple pages.

### Task 2: Replace multi-page shell with single-screen shell

**Files:**
- Modify: `app/config.py`
- Modify: `app/main.py`
- Modify: `app/components/sidebar.py` or remove its invocation from the shell

- [ ] Reduce the UI page registry to the detection entry or bypass registry navigation entirely.
- [ ] Render the detection page directly and keep CSS/session initialization needed by detection.
- [ ] Remove unused page imports from `app/main.py` so startup cannot fail due to removed/unused routes.

### Task 3: Trim detection output to diagnosis-only

**Files:**
- Modify: `app/pages/detection.py`
- Modify: `app/services/inference_adapter.py` only if needed for a clean plant-type field
- Test: `tests/test_minimal_ui.py`

- [ ] Keep model selection, upload, preview, run inference and result state.
- [ ] Remove sample gallery/camera/crop filter/transformation toolbar and botanical/treatment detail rendering from the active page.
- [ ] Render only predicted disease and derived plant type, with minimal readiness/error message.
- [ ] Ensure new upload clears prior result and model changes do not reuse stale prediction.

### Task 4: Verify and update handoff evidence

**Files:**
- Modify: `reports/codex/sprint_13/SPRINT_REPORT.md`
- Test: full `python -m pytest -q`

- [ ] Run focused tests, full tests, and Streamlit startup smoke.
- [ ] Record files changed, command output, UI state, remaining blockers and next handoff action.
