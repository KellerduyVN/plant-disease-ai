# Release and checkpoint integration checklist

This checklist keeps canonical release, preliminary experiments and product inference separate. It does not authorize training or change `REVIEW_REQUIRED`.

## Windows app launch

The product entry point is `app/main.py`. The repository pins Python 3.12. The checked Windows interpreter is Python 3.12.10 with Streamlit 1.66.1, NumPy 2.5.3, Pillow 12.3.0, PyYAML 6.0.3, Kaggle CLI 2.2.5 and pytest 9.1.1. TensorFlow, Matplotlib and Streamlit-WebRTC are absent. NumPy 2.5.3 differs from the project pin 1.26.4, so ML compatibility in this environment is unverified. The app startup was checked on port 8503; existing listeners on 8501/8502 were left untouched. No package was installed during this task.

After reviewing dependencies, choose one setup path in a PowerShell terminal:

```powershell
# UI and upload-only, in an isolated venv; does not install TensorFlow or Kaggle.
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install streamlit==1.66.1 numpy==1.26.4 Pillow==12.3.0

# Optional trained-model inference on Windows CPU:
.\.venv\Scripts\python.exe -m pip install tensorflow==2.21.0

# Optional continuous camera for the existing Sprint 10 demo component:
.\.venv\Scripts\python.exe -m pip install streamlit-webrtc
```

For all project scripts, training and tests, install the pinned full set with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. For TensorFlow GPU use the WSL2 profile; native Windows GPU is not supported by current TensorFlow (2.10 was the last native-Windows GPU release). TensorFlow 2.21 documents Python 3.10–3.13 and WSL2 GPU requirements; this project pins Python 3.12. See the official [TensorFlow pip installation guide](https://www.tensorflow.org/install/pip) and [Streamlit installation guide](https://docs.streamlit.io/get-started/installation/command-line).

After the required UI packages are installed, start the app with one command:

```powershell
.\scripts\run_app.ps1
```

The launcher uses `.venv` when present, otherwise selects Python 3.12, checks the entry point and required imports, and starts `python -m streamlit run app/main.py`. It never installs packages, fetches a model, starts Kaggle, or trains. Add `-RequireInference` to require TensorFlow and `-RequireCamera` to require `streamlit-webrtc`.

## Kaggle-to-product acceptance

1. **Receive generator output.** Preserve the Kaggle cell exit code and the complete output folder. Never combine files from different generator runs.
2. **Check exit status and SHA-256.** Require generator exit code zero. Compute checksums for `manifest.csv`, `dataset_contract.json`, `class_names.json`, `quarantine_audit.json`, `near_duplicate_audit.json`, `split_warnings.json`, and `validation_summary.json`. Each sidecar digest must equal its contract digest; in particular do not replace the missing quarantine sidecar with guessed JSON or edit its expected digest.
3. **Validate the whole bundle.** Attach the exact PlantVillage `color/` input and run:

   ```bash
   python scripts/validate_dataset.py --dataset-root "$PLANTVILLAGE_ROOT" --manifest "$PLANTVILLAGE_MANIFEST_DIR/manifest.csv" --contract "$PLANTVILLAGE_MANIFEST_DIR/dataset_contract.json" --class-names "$PLANTVILLAGE_MANIFEST_DIR/class_names.json" --expected-classes 38 --verify-hashes --json
   ```

   Require matching dataset fingerprint, manifest hash, ordered 38-class mapping, seed 42, 70/15/15 counts, per-split class counts, exact duplicate safety, sidecar hashes, and no path escape or known split leakage. Preserve all warnings and audit records.
4. **Decide whether a preliminary run is allowed.** If contract is `READY`, the normal training path may proceed after dry-run. If it remains `REVIEW_REQUIRED`, only the explicitly named `preliminary_experiment` path is permitted: it must have an exhaustive cache-hit uncertainty audit matching the same source fingerprint, and excludes every audited uncertain-pair endpoint. It must never build/evaluate a test dataset. If any gate fails or status is different, stop. No test split for selection/tuning.
5. **Run smoke checks.** On Kaggle, verify the runtime sees the intended GPU. Run one CNN real-data train batch plus one validation batch, then the same for MobileNetV2. For preliminary mode use `04_preliminary_experiment.ipynb`; it checks the complete artifact bundle, audit fingerprint/counts, logs output live, and has bounded timeouts. Do not confuse synthetic CLI smoke with real-data smoke.
6. **Run five epochs only after smoke succeeds.** Execute one five-epoch CNN and one five-epoch MobileNetV2 run with unique run IDs. Keep seed, same manifest and uncertain-endpoint exclusion. Record actual TensorFlow/GPU, image counts, batch sizes, runtime, history and run IDs. Never publish unmeasured metrics.
7. **Collect artifacts.** Download each full run directory, not only its checkpoint: config, class mapping/metadata, history, metrics with scope, `best_model.keras`, model `.keras`, plots, confusion matrix/classification report where produced, and `SHA256SUMS.txt`. Preserve Kaggle logs and source bundle provenance. Preliminary outputs are validation-only and `inference_eligible=false`.
8. **Verify import conditions.** `scripts/import_model_artifact.py` intentionally refuses preliminary runs. Only a canonical completed run whose data contract passed release and integrity gates can be imported. The importer checks metadata, history, metrics, both checkpoint checksums, and refuses to overwrite an existing model directory. Do not add an override for preliminary runs.
9. **Test actual inference.** For a canonical completed run, run `python scripts/validate_model_artifact.py --run-dir artifacts/runs/<run-id> --image <real-image-path>`. Require correct 38-class output, class mapping, model-specific preprocessing and successful `.keras` load. A preliminary run can only be inspected using the validator's explicit `--allow-preliminary` option; that does not make it importable or release-eligible.
10. **Accept the demo.** With model files in `artifacts/models/<model>/`, start `.\scripts\run_app.ps1`; verify upload and actual inference. Separately verify webcam permissions, stop/release, phone HTTPS, real measured latency/FPS, and dashboard artifact rendering on actual devices. Record failed/skipped checks; do not call hardware paths PASS unless exercised.

## Current status

- **PASS:** 119 repository tests, Python compile, all 8 notebook code-cell compiles, import/validation/summarizer CLI help, source-level artifact and split-isolation fixtures. Streamlit process health endpoint returned HTTP 200 on port 8503; this proves server startup only, not browser rendering, checkpoint inference or camera.
- **PENDING Kaggle:** real manifest/contract/sidecars, GPU smoke, five-epoch runs and resulting real metrics/checkpoints.
- **PENDING Antigravity:** final integration and runtime acceptance of the owned `app/` camera/dashboard changes.
- **SKIPPED locally:** trained-model inference because TensorFlow/checkpoints are absent; camera path because `streamlit-webrtc` is absent and no camera acceptance was performed; training dashboards with real metrics because no training artifacts exist.
