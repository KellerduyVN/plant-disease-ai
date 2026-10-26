# Sprint 10 — Preliminary evaluation and inference demo

## Current data and safety state

The shared contract remains `REVIEW_REQUIRED`. Preliminary mode is an explicit exploratory route: it validates the canonical manifest and its audit sidecars, requires a cache-verified exhaustive uncertainty bundle, removes every uncertain pair endpoint from all manifest splits, builds only train and validation TensorFlow datasets, and never evaluates the test split. The validation set selects the checkpoint and is then used for diagnostics, so those metrics are selection-set results rather than an unbiased estimate. This route does not release the model or contract.

The Kaggle artifact inspection for Sprint 10 found a valid 54,303-row manifest and matching semantic manifest hash / dataset fingerprint, as well as the exhaustive uncertainty bundle (1,477 same-label and 103 cross-label pairs). It did **not** find `quarantine_audit.json` in the published manifest dataset, although `dataset_contract.json` v1.3 records a SHA-256 for that file. The existing trainer correctly refuses to proceed without that exact sidecar. Training must wait until the sidecar from the same canonical generation is attached and its checksum validates. Do not synthesize a replacement from the counts.

## Kaggle setup

1. Generate a new source-only package from this checkout (it contains no PlantVillage images, model files, cache, or credentials):

   ```powershell
   python scripts/package_manifest_source.py --output artifacts/kaggle_bridge/preliminary_source_sprint10
   ```

2. Upload the package as a private Kaggle dataset. Attach that package, `abdallahalidev/plantvillage-dataset`, `phamvandong/plant-disease-ai-experiment-artifacts-sprint09`, and `phamvandong/plant-disease-ai-audit-sprint08d` to a Kaggle notebook. Update the local `notebooks/04_preliminary_experiment.ipynb` in the existing kernel. Set Accelerator to **GPU T4 x2** and enable Internet only if MobileNetV2 ImageNet weights are not cached.
3. Set these notebook environment variables if the Kaggle mount names differ:

   ```text
   PLANT_DISEASE_PROJECT_ROOT=/kaggle/input/datasets/phamvu/plant-disease-ai-preliminary-sprint10
   PLANTVILLAGE_ROOT=/kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color
   PLANTVILLAGE_MANIFEST_DIR=/kaggle/input/datasets/phamvu/plant-disease-ai-experiment-artifacts-sprint09
   PLANTVILLAGE_UNCERTAIN_AUDIT=/kaggle/input/datasets/phamvu/plant-disease-ai-audit-sprint08d/all_uncertain.json
   ```

4. Before running cells, publish/attach `quarantine_audit.json` from the **same canonical run** as the manifest and contract. Its SHA-256 must equal `dataset_contract.json.quarantine_audit_sha256`. If that exact artifact was lost, rerun the canonical generator from the matching immutable source and cache; do not rebuild or edit the sidecar manually. The notebook's first cell checks that the sidecar exists; the training CLI independently verifies its hash and group constraints.
5. Run all cells from top to bottom. Confirm TensorFlow 2.20.0 sees the GPU, the audit reports cache hit / exhaustive status / matching source fingerprint and 1,477 + 103 pairs, and the contract remains `REVIEW_REQUIRED`. CNN and MobileNetV2 each run a one-epoch, one-batch smoke test first. Full five-epoch runs follow only if both smoke cells succeed. The supplied two-GPU runtime is recorded, but the current training code places work on `/GPU:0`; the second T4 is not used for distributed training.
6. Download the run directories and `metrics/preliminary_model_comparison.csv` / `.md` from `/kaggle/working/preliminary_experiment/`. Preserve each `config.json`, `history.csv`, checkpoint, SHA list, validation report and confusion matrix together.

Each run uses seed 42 and the same remaining canonical train/validation rows. CNN uses 224×224 RGB scaled to [0,1], batch 32; MobileNetV2 uses the same image size and RGB conversion with [-1,1] preprocessing, batch 16, frozen ImageNet backbone. The batch size and initialization differ and must be stated in comparisons. Increase to 10–15 epochs only after both five-epoch results are captured and runtime permits. No test-set metrics are created in this mode.

## Inference demo after real training

The standalone Streamlit demo is `src/inference/streamlit_demo.py`; it discovers only completed, checksummed runs with valid 38-class metadata. There is no random-weight fallback. For a preliminary run, the UI labels the `REVIEW_REQUIRED` and validation-selection limitations. It supports upload and camera input, displays top 3 scores, median/p95 latency and effective repeated single-image FPS, and warns on low score, small top-1 margin, low resolution or blur. Softmax scores are uncalibrated; the image-quality checks are heuristic and cannot reliably detect out-of-domain images.

From the project root, after installing the project's pinned Python dependencies and downloading a real completed run directory:

```powershell
$env:PLANT_DISEASE_RUNS_DIR = "C:\path\to\downloaded\runs"
python -m streamlit run src/inference/streamlit_demo.py
```

Validate a checkpoint and benchmark one image on CPU (no model is loaded unless the completed artifact passes metadata and checksum checks):

```powershell
python scripts/validate_model_artifact.py --run-dir artifacts/runs/<run-id> --image C:\path\to\leaf.jpg --device cpu --allow-preliminary --repeats 10 --output-json artifacts/metrics/inference_smoke.json
```

For WSL2, use the same commands with Linux paths. The demo's camera input depends on browser webcam permission and is not a continuous video FPS benchmark. Do not distribute preliminary checkpoints as released models.

## Current measured results

No real training was started in this workspace or on Kaggle during Sprint 10. The comparison generator reports `NOT_RUN` and `N/A` for both models until valid completed run artifacts exist. Smoke tests, dry-runs and synthetic unit fixtures are never promoted to experiment metrics.
