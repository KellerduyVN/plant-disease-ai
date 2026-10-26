# Kaggle Sprint 10 preliminary package

Package contents are prepared locally; this does **not** mean Kaggle smoke tests or training have run.

## Upload and attach

1. Upload `artifacts/kaggle_bridge/sprint10_preliminary_training_package.zip` as a Kaggle Dataset. Keep its visibility private. The package contains source/configs, the canonical metadata ZIP and deep-scan cache, not PlantVillage images or model weights.
2. In Kaggle, create/import `notebooks/05_kaggle_preliminary_training.ipynb` and attach that package dataset plus the Kaggle PlantVillage dataset `abdallahalidev/plantvillage-dataset`. After each package change, create a **new Kaggle Dataset version** from the updated ZIP/package contents and attach that version.
3. Set the notebook Accelerator to **GPU**. Kaggle may expose the package as the ZIP or extract it to a `project/` directory. The notebook recognizes either form from its source tree and `package_manifest.json`, then searches the inputs for exactly one PlantVillage `color/` root with 38 class folders. It stops on missing or ambiguous package/data mounts; no owner name or mount path needs to be edited. If Kaggle expanded the nested canonical ZIP to `dataset_kaggle/plant_disease_canonical_rebuild/`, the notebook validates and uses that directory directly.
4. Run all cells from the top. The source-image cell verifies 54,305 supported files and decodes each image. The cache replay additionally checks every cached image SHA-256 (`--verify-cache-hashes`); it may take substantial time.
5. The canonical preflight validates manifest, contract, sidecars, mapping and splits. `REVIEW_REQUIRED` remains intact. The exhaustive audit must yield 1,477 same-label and 103 cross-label uncertain pairs; the trainer excludes every endpoint from preliminary train/validation. The test split is not opened for preliminary metrics.
6. Both CNN and MobileNetV2 one-epoch/one-batch smoke checks run before the optional training cell. If ImageNet MobileNetV2 weights are not already cached, the notebook stops before smoke. Only enable Kaggle Internet and explicitly arrange the official weights if needed; do not bypass the failure.
7. Training defaults to disabled. After reviewing all gates and both smoke results, set `RUN_PRELIMINARY_TRAINING = True` in the last cell to run 5 epochs per model. Outputs are under `/kaggle/working/sprint10_preliminary/runs/`; download them from notebook output. They remain exploratory train/validation results, never official test results.

Every failed integrity, fingerprint, cache, mount, audit, GPU or model-weight gate stops execution. Do not edit the canonical bundle, cache, audit counts, or release status to continue.

## Local package verification

From repository root on Windows PowerShell:

```powershell
python scripts/build_sprint10_kaggle_package.py
python -m pytest -q
Get-FileHash artifacts/kaggle_bridge/sprint10_preliminary_training_package.zip -Algorithm SHA256
```

The builder refuses to replace an existing package ZIP. The submitted package SHA-256 from this build is recorded in `reports/codex/sprint_10/SPRINT_REPORT.md`.
