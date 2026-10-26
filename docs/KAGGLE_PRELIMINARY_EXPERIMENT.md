# Kaggle Preliminary CNN vs MobileNetV2 (Sprint 08D)

## Safety and scope

This is an exploratory training route for the current `REVIEW_REQUIRED` dataset. The normal training command still requires contract `READY`. The preliminary flag keeps all manifest/contract validation, requires a cache-verified exhaustive uncertain-pair audit matching the source-image fingerprint, and excludes every uncertain-pair endpoint from train, validation, and test rows. It never builds or evaluates a test TensorFlow dataset. Residual false-negative risk remains, so results are train/validation only and cannot be described as final test performance.

The route does not edit or regenerate canonical metadata. It rejects missing/incomplete audits, cache misses, fingerprint mismatches, malformed pair paths/labels, audit count inconsistencies, or removal of a class from train/validation. Verified and exact groups remain subject to the existing manifest validator and quarantine audit checks.

## Build current source package

Run from the project checkout. This copies source/config only, not PlantVillage images, cache, model files, or credentials:

```powershell
python scripts/package_manifest_source.py --output artifacts/kaggle_bridge/preliminary_source_sprint10
```

Upload that new directory as a private Kaggle dataset version so Kaggle sees the current trainer and comparison script. Do not upload data images, model weights, cache, or credentials.

## Kaggle notebook steps

Open the existing `04_preliminary_experiment` notebook, attach the current source package, PlantVillage dataset, canonical manifest output, and Sprint 08D exhaustive audit bundle. Select **Settings → Accelerator → GPU** and save the updated `notebooks/04_preliminary_experiment.ipynb`. Configure exact Kaggle mount paths:

- `PLANT_DISEASE_PROJECT_ROOT`: directory containing packaged `src/`, `scripts/`, and `configs/`.
- `PLANTVILLAGE_ROOT`: mounted PlantVillage `color/` directory.
- `PLANTVILLAGE_MANIFEST_DIR`: directory containing `manifest.csv`, `dataset_contract.json`, `quarantine_audit.json`, and original `near_duplicate_audit.json`.
- `PLANTVILLAGE_UNCERTAIN_AUDIT`: attached Sprint 08D `all_uncertain.json`.

The notebook checks TensorFlow GPU visibility, 38 classes and 54,303 manifest rows, then validates the attached audit's cache hit, exhaustive markers, 1,477 same-label + 103 cross-label counts, and the source fingerprint from `dataset_contract.json`'s `integrity_scan.dataset_fingerprint`. It does not recompute the pair audit when this verified bundle is available.

**Current blocker from Kaggle artifact inspection:** the published Sprint 09 manifest dataset lacks `quarantine_audit.json` even though its contract records the file's SHA-256. Publish the exact sidecar from the same canonical manifest run before smoke training. The notebook and CLI fail closed if it is absent or mismatched; do not synthesize it.

It copies the exhaustive audit bundle under `/kaggle/working/preliminary_experiment/audit`. Confirm counts of 1,477 same-label + 103 cross-label = 1,580 before the training cells. Every endpoint is excluded by the trainer; the canonical manifest stays untouched.

Run in order:

1. CNN real-data smoke: one train batch + one validation batch for one epoch, batch size 32.
2. MobileNetV2 real-data smoke: one train batch + one validation batch for one epoch, batch size 16.
3. If both smoke runs succeed, CNN preliminary run for 5 epochs.
4. MobileNetV2 preliminary run for 5 epochs.
5. Inspect artifacts under `/kaggle/working/preliminary_experiment/runs/` and download through Kaggle notebook outputs.

MobileNetV2 uses `weights: imagenet` and frozen backbone in this fast comparison; if the weights are not cached, the notebook passes the existing explicit `--allow-weight-download` flag. Kaggle Internet must be enabled for that download. CNN starts from random initialization. Both use seed 42, the same filtered rows, and the same 224×224 RGB images. CNN scales to `[0,1]`; MobileNetV2 scales to `[-1,1]`. Batch sizes differ (32 vs 16) to limit memory and make the compute schedules non-identical; record this when comparing results. Fine tuning is skipped in preliminary mode.

## CLI equivalents

After the notebook's audit cell creates `all_uncertain.json`, the real-data smoke command is:

```bash
python -m src.training.train --model cnn --dataset-root "$PLANTVILLAGE_ROOT" --manifest "$PLANTVILLAGE_MANIFEST_DIR/manifest.csv" --output-dir /kaggle/working/preliminary_experiment/runs --run-id cnn-prelim-smoke --seed 42 --device gpu --preliminary-experiment --uncertain-audit /kaggle/working/preliminary_experiment/audit/all_uncertain.json --preliminary-smoke --batch-size 32
```

The MobileNetV2 call is the same with `--model mobilenetv2 --run-id mobilenetv2-prelim-smoke --batch-size 16 --allow-weight-download`. For full five-epoch runs, omit `--preliminary-smoke` and add `--epochs 5`; use unique IDs `cnn-prelim-5ep` and `mobilenetv2-prelim-5ep`. Ten to fifteen epochs are available by changing `--epochs` only after smoke succeeds. A preliminary run starts fresh; resume is deliberately rejected to avoid mixing training histories/selection provenance.

## Artifacts and runtime accounting

Each completed run writes isolated `config.json`, `history.csv`, `training_history.csv`, validation-selected `best_model.keras`, model checkpoint, `training_curves.png`, `class_names.json`, `preliminary_metrics.json`, validation classification report, validation confusion matrix, and checksum file. Metrics contain fit/evaluation wall time, validation loss/accuracy/macro precision/recall/F1, train metrics, row counts, parameter count and checkpoint size. The confusion matrix and report are explicitly validation selection-set diagnostics. Test metrics and test confusion matrix are never generated in preliminary mode.

Before exclusion, the supplied split has 38,011 train rows. The approximate steps per epoch are `ceil(filtered_train_rows / batch_size)`: at the original count that is 1,188 for CNN batch 32 and 2,376 for MobileNetV2 batch 16, and actual values will be lower after endpoint exclusion. Five epochs are therefore at most approximately 5,940 CNN steps and 11,880 MobileNetV2 steps. Absolute wall-clock estimates cannot be verified without the actual Kaggle GPU, image I/O, and current runtime; smoke is only one batch and not a throughput benchmark. Use Kaggle's epoch progress and `training_seconds` from each real run rather than inventing an ETA. Ten/fifteen epochs scale the step count linearly if throughput stays similar, but this is not guaranteed.

## Current limitations

No model has been trained in this workspace. No GPU visibility, Kaggle runtime, real cache replay, or wall-clock duration has been measured here. The all-uncertain endpoint exclusion addresses the supplied 1,580 known candidates only. Average-hash candidate generation, whole-image SSIM/MAE, and available metadata cannot prove same-leaf identity or eliminate missed duplicates. Report training/validation curves as preliminary evidence, not final accuracy; do not compare against or open the test set until data release review is complete.
