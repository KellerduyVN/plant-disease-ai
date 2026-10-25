# Shared PlantVillage dataset contract

Both training machines must use the same PlantVillage color branch and the same generated manifest. Do not independently split data on each machine. The manifest and contract are created only after the real dataset has been scanned and deep integrity/leakage checks have completed.

## Files

Keep the shared, non-image metadata together under datasets/splits:

- manifest.csv: one row per usable image with portable relative path, label, contiguous class index, split, file SHA-256, duplicate-group ID, and dimensions.
- dataset_contract.json: dataset version/fingerprint, manifest hash, class order/mapping, split counts, seed, target ratios, and selected variant.
- class_names.json: EDA-verified class names and shared class-to-index mapping; this file may exist while the image manifest is pending.
- split_warnings.json: small-class warnings; resolve the evaluation policy before training.
- validation_summary.json: generator output summarizing real-tree integrity checks, class/split counts, warnings, manifest checksum, cache status, and `READY`/`REVIEW_REQUIRED` release status.
- quarantine_audit.json: record-level audit for exact-label conflicts and near-hash candidates excluded by policy. Keep it beside the contract for review.

The canonical manifest columns are `path,label,class_index,split,sha256,group_id`; optional `width,height` columns may follow. `path` is relative to the selected `color/` root and always uses `/`. The current training reader validates this schema and both CNN/MobileNetV2 configurations point at the same `datasets/splits/manifest.csv`.

## EDA validation and manifest generation

Validate the FAST EDA exports and build a manifest only after making the real PlantVillage color tree available locally:

```powershell
python scripts/build_dataset_manifest.py --help
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --summary dataset_kaggle/dataset_summary.json --distribution dataset_kaggle/class_distribution.csv --output-dir datasets/splits
```

For Kaggle, run `python scripts/build_manifest_notebook.py` to regenerate `notebooks/03_canonical_manifest.ipynb`, then run `python scripts/package_manifest_source.py` to stage a small source-only dataset package. Upload that directory as a private Kaggle source dataset; it contains generator/modules and EDA JSON/CSV, but no PlantVillage images, weights, or credentials. Attach it and the PlantVillage dataset to the notebook; set `PLANT_DISEASE_PROJECT_ROOT` to the mounted source directory. Set `PLANTVILLAGE_DEEP_CACHE` to a previous attached cache when resuming after a failed run. The notebook writes outputs under `/kaggle/working/` and does not train. Download the cache and validation outputs, then review audit/warnings before release. Never put credentials in notebook code/output.

The generator first compares the real filename inventory against both EDA exports, then decodes every image and computes SHA-256 and 64-bit average hash. SHA-256 groups are the hard split unit. Exact SHA groups with conflicting labels are quarantined without relabeling. Average-hash matches remain direct pair candidates; the generator never takes transitive near-duplicate connected components. Cross-label candidate pairs and same-label candidates whose provisional assignment would cross splits are quarantined with paths, labels, distance, hash, and reason in `quarantine_audit.json`. Original images are not modified or deleted. Remaining direct near candidates stay within one split.

Any quarantined sample or split warning makes `release_status` equal `REVIEW_REQUIRED`; both `validate_dataset.py` and the training CLI refuse to train until a human reviews the audit and explicitly approves the contract. Do not relabel or suppress warnings to obtain a passing status. If a class loses all samples, generation stops and writes only the quarantine audit; resolve the dataset policy before another generation. If a class has fewer than three independent exact-SHA groups, the warning records that 70/15/15 cannot populate all splits safely.

Optional deep-scan cache example:

```powershell
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --output-dir datasets/splits --deep-cache artifacts/plantvillage-deep-cache.json --cache-source-id "abdallahalidev/plantvillage-dataset@<version>"
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --output-dir datasets/splits-retry --deep-cache artifacts/plantvillage-deep-cache.json --cache-source-id "abdallahalidev/plantvillage-dataset@<version>" --reuse-deep-cache
```

The cache stores per-image SHA-256, average hash, dimensions, file size/mtime, and portable paths. Bind it to the exact attached source version with `--cache-source-id owner/dataset@version` (or `PLANTVILLAGE_DATASET_VERSION_ID`). Default reuse verifies schema, payload checksum, algorithm versions, threshold, exact mount root, source/version ID, complete relative-path/label inventory, stored content fingerprint, and current size/mtime fingerprint; it avoids reopening image contents. This is intended for the same read-only Kaggle dataset mount/version. For strict content revalidation, add `--verify-deep-cache-hashes`; it recomputes SHA-256 for every image without decoding them. Any detected mismatch invalidates the cache and triggers a fresh decode/hash scan. Stat-only mode cannot detect a file whose bytes were changed while preserving size and mtime; use strict mode for mutable/untrusted local data. Keep cache outside canonical output directories; it is not shared metadata. The generator refuses to overwrite shared outputs unless `--replace-existing` is explicitly passed.

`class_names.json` may be shared after its order is verified against EDA, even while the image-level manifest remains pending. The dataset contract, manifest fingerprint, and image checksums must only be generated from the actual image tree.

After a dataset custodian publishes the canonical metadata, each training machine can run `python scripts/validate_dataset.py --dataset-root <local-color-root>` to verify that its local tree matches the shared class map, manifest and contract. Use `--verify-hashes` for a full per-image SHA-256 pass. A collaborator must not generate an independent local split.

## Evaluation contract

Both models consume the same manifest and its ordered class mapping. Evaluation uses only rows marked `test`; reported metrics include test loss/accuracy, macro precision/recall/F1, per-class precision/recall/F1/support, and a confusion matrix whose row/column order is `class_names`. Validation data is for model selection; test metrics are for final evaluation.

Do not put image data, checkpoints, or trained model files in Git. `.gitignore` allows the canonical metadata files (`dataset_contract.json`, `class_names.json`, `manifest.csv`, `split_warnings.json`) under `datasets/splits/` while ignoring other generated split contents.

## Portability and verification

The manifest path is relative to the selected color root, with forward slashes. Set PLANTVILLAGE_ROOT on each machine to its local color directory, for example the folder containing class subdirectories. The physical Windows and Kaggle paths can differ.

Training validates path containment, file presence, contiguous class indices, split names, and that a path, SHA-256, or group ID never crosses splits. It re-hashes manifest files before training and compares the content fingerprint, canonical manifest hash, class mapping, and dataset version with dataset_contract.json. This verification reads every file and may take time; the CLI reports progress.

Fingerprinting depends on the manifest's file SHA-256 values and relative paths. Different image bytes or relabeling changes the fingerprint. Class order comes from the shared manifest, not a new per-machine directory listing. Keep the test split unchanged and use it only for final evaluation, not hyperparameter choices.

## Leakage limits

Near-duplicate candidates use a 64-bit grayscale average hash and Hamming threshold 5. It is a low-cost visual heuristic, can flag unrelated images, and can miss crops, rotations, or strong lighting changes. The six-band index is complete for candidate pairs within this threshold, but the hash itself is lossy. Direct pairs are never transitively unioned. Cross-label or cross-split candidates are quarantined and audited. This cannot prove leaf identity without source/leaf IDs; retain `REVIEW_REQUIRED` until the audit and class/split counts are reviewed. Any corrected policy requires regenerating and redistributing one canonical manifest before either machine trains.
