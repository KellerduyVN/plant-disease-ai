# Shared PlantVillage dataset contract

Both training machines must use the same PlantVillage color branch and the same generated manifest. Do not independently split data on each machine. The manifest and contract are created only after the real dataset has been scanned and deep integrity/leakage checks have completed.

## Files

Keep the shared, non-image metadata together under datasets/splits:

- manifest.csv: one row per usable image with portable relative path, label, contiguous class index, split, file SHA-256, duplicate-group ID, and dimensions.
- dataset_contract.json: dataset version/fingerprint, manifest hash, class order/mapping, split counts, seed, target ratios, and selected variant.
- class_names.json: EDA-verified class names and shared class-to-index mapping; this file may exist while the image manifest is pending.
- split_warnings.json: small-class warnings; resolve the evaluation policy before training.
- validation_summary.json: generator output summarizing real-tree integrity checks, class/split counts, warnings, and manifest checksum. Review warnings before distribution; it is generated only when the manifest generator completes.

The canonical manifest columns are `path,label,class_index,split,sha256,group_id`; optional `width,height` columns may follow. `path` is relative to the selected `color/` root and always uses `/`. The current training reader validates this schema and both CNN/MobileNetV2 configurations point at the same `datasets/splits/manifest.csv`.

## EDA validation and manifest generation

Validate the FAST EDA exports and build a manifest only after making the real PlantVillage color tree available locally:

```powershell
python scripts/build_dataset_manifest.py --help
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --summary dataset_kaggle/dataset_summary.json --distribution dataset_kaggle/class_distribution.csv --output-dir datasets/splits
```

For Kaggle, open `notebooks/03_canonical_manifest.ipynb`, attach the PlantVillage dataset and a read-only copy of this repository's source (or clone the private repository into `/kaggle/working/plant-disease-ai` using a credential mechanism that is not saved in notebook output). Set `PLANT_DISEASE_PROJECT_ROOT` or edit `PROJECT_ROOT` to the source checkout, then run cells in order. The notebook writes to `/kaggle/working/canonical_manifest/` and does not train a model. It reports counts and a checksum only after the generator finishes; download and review all warnings before any canonical release. Never attach credentials as notebook code or output.

The generator first compares the real filename inventory against both EDA exports, then decodes every image, computes SHA-256 and average hash, rejects unreadable files and conflicting duplicate labels, and groups exact/near duplicates before assigning whole groups. It refuses to overwrite existing shared files unless `--replace-existing` is explicitly passed. If there are fewer than three independent groups in a class, the output warning records that all three splits cannot be populated safely; do not silently alter the requested 70/15/15 target.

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

Near-duplicate grouping uses the average-hash heuristic generated in the deep scan. It cannot prove leaf identity without source/leaf IDs, and may miss crops, rotations, or strong lighting changes. Review flagged groups. Any corrected group assignment requires regenerating and redistributing one canonical manifest before either machine trains.
