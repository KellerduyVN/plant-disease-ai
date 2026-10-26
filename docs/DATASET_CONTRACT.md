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
- near_duplicate_audit.json: counts and deterministic samples of near-hash candidates partitioned into verified, uncertain, and rejected pairs; samples are not exhaustive.

The canonical manifest columns are `path,label,class_index,split,sha256,group_id`; optional `width,height` columns may follow. `path` is relative to the selected `color/` root and always uses `/`. The current training reader validates this schema and both CNN/MobileNetV2 configurations point at the same `datasets/splits/manifest.csv`.

## EDA validation and manifest generation

Validate the FAST EDA exports and build a manifest only after making the real PlantVillage color tree available locally:

```powershell
python scripts/build_dataset_manifest.py --help
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --summary dataset_kaggle/dataset_summary.json --distribution dataset_kaggle/class_distribution.csv --output-dir datasets/splits
```

For Kaggle, run `python scripts/build_manifest_notebook.py` to regenerate `notebooks/03_canonical_manifest.ipynb`, then run `python scripts/package_manifest_source.py` to stage a small source-only dataset package. Upload that directory as a private Kaggle source dataset; it contains generator/modules and EDA JSON/CSV, but no PlantVillage images, weights, or credentials. Attach it and the PlantVillage dataset to the notebook; set `PLANT_DISEASE_PROJECT_ROOT` to the mounted source directory. Set `PLANTVILLAGE_DEEP_CACHE` to a previous attached cache when resuming after a failed run. The notebook writes outputs under `/kaggle/working/` and does not train. Download the cache and validation outputs, then review audit/warnings before release. Never put credentials in notebook code/output.

The generator first compares the real filename inventory against both EDA exports, then decodes every image and computes SHA-256, 64-bit average hash, and small verifier thumbnails. SHA-256 groups are the hard split unit. Exact SHA groups with conflicting labels are quarantined without relabeling. aHash matches remain candidate pairs only. Pixel-verified duplicate pairs alone can affect quarantine or same-split constraints; uncertain pairs are sampled in `near_duplicate_audit.json` and block release. Original images are not modified or deleted.

The generator always sets `release_status` to `REVIEW_REQUIRED`; it cannot self-approve canonical data. The read-only validator and training CLI refuse to train until a human reviews the audits and explicitly approves the contract through the project release process. Do not relabel or suppress warnings to obtain a passing status. If a class loses all samples, generation stops and writes the quarantine audit; resolve the dataset policy before another generation. If a class has fewer than three independent groups, the warning records that 70/15/15 cannot populate all splits safely.

Summarize and sample the real Kaggle audit without downloading the full image collection:

```bash
python scripts/audit_near_duplicates.py \
  --input /kaggle/working/canonical_manifest_run_03/near_duplicate_audit.json \
  --sample-size 50 \
  --output /kaggle/working/canonical_manifest_run_03/near_duplicate_audit_sample.json \
  --dataset-root /kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color \
  --contact-sheet /kaggle/working/canonical_manifest_run_03/near_duplicate_review.png
```

The contact sheet opens only sampled image paths under the mounted color root; paths escaping that root are rejected. Keep the full audit, samples, and image pairs for a custodian review. Sampling is deterministic and not exhaustive. The default sample takes a prefix of each available category and should not be treated as a random or class-balanced sample.

To audit every uncertain pair using a compatible Sprint 08C deep-scan cache, attach the exact PlantVillage color dataset and the cache artifact to a Kaggle notebook. This command requires a cache hit and never falls back to decoding or hashing all images. Supplying the old audit checks that the regenerated inventory fingerprint matches it:

```bash
python scripts/audit_near_duplicates.py \
  --input /kaggle/working/canonical_manifest_run_03/near_duplicate_audit.json \
  --recompute-from-cache \
  --dataset-root /kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color \
  --cache /kaggle/input/<attached-cache-dataset>/plantvillage_deep_scan_cache.json \
  --cache-source-id "abdallahalidev/plantvillage-dataset@<exact-version>" \
  --output /kaggle/working/near_duplicate_review/all_uncertain.json \
  --all-uncertain --page-size 12 \
  --contact-sheet /kaggle/working/near_duplicate_review/uncertain.png
```

The JSON records the available and included counts in four strata: `verified`, `uncertain_same_label`, `uncertain_cross_label`, and `rejected`. `--all-uncertain` includes every uncertain pair only when the source is explicitly exhaustive or was recomputed from a compatible cache. To make a focused cross-label contact sheet from the complete bundle, rerun the same command with the complete bundle as `--input`, omit `--recompute-from-cache`, and add `--category uncertain_cross_label --contact-sheet /kaggle/working/near_duplicate_review/cross_label.png`. The `--category` option can be repeated. Contact sheets are paginated, show both class names, pair status, aHash distance, SSIM, grayscale MAE, and RGB MAE. Review all cross-label uncertainty first, then the remaining uncertain strata. These artifacts are review evidence only: they do not modify the manifest, thresholds, quarantine, or contract status.

Optional deep-scan cache example:

```powershell
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --output-dir datasets/splits --deep-cache artifacts/plantvillage-deep-cache.json --cache-source-id "abdallahalidev/plantvillage-dataset@<version>"
python scripts/build_dataset_manifest.py --dataset-root "C:\path\to\color" --output-dir datasets/splits-retry --deep-cache artifacts/plantvillage-deep-cache.json --cache-source-id "abdallahalidev/plantvillage-dataset@<version>" --reuse-deep-cache
```

The cache stores per-image SHA-256, aHash, grayscale/RGB verifier thumbnails, dimensions, file size/mtime, and portable paths. Bind it to the exact attached source version with `--cache-source-id owner/dataset@version` (or `PLANTVILLAGE_DATASET_VERSION_ID`) when creating the cache. Cache reuse requires the supplied source ID to exactly match the cached value; omit the option when the cache's `cache_source_id` is JSON `null`. Reuse verifies schema, payload checksum, all algorithm versions, threshold, exact mount root, source/version ID, complete relative-path/label inventory, stored content fingerprint, and current size/mtime fingerprint; it avoids reopening image contents. The previous cache schema is incompatible because it lacks verifier thumbnails and will be invalidated. This is intended for the same read-only Kaggle dataset mount/version. For strict content revalidation, add `--verify-deep-cache-hashes`; it recomputes SHA-256 for every image without decoding them. Any detected mismatch invalidates the cache and triggers a fresh decode/hash scan. Stat-only mode cannot detect bytes changed while preserving size and mtime; use strict mode for mutable/untrusted local data. Keep cache outside canonical output directories; it is not shared metadata. The generator refuses to overwrite shared outputs unless `--replace-existing` is explicitly passed.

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

Near-duplicate analysis has two stages. A 64-bit grayscale average hash (aHash), Hamming threshold 5, and six-band index generate candidates only; aHash similarity alone never quarantines a row or constrains its split. Each candidate is compared using cached 32x32 grayscale and 8x8 RGB thumbnails, global SSIM/MAE, and the eight right-angle/flip orientations. A high-confidence verified edge requires SSIM >= 0.985, grayscale MAE <= 4/255, and RGB-thumbnail MAE <= 8/255. Clear rejects are counted; an intermediate score is uncertain, sampled into `near_duplicate_audit.json`, and keeps the contract `REVIEW_REQUIRED`. Verified cross-label pairs are quarantined with an audit; verified same-label pairs that would cross splits are conservatively quarantined. No raw aHash candidate is treated as a duplicate. This is still a whole-image similarity test, not proof of same-leaf identity; crops, perspective changes, and undocumented source relationships can be missed. The generator always writes `REVIEW_REQUIRED`; only an explicit human release review can approve a contract.

Deep-scan cache schema and algorithm versions include both thumbnail descriptors and the verifier. Existing caches without these fields are intentionally rejected and must be rebuilt once. New cache reuse validates the source/version ID, inventory/stat fingerprint, cache checksum, and algorithm/schema versions. Fast reuse does not recompute file hashes if size and mtime are unchanged; use strict SHA verification or the immutable Kaggle dataset version.
