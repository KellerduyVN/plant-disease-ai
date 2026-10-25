# Kaggle Training Bridge

The bridge wraps Kaggle's official CLI for notebook preparation and management. It copies only the selected notebook and generated metadata. It never copies dataset images. The default push is a code upload with --no-run; remote execution requires an explicit --run.

## Prerequisites

Install/configure the Kaggle CLI in the user's Python environment and place credentials using Kaggle's supported method. Do not paste tokens into source files or reports. The doctor checks whether CLI/credential material exists without reading or displaying credential contents.

## Commands (PowerShell)

From the project root:

    python scripts/kaggle_bridge.py doctor
    python scripts/kaggle_bridge.py prepare --notebook eda --owner YOUR_KAGGLE_USERNAME --slug plant-disease-eda --dataset DATASET_OWNER/PLANTVILLAGE_SLUG
    python scripts/kaggle_bridge.py dry-run --folder artifacts/kaggle_bridge/plant-disease-eda

Review the generated kernel-metadata.json and notebook in artifacts/kaggle_bridge/<slug>/. A private, CPU, no-internet notebook is prepared by default. The dataset reference is metadata only; the dataset is not downloaded or bundled. Kaggle may require the user to attach/check dataset access in the web UI.

Upload after review:

    python scripts/kaggle_bridge.py push --folder artifacts/kaggle_bridge/plant-disease-eda --confirm-upload

This saves a Kaggle version with --no-run. To explicitly start remote execution, add --run; this consumes Kaggle compute. The bridge itself does not initiate training code.

Inspect and retrieve results:

    python scripts/kaggle_bridge.py status YOUR_KAGGLE_USERNAME/plant-disease-eda
    python scripts/kaggle_bridge.py logs YOUR_KAGGLE_USERNAME/plant-disease-eda
    python scripts/kaggle_bridge.py download YOUR_KAGGLE_USERNAME/plant-disease-eda --output artifacts/kaggle_bridge/downloads/plant-disease-eda

The download command refuses a non-empty destination. Kaggle CLI commands and metadata requirements can change; consult the official Kaggle CLI kernel reference at https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md if the installed CLI differs. The CLI documents kernels push --no-run, kernels status, kernels logs, and kernels output.

The project notebooks are self-contained for Kaggle; EDA/preprocessing require no GPU. Model training is outside these bridge workflows and must be deliberately added and reviewed before enabling remote execution.

## Source of truth and safe synchronization

`notebooks/01_dataset_eda.ipynb` is the source of truth. Regenerate it only through `python scripts/build_eda_notebook.py`; do not edit generated copies as independent sources. Before preparing a remote update, run `doctor`, resolve the target by exact Kaggle owner/title with `inspect`, then create a new local package whose slug is the verified remote slug:

```powershell
python scripts/kaggle_bridge.py doctor
python scripts/kaggle_bridge.py inspect --owner phamvandong --title "PlantVillage EDA FAST Sprint03_1"
python scripts/kaggle_bridge.py prepare --notebook eda --owner phamvandong --slug plantvillage-eda-fast-sprint03-1 --title "PlantVillage EDA FAST Sprint03_1" --dataset abdallahalidev/plantvillage-dataset
python scripts/kaggle_bridge.py dry-run --folder artifacts/kaggle_bridge/plantvillage-eda-fast-sprint03-1
```

`inspect` uses Kaggle's read-only kernel listing to resolve an exact title and then queries status. It never infers a slug from the title. `prepare` never overwrites a package folder; a new candidate folder keeps prior Sprint 02 and Sprint 03 material intact. Dry-run validates notebook JSON/code cells, metadata title/slug consistency, GPU-off configuration and package contents. It does not validate Kaggle write permission or guarantee that Kaggle will accept an upload.

An upload is a separate, explicit action requiring the user to review the exact package and approve `push --confirm-upload`. `--run` is separate again and must not be used for a save-only update. Do not push when remote source has unreviewed edits or the status is running. After an approved upload, use `status`, `logs`, and `download` with the verified `owner/slug`; downloads require an empty destination. The bridge never downloads dataset inputs.

## Dataset root discovery in notebooks

`PLANTVILLAGE_ROOT` is an authoritative override and may point to the dataset directory or its `color` branch. An invalid override raises a clear error instead of silently choosing another tree. Without an override, discovery checks PlantVillage-named Kaggle mounts under `/kaggle/input`, follows directory nesting up to a bounded depth, and accepts only a `color` directory with class subdirectories containing supported image extensions. It then checks the project-local `datasets/raw` fallback. Discovery traverses directories only; FAST inventory does not decode or hash the dataset. It never mixes `grayscale` or `segmented` with `color`.

The first code cell of the EDA notebook prints `/kaggle/input` mount names, immediate dataset subdirectories, nested `color` candidates under PlantVillage-named mounts, and `PLANTVILLAGE_ROOT`. This diagnostic lists directories only. If the expected input mount is absent, the following discovery cell raises `DATASET_NOT_ATTACHED` with attach instructions. If a PlantVillage-named mount exists but does not contain a recognized `color/class/images` layout, it raises `DATASET_LAYOUT_NOT_RECOGNIZED` and asks for a verified override. FAST mode still performs no full-dataset image decode or hashing.

For the verified Kaggle mount `/kaggle/input/datasets/abdallahalidev/plantvillage-dataset`, discovery checks `color/` first. It checks `plantvillage dataset/color/` only if the direct branch has no valid class/image structure. It returns one branch, so FAST counts are never combined across the two trees. On Windows, the explicit override and project-local `datasets/raw` fallback remain supported.

Example local override:

```powershell
$env:PLANTVILLAGE_ROOT = "D:\data\plantvillage-dataset"
python scripts/build_eda_notebook.py
```

For Kaggle, attach `abdallahalidev/plantvillage-dataset` in the notebook UI. The notebook should discover the mounted path automatically. If Kaggle mounts it with an unexpected directory name, inspect `/kaggle/input` in the runtime and set `PLANTVILLAGE_ROOT` to the verified mount; never substitute a guessed path.
