# Kaggle GPU guide — Corn/Tomato 14 classes

## Package

The GPU package is generated at:

`artifacts/kaggle_bridge/tomato_corn_14/tomato_corn_14_gpu_package_v2.zip`

SHA-256 is printed by `scripts/build_tomato_corn_kaggle_package.py` and should be recorded when uploading the private package dataset.

## Kaggle steps

1. Create a private Kaggle Dataset from the ZIP package.
2. Create or upload a second private Kaggle Dataset containing the folder `tomato_corn/Corn` and `tomato_corn/Tomato`.
3. Create a Kaggle Notebook and attach both private datasets.
4. Set Accelerator to `GPU`.
5. In a notebook cell, extract and run the packaged script:

```python
from pathlib import Path
import zipfile
package = next(Path("/kaggle/input").rglob("tomato_corn_14_gpu_package_v2.zip"))
target = Path("/kaggle/working/tomato_corn_14_package")
target.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(package) as archive:
    archive.extractall(target)
%run /kaggle/working/tomato_corn_14_package/project/kaggle_train_tomato_corn.py
```

The script discovers mounts, requires exactly one Corn/Tomato dataset, checks TensorFlow GPU visibility, runs the 14-class preflight, then trains CNN and MobileNetV2 for five preliminary epochs.

## Safety boundary

This is preliminary training only. The contract remains `REVIEW_REQUIRED` because the near-duplicate audit contains uncertain pairs. The output must be downloaded from `/kaggle/working/tomato_corn_14/runs/`, reviewed, and validated before any model is promoted to the app.

Do not attach the old Sprint 10 38-class package to this workflow.
