"""Build a source-only Kaggle preliminary-training package and notebook.

The builder verifies the supplied canonical bundle and deep-scan cache before
packaging. It never creates training results or modifies those inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))
CANONICAL_ZIP = ROOT / "dataset_kaggle" / "plant_disease_canonical_rebuild.zip"
CACHE = ROOT / "dataset_kaggle" / "plantvillage_deep_scan_cache_rebuild.json"
PACKAGE = ROOT / "artifacts" / "kaggle_bridge" / "sprint10_preliminary_training_package_mountfix_v3.zip"
NOTEBOOK = ROOT / "notebooks" / "05_kaggle_preliminary_training.ipynb"


def discover_package_mounts(input_root: Path, expected_zip: str | None = None):
    """Return valid (kind, path) package mounts; no account or owner assumptions."""
    required = (
        "src/training/train.py", "configs/train_cnn.yaml", "configs/train_mobilenetv2.yaml",
        "scripts/audit_near_duplicates.py", "scripts/preflight_kaggle_bundle.py",
        "dataset_kaggle/plantvillage_deep_scan_cache_rebuild.json",
    )
    input_root = Path(input_root)
    found = []
    if not input_root.is_dir():
        return found
    for base, dirs, files in os.walk(input_root):
        current = Path(base)
        depth = len(current.relative_to(input_root).parts)
        dirs[:] = [d for d in dirs if depth < 8 and d.lower() != "color"]
        zip_names = [name for name in files if name.lower().endswith(".zip")
                     and (expected_zip is None or name == expected_zip)]
        for zip_name in zip_names:
            candidate = current / zip_name
            try:
                with zipfile.ZipFile(candidate) as archive:
                    names = set(archive.namelist())
                    manifest = json.loads(archive.read("project/package_manifest.json").decode("utf-8"))
                    listed = set(manifest) if isinstance(manifest, dict) else set()
                    manifest_schema_valid = bool(listed) and all(
                        isinstance(rel, str) and isinstance(meta, dict)
                        and isinstance(meta.get("size_bytes"), int) and meta["size_bytes"] >= 0
                        and isinstance(meta.get("sha256"), str) and len(meta["sha256"]) == 64
                        and all(char in "0123456789abcdef" for char in meta["sha256"].lower())
                        for rel, meta in manifest.items()
                    ) if isinstance(manifest, dict) else False
                    required_members = {f"project/{rel}" for rel in required}
                    canonical = "dataset_kaggle/plant_disease_canonical_rebuild.zip"
                    if (manifest_schema_valid and set(required) <= listed and canonical in listed
                            and {"project/package_manifest.json", *required_members} <= names):
                        found.append(("zip", candidate))
            except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError, TypeError):
                continue
        if "package_manifest.json" in files:
            if all((current / name).is_file() for name in required):
                try:
                    manifest = json.loads((current / "package_manifest.json").read_text(encoding="utf-8"))
                    # Kaggle may expand the nested canonical ZIP in place. The
                    # package manifest must still identify all required source
                    # files and cache; later cells verify every listed digest.
                    listed = set(manifest) if isinstance(manifest, dict) else set()
                    manifest_schema_valid = bool(listed) and all(
                        isinstance(rel, str) and isinstance(meta, dict)
                        and isinstance(meta.get("size_bytes"), int) and meta["size_bytes"] >= 0
                        and isinstance(meta.get("sha256"), str) and len(meta["sha256"]) == 64
                        and all(char in "0123456789abcdef" for char in meta["sha256"].lower())
                        for rel, meta in manifest.items()
                    ) if isinstance(manifest, dict) else False
                    canonical_zip = "dataset_kaggle/plant_disease_canonical_rebuild.zip"
                    canonical_dir = current / "dataset_kaggle/plant_disease_canonical_rebuild"
                    has_canonical = canonical_zip in listed or (
                        canonical_dir.is_dir() and
                        {"manifest.csv", "dataset_contract.json", "quarantine_audit.json",
                         "near_duplicate_audit.json"} <= {p.name for p in canonical_dir.iterdir() if p.is_file()}
                    )
                    if manifest_schema_valid and set(required) <= listed and has_canonical:
                        found.append(("extracted", current))
                except (OSError, json.JSONDecodeError, TypeError):
                    pass
    unique = {}
    for kind, path in found:
        unique[(kind, path.resolve())] = (kind, path.resolve())
    return list(unique.values())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cells():
    def md(s):
        return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}

    def code(s):
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(True)}

    return [
        md("""# Plant Disease AI - Kaggle Preliminary CNN / MobileNetV2

This notebook runs a fail-closed preliminary experiment on **train and validation only**. The contract stays `REVIEW_REQUIRED`; the test split is not opened, the manifest is not changed, and preliminary results are not official results. Run cells from the top. The final cell keeps `RUN_PRELIMINARY_TRAINING = False` unless you explicitly enable it after all gates and both smoke tests pass.

Attach this package and the PlantVillage color dataset to the Kaggle notebook. The deep-scan cache is included, but is accepted only if its mount root and fingerprint match. Any mismatch stops execution; there is no fallback to a new full image scan/hash.
"""),
        code("""from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, time, zipfile

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working/sprint10_preliminary')
WORK.mkdir(parents=True, exist_ok=True)
EXPECTED_ZIP = 'sprint10_preliminary_training_package.zip'
EXPECTED_CANONICAL = 'plant_disease_canonical_rebuild.zip'
EXPECTED_CACHE = 'plantvillage_deep_scan_cache_rebuild.json'
EXPECTED_SOURCE_FP = 'c5d8cdd2890da9149961ac15f77a1d30f821f818f53b59f2cc949a5ebf37aac2'
EXPECTED_RETAINED_FP = 'd1bfb7d262d750f14381f5819a97b2a7cfd29c14c40f93c9016224b2e92c86b8'

mounts = sorted(p for p in INPUT.iterdir() if p.is_dir()) if INPUT.exists() else []
print('Kaggle input mounts:', [str(p) for p in mounts])
package_mounts=[]
for mount in mounts:
    for base, dirs, files in os.walk(mount):
        current=Path(base)
        depth=len(current.relative_to(mount).parts)
        dirs[:] = [d for d in dirs if depth < 8 and d.lower() != "color"]
        if EXPECTED_ZIP in files:
            candidate=current/EXPECTED_ZIP
            try:
                with zipfile.ZipFile(candidate) as z:
                    names=set(z.namelist())
                    if {'project/package_manifest.json','project/src/training/train.py'} <= names:
                        package_mounts.append(('zip',candidate))
            except (OSError,zipfile.BadZipFile): pass
        if 'package_manifest.json' in files:
            required=['src/training/train.py','configs/train_cnn.yaml','configs/train_mobilenetv2.yaml',
                      'scripts/audit_near_duplicates.py','scripts/preflight_kaggle_bundle.py',
                      'dataset_kaggle/plantvillage_deep_scan_cache_rebuild.json']
            if all((current/r).is_file() for r in required):
                try:
                    manifest=json.loads((current/'package_manifest.json').read_text(encoding='utf-8'))
                    if isinstance(manifest,dict) and manifest: package_mounts.append(('extracted',current))
                except (OSError,json.JSONDecodeError): pass
unique={(kind,path.resolve()):(kind,path.resolve()) for kind,path in package_mounts}
package_mounts=list(unique.values())
if len(package_mounts)!=1: raise RuntimeError(f'PACKAGE_MOUNT_REQUIRED: expected exactly one valid ZIP or extracted package root, found {package_mounts}')
PACKAGE_KIND, PACKAGE_PATH=package_mounts[0]
colors=[]
for mount in mounts:
    for base, dirs, files in os.walk(mount):
        path=Path(base)
        depth=len(path.relative_to(mount).parts)
        dirs[:] = [d for d in dirs if depth < 6]
        if path.name.lower()=='color' and sum((path/d).is_dir() for d in os.listdir(path))==38:
            colors.append(path); dirs[:]=[]
if len(colors)!=1: raise RuntimeError(f'PLANTVILLAGE_COLOR_MOUNT_REQUIRED: expected one valid color/ root with 38 class folders, found {colors}')
DATASET_ROOT=colors[0].resolve()
print('Selected color root:', DATASET_ROOT)
print('Selected package:', PACKAGE_KIND, PACKAGE_PATH)
"""),
        code("""# Reuse a Kaggle-extracted package directly; only extract when the mounted ZIP is the sole package form.
if PACKAGE_KIND=='zip':
    extract_root=WORK/'package_extract'
    if extract_root.exists(): raise RuntimeError(f'EXTRACTION_TARGET_ALREADY_EXISTS: {extract_root}')
    extract_root.mkdir()
    with zipfile.ZipFile(PACKAGE_PATH) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f'PACKAGE_ZIP_CRC_FAILED: {bad}')
        root=extract_root.resolve()
        for info in z.infolist():
            target=(extract_root/info.filename).resolve()
            if root not in target.parents and target!=root: raise RuntimeError(f'ZIP_PATH_TRAVERSAL: {info.filename}')
            if (info.external_attr >> 16) & 0o170000 == 0o120000: raise RuntimeError(f'ZIP_SYMLINK_REJECTED: {info.filename}')
        z.extractall(extract_root)
    PROJECT=extract_root/'project'
else:
    PROJECT=PACKAGE_PATH
if not (PROJECT/'src/training/train.py').is_file(): raise RuntimeError('PACKAGE_SOURCE_INCOMPLETE')
package_manifest=json.loads((PROJECT/'package_manifest.json').read_text(encoding='utf-8'))
for rel,meta in package_manifest.items():
    item=PROJECT/rel
    if not item.exists() and rel=='dataset_kaggle/plant_disease_canonical_rebuild.zip' and (PROJECT/'dataset_kaggle/plant_disease_canonical_rebuild').is_dir():
        continue  # Kaggle expanded this nested ZIP; the four extracted members are verified below against contract pins.
    if not item.is_file() or item.stat().st_size!=meta['size_bytes'] or hashlib.sha256(item.read_bytes()).hexdigest()!=meta['sha256']:
        raise RuntimeError(f'PACKAGE_SOURCE_CHECKSUM_MISMATCH: {rel}')
sys.path.insert(0,str(PROJECT))
from src.data.eda_scan import _cache_digest

canonical=PROJECT/'dataset_kaggle'/EXPECTED_CANONICAL
cache=PROJECT/'dataset_kaggle'/EXPECTED_CACHE
required={'manifest.csv','dataset_contract.json','quarantine_audit.json','near_duplicate_audit.json'}
if not cache.is_file(): raise RuntimeError('PACKAGE_MISSING_DEEP_CACHE')
extracted_canonical=PROJECT/'dataset_kaggle'/'plant_disease_canonical_rebuild'
if extracted_canonical.is_dir():
    bundle=extracted_canonical
    present={p.name for p in bundle.iterdir() if p.is_file()}
    if present!=required: raise RuntimeError(f'CANONICAL_EXTRACTED_MEMBERS_INVALID: {present}')
elif canonical.is_file():
    bundle=WORK/'canonical'
    bundle.mkdir(exist_ok=False)
    with zipfile.ZipFile(canonical) as z:
        if z.testzip(): raise RuntimeError('CANONICAL_ZIP_CRC_FAILED')
        if set(z.namelist())!=required: raise RuntimeError(f'CANONICAL_ZIP_MEMBERS_INVALID: {z.namelist()}')
        for member in z.namelist():
            target=(bundle/member).resolve()
            if bundle.resolve() not in target.parents: raise RuntimeError('CANONICAL_ZIP_PATH_TRAVERSAL')
        z.extractall(bundle)
else: raise RuntimeError('PACKAGE_MISSING_CANONICAL_BUNDLE')
contract=json.loads((bundle/'dataset_contract.json').read_text(encoding='utf-8-sig'))
if contract.get('release_status')!='REVIEW_REQUIRED': raise RuntimeError('RELEASE_STATUS_CHANGED_OR_UNEXPECTED')
if contract.get('dataset_fingerprint')!=EXPECTED_RETAINED_FP or contract.get('manifest_sample_count')!=54303: raise RuntimeError('CANONICAL_CONTRACT_FINGERPRINT_OR_COUNT_MISMATCH')
if contract.get('class_count')!=38 or len(contract.get('class_names',[]))!=38: raise RuntimeError('CANONICAL_CLASS_COUNT_MISMATCH')
for name,key in [('quarantine_audit.json','quarantine_audit_sha256'),('near_duplicate_audit.json','near_duplicate_audit_sha256')]:
    actual=hashlib.sha256((bundle/name).read_bytes()).hexdigest()
    if actual!=contract.get(key): raise RuntimeError(f'SIDECAR_SHA256_MISMATCH: {name}')
payload=json.loads(cache.read_text(encoding='utf-8'))
if payload.get('cache_schema_version')!=3 or payload.get('record_count')!=54305 or payload.get('dataset_fingerprint')!=EXPECTED_SOURCE_FP: raise RuntimeError('DEEP_CACHE_SCHEMA_COUNT_OR_FINGERPRINT_MISMATCH')
if payload.get('cache_source_id') is not None: raise RuntimeError('DEEP_CACHE_SOURCE_ID_CHANGED')
cache_digest=payload.get('cache_sha256'); cache_payload=dict(payload); cache_payload.pop('cache_sha256',None)
if _cache_digest(cache_payload)!=cache_digest: raise RuntimeError('DEEP_CACHE_INTERNAL_CHECKSUM_MISMATCH')
if Path(payload.get('dataset_root','')).resolve()!=DATASET_ROOT: raise RuntimeError(f'DEEP_CACHE_MOUNT_ROOT_MISMATCH: cache={payload.get("dataset_root")} actual={DATASET_ROOT}; do not bypass or rescan')
print('Bundle and cache structure/checksums PASS. Contract remains',contract['release_status'])
"""),
        code("""# Confirm all source images are present/readable by inventory metadata only (no full decode/hash here).
from PIL import Image
image_ext={'.jpg','.jpeg','.png','.bmp','.webp'}
class_dirs=sorted(p for p in DATASET_ROOT.iterdir() if p.is_dir())
if len(class_dirs)!=38: raise RuntimeError(f'CLASS_FOLDER_COUNT_MISMATCH: {len(class_dirs)}')
image_paths=[]
for cls in class_dirs:
    image_paths.extend(p for p in cls.iterdir() if p.is_file() and p.suffix.lower() in image_ext)
if len(image_paths)!=54305: raise RuntimeError(f'SOURCE_IMAGE_COUNT_MISMATCH: expected 54305, got {len(image_paths)}')
print('Image files:',len(image_paths),'classes:',len(class_dirs))
# Decode check is required by the user. Verify every file and fail closed on any error.
bad=[]
for i,p in enumerate(image_paths,1):
    try:
        with Image.open(p) as im: im.verify()
    except Exception as e: bad.append((str(p.relative_to(DATASET_ROOT)),str(e)))
    if i%5000==0: print(f'decode validation {i}/{len(image_paths)}')
if bad: raise RuntimeError(f'SOURCE_IMAGE_DECODE_FAILURES: {len(bad)}; examples={bad[:5]}')
print('All source images decode/verify successfully.')
"""),
        code("""# Recompute exhaustive uncertain pair audit strictly from cache; cache mismatch cannot fall back to image scan.
AUDIT=WORK/'all_uncertain.json'
cmd=[sys.executable,str(PROJECT/'scripts/audit_near_duplicates.py'),'--recompute-from-cache',
     '--dataset-root',str(DATASET_ROOT),'--cache',str(cache),'--expected-fingerprint',EXPECTED_SOURCE_FP,'--verify-cache-hashes',
     '--output',str(AUDIT),'--all-uncertain']
print('Running cache-backed exhaustive audit:', ' '.join(cmd), flush=True)
proc=subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True,timeout=900)
print(proc.stdout); print(proc.stderr)
if proc.returncode: raise RuntimeError(f'UNCERTAIN_AUDIT_FAILED exit={proc.returncode}; no training allowed')
audit=json.loads(AUDIT.read_text(encoding='utf-8'))
if audit.get('cache_status')!='hit' or not audit.get('recomputed_from_cache') or not audit.get('uncertain_pairs_complete') or not audit.get('source_samples_exhaustive'): raise RuntimeError('AUDIT_NOT_EXHAUSTIVE_CACHE_VERIFIED')
if audit.get('dataset_fingerprint')!=EXPECTED_SOURCE_FP: raise RuntimeError('AUDIT_SOURCE_FINGERPRINT_MISMATCH')
strata=audit.get('included_records_by_category',{})
samples=audit.get('samples',{})
if strata.get('uncertain_same_label')!=1477 or strata.get('uncertain_cross_label')!=103 or len(samples.get('uncertain_same_label',[]))!=1477 or len(samples.get('uncertain_cross_label',[]))!=103: raise RuntimeError(f'UNCERTAIN_COUNTS_MISMATCH: {strata}')
print('Exhaustive uncertain counts PASS:',strata)
"""),
        code("""# Canonical bundle preflight against actual dataset; integrity PASS does not release REVIEW_REQUIRED.
cmd=[sys.executable,str(PROJECT/'scripts/preflight_kaggle_bundle.py'),'--bundle',str(bundle),'--dataset-root',str(DATASET_ROOT),'--expected-classes','38']
proc=subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True,timeout=900)
print(proc.stdout); print(proc.stderr)
if proc.returncode: raise RuntimeError(f'CANONICAL_PREFLIGHT_FAILED exit={proc.returncode}')
from src.training.train import _read_verified_manifest, _filter_preliminary_uncertain
manifest=bundle/'manifest.csv'
verified=_read_verified_manifest(manifest,DATASET_ROOT,allow_review_required=True)
filtered, audit_info=_filter_preliminary_uncertain(verified,bundle/'dataset_contract.json',DATASET_ROOT,AUDIT)
if audit_info.get('uncertain_pairs_total')!=1580 or audit_info.get('uncertain_same_label_pairs')!=1477 or audit_info.get('uncertain_cross_label_pairs')!=103: raise RuntimeError(f'FILTERED_AUDIT_COUNTS_INVALID: {audit_info}')
for split in ('train','validation'):
    if {r['label'] for r in filtered if r['split']==split}!=set(verified['class_names']): raise RuntimeError(f'CLASS_LOST_AFTER_FILTER: {split}')
print('All gates PASS; endpoint-filtered train/validation rows:',len(filtered),'audit:',audit_info)
print('Test split remains unopened and unused.')
"""),
        code("""# GPU and MobileNetV2 weight preflight. No CPU fallback.
import tensorflow as tf
gpus=tf.config.list_physical_devices('GPU')
print('TensorFlow',tf.__version__,'GPUs',gpus)
if not gpus: raise RuntimeError('GPU_NOT_VISIBLE_TO_TENSORFLOW: enable Kaggle GPU accelerator')
for gpu in gpus:
    try: tf.config.experimental.set_memory_growth(gpu,True)
    except RuntimeError: pass
from src.training.train import _cached_mobilenet_weights
if not _cached_mobilenet_weights(): raise RuntimeError('MOBILENET_IMAGENET_WEIGHTS_NOT_CACHED: enable Kaggle Internet and explicitly allow download, or attach/cache official weights; stopped before smoke')
print('GPU and cached MobileNetV2 ImageNet weights PASS')
"""),
        code("""# Smoke tests: one train/validation batch, one epoch each. Streams logs, timeout 30 minutes/model.
RUNS=WORK/'runs'; RUNS.mkdir(exist_ok=True)
def run_streaming(args, timeout=1800):
    print('START', ' '.join(args), flush=True); start=time.time()
    p=subprocess.Popen(args,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        while True:
            line=p.stdout.readline()
            if line: print(line,end='',flush=True)
            elif p.poll() is not None: break
            if time.time()-start>timeout: p.kill(); raise TimeoutError(f'TIMEOUT after {timeout}s: {args}')
        if p.returncode: raise RuntimeError(f'COMMAND_FAILED exit={p.returncode}: {args}')
    finally:
        if p.poll() is None: p.kill()
    print('FINISHED seconds=',round(time.time()-start,1),flush=True)

def smoke(model,batch):
    run_id=f'{model}-prelim-smoke'
    run_streaming([sys.executable,'-u','-m','src.training.train','--model',model,'--config',str(PROJECT/'configs'/('train_cnn.yaml' if model=='cnn' else 'train_mobilenetv2.yaml')),'--dataset-root',str(DATASET_ROOT),'--manifest',str(manifest),'--output-dir',str(RUNS),'--run-id',run_id,'--seed','42','--device','gpu','--preliminary-experiment','--uncertain-audit',str(AUDIT),'--preliminary-smoke','--batch-size',str(batch)])
    status=json.loads((RUNS/run_id/'config.json').read_text())
    if status.get('status')!='SMOKE_COMPLETED': raise RuntimeError(f'{model} smoke status invalid: {status}')
smoke('cnn',32)
smoke('mobilenetv2',16)
print('Both model smoke tests PASS; smoke creates no reported metrics.')
"""),
        md("""## Preliminary run (optional, explicit)

Only set the next flag to `True` after every previous cell and both smoke tests pass. These runs use **5 epochs**, exclude all uncertain endpoints, report train/validation only, and leave the contract `REVIEW_REQUIRED`. They do not evaluate or access the test split.
"""),
        code("""RUN_PRELIMINARY_TRAINING = False  # Change manually to True only after reviewing all gates above.
if RUN_PRELIMINARY_TRAINING:
    for model,batch in [('cnn',32),('mobilenetv2',16)]:
        run_streaming([sys.executable,'-u','-m','src.training.train','--model',model,'--config',str(PROJECT/'configs'/('train_cnn.yaml' if model=='cnn' else 'train_mobilenetv2.yaml')),'--dataset-root',str(DATASET_ROOT),'--manifest',str(manifest),'--output-dir',str(RUNS),'--run-id',f'{model}-prelim-5ep','--seed','42','--device','gpu','--preliminary-experiment','--uncertain-audit',str(AUDIT),'--epochs','5','--batch-size',str(batch)])
    print('Preliminary runs complete only if both commands exited 0. Preserve raw outputs; do not label as official test results.')
else:
    print('Training NOT RUN. Set RUN_PRELIMINARY_TRAINING=True explicitly after gates and smoke tests pass.')
"""),
    ]


def build_notebook():
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    doc={"cells":cells(),"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10+"}},"nbformat":4,"nbformat_minor":5}
    NOTEBOOK.write_text(json.dumps(doc,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")


def build_package():
    if PACKAGE.exists(): raise FileExistsError(f"Refusing to overwrite package: {PACKAGE}")
    with zipfile.ZipFile(CANONICAL_ZIP) as z:
        if z.testzip(): raise ValueError("Canonical ZIP CRC failure")
        names=set(z.namelist())
        required={"manifest.csv","dataset_contract.json","quarantine_audit.json","near_duplicate_audit.json"}
        if names!=required: raise ValueError(f"Canonical ZIP contents differ: {names}")
        with __import__('tempfile').TemporaryDirectory() as temp:
            z.extractall(temp)
            contract=json.loads((Path(temp)/"dataset_contract.json").read_text(encoding="utf-8-sig"))
            if contract.get("release_status")!="REVIEW_REQUIRED" or contract.get("manifest_sample_count")!=54303 or contract.get("class_count")!=38:
                raise ValueError("Canonical contract status/count/class validation failed")
            for name,key in (("quarantine_audit.json","quarantine_audit_sha256"),("near_duplicate_audit.json","near_duplicate_audit_sha256")):
                if sha256(Path(temp)/name)!=contract.get(key): raise ValueError(f"Canonical sidecar checksum mismatch: {name}")
    payload=json.loads(CACHE.read_text(encoding="utf-8"))
    from src.data.eda_scan import _cache_digest
    cache_digest=payload.get("cache_sha256")
    cache_payload=dict(payload); cache_payload.pop("cache_sha256",None)
    if payload.get("cache_schema_version")!=3 or payload.get("record_count")!=54305 or payload.get("dataset_fingerprint")!="c5d8cdd2890da9149961ac15f77a1d30f821f818f53b59f2cc949a5ebf37aac2" or _cache_digest(cache_payload)!=cache_digest:
        raise ValueError("Deep scan cache schema/count/fingerprint/internal digest validation failed")
    source_files=[Path("src/__init__.py"),Path("src/data/__init__.py"),Path("src/data/contract.py"),Path("src/data/eda_scan.py"),Path("src/data/manifest.py"),Path("src/data/preprocessing.py"),Path("src/data/dataset_loader.py"),Path("src/models/__init__.py"),Path("src/models/cnn.py"),Path("src/models/mobilenetv2.py"),Path("src/training/__init__.py"),Path("src/training/train.py"),Path("src/training/experiment_tracking.py"),Path("scripts/audit_near_duplicates.py"),Path("scripts/preflight_kaggle_bundle.py"),Path("scripts/build_dataset_manifest.py"),Path("scripts/validate_dataset.py"),Path("configs/train_cnn.yaml"),Path("configs/train_mobilenetv2.yaml")]
    missing=[str(p) for p in source_files if not (ROOT/p).is_file()]
    if missing: raise FileNotFoundError("Package source incomplete: "+", ".join(missing))
    if not NOTEBOOK.is_file(): build_notebook()
    files=source_files+[Path("scripts/build_sprint10_kaggle_package.py"),Path("notebooks/05_kaggle_preliminary_training.ipynb"),Path("docs/KAGGLE_PRELIMINARY_EXPERIMENT.md"),Path("docs/KAGGLE_SPRINT10_PACKAGE_GUIDE.md"),Path("dataset_kaggle/plant_disease_canonical_rebuild.zip"),Path("dataset_kaggle/plantvillage_deep_scan_cache_rebuild.json")]
    manifest={str(p).replace("\\","/"): {"size_bytes":(ROOT/p).stat().st_size,"sha256":sha256(ROOT/p)} for p in files}
    PACKAGE.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(PACKAGE,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files: z.write(ROOT/p,"project/"+str(p).replace("\\","/"))
        z.writestr("project/package_manifest.json",json.dumps(manifest,indent=2)+"\n")
    print("Notebook:",NOTEBOOK)
    print("Package:",PACKAGE,"bytes:",PACKAGE.stat().st_size,"sha256:",sha256(PACKAGE))
    print("Canonical ZIP:",CANONICAL_ZIP.stat().st_size,"sha256:",sha256(CANONICAL_ZIP))
    print("Deep cache:",CACHE.stat().st_size,"sha256:",sha256(CACHE))


if __name__=="__main__":
    # Preserve a reviewed notebook with local hotfixes; only scaffold it when absent.
    if not NOTEBOOK.is_file():
        build_notebook()
    build_package()
