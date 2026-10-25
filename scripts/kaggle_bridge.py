"""Safe project-local wrapper around Kaggle's official notebook CLI."""
from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_ROOT = ROOT / "artifacts" / "kaggle_bridge"
NOTEBOOKS = {
    "eda": ROOT / "notebooks" / "01_dataset_eda.ipynb",
    "preprocessing": ROOT / "notebooks" / "02_preprocessing.ipynb",
}
MAX_NOTEBOOK_BYTES = 20 * 1024 * 1024


def credential_present():
    if os.environ.get("KAGGLE_API_TOKEN") or (
        os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    ):
        return True
    return any(
        p.is_file()
        for p in (
            Path.home() / ".kaggle" / "kaggle.json",
            Path.home() / ".kaggle" / "access_token",
            Path.home() / ".kaggle" / "credentials.json",
        )
    )


def run_cli(args, *, check=False):
    executable = shutil.which("kaggle")
    if not executable:
        raise RuntimeError("Kaggle CLI not found on PATH. See docs/KAGGLE_BRIDGE.md.")
    completed = subprocess.run([executable, *args], cwd=ROOT, text=True, capture_output=True)
    output = (completed.stdout or "") + (completed.stderr or "")
    if output:
        print(output, end="" if output.endswith("\n") else "\n")
    if check and completed.returncode:
        raise RuntimeError(f"Kaggle CLI exited with code {completed.returncode}")
    return completed.returncode


def query_cli(args):
    """Run a read-only Kaggle query and return its captured output."""
    executable = shutil.which("kaggle")
    if not executable:
        raise RuntimeError("Kaggle CLI not found on PATH. See docs/KAGGLE_BRIDGE.md.")
    completed = subprocess.run([executable, *args], cwd=ROOT, text=True, capture_output=True)
    return completed.returncode, completed.stdout, completed.stderr


def notebook_slug(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return re.sub(r"-+", "-", slug)


def inspect_remote(owner, title):
    """Resolve a kernel by exact title through read-only Kaggle listing."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner or ""):
        raise ValueError("Kaggle owner must contain only letters, digits, underscore or hyphen")
    code, stdout, stderr = query_cli([
        "kernels", "list", "--user", owner, "--search", title, "--format", "json"
    ])
    if code:
        raise RuntimeError(f"Kaggle read-only kernel search failed (exit {code}): {(stderr or stdout).strip()}")
    try:
        rows = json.loads(stdout or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError("Kaggle kernel search returned invalid JSON") from exc
    matches = [row for row in rows if str(row.get("title", "")).casefold() == title.casefold()
               and str(row.get("ref", "")).split("/", 1)[0].casefold() == owner.casefold()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one exact-title kernel for {owner!r}; found {len(matches)}. "
                           "Review Kaggle Notebook URL/title manually; no remote change was attempted.")
    row = matches[0]
    ref = row.get("ref")
    if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref):
        raise RuntimeError("Kaggle returned a malformed kernel reference")
    print(f"Verified exact-title remote match: {ref}")
    print(f"Title: {row.get('title')}; lastRunTime: {row.get('lastRunTime', 'unknown')}")
    status_code, status_out, status_err = query_cli(["kernels", "status", ref])
    status_text = (status_out or status_err).strip()
    print("Remote status:", status_text or f"unavailable (exit {status_code})")
    print("Read-only inspection only; no pull, upload, update, or execution requested.")
    return 0 if status_code == 0 else status_code


def prepare(notebook, owner, slug, *, title=None, dataset=None, private=True):
    if notebook not in NOTEBOOKS:
        raise ValueError(f"Unknown notebook {notebook!r}; choose from {sorted(NOTEBOOKS)}")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", value or "") for value in (owner, slug)):
        raise ValueError("owner and slug must contain only letters, digits, underscore or hyphen")
    source = NOTEBOOKS[notebook]
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.stat().st_size > MAX_NOTEBOOK_BYTES:
        raise ValueError("Notebook exceeds the safe 20 MiB bridge limit")
    destination = BRIDGE_ROOT / slug
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing bridge folder: {destination}")
    destination.mkdir(parents=True)
    shutil.copy2(source, destination / source.name)
    metadata = {
        "id": f"{owner}/{slug}",
        "title": title or f"Plant Disease AI - {notebook.title()}",
        "code_file": source.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": bool(private),
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": [dataset] if dataset else [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Prepared {destination} ({source.stat().st_size:,} notebook bytes); no dataset copied.")
    return destination


def validate_package(folder):
    folder = folder.resolve()
    metadata_path = folder / "kernel-metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    code_name = metadata.get("code_file")
    if not isinstance(code_name, str) or Path(code_name).name != code_name:
        raise ValueError("kernel-metadata.json code_file must be a filename in the package root")
    notebook = folder / code_name
    if not notebook.is_file():
        raise FileNotFoundError(f"Missing notebook: {notebook}")
    notebook_json = json.loads(notebook.read_text(encoding="utf-8"))
    if notebook_json.get("nbformat", 0) < 4 or not isinstance(notebook_json.get("cells"), list):
        raise ValueError("Package code_file is not a valid nbformat 4 notebook")
    for index, cell in enumerate(notebook_json["cells"]):
        if cell.get("cell_type") == "code":
            compile("".join(cell.get("source", [])), f"{notebook}:{index}", "exec")
    actual_files = {p.name for p in folder.iterdir() if p.is_file()}
    expected_files = {"kernel-metadata.json", code_name}
    if actual_files != expected_files or any(p.is_dir() for p in folder.iterdir()):
        raise ValueError("Bridge package may contain only the notebook and kernel-metadata.json; data files are prohibited")
    total_size = sum((folder / name).stat().st_size for name in expected_files)
    if total_size > MAX_NOTEBOOK_BYTES:
        raise ValueError("Package exceeds safe 20 MiB limit")
    if not isinstance(metadata.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", metadata["id"]):
        raise ValueError("Metadata id must be Kaggle owner/slug")
    title = metadata.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Metadata title must be a non-empty string")
    if notebook_slug(title) != metadata["id"].split("/", 1)[1].lower():
        raise ValueError("Metadata title does not resolve to the slug in id. Confirm the exact Kaggle notebook URL/slug; "
                         "Kaggle may reject an inconsistent title/id pair with HTTP 409.")
    for key in ("language", "kernel_type", "is_private", "enable_gpu", "enable_internet",
                "dataset_sources", "competition_sources", "kernel_sources"):
        if key not in metadata:
            raise ValueError(f"Metadata is missing required field {key!r}")
    if metadata["enable_gpu"] is not False:
        raise ValueError("Bridge EDA packages must keep GPU disabled")
    return folder, metadata, notebook, total_size


def doctor():
    executable = shutil.which("kaggle")
    print("Workspace:", ROOT)
    print("Kaggle CLI:", executable or "NOT FOUND")
    if executable:
        run_cli(["--version"])
    print("Credential material:", "detected (contents not read)" if credential_present() else "not detected")
    for name, path in NOTEBOOKS.items():
        print(f"Notebook {name}:", "OK" if path.is_file() else "MISSING")
    return 0 if executable and credential_present() else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kaggle notebook bridge; datasets are never copied")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("prepare")
    p.add_argument("--notebook", choices=NOTEBOOKS, required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--title")
    p.add_argument("--dataset", help="Kaggle dataset ref owner/slug; reference only")
    p.add_argument("--public", action="store_true")
    p = sub.add_parser("dry-run")
    p.add_argument("--folder", type=Path, required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--owner", required=True)
    p.add_argument("--title", required=True, help="Exact display title; slug is resolved from Kaggle results")
    p = sub.add_parser("push")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--confirm-upload", action="store_true")
    p.add_argument("--run", action="store_true", help="Run remotely; default saves with --no-run")
    for command in ("status", "logs", "download"):
        p = sub.add_parser(command)
        p.add_argument("kernel")
        if command == "download":
            p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return doctor()
        if args.command == "prepare":
            prepare(args.notebook, args.owner, args.slug, title=args.title,
                    dataset=args.dataset, private=not args.public)
            return 0
        if args.command == "dry-run":
            folder, metadata, notebook, total_size = validate_package(args.folder)
            print(f"Would upload {metadata.get('id')} ({total_size:,} total bytes).")
            print("No dataset files are included. Push will use --no-run unless --run is specified.")
            return 0
        if args.command == "inspect":
            return inspect_remote(args.owner, args.title)
        if args.command == "push":
            if not args.confirm_upload:
                raise ValueError("Upload requires --confirm-upload after reviewing dry-run.")
            folder, _, _, _ = validate_package(args.folder)
            command = ["kernels", "push", "-p", str(folder)]
            if not args.run:
                command.append("--no-run")
            return run_cli(command, check=True)
        if args.command == "status":
            return run_cli(["kernels", "status", args.kernel])
        if args.command == "logs":
            return run_cli(["kernels", "logs", args.kernel])
        if args.command == "download":
            output = args.output.resolve()
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise FileExistsError(f"Refusing to download over non-empty path: {output}")
            output.mkdir(parents=True, exist_ok=True)
            return run_cli(["kernels", "output", args.kernel, "-p", str(output)])
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
