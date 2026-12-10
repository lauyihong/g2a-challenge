"""Pinned, selective downloads. No model hub login or GPU required."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

HF_REPO = "Sakai-model/tower-challenge-sakai-checkpoints"
HF_REVISION = "dd3276f17e314fc9e2fc6d1c0360a65746ce09e4"
TASKS = ("t123", "t4-2", "t4-3", "t5-2", "t5-3")


def repository(value=None):
    root = Path(value or os.environ.get("RAX_AM_REPO", Path(__file__).resolve().parents[2])).resolve()
    if not (root / "SUBMISSIONS.json").is_file() or not (root / "tree").is_dir():
        raise ValueError("Source checkout required: install with pip install -e . or pass --repo PATH")
    return root


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def under(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f"Path escapes artifact root: {relative}")
    return target


def backend(root, task):
    return json.loads((root / "SUBMISSIONS.json").read_text())["submissions"][0]["backends"][TASKS.index(task)]


def weights(root, task):
    prefix = backend(root, task)["bundle"] + "/"
    with (root / "tools/FILES_SHA256.tsv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["location"] == "hf" and r["path"].startswith(prefix)]
    if not rows:
        raise ValueError(f"No pinned weights for {task}")
    return rows


def download(url, dest, digest, size):
    """Verify before replacement; leave an existing file intact on failure."""
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size == size and sha(dest) == digest:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + ".", suffix=".part", delete=False) as out:
            temporary = Path(out.name)
            h, count = hashlib.sha256(), 0
            with urlopen(url, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > size:
                        raise ValueError("Download exceeds pinned size")
                    h.update(chunk)
                    out.write(chunk)
        if count != size or h.hexdigest() != digest:
            raise ValueError(f"Size/SHA256 mismatch: {dest.name}")
        os.replace(temporary, dest)
        return "downloaded"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fetch(root, task):
    rows = weights(root, task)
    print(f"{task}: {sum(int(r['bytes']) for r in rows) / 1e6:.1f} MB, revision {HF_REVISION}", flush=True)
    for r in rows:
        dest = under(root / "tree", r["path"])
        status = download(f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{r['path']}",
                          dest, r["sha256"], int(r["bytes"]))
        print(f"{status}: {r['path']}", flush=True)
    verify(root, task)


def load_module(name, path):
    import sys
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify(root, task):
    mod = load_module("rax_archive_verifier", root / "tools/verify_package.py")
    report = []
    identity = mod.verify_backend(mod.Roots([str(root / "tree")]), backend(root, task), report)
    if not identity:
        raise ValueError("\n".join(report) + f"\nRun: rax-am fetch --task {task}")
    print(f"VERIFIED {task} {identity}", flush=True)
    return identity
