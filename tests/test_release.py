import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rax_am.assets import download, repository, sha, under
from rax_am.training import train


def test_download_atomic_verification_and_repair(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(b"released checkpoint")
    digest = sha(source)
    destination.write_bytes(b"old bytes")
    with pytest.raises(ValueError, match="mismatch"):
        download(source.as_uri(), destination, "0" * 64, source.stat().st_size)
    assert destination.read_bytes() == b"old bytes"
    assert not list(tmp_path.glob("*.part"))
    assert download(source.as_uri(), destination, digest, source.stat().st_size) == "downloaded"
    source.unlink()
    assert download(source.as_uri(), destination, digest, destination.stat().st_size) == "cached"


def test_download_rejects_oversize(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"too large")
    with pytest.raises(ValueError, match="exceeds"):
        download(source.as_uri(), tmp_path / "dest", sha(source), 1)
    assert not (tmp_path / "dest").exists()
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("path", ["../escape", "a/../../escape"])
def test_path_escape_rejected(tmp_path, path):
    with pytest.raises(ValueError, match="escapes"):
        under(tmp_path, path)


def test_training_preserves_existing_run(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    evidence = out / "keep.json"
    evidence.write_text("original")
    with pytest.raises(ValueError, match="empty"):
        train(repository(), "t4-2", tmp_path / "data", out, [], False)
    assert evidence.read_text() == "original"


def test_all_training_routes_dry_run(tmp_path):
    for task in ("t123", "t4-2", "t4-3", "t5-2", "t5-3"):
        result = subprocess.run([sys.executable, "-m", "rax_am", "train", "--task", task,
                                 "--data", str(tmp_path / "missing"), "--out", str(tmp_path / task),
                                 "--dry-run", "--", "--steps", "4"], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        route = json.loads(result.stdout)
        assert Path(route["command"][2]).is_file()
        assert not (tmp_path / task).exists()


def test_t4_cpu_train_exports_loadable_models(tmp_path):
    """Synthetic software fixture only; never a TOWER training/result claim."""
    pytest.importorskip("torch")
    data, out = tmp_path / "data", tmp_path / "run"
    data.mkdir()
    rng, n = np.random.default_rng(7), 64
    q = rng.normal(0, .01, (n, 16)).astype(np.float32)
    np.savez(data / "train.npz", cmd=q + .001, qin=q, skill=np.ones(n, np.int64),
             k=np.zeros(n, np.int64), progress=np.arange(n), offset=np.zeros((n, 3)),
             bound=np.ones(n, np.int64), next=np.full(n, 2, np.int64),
             ep_end=np.full(n, n, np.int64), sample=np.ones(n, bool), aug=np.zeros(n, np.int64))
    # These deliberately invalid files prove that this trainer does not consume held-out arrays.
    (data / "validation.npz").write_bytes(b"DO NOT LOAD")
    (data / "test.npz").write_bytes(b"DO NOT LOAD")
    result = subprocess.run([sys.executable, "-m", "rax_am", "train", "--task", "t4-2",
                             "--data", str(data), "--out", str(out), "--", "--device", "cpu",
                             "--steps", "4", "--sel-steps", "4", "--batch", "8", "--hidden", "16", "--layers", "1"],
                            capture_output=True, text=True, timeout=120,
                            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads((out / "release_training.json").read_text())
    assert record["status"] == "COMPLETED"
    assert record["input_sha256"] == {"train.npz": sha(data / "train.npz")}
    from rax_am.assets import load_module
    feats = load_module("release_test_features", repository() / "tree/rax_am_20261029/t4/code/t4am_feat.py")
    for name, dim in (("executor", 256), ("selector", 23)):
        model = feats.NumpyMLP(out / f"{name}.npz")
        result = model(np.zeros((1, feats.D_IN)))
        assert result.shape == (1, dim) and np.isfinite(result).all()
        assert record["output_sha256"][f"{name}.npz"] == sha(out / f"{name}.npz")
