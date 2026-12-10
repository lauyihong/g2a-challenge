"""Invoke archived trainers with portable imports and explicit input paths."""
import json
import os
from pathlib import Path
import subprocess
import sys

from .assets import backend, sha


def train(root, task, data, out, extra, dry_run=False):
    tree = root / "tree"
    data, out = Path(data).resolve(), Path(out).resolve()
    if out.is_relative_to(data) or out.is_relative_to(tree):
        raise ValueError("Write training outputs to a new run directory outside tree/ and the data directory")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty; archived trainers do not resume")
    bundle = tree / backend(root, task)["bundle"]
    if task == "t123":
        script = tree / "rax_am_20261029/t123/train/train_am.py"
        args = [str(data), str(out)]
        needed = [data / f"train_{v['id']}.npz"
                  for v in json.loads((tree / "deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json").read_text())["variants"]]
        needed += sorted(data.glob("train_*.json"))
    elif task.startswith("t4"):
        script = tree / "rax_am_20261029/t4/code/train_t4am.py"
        args, needed = [str(data), str(out)], [data / "train.npz"]
    else:
        script = tree / "rax_am_20261029/t5/tools/train_t5.py"
        variant = f"task{task[1:]}_tower_insertion_{task[-1]}"
        args = [variant, str(data), str(out)]
        needed = [data / f"data_{variant}_{split}.npz" for split in ("train", "validation")]
        needed.append(data / f"data_{variant}_meta.json")
    cmd = [sys.executable, "-B", str(script), *args, *extra]
    print(json.dumps(dict(command=cmd, required_inputs=[str(p) for p in needed],
                          note="T5 archived trainer requires CUDA; output is a candidate, not an evaluated policy."), indent=2), flush=True)
    if dry_run:
        return
    for p in needed:
        if not p.is_file():
            raise ValueError(f"Missing prepared data: {p}; see docs/TRAINING.md")
    env = dict(os.environ, PYTHONPATH=str(bundle), PYTHONDONTWRITEBYTECODE="1")
    out.mkdir(parents=True, exist_ok=True)
    provenance = dict(task=task, trainer_sha256=sha(script), input_sha256={p.name: sha(p) for p in needed},
                      command=cmd, status="RUNNING", evaluation="NOT_RUN")
    record = out / "release_training.json"
    record.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    result = subprocess.run(cmd, env=env, check=False)
    provenance["status"] = "COMPLETED" if result.returncode == 0 else "FAILED"
    provenance["returncode"] = result.returncode
    provenance["output_sha256"] = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*.npz")}
    record.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Trainer failed ({result.returncode}); see {record}")
