"""Write the launch manifest (hashes and settings) for a MolmoAct2 E1-recipe run. Reads files only.

Usage: make_run_manifest.py <run_name> <unit> <out.json> [extra_json]
"""

import hashlib
import json
import os
import sys
import time

W = "/nvme4/tower-challenge-training/molmoact2_20261020"
SP = f"{W}/venv/lib/python3.12/site-packages/lerobot"
run, unit, out = sys.argv[1:4]
extra = json.loads(open(sys.argv[4]).read()) if len(sys.argv) > 4 else {}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


files = {
    "scripts": [f"{W}/scripts/{n}" for n in ("train_molmo_e1.py", "tower_molmo_ext.py", "run_molmo_e1.sh", "env.sh", "test_tower_aug.py",
                                             "ref_augmax_colorjitter.py", "analyze_ckpt_cpu.py", "make_run_manifest.py", "convert_task32_lerobot.py")],
    "run_inputs": [f"{W}/logs/{run}.ext_config.json", f"{W}/logs/{run}.cmdline.txt"],
    "dataset": [f"{W}/data/task32_e1.manifest.json", f"{W}/data/task32_e1/meta/stats.json", f"{W}/data/task32_e1/meta/info.json"],
    "env": [f"{W}/requirements.lock.txt", f"{W}/weights_manifest.tsv"],
    "lerobot_installed": [f"{SP}/{n}" for n in (
        "scripts/lerobot_train.py", "policies/molmoact2/configuration_molmoact2.py", "policies/molmoact2/modeling_molmoact2.py",
        "policies/molmoact2/processor_molmoact2.py", "policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py",
        "datasets/dataset_reader.py", "datasets/sampler.py", "datasets/factory.py", "optim/schedulers.py", "optim/optimizers.py",
        "processor/normalize_processor.py", "configs/train.py")],
    "tests": [f"{W}/logs/test_tower_aug.json", f"{W}/logs/augmax_ref.npz"],
}
hashes = {grp: {p: sha(p) for p in ps if os.path.exists(p)} for grp, ps in files.items()}
missing = [p for ps in files.values() for p in ps if not os.path.exists(p)]
dm = json.load(open(f"{W}/data/task32_e1.manifest.json"))
manifest = {
    "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "run": run,
    "systemd_unit": unit,
    "run_dir": f"{W}/runs/{run}",
    "logs": {"stdout_stderr": f"{W}/logs/{run}.log", "steps_jsonl": f"{W}/logs/{run}.steps.jsonl"},
    "ext_config": json.load(open(f"{W}/logs/{run}.ext_config.json")),
    "cmdline": open(f"{W}/logs/{run}.cmdline.txt").read().strip(),
    "dataset_identity": dm.get("identity") or dm.get("dataset_identity"),
    "hashes_sha256": hashes,
    "missing": missing,
    **extra,
}
json.dump(manifest, open(out, "w"), indent=1)
print("wrote", out, "missing", missing)
