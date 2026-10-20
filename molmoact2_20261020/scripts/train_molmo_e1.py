#!/usr/bin/env python
"""Launcher for the MolmoAct2 E1-recipe fine-tune: lerobot 0.6.1 `lerobot_train` plus versioned extensions.

Usage: train_molmo_e1.py --ext-config <json> -- <lerobot-train arguments>

The extensions (tower_molmo_ext.py) are applied by replacing two module-level names in
lerobot.scripts.lerobot_train before train() runs; the installed lerobot files are not modified:
- make_train_eval_datasets: after the stock call, (a) action q01/q99 := train min/max in memory,
  (b) camera-aware E1 augmentation on the train dataset, (c) cfg.policy.drop_n_last_frames (E1 window set);
- EpisodeAwareSampler: records the sampler length and the drop setting;
- update_policy: StepMonitor (per-step JSONL, precision/dtype assertions, bit-unchanged probes, smoke stop).
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _guard_env() -> None:
    need = {
        "CUDA_VISIBLE_DEVICES": "4",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "ACCELERATE_MIXED_PRECISION": "bf16",
        "HF_HUB_OFFLINE": "1",
    }
    bad = {k: os.environ.get(k) for k, v in need.items() if os.environ.get(k) != v}
    if bad:
        raise SystemExit(f"refusing to start, environment not as required: {bad}")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        if os.environ.get(k):
            raise SystemExit(f"refusing to start: proxy variable {k} is set")


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv or argv[0] != "--ext-config":
        raise SystemExit(__doc__)
    sep = argv.index("--")
    ext_cfg_path = argv[1]
    lerobot_args = argv[sep + 1 :]
    _guard_env()
    X = json.loads(open(ext_cfg_path).read())

    import torch

    if torch.cuda.device_count() != 1:
        raise SystemExit(f"expected exactly one visible GPU, got {torch.cuda.device_count()}")

    import tower_molmo_ext as ext
    import lerobot.scripts.lerobot_train as LT

    monitor = ext.StepMonitor(X["monitor"])
    monitor.event(
        "launch",
        {
            "ext_config": X,
            "ext_config_path": ext_cfg_path,
            "lerobot_args": lerobot_args,
            "pid": os.getpid(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
    )

    orig_make = LT.make_train_eval_datasets

    def make_train_eval_datasets(cfg):
        train_ds, eval_ds = orig_make(cfg)
        if eval_ds is not None:
            raise RuntimeError("eval_split must be 0 for this run (validation is a separate dataset)")
        info = {"num_frames": int(train_ds.num_frames), "num_episodes": int(train_ds.num_episodes)}
        if X["action_stats"] == "minmax":
            info["action_stats"] = ext.widen_action_stats_to_minmax(train_ds)
        elif X["action_stats"] != "frozen_q01_q99":
            raise RuntimeError(f"unknown action_stats rule {X['action_stats']!r}")
        a = X["aug"]
        if a.get("enable"):
            aug = ext.TowerE1Augment(
                non_wrist_keys=a["non_wrist_keys"], all_keys=a["all_keys"], crop_frac=a["crop_frac"],
                rotate_deg=a["rotate_deg"], jitter_p=a["jitter_p"], brightness=a["brightness"],
                contrast=a["contrast"], hue=a["hue"],
            )
            info["aug"] = ext.install_aug(train_ds, aug)
        cfg.policy.drop_n_last_frames = int(X["drop_n_last_frames"])
        info["drop_n_last_frames"] = cfg.policy.drop_n_last_frames
        st = train_ds.meta.stats
        info["stats_in_use"] = {
            k: {q: ext._as_np(st[k][q]).astype(float).tolist() for q in ("q01", "q99")} for k in ("observation.state", "action")
        }
        monitor.event("dataset", info)
        return train_ds, eval_ds

    LT.make_train_eval_datasets = make_train_eval_datasets

    OrigSampler = LT.EpisodeAwareSampler

    class RecordingSampler(OrigSampler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            payload = {"len": len(self), "drop_n_last_frames": kwargs.get("drop_n_last_frames"), "shuffle": kwargs.get("shuffle"), "seed": kwargs.get("seed")}
            exp = X.get("expected_sampler_len")
            monitor.event("sampler", payload)
            if exp is not None and len(self) != int(exp):
                raise RuntimeError(f"sampler length {len(self)} != expected {exp}")

    LT.EpisodeAwareSampler = RecordingSampler
    LT.update_policy = monitor.wrap(LT.update_policy)

    sys.argv = [sys.argv[0]] + lerobot_args
    t0 = time.time()
    try:
        LT.main()
    except ext.SmokeDone:
        monitor.event("smoke_done", {"calls": monitor.calls, "wall_s": time.time() - t0})
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    monitor.event("train_done", {"calls": monitor.calls, "wall_s": time.time() - t0})


if __name__ == "__main__":
    main()
