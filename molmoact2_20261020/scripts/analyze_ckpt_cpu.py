"""CPU-only analysis of a lerobot MolmoAct2 training checkpoint (no GPU). Two parts:

A. Load test the way serve_molmo.py loads a trained checkpoint (strict), on CPU; check the saved
   processor stats: action q01/q99 == train min/max, state q01/q99 == frozen train q01/q99, counters -1/+1.
B. Precision explanation for the bit-unchanged probe: from the saved AdamW state (exp_avg, exp_avg_sq,
   step) and weights, predict for each trainable element whether the next update is below half an ulp of
   the weight, in fp32 (what we train) and in bf16 (the 0.6.1 default), at the scheduled lr and at the
   peak / floor lr. Broken down by group and by LoRA A / LoRA B / dense.

Usage: CUDA_VISIBLE_DEVICES= analyze_ckpt_cpu.py <checkpoint_dir (…/checkpoints/NNNNNN)> <dataset_root> <out.json>
"""

import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

torch.set_num_threads(int(os.environ.get("ANALYZE_THREADS", "16")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tower_molmo_ext as ext  # noqa: E402

ck, ds_root, out_path = sys.argv[1:4]
pm = os.path.join(ck, "pretrained_model")
res: dict = {"checkpoint": ck}

# ---- A. stats in the saved processors
stats = json.load(open(os.path.join(ds_root, "meta", "stats.json")))
pre_state = load_file(os.path.join(pm, "policy_preprocessor_step_3_molmoact2_masked_normalizer.safetensors"))
post_state = load_file(os.path.join(pm, "policy_postprocessor_step_1_molmoact2_masked_unnormalizer.safetensors"))
res["pre_state_keys"] = sorted(pre_state)
chk = {}
for name, st in (("pre", pre_state), ("post", post_state)):
    if "action.q01" in st:
        chk[f"{name}_action_q01_eq_train_min"] = bool(np.array_equal(st["action.q01"].numpy(), np.float32(stats["action"]["min"])))
        chk[f"{name}_action_q99_eq_train_max"] = bool(np.array_equal(st["action.q99"].numpy(), np.float32(stats["action"]["max"])))
if "observation.state.q01" in pre_state:
    chk["pre_state_q01_eq_frozen"] = bool(np.array_equal(pre_state["observation.state.q01"].numpy(), np.float32(stats["observation.state"]["q01"])))
    chk["pre_state_q99_eq_frozen"] = bool(np.array_equal(pre_state["observation.state.q99"].numpy(), np.float32(stats["observation.state"]["q99"])))
    chk["pre_counter_q01_q99"] = [pre_state["observation.state.q01"][8:].tolist(), pre_state["observation.state.q99"][8:].tolist()]
res["stats_checks"] = chk

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy  # noqa: E402

t0 = time.time()
cfg = PreTrainedConfig.from_pretrained(pm)
cfg.device = "cpu"
cfg.enable_inference_cuda_graph = False
cfg.push_to_hub = False
policy = MolmoAct2Policy.from_pretrained(pm, config=cfg, strict=True)
pre, post = make_pre_post_processors(cfg, pretrained_path=pm, preprocessor_overrides={"device_processor": {"device": "cpu"}},
                                     postprocessor_overrides={"device_processor": {"device": "cpu"}})
res["load_strict_cpu_s"] = time.time() - t0
res["cfg"] = {k: getattr(cfg, k) for k in ("model_dtype", "enable_lora_vlm", "action_mode", "chunk_size", "n_action_steps", "normalize_gripper",
                                          "setup_type", "control_mode", "num_inference_steps", "scheduler_decay_steps")}
res["pre_steps"] = [type(s).__name__ for s in pre.steps]
res["post_steps"] = [type(s).__name__ for s in post.steps]

# ---- B. precision prediction from the optimizer state
groups = policy.get_optim_params()
names = {id(p): n for n, p in policy.named_parameters()}
flat = [(gi, names[id(p)], p) for gi, g in enumerate(groups) for p in g["params"]]
f = safe_open(os.path.join(ck, "training_state", "optimizer_state.safetensors"), "pt")
keyset = set(f.keys())
n_state = len({k.split("/")[1] for k in keyset})
assert n_state <= len(flat) and all(int(k.split("/")[1]) < len(flat) for k in keyset), (n_state, len(flat))
res["optimizer_state_tensors"] = n_state
res["params_in_groups"] = len(flat)
no_state = []
pg = json.load(open(os.path.join(ck, "training_state", "optimizer_param_groups.json")))
assert [len(g["params"]) for g in pg] == [len(g["params"]) for g in groups]
b1, b2 = pg[0]["betas"]
eps = pg[0]["eps"]
sched_lr = [g["lr"] for g in pg]
init_lr = [g["initial_lr"] for g in pg]
labels = {}
for gi, name, _ in flat:
    labels.setdefault(gi, ext.classify_param(name))


def half_ulp_fp32(w):
    a = w.abs()
    return (torch.nextafter(a, torch.full_like(a, float("inf"))) - a) / 2


def half_ulp_bf16(w):
    a = w.abs().clamp_min(1e-30)
    return torch.exp2(torch.floor(torch.log2(a)) - 7) / 2


modes = {"scheduled_next": None, "peak": 1.0, "floor": 0.1}
acc: dict = {}
for i, (gi, name, p) in enumerate(flat):
    if f"state/{i}/exp_avg" not in keyset:
        no_state.append(name)
        continue
    m = f.get_tensor(f"state/{i}/exp_avg").float()
    v = f.get_tensor(f"state/{i}/exp_avg_sq").float()
    t = float(f.get_tensor(f"state/{i}/step"))
    w = p.detach().float()
    assert m.shape == w.shape, (name, m.shape, w.shape)
    kind = "lora_A" if "lora_A" in name else ("lora_B" if "lora_B" in name else "dense")
    key = f"{labels[gi]}:{kind}"
    a = acc.setdefault(key, {"numel": 0, "active": 0, **{f"{mo}_sub_half_ulp_fp32": 0 for mo in modes}, **{f"{mo}_sub_half_ulp_bf16": 0 for mo in modes},
                             "abs_mhat_active_sum": 0.0})
    active = m != 0
    mhat = m / (1 - b1 ** t)
    denom = (v / (1 - b2 ** t)).sqrt() + eps
    h32, h16 = half_ulp_fp32(w), half_ulp_bf16(w)
    a["numel"] += w.numel()
    a["active"] += int(active.sum())
    a["abs_mhat_active_sum"] += float(mhat.abs()[active].sum())
    for mo, fac in modes.items():
        lr = sched_lr[gi] if fac is None else init_lr[gi] * fac
        u = (lr * mhat / denom).abs()
        a[f"{mo}_sub_half_ulp_fp32"] += int(((u < h32) & active).sum())
        a[f"{mo}_sub_half_ulp_bf16"] += int(((u < h16) & active).sum())
out = {}
for key, a in sorted(acc.items()):
    d = {"numel": a["numel"], "active": a["active"], "mean_abs_mhat_active": a["abs_mhat_active_sum"] / max(a["active"], 1)}
    for mo in modes:
        d[f"{mo}_frac_active_sub_half_ulp_fp32"] = a[f"{mo}_sub_half_ulp_fp32"] / max(a["active"], 1)
        d[f"{mo}_frac_active_sub_half_ulp_bf16"] = a[f"{mo}_sub_half_ulp_bf16"] / max(a["active"], 1)
    out[key] = d
res["precision_prediction"] = out
res["params_without_optimizer_state"] = no_state
res["lrs"] = {"scheduled_next": sched_lr, "initial": init_lr, "betas": [b1, b2], "eps": eps}
json.dump(res, open(out_path, "w"), indent=1)
print(json.dumps(res, indent=1))
print("ANALYZE_OK")
