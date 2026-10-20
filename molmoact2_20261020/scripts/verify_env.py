#!/usr/bin/env python
"""MolmoAct2 (lerobot 0.6.1) environment check on one GPU.

Modes
  infer : versions, installed MolmoAct2Config defaults, load the policy, dummy 3-camera
          continuous inference (single sample, sequential mean8, batched mean8), timings, memory.
  grad  : precision pre-check on a DUMMY batch (not the smoke on real data): build the policy with
          the requested model_dtype / LoRA setting, run 2 AdamW steps at the PEAK per-group lr under
          bf16 autocast, and report per parameter group the fraction of trainable elements that are
          bit-identical after each step, plus parameter dtypes.

Run with HF_HUB_OFFLINE=1 and local snapshot paths; nothing here downloads.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["infer", "grad"], default="infer")
p.add_argument("--ckpt", required=True, help="local allenai/MolmoAct2 snapshot dir")
p.add_argument("--fast-tok", required=True, help="local allenai/MolmoAct2-FAST-Tokenizer snapshot dir")
p.add_argument("--out", required=True, help="json report path")
p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
p.add_argument("--lora", action="store_true", help="enable_lora_vlm=True (grad mode)")
p.add_argument("--chunk", type=int, default=16)
p.add_argument("--n-timed", type=int, default=5)
p.add_argument("--batch", type=int, default=2, help="grad mode batch size")
args = p.parse_args()

REPORT: dict = {"mode": args.mode, "argv": sys.argv[1:], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def log(key, value):
    REPORT[key] = value
    print(f"[{key}] " + json.dumps(value, default=str)[:4000], flush=True)


def dump():
    REPORT["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(args.out, "w") as f:
        json.dump(REPORT, f, indent=1, default=str)


import torch  # noqa: E402

import importlib.metadata as md  # noqa: E402

vers = {}
for name in ["torch", "torchvision", "transformers", "lerobot", "peft", "accelerate", "scipy", "numpy",
             "h5py", "msgpack", "websockets", "huggingface-hub", "safetensors", "tokenizers", "datasets",
             "torchcodec", "av", "draccus", "pillow", "opencv-python-headless"]:
    try:
        vers[name] = md.version(name)
    except md.PackageNotFoundError:
        vers[name] = None
vers["python"] = sys.version.split()[0]
log("versions", vers)
log("cuda", {
    "available": torch.cuda.is_available(),
    "torch_cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "device_count": torch.cuda.device_count(),
    "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
    "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else None,
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
})

from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config  # noqa: E402
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy  # noqa: E402
from lerobot.policies.molmoact2.processor_molmoact2 import make_molmoact2_pre_post_processors  # noqa: E402

defaults = {}
for f in dataclasses.fields(MolmoAct2Config):
    if f.default is not dataclasses.MISSING:
        defaults[f.name] = f.default
    elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        defaults[f.name] = f.default_factory()  # type: ignore[misc]
    else:
        defaults[f.name] = "<required>"
log("installed_config_defaults", {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None), list, tuple)) else v) for k, v in defaults.items()})

IMG_KEYS = ["observation.images.left_back", "observation.images.left_wrist", "observation.images.back_wrist"]
STATE_DIM, ACT_DIM = 10, 8  # back arm 7 joints + gripper + 2 event counters ; back arm 7 joints + gripper
TASK = "Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position."
SETUP = "PLACEHOLDER bimanual arms; only the back arm moves"  # placeholder text, final string decided later
CONTROL = "absolute joint pose"

cfg = MolmoAct2Config(
    checkpoint_path=args.ckpt,
    discrete_action_tokenizer=args.fast_tok,
    model_dtype=args.dtype,
    chunk_size=args.chunk,
    n_action_steps=args.chunk,
    action_mode="both",
    inference_action_mode="continuous",
    setup_type=SETUP,
    control_mode=CONTROL,
    image_keys=list(IMG_KEYS),
    normalize_gripper=True,
    enable_lora_vlm=bool(args.lora),
    gradient_checkpointing=(args.mode == "grad"),
    device="cuda",
    push_to_hub=False,
    input_features={**{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in IMG_KEYS},
                    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))},
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACT_DIM,))},
)


def ident_stats(d):
    one = torch.ones(d)
    return {"q01": -one, "q99": one.clone(), "min": -one, "max": one.clone(), "mean": torch.zeros(d), "std": one.clone()}


stats = {"observation.state": ident_stats(STATE_DIM), "action": ident_stats(ACT_DIM)}

t0 = time.time()
pre, post = make_molmoact2_pre_post_processors(cfg, dataset_stats=stats)
t_proc = time.time() - t0
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
policy = MolmoAct2Policy(cfg)
t_cpu = time.time() - t0
policy.to("cuda")
torch.cuda.synchronize()
t_load = time.time() - t0

by_dtype: dict = {}
trainable_by_dtype: dict = {}
for n, prm in policy.named_parameters():
    by_dtype[str(prm.dtype)] = by_dtype.get(str(prm.dtype), 0) + prm.numel()
    if prm.requires_grad:
        trainable_by_dtype[str(prm.dtype)] = trainable_by_dtype.get(str(prm.dtype), 0) + prm.numel()
log("load", {
    "processor_build_s": round(t_proc, 2), "policy_init_cpu_s": round(t_cpu, 2), "load_to_gpu_total_s": round(t_load, 2),
    "params_by_dtype": by_dtype, "trainable_by_dtype": trainable_by_dtype,
    "gpu_mem_allocated_GiB": round(torch.cuda.memory_allocated() / 2**30, 2),
    "gpu_mem_reserved_GiB": round(torch.cuda.memory_reserved() / 2**30, 2),
})
dump()


def smi():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader",
                              "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi failed: {e}"


rng = np.random.default_rng(0)


def make_obs(batch: int | None, with_action: bool = False):
    shape = (3, 224, 224) if batch is None else (batch, 3, 224, 224)
    obs = {k: torch.from_numpy(rng.integers(0, 256, shape, dtype=np.uint8)).float() / 255.0 for k in IMG_KEYS}
    obs["observation.state"] = torch.from_numpy(rng.uniform(-0.9, 0.9, (STATE_DIM,) if batch is None else (batch, STATE_DIM)).astype(np.float32))
    obs["task"] = TASK if batch is None else [TASK] * batch
    if with_action:
        obs["action"] = torch.from_numpy(rng.uniform(-0.9, 0.9, (batch, args.chunk, ACT_DIM)).astype(np.float32))
    return obs


def gen(seed: int):
    g = torch.Generator(device="cuda")
    g.manual_seed(int(seed))
    return g


def cuda_time(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1000.0


if args.mode == "infer":
    policy.eval()
    obs1 = make_obs(None)
    batch1, t_pre = cuda_time(lambda: pre(dict(obs1)))
    keys = {k: (tuple(v.shape), str(v.dtype)) for k, v in batch1.items() if torch.is_tensor(v)}
    log("preprocessed_batch", {"preprocess_ms": round(t_pre, 1), "tensors": keys,
                               "n_input_ids": int(batch1["input_ids"].shape[-1])})
    try:
        txt = pre.steps[-2].processor.tokenizer.decode(batch1["input_ids"][0].tolist())
        log("prompt_text_excerpt", txt.replace("<im_patch>", "")[-700:])
    except Exception as e:  # noqa: BLE001
        log("prompt_text_excerpt", f"decode failed: {e}")

    a_first, t_first = cuda_time(lambda: policy.predict_action_chunk(batch1, generator=gen(1)))
    times = []
    outs = []
    for i in range(args.n_timed):
        a, t = cuda_time(lambda i=i: policy.predict_action_chunk(batch1, generator=gen(100 + i)))
        times.append(t)
        outs.append(a)
    a_rep, _ = cuda_time(lambda: policy.predict_action_chunk(batch1, generator=gen(100)))
    det_diff = float((a_rep - outs[0]).abs().max())
    seed_diff = float((outs[1] - outs[0]).abs().max())
    unnorm = post(outs[0])
    log("single_sample", {
        "first_call_ms_incl_graph_capture": round(t_first, 1),
        "timed_ms": [round(t, 1) for t in times], "median_ms": round(float(np.median(times)), 1),
        "out_shape": tuple(outs[0].shape), "out_dtype": str(outs[0].dtype),
        "same_seed_max_abs_diff": det_diff, "diff_seed_max_abs_diff": seed_diff,
        "postprocessed_shape": tuple(unnorm.shape) if torch.is_tensor(unnorm) else str(type(unnorm)),
        "finite": bool(torch.isfinite(outs[0]).all()),
    })
    dump()

    def mean8_seq():
        acc = []
        for j in range(8):
            acc.append(policy.predict_action_chunk(batch1, generator=gen(200 + j)))
        return torch.stack(acc, 0).mean(0)

    m_times = []
    for _ in range(3):
        _, t = cuda_time(mean8_seq)
        m_times.append(t)
    log("mean8_sequential", {"timed_ms": [round(t, 1) for t in m_times], "median_ms": round(float(np.median(m_times)), 1)})

    try:
        obs8 = make_obs(None)
        obs8b = {k: (torch.stack([v] * 8, 0) if torch.is_tensor(v) else [v] * 8) for k, v in obs8.items()}
        batch8, t_pre8 = cuda_time(lambda: pre(dict(obs8b)))
        _, t_first8 = cuda_time(lambda: policy.predict_action_chunk(batch8, generator=gen(300)))
        b_times = []
        for j in range(3):
            a8, t = cuda_time(lambda j=j: policy.predict_action_chunk(batch8, generator=gen(301 + j)))
            b_times.append(t)
        spread = float(a8.std(0).mean())
        log("mean8_batched", {"preprocess8_ms": round(t_pre8, 1), "first_call_ms": round(t_first8, 1),
                              "timed_ms": [round(t, 1) for t in b_times], "median_ms": round(float(np.median(b_times)), 1),
                              "out_shape": tuple(a8.shape), "mean_per_elem_std_across_8": spread})
    except Exception as e:  # noqa: BLE001
        log("mean8_batched", f"FAILED: {type(e).__name__}: {e}")
    log("memory_after_infer", {"max_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                               "reserved_GiB": round(torch.cuda.memory_reserved() / 2**30, 2), "nvidia_smi": smi()})
    dump()

else:  # grad pre-check
    policy.train()
    groups = policy.get_optim_params()
    names = {id(prm): n for n, prm in policy.named_parameters()}
    group_info = []
    for gi, g in enumerate(groups):
        ex = [names.get(id(q), "?") for q in g["params"][:3]]
        dts = sorted({str(q.dtype) for q in g["params"]})
        group_info.append({"group": gi, "lr": g["lr"], "n_tensors": len(g["params"]),
                           "n_elems": int(sum(q.numel() for q in g["params"])), "dtypes": dts, "examples": ex})
    log("optim_groups", group_info)
    opt = torch.optim.AdamW(groups, betas=tuple(cfg.optimizer_betas), eps=cfg.optimizer_eps,
                            weight_decay=cfg.optimizer_weight_decay)
    obs = make_obs(args.batch, with_action=True)
    batch, t_pre = cuda_time(lambda: pre(dict(obs)))
    log("train_batch", {"preprocess_ms": round(t_pre, 1),
                        "tensors": {k: (tuple(v.shape), str(v.dtype)) for k, v in batch.items() if torch.is_tensor(v)}})
    prev = [[q.detach().clone() for q in g["params"]] for g in groups]
    steps = []
    for step in range(2):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, metrics = policy.forward(batch)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], cfg.optimizer_grad_clip_norm)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        per_group = []
        for gi, g in enumerate(groups):
            tot = 0
            same = 0
            for q, q0 in zip(g["params"], prev[gi]):
                tot += q.numel()
                same += int((q.detach() == q0).sum())
            per_group.append({"group": gi, "lr": g["lr"], "frac_bit_unchanged": same / max(tot, 1)})
        prev = [[q.detach().clone() for q in g["params"]] for g in groups]
        steps.append({"step": step + 1, "loss": float(loss), "metrics": metrics, "grad_norm": float(gn),
                      "step_s": round(dt, 2), "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "per_group": per_group})
        log(f"grad_step_{step + 1}", steps[-1])
        dump()
    log("memory_after_grad", {"nvidia_smi": smi()})

dump()
print("DONE", flush=True)
