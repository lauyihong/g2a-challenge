"""Versioned training-time extensions for the MolmoAct2 E1-recipe run (lerobot 0.6.1).

Imported only by train_molmo_e1.py (and its CPU test). Serving never imports this file; what the trained
checkpoint carries is the saved pre/post-processor (stats included) written by lerobot itself.

1. TowerE1Augment: per-camera image augmentation that reproduces openpi
   `preprocess_observation(train=True)` as used by E1 (augmax 0.x, see comparison/vendor/openpi):
   - non-wrist cameras (left_back): RandomCrop(int(0.95 W), int(0.95 H)) at a uniform continuous offset ->
     Resize back to W x H -> Rotate(U[-5, 5] deg); one bilinear resample, zero padding outside the image;
   - every camera: augmax ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5) with its defaults
     hue=0.1 and p=0.5. augmax computes the saturation adjustment and discards it (no effect), so it is
     reproduced as a no-op. Brightness/contrast act on HSV value with augmax's own formulas; hue is shifted
     in [0, 1) turns.
   E1 applied this at 224x224 before the model; here it runs at native 640x480 before the MolmoAct2
   processor resizes to 378x378. The crop/rotation are defined relative to the image, so the geometry is the same.
2. TowerAugReader: DatasetReader subclass that applies (1) with the camera key (LeRobot's own image_transforms
   hook cannot tell cameras apart). Installed on the training dataset only.
3. widen_action_stats_to_minmax: in-memory override of the 'action' q01/q99 with the train min/max, so the
   0.6.1 processor's clamp of normalized action targets/outputs to [-1, 1] does not cut the 9.9 % of train
   rows that exceed q01/q99 (E1 never clipped actions). State stats are untouched (E1 clipped state too).
4. StepMonitor: per-step JSONL, first-call precision/dtype assertions, bit-unchanged probes, smoke stop.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.datasets.dataset_reader import DatasetReader

EXT_VERSION = "tower_molmo_ext/1"

# ----------------------------------------------------------------------------------------------------------
# 1. Augmentation (augmax-faithful, torch, CPU in DataLoader workers)
# ----------------------------------------------------------------------------------------------------------


def augmax_rgb_to_hsv(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """augmax.utils.rgb_to_hsv applied to every pixel of a [3, H, W] float image."""
    value, argmax = img.max(dim=0)  # first maximal index, like jnp.argmax
    rng = value - img.min(dim=0).values
    second = torch.remainder(argmax + 1, 3).unsqueeze(0)
    third = torch.remainder(argmax + 2, 3).unsqueeze(0)
    p_second = img.gather(0, second).squeeze(0)
    p_third = img.gather(0, third).squeeze(0)
    safe_rng = torch.where(rng == 0, torch.ones_like(rng), rng)
    hue = torch.where(rng == 0, torch.zeros_like(rng), (2 * argmax.to(img.dtype) + (p_second - p_third) / safe_rng) / 6)
    safe_val = torch.where(value == 0, torch.ones_like(value), value)
    sat = torch.where(value == 0, torch.zeros_like(value), rng / safe_val)
    return hue, sat, value


def augmax_hsv_to_rgb(hue: torch.Tensor, sat: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """augmax.utils.hsv_to_rgb; returns [3, H, W]."""
    n = torch.tensor([5.0, 3.0, 1.0], dtype=value.dtype).view(3, 1, 1)
    k = torch.remainder(n + hue.unsqueeze(0) * 6, 6)
    return value.unsqueeze(0) - value.unsqueeze(0) * sat.unsqueeze(0) * torch.clamp(torch.minimum(k, 4 - k), 0, 1)


def augmax_adjust_brightness(value: torch.Tensor, amount: float) -> torch.Tensor:
    if amount < 0.0:
        return value * (1.0 + amount)
    return value * (1.0 - amount) + amount


def augmax_adjust_contrast(value: torch.Tensor, amount: float) -> torch.Tensor:
    slant = math.tan((amount + 1.0) * (math.pi / 4))
    # augmax: p1 = (slant - slant^2) / (2 (1 - slant^2)) == slant / (2 (1 + slant)) (no 0/0 at slant == 1)
    p1 = slant / (2 * (1 + slant))
    p2 = 1 - p1
    mid = slant * (value - 0.5) + 0.5
    low = value / slant
    high = value / slant + 1 - 1 / slant
    return torch.where(value < p1, low, torch.where(value > p2, high, mid))


def augmax_color_jitter_apply(img: torch.Tensor, brightness: float, contrast: float, hue: float) -> torch.Tensor:
    """Deterministic core of augmax ColorJitter for given amounts (saturation op is a no-op in augmax)."""
    h, s, v = augmax_rgb_to_hsv(img)
    v = augmax_adjust_brightness(v, brightness)
    v = augmax_adjust_contrast(v, contrast)
    h = h + hue
    return augmax_hsv_to_rgb(h, s, v)


def crop_resize_rotate(img: torch.Tensor, crop_frac: float, ox: float, oy: float, theta_rad: float) -> torch.Tensor:
    """RandomCrop(int(crop_frac*W), int(crop_frac*H)) at offset (ox, oy) px from centre -> Resize(W, H) -> Rotate(theta).

    Single bilinear resample with zero padding (augmax: map_coordinates(order=1, mode='constant', cval=0)).
    Output pixel (X, Y) relative to the centre maps back to input (s_x R X + ox, s_y R Y + oy).
    """
    _, H, W = img.shape
    cw, ch = int(W * crop_frac), int(H * crop_frac)
    sx, sy = cw / W, ch / H
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    theta = torch.tensor(
        [[sx * c, -sx * s * (H / W), 2 * ox / W], [sy * s * (W / H), sy * c, 2 * oy / H]], dtype=img.dtype
    ).unsqueeze(0)
    grid = F.affine_grid(theta, [1, 3, H, W], align_corners=False)
    out = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.squeeze(0)


class TowerE1Augment:
    """Callable (camera_key, image[3,H,W] float in [0,1]) -> augmented image. Uses the worker's torch RNG."""

    def __init__(
        self,
        non_wrist_keys: list[str],
        all_keys: list[str],
        crop_frac: float = 0.95,
        rotate_deg: float = 5.0,
        jitter_p: float = 0.5,
        brightness: float = 0.3,
        contrast: float = 0.4,
        hue: float = 0.1,
    ):
        self.non_wrist_keys = list(non_wrist_keys)
        self.all_keys = list(all_keys)
        self.crop_frac = float(crop_frac)
        self.rotate_deg = float(rotate_deg)
        self.jitter_p = float(jitter_p)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.hue = float(hue)

    def describe(self) -> dict[str, Any]:
        return {
            "class": "TowerE1Augment",
            "version": EXT_VERSION,
            "non_wrist_keys": self.non_wrist_keys,
            "all_keys": self.all_keys,
            "non_wrist": f"crop {self.crop_frac} (continuous uniform offset) -> resize back -> rotate U[-{self.rotate_deg},{self.rotate_deg}] deg; bilinear, zero pad",
            "all": f"p={self.jitter_p}: brightness U[-{self.brightness},{self.brightness}], contrast U[-{self.contrast},{self.contrast}] (augmax formulas on HSV value), hue U[-{self.hue},{self.hue}] turns; saturation no-op (augmax)",
            "source": "openpi models/model.py preprocess_observation(train=True) + augmax ColorJitter defaults (hue=0.1, p=0.5)",
        }

    @staticmethod
    def _u(lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * torch.rand(()).item())

    def __call__(self, key: str, img: torch.Tensor) -> torch.Tensor:
        if key not in self.all_keys:
            raise KeyError(f"TowerE1Augment: unexpected camera key {key!r}")
        if img.ndim != 3 or img.shape[0] != 3 or not img.is_floating_point():
            raise ValueError(f"TowerE1Augment expects float [3,H,W], got {tuple(img.shape)} {img.dtype}")
        out = img
        if key in self.non_wrist_keys:
            _, H, W = img.shape
            lim_x = (W - int(W * self.crop_frac)) / 2
            lim_y = (H - int(H * self.crop_frac)) / 2
            ox, oy = self._u(-lim_x, lim_x), self._u(-lim_y, lim_y)
            th = math.radians(self._u(-self.rotate_deg, self.rotate_deg))
            out = crop_resize_rotate(out, self.crop_frac, ox, oy, th)
        b = self._u(-self.brightness, self.brightness)
        c = self._u(-self.contrast, self.contrast)
        h = self._u(-self.hue, self.hue)
        if torch.rand(()).item() < self.jitter_p:
            out = augmax_color_jitter_apply(out, b, c, h)
        return out.clamp_(0.0, 1.0)


class TowerAugReader(DatasetReader):
    """DatasetReader that applies a camera-aware augmentation after the stock get_item.

    It also serves delta-timestamp queries of small numeric columns (the 16-step action chunk) from an
    in-memory copy of that column. The stock `hf_dataset[key][indices]` path costs ~0.43 s per sample on this
    dataset (it materialises whole rows, PNG images included); the cached values are verified bit-equal to
    the stock path at install time.
    """

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        cache = getattr(self, "_tower_col_cache", None)
        if not cache:
            return super()._query_hf_dataset(query_indices)
        result: dict = {}
        rest: dict = {}
        for key, q_idx in query_indices.items():
            if key in cache:
                rel = q_idx if self._absolute_to_relative_idx is None else [self._absolute_to_relative_idx[i] for i in q_idx]
                result[key] = cache[key][torch.as_tensor(rel, dtype=torch.long)]
            else:
                rest[key] = q_idx
        if rest:
            result.update(super()._query_hf_dataset(rest))
        return result

    def get_item(self, idx) -> dict:
        item = super().get_item(idx)
        aug = getattr(self, "_tower_aug", None)
        if aug is not None:
            for cam in self._meta.camera_keys:
                if cam in item:
                    item[cam] = aug(cam, item[cam])
        return item


def _build_col_cache(reader, keys, n_checks: int = 8, seed: int = 0) -> dict[str, Any]:
    h = reader.hf_dataset
    cache: dict[str, torch.Tensor] = {}
    checks = []
    g = np.random.default_rng(seed)
    for key in keys:
        sub = h.select_columns([key]).with_format("numpy")
        vals = sub[0 : len(sub)][key]
        arr = np.asarray(vals)
        if arr.dtype == object or arr.ndim == 1:
            arr = np.stack([np.asarray(v, dtype=np.float32) for v in vals])
        cache[key] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if cache[key].shape[0] != len(h):
            raise RuntimeError(f"column cache {key}: {cache[key].shape[0]} rows != {len(h)}")
        for _ in range(n_checks):
            start = int(g.integers(0, len(h) - 16))
            idx = list(range(start, start + 16))
            stock = torch.stack(h[key][idx])
            if stock.dtype != cache[key].dtype or not torch.equal(stock, cache[key][torch.as_tensor(idx)]):
                raise RuntimeError(f"column cache {key} differs from the stock query at rows {start}..{start + 15}")
            checks.append(start)
    reader._tower_col_cache = cache
    return {"keys": list(keys), "rows": int(len(h)), "bit_equal_checks_vs_stock_query": len(checks)}


def install_aug(dataset, aug: TowerE1Augment, cache_keys=("action",)) -> dict[str, Any]:
    if getattr(dataset, "image_transforms", None) is not None:
        raise RuntimeError("LeRobot image_transforms must be disabled when TowerE1Augment is used")
    reader = dataset._ensure_reader()
    if reader.hf_dataset is None:
        reader.load_and_activate()
    if reader._image_transforms is not None:
        raise RuntimeError("reader already has image transforms")
    cams = list(dataset.meta.camera_keys)
    if sorted(cams) != sorted(aug.all_keys):
        raise RuntimeError(f"camera keys {cams} != augmentation keys {aug.all_keys}")
    reader.__class__ = TowerAugReader
    reader._tower_aug = aug
    cache_info = _build_col_cache(reader, cache_keys) if cache_keys else None
    return {"camera_keys": cams, **aug.describe(), "column_cache": cache_info}


# ----------------------------------------------------------------------------------------------------------
# 3. Action stats
# ----------------------------------------------------------------------------------------------------------


def _as_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def widen_action_stats_to_minmax(dataset) -> dict[str, Any]:
    st = dataset.meta.stats["action"]
    before = {k: _as_np(st[k]).astype(np.float64).tolist() for k in ("q01", "q99", "min", "max")}
    for q, m in (("q01", "min"), ("q99", "max")):
        src = st[m]
        st[q] = src.clone() if isinstance(src, torch.Tensor) else np.array(src, copy=True)
    after = {k: _as_np(st[k]).astype(np.float64).tolist() for k in ("q01", "q99")}
    lo, hi = np.array(before["q01"]), np.array(before["q99"])
    nlo, nhi = np.array(after["q01"]), np.array(after["q99"])
    return {
        "rule": "action q01:=min, q99:=max (train split, from the frozen meta/stats.json); state stats unchanged",
        "before": before,
        "after": after,
        "range_ratio_new_over_old": ((nhi - nlo) / (hi - lo)).tolist(),
    }


# ----------------------------------------------------------------------------------------------------------
# 4. Step monitor
# ----------------------------------------------------------------------------------------------------------


class SmokeDone(Exception):
    pass


def classify_param(name: str) -> str:
    # Same rules and order as MolmoAct2Policy.get_optim_params (lerobot 0.6.1).
    if "action_expert" in name:
        return "action_expert"
    if any(p in name for p in ("image_pooling_2d", "image_projector")):
        return "connector"
    if any(p in name for p in ("vision", "image_encoder", "vit")):
        return "vit"
    if any(p in name for p in ("multi_modal_projector", "connector", "mm_projector")):
        return "connector"
    return "vlm"


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().reshape(-1)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    return t


class StepMonitor:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.jsonl = cfg["steps_jsonl"]
        self.probe_steps = set(int(s) for s in cfg.get("probe_steps", []))
        self.smoke_steps = cfg.get("smoke_steps")  # None for the real run
        self.post_probes = list(cfg.get("post_probes", []))  # e.g. ["peak", "floor"] (smoke only)
        self.floor_factor = float(cfg.get("floor_factor", 0.1))
        self.calls = 0
        self.t_prev_start: float | None = None
        self.group_labels: list[str] = []
        self.events: dict[str, Any] = {}
        os.makedirs(os.path.dirname(self.jsonl), exist_ok=True)

    def write(self, rec: dict[str, Any]) -> None:
        rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()

    def event(self, name: str, payload: Any) -> None:
        self.events[name] = payload
        self.write({"event": name, "payload": payload})

    @staticmethod
    def _inner_opt(optimizer):
        return getattr(optimizer, "optimizer", optimizer)

    def _first_call(self, policy, optimizer, accelerator) -> None:
        inner = accelerator.unwrap_model(policy)
        names = {id(p): n for n, p in inner.named_parameters()}
        opt = self._inner_opt(optimizer)
        groups = []
        in_groups = set()
        for i, g in enumerate(opt.param_groups):
            ps = g["params"]
            labels = sorted({classify_param(names[id(p)]) for p in ps})
            if len(labels) != 1:
                raise RuntimeError(f"param group {i} mixes classes {labels}")
            lora = sum(p.numel() for p in ps if "lora_" in names[id(p)])
            numel = sum(p.numel() for p in ps)
            label = labels[0] + ("_lora" if lora == numel else ("" if lora == 0 else "_mixed"))
            self.group_labels.append(label)
            in_groups.update(id(p) for p in ps)
            groups.append(
                {
                    "index": i,
                    "label": label,
                    "n_tensors": len(ps),
                    "numel": numel,
                    "lora_numel": lora,
                    "dtypes": dict(Counter(str(p.dtype) for p in ps)),
                    "initial_lr": g.get("initial_lr"),
                    "lr_step1": g["lr"],
                    "betas": list(g.get("betas", [])),
                    "eps": g.get("eps"),
                    "weight_decay": g.get("weight_decay"),
                }
            )
        trainable = [(n, p) for n, p in inner.named_parameters() if p.requires_grad]
        frozen = [(n, p) for n, p in inner.named_parameters() if not p.requires_grad]
        missing = [n for n, p in trainable if id(p) not in in_groups]
        tr_dtypes = Counter()
        for _, p in trainable:
            tr_dtypes[str(p.dtype)] += p.numel()
        fr_dtypes = Counter()
        for _, p in frozen:
            fr_dtypes[str(p.dtype)] += p.numel()
        info = {
            "accelerator_mixed_precision": str(accelerator.mixed_precision),
            "groups": groups,
            "trainable_numel_by_dtype": dict(tr_dtypes),
            "frozen_numel_by_dtype": dict(fr_dtypes),
            "trainable_not_in_optimizer": missing[:20],
            "n_trainable_not_in_optimizer": len(missing),
            "lora_trainable_numel": sum(p.numel() for n, p in trainable if "lora_" in n),
            "policy_class": type(inner).__name__,
            "torch_cuda_device": torch.cuda.get_device_name(0),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        # Capture the autocast state inside forward (via _model_inputs, the first call in MolmoAct2Policy.forward).
        orig = inner._model_inputs
        captured: dict[str, Any] = {}

        def _probe(batch):
            captured["autocast_enabled"] = bool(torch.is_autocast_enabled("cuda"))
            captured["autocast_dtype"] = str(torch.get_autocast_dtype("cuda"))
            inner._model_inputs = orig
            return orig(batch)

        inner._model_inputs = _probe
        self._autocast_capture = captured
        self.event("first_call", info)
        if str(accelerator.mixed_precision) != "bf16":
            raise RuntimeError(f"accelerator.mixed_precision={accelerator.mixed_precision!r}, expected bf16")
        if set(tr_dtypes) != {"torch.float32"}:
            raise RuntimeError(f"trainable parameters must all be float32, got {dict(tr_dtypes)}")
        if missing:
            raise RuntimeError(f"{len(missing)} trainable tensors are not in the optimizer")

    def _snapshot(self, optimizer):
        opt = self._inner_opt(optimizer)
        return [[p.detach().to("cpu", copy=True) for p in g["params"]] for g in opt.param_groups]

    def _compare(self, optimizer, snap) -> list[dict[str, Any]]:
        opt = self._inner_opt(optimizer)
        out = []
        for gi, (g, old_list) in enumerate(zip(opt.param_groups, snap)):
            n = same = active = same_active = 0
            sum_abs_d = 0.0
            max_abs_d = 0.0
            sum_abs_w = 0.0
            for p, old in zip(g["params"], old_list):
                o = old.to(p.device, non_blocking=True)
                eq = _bits(p) == _bits(o)
                st = opt.state.get(p, {})
                ea = st.get("exp_avg")
                act = (ea.detach().reshape(-1) != 0) if ea is not None else torch.ones_like(eq)
                n += eq.numel()
                same += int(eq.sum())
                active += int(act.sum())
                same_active += int((eq & act).sum())
                d = (p.detach().float() - o.float()).abs()
                sum_abs_d += float(d.sum())
                max_abs_d = max(max_abs_d, float(d.max()) if d.numel() else 0.0)
                sum_abs_w += float(o.float().abs().sum())
            out.append(
                {
                    "group": self.group_labels[gi] if gi < len(self.group_labels) else str(gi),
                    "numel": n,
                    "frac_bit_unchanged": same / max(n, 1),
                    "numel_active": active,
                    "frac_bit_unchanged_among_active": same_active / max(active, 1),
                    "mean_abs_update": sum_abs_d / max(n, 1),
                    "max_abs_update": max_abs_d,
                    "mean_abs_weight": sum_abs_w / max(n, 1),
                }
            )
        return out

    def wrap(self, orig_update_policy):
        monitor = self

        def update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, lr_scheduler=None, lock=None, sample_weighter=None):
            t_start = time.perf_counter()
            iter_s = None if monitor.t_prev_start is None else t_start - monitor.t_prev_start
            monitor.t_prev_start = t_start
            monitor.calls += 1
            step = monitor.calls
            if step == 1:
                monitor._first_call(policy, optimizer, accelerator)
            opt = monitor._inner_opt(optimizer)
            mode = None
            if monitor.smoke_steps is not None and step > int(monitor.smoke_steps):
                k = step - int(monitor.smoke_steps) - 1
                if k >= len(monitor.post_probes):
                    raise SmokeDone()
                mode = monitor.post_probes[k]
                for g in opt.param_groups:
                    g["lr"] = g["initial_lr"] * (1.0 if mode == "peak" else monitor.floor_factor)
            lrs = [float(g["lr"]) for g in opt.param_groups]
            probe = (step in monitor.probe_steps) or (mode is not None)
            t_probe = 0.0
            snap = None
            if probe:
                tp = time.perf_counter()
                snap = monitor._snapshot(optimizer)
                t_probe += time.perf_counter() - tp
            tu = time.perf_counter()
            train_metrics, output_dict = orig_update_policy(
                train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator=accelerator,
                lr_scheduler=lr_scheduler, lock=lock, sample_weighter=sample_weighter,
            )
            torch.cuda.synchronize()
            update_s = time.perf_counter() - tu
            rec: dict[str, Any] = {
                "step": step,
                "mode": mode or ("train" if monitor.smoke_steps is None or step <= int(monitor.smoke_steps) else mode),
                "loss": float(output_dict.get("loss")) if output_dict and "loss" in output_dict else None,
                "action_flow_loss": float(output_dict["action_flow_loss"]) if output_dict and "action_flow_loss" in output_dict else None,
                "grad_norm": float(train_metrics.grad_norm.val),
                "lrs": lrs,
                "update_s": update_s,
                "iter_s": iter_s,
                "dataloading_s": float(train_metrics.dataloading_s.val),
                "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            if step == 1:
                rec["autocast_in_forward"] = dict(getattr(monitor, "_autocast_capture", {}))
                if not rec["autocast_in_forward"].get("autocast_enabled") or "bfloat16" not in rec["autocast_in_forward"].get("autocast_dtype", ""):
                    monitor.write(rec)
                    raise RuntimeError(f"forward did not run under bf16 autocast: {rec['autocast_in_forward']}")
            if probe:
                tp = time.perf_counter()
                rec["probe"] = monitor._compare(optimizer, snap)
                del snap
                t_probe += time.perf_counter() - tp
                rec["probe_s"] = t_probe
            if rec["loss"] is not None and not math.isfinite(rec["loss"]):
                monitor.write(rec)
                raise RuntimeError(f"non-finite loss at step {step}: {rec['loss']}")
            monitor.write(rec)
            return train_metrics, output_dict

        return update_policy
