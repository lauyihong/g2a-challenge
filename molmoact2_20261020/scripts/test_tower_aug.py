"""CPU tests for tower_molmo_ext (no GPU, no weights). Run with the MolmoAct2 venv, CUDA_VISIBLE_DEVICES=''.

Usage: test_tower_aug.py <augmax_ref.npz> <dataset_root> <out.json>
"""

import json
import math
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import tower_molmo_ext as ext


def main():
    ref_path, ds_root, out_path = sys.argv[1:4]
    res: dict = {}

    # 1. augmax parity of the colour pieces (fixed amounts)
    R = np.load(ref_path)
    img = torch.from_numpy(R["img"]).permute(2, 0, 1).contiguous()
    h, s, v = ext.augmax_rgb_to_hsv(img)
    res["hsv_max_abs_diff"] = {
        "hue": float((h - torch.from_numpy(R["hue"])).abs().max()),
        "sat": float((s - torch.from_numpy(R["sat"])).abs().max()),
        "val": float((v - torch.from_numpy(R["val"])).abs().max()),
    }
    diffs = []
    for a, o in zip(R["amounts"], R["outs"]):
        mine = ext.augmax_color_jitter_apply(img, float(a[0]), float(a[1]), float(a[2]))
        diffs.append(float((mine - torch.from_numpy(o).permute(2, 0, 1)).abs().max()))
    res["colorjitter_max_abs_diff_per_amount"] = diffs
    assert max(res["hsv_max_abs_diff"].values()) < 1e-5, res["hsv_max_abs_diff"]
    assert max(diffs) < 1e-4, diffs

    # 2. geometry: identity, pure crop, rotation sanity
    x = torch.rand(3, 480, 640)
    ident = ext.crop_resize_rotate(x, 1.0, 0.0, 0.0, 0.0)
    res["geom_identity_max_abs_diff"] = float((ident - x).abs().max())
    assert res["geom_identity_max_abs_diff"] < 2e-4  # float32 grid rounding (~5e-5 observed)
    # a horizontal ramp: centre crop keeps the centre value, a +ox shift moves sampling right
    ramp = torch.linspace(0, 1, 640).view(1, 1, 640).expand(3, 480, 640).contiguous()
    c0 = ext.crop_resize_rotate(ramp, 0.95, 0.0, 0.0, 0.0)
    c1 = ext.crop_resize_rotate(ramp, 0.95, 16.0, 0.0, 0.0)
    res["geom_centre_crop_centre_value"] = [float(ramp[0, 240, 320]), float(c0[0, 240, 320])]
    res["geom_shift_right_delta_at_centre"] = float(c1[0, 240, 320] - c0[0, 240, 320])  # expect ~16/639
    res["geom_crop_edge_values"] = [float(c0[0, 240, 0]), float(c0[0, 240, 639])]  # expect ~0.025 / ~0.975
    assert abs(res["geom_shift_right_delta_at_centre"] - 16 / 639) < 2e-3
    rot = ext.crop_resize_rotate(torch.ones(3, 480, 640), 1.0, 0.0, 0.0, math.radians(5))
    res["geom_rot5_zero_fraction"] = float((rot[0] < 0.5).float().mean())  # black corners only
    assert 0.0 < res["geom_rot5_zero_fraction"] < 0.08

    # 3. TowerE1Augment behaviour
    keys = ["observation.images.left_back", "observation.images.left_wrist", "observation.images.back_wrist"]
    aug_nojit = ext.TowerE1Augment(non_wrist_keys=keys[:1], all_keys=keys, jitter_p=0.0)
    torch.manual_seed(0)
    for k in keys[1:]:
        assert torch.equal(aug_nojit(k, x.clone()), x), "wrist camera must be unchanged without jitter"
    lb = aug_nojit(keys[0], x.clone())
    res["left_back_changed_without_jitter"] = bool(not torch.equal(lb, x))
    aug = ext.TowerE1Augment(non_wrist_keys=keys[:1], all_keys=keys)
    torch.manual_seed(1)
    n_changed = sum(int(not torch.equal(aug(keys[1], x.clone()), x)) for _ in range(400))
    res["wrist_jitter_applied_fraction_400"] = n_changed / 400  # expect ~0.5
    assert 0.4 < res["wrist_jitter_applied_fraction_400"] < 0.6

    # 4. On the real train dataset: install, item shapes/ranges, pickle round trip, spawn DataLoader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/tower_task32_e1", root=ds_root, delta_timestamps={"action": [i / 10 for i in range(16)]}, return_uint8=True)
    plain = ds[100]
    res["install"] = ext.install_aug(ds, aug)
    torch.manual_seed(2)
    t0 = time.perf_counter()
    items = [ds[100] for _ in range(20)]
    res["getitem_aug_ms_mean"] = (time.perf_counter() - t0) / 20 * 1000
    it = items[0]
    res["item_image_shapes"] = {k: list(it[k].shape) for k in keys}
    res["item_image_ranges"] = {k: [float(it[k].min()), float(it[k].max())] for k in keys}
    res["left_back_differs_from_plain_fraction_of_20"] = sum(int(not torch.equal(i[keys[0]], plain[keys[0]])) for i in items) / 20
    res["wrist_differs_from_plain_fraction_of_20"] = sum(int(not torch.equal(i[keys[1]], plain[keys[1]])) for i in items) / 20
    assert torch.equal(it["observation.state"], plain["observation.state"]) and torch.equal(it["action"], plain["action"])
    # column cache vs stock query: 200 random 16-row windows, plus every episode's padded tail via __getitem__
    h = ds.reader.hf_dataset
    g = np.random.default_rng(5)
    for _ in range(200):
        st = int(g.integers(0, len(h) - 16))
        idx = list(range(st, st + 16))
        assert torch.equal(torch.stack(h["action"][idx]), ds.reader._tower_col_cache["action"][torch.as_tensor(idx)])
    res["column_cache_windows_checked"] = 200
    ref = LeRobotDataset("local/tower_task32_e1", root=ds_root, delta_timestamps={"action": [i / 10 for i in range(16)]}, return_uint8=True)
    ends = [int(e) - 1 for e in ds.meta.episodes["dataset_to_index"]][:6]
    for e in ends + [0, 1000, 5000]:
        a, b2 = ds[e], ref[e]
        assert torch.equal(a["action"], b2["action"]) and torch.equal(a["action_is_pad"], b2["action_is_pad"]), e
    res["getitem_action_and_pad_equal_to_stock_rows"] = ends + [0, 1000, 5000]
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    for i in range(20):
        ds[i * 997]
    res["getitem_aug_cached_ms_mean_1thread"] = (time.perf_counter() - t0) / 20 * 1000
    ds2 = pickle.loads(pickle.dumps(ds))
    res["pickle_reader_class"] = type(ds2.reader).__name__
    assert res["pickle_reader_class"] == "TowerAugReader"
    dl = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=2, multiprocessing_context="spawn", shuffle=False)
    b = next(iter(dl))
    res["spawn_batch_shapes"] = {k: list(b[k].shape) for k in keys + ["observation.state", "action"]}
    del dl
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("TEST_TOWER_AUG_OK")


if __name__ == "__main__":
    main()
