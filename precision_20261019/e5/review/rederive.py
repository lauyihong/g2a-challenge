"""Adversarial review (2026-10-19): independent re-derivation of the E5 gate numbers from the dump. CPU only."""
import sys, json, pathlib
sys.dont_write_bytecode = True
import numpy as np, mujoco
B = pathlib.Path("/nvme4/tower-challenge-training")
D = B / "evaluation/precision_20261019/e5"
z = np.load(D / "offline/e5_dump_pi05v3_G_events_s42_cont7500_lr5e6_20261015__final.npz")
tr = json.loads((B / "closed_loop_20261012/task3-2_track_10hz.json").read_text())
lo, hi = np.asarray(tr["action_lower"], np.float32), np.asarray(tr["action_upper"], np.float32)
m = mujoco.MjModel.from_binary_path(str(B / "evaluation/simulation/converted/scene.mjb"))
d = mujoco.MjData(m)
names = [m.joint(i).name for i in range(m.njnt)]
back = [m.jnt_qposadr[m.joint("back_joint%d" % (j + 1)).id] for j in range(7)]
left = [m.jnt_qposadr[m.joint("left_joint%d" % (j + 1)).id] for j in range(7)]
def fk(c):
    c = np.clip(np.asarray(c, np.float64), lo, hi)
    d.qpos[:] = m.qpos0
    d.qpos[left] = c[0:7]; d.qpos[back] = c[8:15]
    mujoco.mj_forward(m, d)
    return 500.0 * (d.xpos[m.body("back_gripper_link1").id] + d.xpos[m.body("back_gripper_link2").id])
def evs(chunk, c0):
    closed = None if c0[0] < 0 else bool(c0[0]); out = []
    for k, x in enumerate(chunk):
        g = float(x[15])
        if closed is None:
            closed = g < 0.06; continue
        if (not closed) and g < 0.05: closed = True; out.append((k, "close"))
        elif closed and g > 0.07: closed = False; out.append((k, "open"))
    return out
meta = z["meta"]; res = {"release": [], "grasp": []}; evsame = []; m8 = {"release": [], "grasp": []}
dup = 0; rec_evt_ok = 0; maxrad = []
for w in range(len(meta)):
    ei, kc, blk, bk, t, r = map(int, meta[w]); kind = "grasp" if kc == 0 else "release"
    m128 = z["m128"][w].astype(np.float64); mean = m128.mean(0); z1 = z["zero1"][w].astype(np.float64)
    dup += int(np.any([np.array_equal(m128[0], m128[16 * b]) for b in range(1, 8)]))
    ref = fk(mean[bk]); res[kind].append(float(np.linalg.norm(fk(z1[bk]) - ref)))
    c0 = z["counter0"][w]
    evsame.append(evs(np.clip(z1, lo, hi), c0) == evs(np.clip(mean, lo, hi), c0))
    rec = z["rec"][w]; rec_evt_ok += int(any(k == bk for k, _ in evs(rec, c0)))
    s8 = z["s8"][w].astype(np.float64)
    m8[kind].append(float(np.median([np.linalg.norm(fk(s8[j].mean(0)[bk]) - ref) for j in range(s8.shape[0])])))
    J = list(range(7)) + list(range(8, 15)); maxrad.append(float(np.abs(z1 - mean)[:, J].max()))
out = dict(windows=len(meta), median_zero1_vs_m128_mm={k: round(float(np.median(v)), 3) for k, v in res.items()},
           min_zero1_vs_m128_mm={k: round(float(np.min(v)), 3) for k, v in res.items()},
           zero1_events_identical_frac=round(float(np.mean(evsame)), 4),
           mean8_vs_m128_median_mm={k: round(float(np.median(v)), 3) for k, v in m8.items()},
           m128_duplicate_batches=dup, recorded_event_at_back=rec_evt_ok,
           zero1_vs_m128_joint_rad_max_median=round(float(np.median(maxrad)), 4),
           zero1_det_all=bool(z["zero1_det"].all()), episodes=[str(e)[8:14] for e in z["episodes"]])
print(json.dumps(out))
(D / "review/rederive.json").write_text(json.dumps(out, indent=1))
