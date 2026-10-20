"""Independent re-check of the E5 offline gate headline numbers (2026-10-19, resume review; CPU only).

usage: simulation-venv python -I recheck_gate.py DUMP.npz RESULTS.json
Written from scratch (does not import e5_offline_fk.py or pi05_v3_phase.py) to cross-check stage 2:
  - the dump's sha256 equals the one recorded in its .sha256.json manifest and in the results file;
  - FK: MuJoCo proxy scene.mjb, world frame, back-gripper centre = mean of back_gripper_link1/link2 body positions,
    command layout [left q1..q7, left grip, back q1..q7, back grip] (indices 0-6 and 8-14 are arm joints);
  - commands clipped to the published action bounds of the 10 Hz track; m128 reference = clip(mean of 128 draws);
  - events: hysteresis written out by hand (close: grip < 0.05 m while open; open: grip > 0.07 m while closed),
    started from the recorded counter state at the chunk start (dump field counter0[0]: 1 closed, 0 open, -1 unknown);
  - gate: median 3D |FK(zero1) - FK(m128)| at the recorded event index per window type, and the fraction of windows
    whose zero1 event list equals the m128 event list.
Prints one JSON line RECHECK {...} with the recomputed values and whether each matches the results file (1e-6 mm).
Reads only the dump (validation-split windows); opens no HDF5 and no test-split data.
"""
import sys
import json
import hashlib
import pathlib
import numpy as np
import mujoco

B = pathlib.Path('/nvme4/tower-challenge-training')
dump_path, results_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
with open(dump_path, 'rb') as fh:
    dump_sha = hashlib.file_digest(fh, 'sha256').hexdigest()
manifest = json.loads(dump_path.with_suffix('.sha256.json').read_text())
results = json.loads(results_path.read_text())

track = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
lo = np.asarray(track['action_lower'], np.float32)
hi = np.asarray(track['action_upper'], np.float32)
model = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
data = mujoco.MjData(model)
names = [f'left_joint{j}' for j in range(1, 8)] + [f'back_joint{j}' for j in range(1, 8)]
qadr = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
cmd_idx = list(range(0, 7)) + list(range(8, 15))


def gripper_centre_mm(cmd):
    data.qpos[:] = model.qpos0
    for a, i in zip(qadr, cmd_idx):
        data.qpos[a] = cmd[i]
    mujoco.mj_kinematics(model, data)
    return 500.0 * (data.body('back_gripper_link1').xpos + data.body('back_gripper_link2').xpos)


def event_list(chunk, state0):
    closed = None if state0 < 0 else bool(state0)
    out = []
    for k, x in enumerate(chunk):
        g = float(x[15])
        if closed is None:          # unknown start: EventCounter initialises from the first command (0.06 m)
            closed = g < 0.06
            continue
        if not closed and g < 0.05:
            closed = True
            out.append((k, 'close'))
        elif closed and g > 0.07:
            closed = False
            out.append((k, 'open'))
    return out


z = np.load(dump_path)
meta = z['meta']
kinds, d_w, same_w = [], [], []
unknown_start = 0
for w in range(len(meta)):
    ei, kc, block, back, t, r = (int(v) for v in meta[w])
    kinds.append('grasp' if kc == 0 else 'release')
    zero1 = np.clip(z['zero1'][w].astype(np.float32), lo, hi)
    m128 = np.clip(z['m128'][w].mean(0), lo, hi)
    d_w.append(float(np.linalg.norm(gripper_centre_mm(zero1[back]) - gripper_centre_mm(m128[back]))))
    c0 = int(z['counter0'][w][0])
    unknown_start += c0 < 0
    same_w.append(event_list(zero1, c0) == event_list(m128, c0))
dist = {k: [d for d, kk in zip(d_w, kinds) if kk == k] for k in ('grasp', 'release')}
same = {k: [s for s, kk in zip(same_w, kinds) if kk == k] for k in ('grasp', 'release')}

# per-window comparison with the results file (field w = window index in the dump)
per_window = results['windows']
assert len(per_window) == len(meta)
devs, ev_mismatch, kind_mismatch = [], 0, 0
for row in per_window:
    w = int(row['w'])
    kind_mismatch += row['kind'] != kinds[w]
    devs.append(abs(row['zero1_vs_m128_mm'] - d_w[w]))
    ev_mismatch += bool(row['zero1_events_identical']) != same_w[w]
out = dict(
    dump_sha256=dump_sha, dump_sha_matches_manifest=dump_sha == manifest['sha256'],
    dump_sha_matches_results=dump_sha == results.get('dump_sha256'),
    windows=len(meta), windows_by_kind={k: len(v) for k, v in dist.items()}, unknown_start_windows=int(unknown_start),
    median_zero1_vs_m128_mm={k: round(float(np.median(v)), 3) for k, v in dist.items()},
    zero1_events_identical_frac={k: round(float(np.mean(v)), 4) for k, v in same.items()},
    zero1_events_identical_all=round(float(np.mean(same['grasp'] + same['release'])), 4),
    max_abs_dev_vs_results_mm=float(max(devs)), event_flag_mismatches_vs_results=int(ev_mismatch),
    kind_mismatches_vs_results=int(kind_mismatch),
    gate_recomputed=bool(max(np.median(dist['grasp']), np.median(dist['release'])) <= 0.5
                         and np.mean(same['grasp'] + same['release']) >= 0.95))
print('RECHECK', json.dumps(out), flush=True)
