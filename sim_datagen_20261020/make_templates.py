"""Per-demo teacher templates from split['train'] only (D1, user-approved 2026-10-20 "D1现在开工写代码").

Runs on Aliyun (simulation venv: h5py + numpy; kinematics via kin_np, no MuJoCo needed). Reads HDF5 + prepared
source_indices of the 40 train episodes; split['validation'] and split['test'] are never opened (audit hook).
  /nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python -I make_templates.py
Writes templates/<episode>.npz (10 Hz arrays) + templates/index.json (phase segments, per-block grasp/place facts)
+ templates/stats.json (train aggregates the teacher uses).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kin_np import BackArm, rot_log  # noqa: E402

B = Path('/nvme4/tower-challenge-training')
C = B / 'comparison'
HDF = B / 'data/data/task3-2_vertical_stacking_2'
OUT = HERE / 'templates'

protocol_bytes = (C / 'data_protocol.json').read_bytes()
PROTOCOL_SHA = hashlib.sha256(protocol_bytes).hexdigest()
assert PROTOCOL_SHA == (C / 'data_protocol.sha256').read_text().split()[0], 'data_protocol.json changed'
SPLIT = json.loads(protocol_bytes)['split']
TRAIN = list(SPLIT['train'])
FORBIDDEN = frozenset(SPLIT['test']) | frozenset(SPLIT['validation'])
assert len(TRAIN) == 40 and not (FORBIDDEN & set(TRAIN))


def _audit(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if any(t in path for t in FORBIDDEN):
            raise RuntimeError(f'non-train file opened: {path}')


sys.addaudithook(_audit)
import h5py  # noqa: E402

arm = BackArm()


def segments(phase10, names):
    out, s = [], 0
    for i in range(1, len(phase10) + 1):
        if i == len(phase10) or phase10[i] != phase10[s]:
            out.append(dict(phase=names[int(phase10[s])], code=int(phase10[s]), start=s, end=i))  # [start, end)
            s = i
    return out


def yaw_of(qxyzw):
    x, y, z, w = qxyzw
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main():
    OUT.mkdir(exist_ok=True)
    index, rows = {}, []
    for e in TRAIN:
        with h5py.File(HDF / f'{e}.hdf5', 'r') as f:
            lq = f['leader/qpos'][:].astype(np.float64)
            oq = f['observations/qpos'][:].astype(np.float64)
            blocks = f['sim/block_poses'][:].astype(np.float64)
            phase30 = f['sim/task_phase'][:]
            t30 = f['sim/time'][:]
            a = f['sim'].attrs
            tm = json.loads(a['target_mapping'])
            names = json.loads(a['phase_names'])
            events = json.loads(a['events_json']) if 'events_json' in a else []
        src = np.load(C / 'prepared' / e / 'source_indices.npy')
        T = len(src)
        cmd10, q10, b10, ph10, t10 = lq[src], oq[src], blocks[src], phase30[src].astype(np.int16), t30[src]
        gc_o = np.zeros((T, 3)); R_o = np.zeros((T, 3, 3)); gc_c = np.zeros((T, 3)); R_c = np.zeros((T, 3, 3))
        for i in range(T):
            gc_o[i], R_o[i] = arm.fk(q10[i, 8:15])
            gc_c[i], R_c[i] = arm.fk(cmd10[i, 8:15])
        np.savez_compressed(OUT / f'{e}.npz', cmd10=cmd10, q10=q10, blocks10=b10, phase10=ph10, t10=t10, src=src,
                            gc_obs=gc_o, R_obs=R_o, gc_cmd=gc_c, R_cmd=R_c)
        segs = segments(ph10, names)
        per_block = []
        for slot, x in enumerate(tm):
            k = x['block_index']
            goal = np.asarray(x['goal'])
            # 10 Hz events: close = first cmd15 < 0.05 after previous block done; open = first cmd15 >= 0.06 after close
            start = per_block[-1]['open10'] if per_block else 0
            close = start + int(np.argmax(cmd10[start:, 15] < 0.05))
            opn = close + int(np.argmax(cmd10[close:, 15] >= 0.06))
            lifted = close + int(np.argmax(b10[close:, k, 2] - b10[0, k, 2] > 0.010))
            r = opn - 1
            # in-hand offset of the block in the gripper_base frame (observed q), at lift and just before release
            def inhand(i):
                return (R_o[i].T @ (b10[i, k, :3] - gc_o[i])).tolist()
            per_block.append(dict(
                slot=slot, block_index=k, block_id=x['block_id'], close10=close, open10=opn, lifted10=lifted,
                block0=b10[0, k].tolist(), yaw0_deg=np.degrees(yaw_of(b10[0, k, 3:])), goal=goal.tolist(),
                gc_minus_block_at_close_world_mm=((gc_o[close] - b10[close, k, :3]) * 1000).tolist(),
                cmd_gc_minus_block_at_close_world_mm=((gc_c[close] - b10[close, k, :3]) * 1000).tolist(),
                inhand_at_lift_mm=(np.array(inhand(min(lifted + 5, T - 1))) * 1000).tolist(),
                inhand_before_release_mm=(np.array(inhand(r)) * 1000).tolist(),
                block_minus_goal_before_release_mm=((b10[r, k, :3] - goal[:3]) * 1000).tolist(),
                block_minus_goal_final_mm=((b10[-1, k, :3] - goal[:3]) * 1000).tolist(),
                track_err_close_mm=((gc_o[close] - gc_c[close]) * 1000).tolist(),
                track_err_release_mm=((gc_o[r] - gc_c[r]) * 1000).tolist(),
                close_cmd_profile=cmd10[close - 2:close + 25, 15].tolist(),
                open_cmd_profile=cmd10[opn - 2:opn + 15, 15].tolist(),
                R_grasp_vs_block_deg=float(np.degrees(np.linalg.norm(rot_log(R_o[close])))),
            ))
        index[e] = dict(T=T, duration_s=float(t10[-1] - t10[0]), segments=segs, blocks=per_block,
                        left_cmd_const=bool(np.ptp(cmd10[:, :8], 0).max() < 1e-9), names=names, n_events=len(events))
        rows.append(per_block)
        print(e[:14], T, [s['phase'][:4] for s in segs][:30], flush=True)
    stats = {}
    for slot in (0, 1):
        for key in ('gc_minus_block_at_close_world_mm', 'cmd_gc_minus_block_at_close_world_mm', 'inhand_at_lift_mm',
                    'inhand_before_release_mm', 'block_minus_goal_before_release_mm', 'block_minus_goal_final_mm',
                    'track_err_close_mm', 'track_err_release_mm'):
            v = np.array([r[slot][key] for r in rows])
            stats[f'block{slot + 1}/{key}'] = dict(mean=v.mean(0).round(3).tolist(), sd=v.std(0).round(3).tolist())
    (OUT / 'index.json').write_text(json.dumps(index))
    (OUT / 'stats.json').write_text(json.dumps(dict(data_protocol_sha256=PROTOCOL_SHA, n=len(TRAIN), stats=stats), indent=1))
    print('STATS', json.dumps(stats))
    print('TEMPLATES_OK', len(TRAIN))


if __name__ == '__main__':
    main()
