"""D0 labels: phase-aligned pre-convergence frames and their block/goal/arm quantities (CPU, simulation venv).

usage: d0_labels.py [--out labels/d0_labels_v1] [--window approach:2.5:4.5 --window transport:5.5:7.5]
                    [--allow-post-convergence]

For every train and validation demonstration (never test; Split guard), every placed block (1 = first placed,
2 = second) and every window, one row per delta on a 0.1 s grid: the 10 Hz prepared frame nearest to
t_event - delta (event = last grasp_center_verified of the block for 'approach', last 'released' for 'transport'),
and at that frame, in the world frame (mm):
  src_xy      the block's pose (sim/block_poses; approach: still on the source stack; transport: carried)
  src0_xy     the block's initial pose
  goal_xy     the block's target (sim.attrs target_mapping)
  tcp_now     back-gripper centre from the recorded joint state (MuJoCo proxy FK, as sampling_fk.py)
  cmd_now     same from the recorded command at the frame
  cmd_end     same from the recorded command 15 steps later (the expert's chunk end; expert reference only)
These are evaluation labels (no training use). Writes <out>.npz, <out>.json and <out>.sha256.json.
"""
import sys
import json
import argparse
import pathlib
import numpy as np
import h5py
import mujoco

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from d0_common import (B, HERE, BLOCKS, WINDOWS, DELTA_GRID_S, FRAME_TOL_S, CHUNK, Split, deltas, is_post_convergence,
                       write_manifest, yaw_from_quat, sha256_file)

m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]


def fk(q):
    """Back-gripper centre (world, m) from a 16-dim [left7, left_grip, back7, back_grip] vector (sampling_fk.py)."""
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2


def parse_windows(specs, allow_post):
    out = []
    for s in specs:
        name, lo, hi = s.split(':')
        lo, hi = float(lo), float(hi)
        assert name in WINDOWS, name
        post = is_post_convergence(name, lo)
        if post and not allow_post:
            raise SystemExit(f'window {s} reaches post-convergence frames (< {name} t-{lo}s); '
                             'use --allow-post-convergence to label it as a diagnostic')
        label = name if (lo, hi) == (WINDOWS[name]['lo'], WINDOWS[name]['hi']) else f'{name}_{lo:g}_{hi:g}'
        out.append(dict(label=label, kind=name, lo=lo, hi=hi, post_convergence=post))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(HERE / 'labels' / 'd0_labels_v1'))
    ap.add_argument('--window', action='append', default=None)
    ap.add_argument('--allow-post-convergence', action='store_true')
    args = ap.parse_args()
    specs = args.window or [f"{k}:{w['lo']}:{w['hi']}" for k, w in WINDOWS.items()]
    windows = parse_windows(specs, args.allow_post_convergence)
    split = Split()
    episodes = split.train + split.validation
    rows, info = [], {}
    for ei, e in enumerate(episodes):
        with h5py.File(split.hdf5(e), 'r') as h:
            a = h['sim'].attrs
            ev = json.loads(a['events_json'])
            tm = {g['block_index']: g for g in json.loads(a['target_mapping'])}
            ids = json.loads(a['block_ids']) if isinstance(a['block_ids'], str) else list(a['block_ids'])
            t = h['sim/time'][:]
            bp = h['sim/block_poses'][:].astype(np.float64)
            ph = h['sim/task_phase'][:]
        pr = split.prepared(e)
        si = np.load(pr / 'source_indices.npy')
        times = np.load(pr / 'times.npy')
        state = np.load(pr / 'state.npy').astype(np.float64)
        actions = np.load(pr / 'actions.npy').astype(np.float64)
        assert np.allclose(times, t[si], atol=1e-9), e
        for blk, (bi, bid) in BLOCKS.items():
            assert ids[bi] == bid, (e, ids)
        rel_first = {}
        for x in ev:
            if x['event'] == 'released' and x.get('block_id') not in rel_first:
                rel_first[x['block_id']] = x['time']
        order = sorted(rel_first, key=rel_first.get)
        assert order[:2] == [BLOCKS[1][1], BLOCKS[2][1]], (e, order)
        einfo = dict(split=split.split_of(e), n_frames=int(len(times)), events={})
        for blk, (bi, bid) in BLOCKS.items():
            ev_t = {}
            for kind, w in WINDOWS.items():
                hits = [x['time'] for x in ev if x.get('block_id') == bid and x['event'] == w['event']]
                ev_t[kind] = dict(t=float(hits[-1]), count=len(hits))
            einfo['events'][str(blk)] = ev_t
            goal = np.asarray(tm[bi]['goal'][:2]) * 1000
            for wi, win in enumerate(windows):
                tev = ev_t[win['kind']]['t']
                for dl in deltas(win['kind'], DELTA_GRID_S, win['lo'], win['hi']):
                    f = int(np.argmin(np.abs(times - (tev - dl))))
                    if abs(times[f] - (tev - dl)) > FRAME_TOL_S or f + CHUNK - 1 >= len(actions) or f < 1:
                        continue
                    r = int(si[f])
                    rows.append(dict(
                        ep=ei, block=blk, window=wi, delta=float(dl), frame=f, row=r, t=float(times[f]), t_event=tev,
                        phase=int(ph[r]), src_xy=bp[r, bi, :2] * 1000, src_yaw=yaw_from_quat(bp[r, bi, 3:7]),
                        src0_xy=bp[0, bi, :2] * 1000, goal_xy=goal,
                        tcp_now=fk(state[f, :16]) * 1000, cmd_now=fk(actions[f, :16]) * 1000,
                        cmd_end=fk(actions[f + CHUNK - 1, :16]) * 1000))
        info[e] = einfo
        print('LABELS', e[8:14], einfo['split'], {b: {k: round(v['t'], 2) for k, v in x.items()} for b, x in einfo['events'].items()}, flush=True)
    opened = split.assert_clean()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(out.with_suffix('.npz'), episodes=np.array(episodes), windows=np.array([w['label'] for w in windows]),
                        window_kind=np.array([w['kind'] for w in windows]), **arr)
    meta = dict(
        what='D0 phase-aligned frame labels (evaluation only; no training use)',
        protocol_sha256=split.sha256, opened_episodes=opened, test_episodes_opened=0,
        windows=windows, delta_grid_s=DELTA_GRID_S, frame_tolerance_s=FRAME_TOL_S, rows=len(rows),
        units='mm (world frame, environment_world_meters x1000); yaw deg', episodes=info,
        code={p.name: sha256_file(p) for p in [HERE / 'd0_labels.py', HERE / 'd0_common.py']},
        mjb_sha256=sha256_file(B / 'evaluation/simulation/converted/scene.mjb'))
    out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    write_manifest(out.parent / (out.name + '.sha256.json'), [out.with_suffix('.npz'), out.with_suffix('.json')],
                   dict(protocol_sha256=split.sha256, opened_episodes=opened))
    print('D0_LABELS_DONE', out.with_suffix('.npz'), len(rows), 'rows', len(opened), 'episodes opened (no test)', flush=True)


if __name__ == '__main__':
    main()
