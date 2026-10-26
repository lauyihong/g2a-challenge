"""learn-from-experts prior and program plan for Task5 (rax-t5-20261026, CPU). Reads TRAIN lowdim exports only.

Per train demo and per insertion target k: the generator's phase times (approach, close, lift, transport, place,
release, push, settle, park), the working arm, the commanded tool path (FK of leader/qpos) in the target block's frame
at approach start (approach..transport) and in the world (place..end), the block pose in the gripper frame after the
grasp (in-hand offset), the observed gripper widths (official observation channel) after the grasp and after the release.
Aggregates per variant and target slot: spreads across demos (does a block-frame grasp + world-frame insertion explain
the demos?).

The plan per variant: the template = the train demo of median length (ties: first by name); its 30 Hz commands, the
segment boundaries per target from its own phase events, and the target's reference pose at approach start.
Nothing from validation / test or the simulator is used.
Outputs: OUT/prior_t5_summary.json, PROG/plan_t5.json, PROG/plan_<variant>.npz
usage: python prior_plan_t5.py LOWDIM_DIR OUT_DIR PROGRAM_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'program'))
from kin2 import Arm, quat_xyzw_to_mat, rot_log  # noqa: E402

VARIANTS = ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3')
ARMS = {0: Arm('left'), 1: Arm('back')}
GRIP = {0: 7, 1: 15}
PHASES = ('approach', 'close', 'lift', 'transport', 'place', 'release', 'push', 'settle', 'park')


def jl(x):
    return json.loads(x) if isinstance(x, str) else x


def load(npz):
    z = np.load(npz, allow_pickle=True)
    A = json.loads(npz.with_suffix('.json').read_text())
    S = A['sim_attrs']
    return dict(split=A['split'], stem=A['stem'], cmd=z['leader__qpos'].astype(np.float64),
                q=z['observations__qpos'].astype(np.float64), ctrl=z['sim__controller_qpos'].astype(np.float64),
                eef=z['observations__eef'].astype(np.float64), B=z['sim__block_poses'].astype(np.float64),
                t=z['sim__time'].astype(np.float64), events=jl(S['events_json']), tm=jl(S['target_mapping']),
                ids=jl(S['block_ids']), fixed=jl(S['block_fixed_on_table']), sha=hashlib.sha256(npz.read_bytes()).hexdigest())


def phase_frames(d, bid):
    """First frame of each phase of one target (30 Hz rows, from the generator's own event times)."""
    out = {}
    for e in d['events']:
        if e.get('block_id') != bid:
            continue
        if e.get('event') == 'phase' and e['phase'] not in out:
            out[e['phase']] = int(round(e['time'] * 30))
        if e.get('event') == 'grasp_contact_latched' and 'latched' not in out:
            out['latched'] = int(round(e['time'] * 30))
        if e.get('event') == 'released' and 'released' not in out:
            out['released'] = int(round(e['time'] * 30))
    return out


def planar(pose):
    return pose[:3].copy(), quat_xyzw_to_mat(pose[3:])


def yaw_of_R(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def main(low, out, prog):
    low, out, prog = Path(low), Path(out), Path(prog)
    out.mkdir(parents=True, exist_ok=True)
    summary, plan_json = {}, {}
    for v in VARIANTS:
        files = sorted((low / v).glob('*.npz'))
        demos = [load(f) for f in files]
        train = [d for d in demos if d['split'] == 'train']
        assert len(train) == 44, (v, len(train), sorted({d['split'] for d in demos}))
        tm0 = train[0]['tm']
        nk = len(tm0)
        slots = []
        for k in range(nk):
            bid, arm_i, bi = tm0[k]['block_id'], tm0[k]['arm'], tm0[k]['block_index']
            arm = ARMS[arm_i]
            rec = dict(paths_blk=[], paths_world=[], inhand=[], w_after_grasp=[], w_after_release=[], frames=[],
                       block0=[], ctrl_latched=[], eef_minus_fk=[])
            for d in train:
                t = d['tm'][k]
                assert (t['block_id'], t['arm'], t['block_index']) == (bid, arm_i, bi)
                f = phase_frames(d, bid)
                rec['frames'].append(f)
                p0, R0 = planar(d['B'][f['approach'], bi])
                rec['block0'].append(d['B'][f['approach'], bi].copy())
                path = []
                for i in range(f['approach'], f['transport'] + 1):
                    pc, Rc = arm.fk(d['cmd'][i, arm.cols])
                    path.append(np.r_[R0.T @ (pc - p0), yaw_of_R(R0.T @ Rc)])
                rec['paths_blk'].append(np.array(path))
                end = f.get('park', len(d['cmd']) - 1)
                wp = []
                for i in range(f['place'], end + 1):
                    pc, Rc = arm.fk(d['cmd'][i, arm.cols])
                    wp.append(np.r_[pc, rot_log(Rc)])
                rec['paths_world'].append(np.array(wp))
                # in-hand pose at transport start (observed joints): block in the gripper_base frame
                i = f['transport']
                pg, Rg = arm.fk(d['q'][i, arm.cols])
                pb, Rb = planar(d['B'][i, bi])
                rec['inhand'].append(np.r_[Rg.T @ (pb - pg), rot_log(Rg.T @ Rb)])
                rec['w_after_grasp'].append(float(d['q'][f['transport'], GRIP[arm_i]]))
                rec['w_after_release'].append(float(d['q'][min(f['released'] + 15, len(d['q']) - 1), GRIP[arm_i]]))
                rec['ctrl_latched'].append(float(d['ctrl'][f['transport'], GRIP[arm_i]]))
                # official observations/eef vs our FK of the observed joints (fixed tool transform expected)
                e = d['eef'][f['transport']]
                eo = e[:7] if arm_i == 0 else e[7:]
                rec['eef_minus_fk'].append((eo[:3] - pg).tolist())
            L = min(len(p) for p in rec['paths_blk'])
            # align block-frame paths at the close frame (approach durations differ slightly)
            rel_close = [r['close'] - r['approach'] for r in rec['frames']]
            m = min(rel_close)
            Pb = np.stack([p[c - m:c + (L - max(rel_close))] for p, c in zip(rec['paths_blk'], rel_close)])
            Lw = min(len(p) for p in rec['paths_world'])
            Pw = np.stack([p[:Lw] for p in rec['paths_world']])
            ih = np.array(rec['inhand'])
            b0 = np.array(rec['block0'])
            durs = {n: [(r[n] - r['approach']) / 30 for r in rec['frames'] if n in r] for n in PHASES + ('latched', 'released')}
            slots.append(dict(
                k=k, block_id=bid, block_index=bi, arm='left' if arm_i == 0 else 'back',
                phase_rel_s={n: dict(min=float(np.min(x)), max=float(np.max(x))) for n, x in durs.items() if x},
                approach_start_s=dict(min=min(r['approach'] for r in rec['frames']) / 30, max=max(r['approach'] for r in rec['frames']) / 30),
                grasp_path_blockframe_sd_mm=dict(at_close=(Pb[:, m, :3].std(0) * 1000).round(3).tolist(),
                                                 max_close_to_transport=float(Pb[:, m:, :3].std(0).max() * 1000),
                                                 yaw_sd_deg_at_close=float(np.degrees(Pb[:, m, 3].std()))),
                tool_at_close_blockframe_mm=(Pb[:, m, :3].mean(0) * 1000).round(2).tolist(),
                world_path_place_to_park_sd_mm=dict(max=float(Pw[..., :3].std(0).max() * 1000), median=float(np.median(Pw[..., :3].std(0)) * 1000)),
                inhand_mm=dict(mean=(ih[:, :3].mean(0) * 1000).round(2).tolist(), sd=(ih[:, :3].std(0) * 1000).round(3).tolist(),
                               rot_sd_deg=(np.degrees(ih[:, 3:].std(0))).round(3).tolist()),
                source_pose_spread_mm=(b0[:, :3].std(0) * 1000).round(3).tolist(),
                source_pose_range_mm=((b0[:, :3].max(0) - b0[:, :3].min(0)) * 1000).round(3).tolist(),
                obs_width_after_grasp_m=dict(min=min(rec['w_after_grasp']), max=max(rec['w_after_grasp'])),
                obs_width_after_release_m=dict(min=min(rec['w_after_release']), max=max(rec['w_after_release'])),
                ctrl_width_latched_m=dict(min=min(rec['ctrl_latched']), max=max(rec['ctrl_latched'])),
                eef_minus_fk_mm=dict(mean=(np.mean(rec['eef_minus_fk'], 0) * 1000).round(3).tolist(),
                                     sd=(np.std(rec['eef_minus_fk'], 0) * 1000).round(4).tolist())))
        lens = [len(d['cmd']) for d in train]
        med = sorted(lens)[len(lens) // 2]
        tpl = next(d for d in sorted(train, key=lambda d: d['stem']) if len(d['cmd']) == med)
        segs = []
        for k, t in enumerate(tpl['tm']):
            f = phase_frames(tpl, t['block_id'])
            segs.append(dict(k=k, block_id=t['block_id'], block_index=int(t['block_index']), arm=int(t['arm']), frames=f,
                             ref_pose=tpl['B'][f['approach'], t['block_index']].tolist(), goal=t['goal']))
        bounds = [s['frames']['approach'] if k else 0 for k, s in enumerate(segs)] + [len(tpl['cmd'])]
        for k, s in enumerate(segs):
            s['row0'], s['row1'] = bounds[k], bounds[k + 1]
        np.savez_compressed(prog / f'plan_{v}.npz', cmd=tpl['cmd'], q=tpl['q'], blocks=tpl['B'][:: 1], q0=tpl['q'][0])
        plan_json[v] = dict(template_episode=tpl['stem'], template_npz_sha256=tpl['sha'], n_rows=int(len(tpl['cmd'])),
                            duration_s=len(tpl['cmd']) / 30, train_length_rows=dict(min=min(lens), median=med, max=max(lens)),
                            block_ids=tpl['ids'], block_fixed_on_table=tpl['fixed'], segments=segs,
                            plan_npz_sha256=hashlib.sha256((prog / f'plan_{v}.npz').read_bytes()).hexdigest(),
                            source='SimData train split only (isaaclab_tower lowdim_t45 export of the official HDF5)')
        summary[v] = dict(n_train=len(train), slots=slots, template=tpl['stem'],
                          train_files_sha256=hashlib.sha256(''.join(sorted(d['sha'] for d in train)).encode()).hexdigest())
        print(v, 'template', tpl['stem'], med, [(s['block_id'], s['arm'], s['row0'], s['row1']) for s in segs], flush=True)
    (out / 'prior_t5_summary.json').write_text(json.dumps(summary, indent=1))
    (prog / 'plan_t5.json').write_text(json.dumps(plan_json, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
