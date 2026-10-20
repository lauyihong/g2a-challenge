"""CPU test of the D1 teacher in a kinematic mock world (no physics, no rendering).

Mock: measured joints = label - template tracking offset (cmd10 - q10 at the same template frame) [+ optional joint
bias to exercise the gates]; a block is static until the template's lift starts, then rigidly carried with the
template's in-hand drift, and left where it is at release.  Checks per scene: IK ok, joint deltas bounded, gripper /
left-arm channels identical to the template, label smoothness, grasp error at close, landing xy error vs goal.

usage: python -I test_teacher_kinematic.py --scenes scenes_train_rand_v1_candidates [--bias-rad 0.002] [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kin_np import BackArm  # noqa: E402
from teacher import ARM, PH, Teacher, TeacherCfg, Template, quat_xyzw_to_mat  # noqa: E402


def mat_to_quat_xyzw(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])


def run_scene(scene, arm, tdir, bias, cfg):
    eid = scene['gen']['base_episode']
    tpl = Template.load(tdir / f'{eid}.npz', scene['target_mapping'])
    te = Teacher(tpl, arm, cfg)
    blocks = np.array(scene['block_poses0'], float)
    q = tpl.q10[0].copy()
    labels, attached = [], {}
    res = dict(scene=scene['episode'], case=scene['gen']['case'])
    steps = 0
    while not te.finished() and steps < 2000:
        label, executed, info = te.act(q, blocks)
        f = te.last_frame
        q = executed - (tpl.cmd10[f] - tpl.q10[f])
        q[ARM] += bias
        labels.append(label)
        pg, Rg = arm.fk(q[ARM])
        for b, (v0, Rbg, v_t0, n) in attached.items():
            tpg, tR = arm.fk(tpl.q10[f, ARM])
            v_t = tR.T @ (tpl.blocks10[f, b, :3] - tpg)
            blocks[b, :3] = pg + Rg @ (v0 + (v_t - v_t0))
            blocks[b, 3:] = mat_to_quat_xyzw(Rg @ Rbg)
        for n, op in enumerate(te.ops):
            if f == op.c and info['gate'] is None:  # close starts: grasp error (measured gc vs block-referenced target)
                tpg, tR = arm.fk(tpl.q10[op.c, ARM])
                v = tR.T @ (tpl.blocks10[op.c, op.block, :3] - tpg)
                res[f'grasp_err_mm_{n}'] = float(np.linalg.norm((blocks[op.block, :3] - Rg @ v - pg)[:2]) * 1e3)
            ls = op.c + int(np.argmax(tpl.phase10[op.c:] == PH['lift']))
            if f == ls and op.block not in attached and info['gate'] is None:
                Rb = quat_xyzw_to_mat(blocks[op.block, 3:])
                tpg, tR = arm.fk(tpl.q10[f, ARM])
                v_t = tR.T @ (tpl.blocks10[f, op.block, :3] - tpg)
                attached[op.block] = (Rg.T @ (blocks[op.block, :3] - pg), Rg.T @ Rb, v_t, n)
            if f == op.r and op.block in attached and info['gate'] is None:
                res[f'land_err_mm_{n}'] = float(np.linalg.norm(blocks[op.block, :2] - op.goal[:2]) * 1e3)
                del attached[op.block]
        steps += 1
    L = np.array(labels)
    assert steps < 2000, 'teacher did not finish'
    T = len(tpl.cmd10)
    res['frames'] = len(L)
    res['extra_frames'] = len(L) - T
    res['gripper_identical'] = bool(set(np.round(L[:, 15], 6)) <= set(np.round(tpl.cmd10[:, 15], 6)))
    res['left_identical'] = bool(np.allclose(L[:, :8], tpl.cmd10[0, :8]))
    jump = np.abs(np.diff(L[:, ARM], axis=0)).max()
    res['max_jump_rad'] = float(jump)
    res['tpl_max_jump_rad'] = float(np.abs(np.diff(tpl.cmd10[:, ARM], axis=0)).max())
    res['max_delta_rad'] = float(max(np.abs(op.dg).max() for op in te.ops) if te.ops else 0)
    res['max_dp_rad'] = float(max(np.abs(op.dp).max() for op in te.ops))
    res['ik_ok'] = all(o.get('ok', True) for o in te.log['ops'])
    res['gates_applied'] = sum(g['applied'] for g in te.log['gates'])
    res['warnings'] = len(te.log['warnings'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--templates', default=str(HERE / 'templates'))
    ap.add_argument('--bias-rad', type=float, default=0.0)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    arm = BackArm()
    rng = np.random.default_rng(1)
    files = sorted(Path(args.scenes).glob('tr_*.json'))
    if args.limit:
        files = files[::max(1, len(files) // args.limit)][:args.limit]
    rows, fails = [], []
    for p in files:
        scene = json.loads(p.read_text())
        bias = rng.normal(0, args.bias_rad, 7) if args.bias_rad > 0 else np.zeros(7)
        try:
            r = run_scene(scene, arm, Path(args.templates), bias, TeacherCfg())
        except Exception as ex:  # noqa: BLE001
            fails.append(dict(scene=p.stem, error=repr(ex)))
            print('FAIL', p.stem, repr(ex), flush=True)
            continue
        rows.append(r)
    keys = ['grasp_err_mm_0', 'grasp_err_mm_1', 'land_err_mm_0', 'land_err_mm_1', 'max_jump_rad', 'max_delta_rad',
            'max_dp_rad', 'extra_frames', 'gates_applied']
    summ = {k: dict(median=float(np.median([r[k] for r in rows if k in r])), max=float(np.max([r[k] for r in rows if k in r])))
            for k in keys if any(k in r for r in rows)}
    summ.update(n=len(rows), failures=fails, ik_all_ok=all(r['ik_ok'] for r in rows),
                gripper_all_identical=all(r['gripper_identical'] for r in rows), left_all_identical=all(r['left_identical'] for r in rows),
                jump_excess=[r['scene'] for r in rows if r['max_jump_rad'] > r['tpl_max_jump_rad'] + 0.03],
                warnings=sum(r['warnings'] for r in rows))
    by_case = {}
    for r in rows:
        by_case.setdefault(r['case'], []).append(max(r.get('land_err_mm_0', 0), r.get('land_err_mm_1', 0)))
    summ['land_err_max_by_case_mm'] = {k: float(np.max(v)) for k, v in by_case.items()}
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
