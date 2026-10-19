"""Approximate TOWER Task3-2 operation scorer for v007 closed loops (the official scorer is not public).

Definitions follow official_docs results.md; thresholds follow the official sim config where it gives one.
- Planned operations per episode: G=2, P=2 (one grasp and one place per target in target_mapping).
- Grasp success: the target block's centre is >= 15 mm above its frame-0 height for >= 1.0 s (10 Hz samples).
- Place success: at 210 s the target is within placement_m 5 mm (3D) and placement_degrees 5 deg of its goal and
  moved < 2 mm over the last second. 10 / 15 mm variants are reported alongside.
- Task success: both places succeed (the stable final arrangement is approximated by the 1 s stillness check).
- ODR: operation 1 runs until the second target first rises 5 mm (or the end); operation 2 from then. A non-target
  movable block whose centre moves > 10 mm (max displacement from the window start) counts once per operation.
  Denominator per episode = G + P + 1 - task_success. Fixed bases are excluded.
- last_motion_s: last time any arm joint moved > 0.01 rad or a gripper > 2 mm within the preceding 1 s.
"""
import numpy as np
from scipy.spatial.transform import Rotation

ARM = np.r_[0:7, 8:15]
GRIP = np.array([7, 15])


def _angle_deg(qa, qb):
    return float((Rotation.from_quat(qa).inv() * Rotation.from_quat(qb)).magnitude() * 180 / np.pi)


def _first_lift(z, z0, mm=0.015, hold=10):
    up = (z - z0) >= mm
    run = 0
    for t, u in enumerate(up):
        run = run + 1 if u else 0
        if run >= hold:
            return t - hold + 1
    return None


def episode_metrics(scene, q, blocks, actions):
    T = len(blocks)
    targets = scene['target_mapping']
    b0 = blocks[0]
    grasp_t, grasp_ok, place = [], [], []
    for tm in targets:
        k = tm['block_index']
        t = _first_lift(blocks[:, k, 2], b0[k, 2])
        grasp_t.append(t)
        grasp_ok.append(t is not None)
        goal = np.asarray(tm['goal'])
        pe = float(np.linalg.norm(blocks[-1, k, :3] - goal[:3]))
        ae = _angle_deg(blocks[-1, k, 3:], goal[3:])
        still = float(np.linalg.norm(blocks[-1, k, :3] - blocks[max(0, T - 11), k, :3]))
        place.append({'block_id': tm['block_id'], 'pos_err_mm': pe * 1000, 'xy_err_mm': float(np.linalg.norm(blocks[-1, k, :2] - goal[:2]) * 1000),
                      'angle_err_deg': ae, 'moved_last_1s_mm': still * 1000,
                      **{f'pass_{mm}mm': bool(pe <= mm / 1000 and ae <= 5.0 and still <= 0.002) for mm in (5, 10, 15)}})
    t2 = T  # operation 2 starts when the second target first leaves its support by 5 mm (below the 10 mm disturbance threshold)
    if len(targets) > 1:
        k2 = targets[1]['block_index']
        above = np.nonzero(blocks[:, k2, 2] - b0[k2, 2] >= 0.005)[0]
        if len(above):
            t2 = int(above[0])
    windows = [(0, t2, targets[0]['block_index'])] + ([(t2, T, targets[1]['block_index'])] if t2 < T else [])
    movable = [tm['block_index'] for tm in targets]
    disturbed = 0
    for s, e, target in windows:
        for k in movable:
            if k == target or e - s < 1:
                continue
            seg = blocks[s:e, k, :3]
            if np.max(np.linalg.norm(seg - seg[0], axis=1)) > 0.010:
                disturbed += 1
    g = sum(grasp_ok)
    p5 = sum(p['pass_5mm'] for p in place)
    task = p5 == len(targets)
    moving = np.zeros(T, bool)
    for t in range(10, T):
        moving[t] = (np.abs(q[t, ARM] - q[t - 10, ARM]).max() > 0.01) or (np.abs(q[t, GRIP] - q[t - 10, GRIP]).max() > 0.002)
    last = int(np.nonzero(moving)[0][-1]) if moving.any() else 0
    cmd_moving = np.zeros(len(actions), bool)
    for t in range(10, len(actions)):
        cmd_moving[t] = np.abs(actions[t] - actions[t - 10]).max() > 1e-4
    last_cmd = int(np.nonzero(cmd_moving)[0][-1]) if cmd_moving.any() else 0
    return {'grasp_planned': len(targets), 'place_planned': len(targets), 'grasp_successes': int(g),
            'grasp_times_s': [None if t is None else t / 10 for t in grasp_t],
            'place_successes': int(p5), 'place_successes_10mm': int(sum(p['pass_10mm'] for p in place)),
            'place_successes_15mm': int(sum(p['pass_15mm'] for p in place)), 'placement': place,
            'task_success': bool(task), 'progress': f'{g + p5}/{2 * len(targets)}',
            'disturbed_block_occurrences': int(disturbed), 'odr_steps': int(2 * len(targets) + 1 - task),
            'last_motion_s': last / 10, 'last_commanded_motion_s': last_cmd / 10}


def aggregate(rows):
    if not rows:
        return {}
    G = sum(r['grasp_successes'] for r in rows); Gp = sum(r['grasp_planned'] for r in rows)
    P = sum(r['place_successes'] for r in rows); Pp = sum(r['place_planned'] for r in rows)
    out = {'episodes': len(rows), 'TSR': sum(r['task_success'] for r in rows) / len(rows), 'GSR': G / Gp, 'PSR': P / Pp,
           'LHPR': (G + P) / (Gp + Pp), 'ODR': sum(r['disturbed_block_occurrences'] for r in rows) / sum(r['odr_steps'] for r in rows),
           'PSR_10mm': sum(r['place_successes_10mm'] for r in rows) / Pp, 'PSR_15mm': sum(r['place_successes_15mm'] for r in rows) / Pp,
           'last_motion_s': [r['last_motion_s'] for r in rows], 'last_commanded_motion_s': [r['last_commanded_motion_s'] for r in rows]}
    return out
