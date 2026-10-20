"""E6 (PLACEMENT_PRECISION_PLAN_20261019.md, rank 2): goal-corrected release labels -> comparison/prepared_relabel_v6.

Teacher-label rewrite approved by the user on 2026-10-19 (AGENTS.md, section "补充批准", item 1: action labels AND the
matching state[:,8:15] shift; both must be declared in the method description). Training copy = split['train'] only;
a separate eval-only copy of split['validation']; split['test'] is never opened (audit hook + explicit guards).

Interpreter (pinned): /nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python (mujoco 3.x; the openpi
venv's mujoco 2.3.7 cannot load evaluation/simulation/converted/scene.mjb).
  usage: python -I relabel_v6.py [--dry-run]

Spec (E6 verifier af440aed4fc5db9bf in workflow wf_51949181, corrections 5-7), per demo, for both moved blocks in
target_mapping order (block 7 is placed first, block 6 second, both by the back arm):
  lift_k = first raw (30 Hz) frame where block k is > 10 mm above its frame-0 height
  r_k    = last raw frame before leader/qpos[:,15] first reaches >= 0.06 after lift_k
  dp_k   = goal_xy(target_mapping[k]) - block_k_xy(r_k), WORLD frame (sim/block_poses == proxy world frame), clipped
           to a 6 mm norm; never observations/eef or the arm base frame
  dq_k   = 6-row damped least squares (lambda 1e-4): J^T (J J^T + lambda I)^-1 (dp_x, dp_y, 0, 0, 0, 0), J = MuJoCo
           proxy Jacobian w.r.t. back_joint1..7 at q = leader/qpos[r_k] of [back gripper centre position (mean of
           back_gripper_link1/2 body origins, as local_release_fk.py); back_gripper_base orientation]; z and
           orientation held
  asserts |FK(q_r + dq) - FK(q_r) - dp| < 0.1 mm (hard) and |(FK(q_obs_r) - block(r)) - train mean| < 1 mm (soft:
           exceedances listed; hard bound 4 x train RMS deviation, see the note in main())
  w_k(t) = smoothstep 0 -> 1 over [t_r - 2.0 s, t_r - 0.5 s]; 1 until retreat (first sim/task_phase == 9 after r_k);
           smoothstep 1 -> 0 over the following 1.0 s (sim time on the 30 Hz timeline)
  dq(t)  = sum_k w_k(t) dq_k on the 30 Hz timeline; the prepared 10 Hz frame i takes dq(source_indices[i]) and gets it
           added to actions[i, 8:15] (leader/qpos back arm) and state[i, 8:15] (observations/qpos back arm).
Everything else is bit-identical (asserted): left arm 0:7, gripper channels 7/15, lifter 16:18, every row with dq == 0,
images, phase, times, source indices, features (symlinked) and the pi05_v3_phase 'events' features. The E1
normalization (pi_normalization.npz of pi05v3_G_events_s42_cont7500_lr5e6_20261015) is only read, never recomputed.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

B = Path('/nvme4/tower-challenge-training')
C = B / 'comparison'
SRC = C / 'prepared'
OUT = C / 'prepared_relabel_v6'
HDF = B / 'data/data/task3-2_vertical_stacking_2'
MJB = B / 'evaluation/simulation/converted/scene.mjb'
E1_RUN = C / 'runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015'
E1_NORM = E1_RUN / 'pi_normalization.npz'
HERE = Path(__file__).resolve().parent

LIFT_M = 0.010
OPEN = 0.06
CLIP_M = 0.006
LAMBDA = 1e-4
RAMP_START_S, RAMP_FULL_S, RAMP_DOWN_S = 2.0, 0.5, 1.0
RETREAT = 9
FK_TOL_M = 1e-4
OFFSET_TOL_M = 1e-3
LINKED = ['images.npy', 'phase.npy', 'times.npy', 'source_indices.npy', 'features.npy', 'features.complete', 'audit.json']
REWRITTEN = ['actions.npy', 'state.npy']
ARM = slice(8, 15)
KEEP_COLS = np.r_[0:8, 15:18]

# ---- split hygiene: file lists come only from data_protocol.json; no test episode may ever be opened ----------------
protocol_bytes = (C / 'data_protocol.json').read_bytes()
PROTOCOL_SHA = hashlib.sha256(protocol_bytes).hexdigest()
assert PROTOCOL_SHA == (C / 'data_protocol.sha256').read_text().split()[0], 'data_protocol.json changed'
SPLIT = json.loads(protocol_bytes)['split']
TEST = frozenset(SPLIT['test'])
assert len(SPLIT['train']) == 40 and len(SPLIT['validation']) == 7 and len(TEST) == 8
assert not (TEST & set(SPLIT['train'])) and not (TEST & set(SPLIT['validation']))
OPENED = []


def _audit(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if any(t in path for t in TEST):
            raise RuntimeError(f'test-split file opened: {path}')


sys.addaudithook(_audit)


def guard(e):
    assert e not in TEST and (e in SPLIT['train'] or e in SPLIT['validation']), e
    OPENED.append(e)
    return e


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ---- MuJoCo proxy kinematics --------------------------------------------------------------------------------------
import mujoco  # noqa: E402
import h5py  # noqa: E402

sys.path.insert(0, str(B))
from pi05_v3_phase import episode_features  # noqa: E402  (numpy only; same arithmetic as training/serving)

MODEL = mujoco.MjModel.from_binary_path(str(MJB))
DATA = mujoco.MjData(MODEL)
QADR = [MODEL.jnt_qposadr[MODEL.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]
BACK_DOF = np.array([MODEL.jnt_dofadr[MODEL.joint(f'back_joint{j + 1}').id] for j in range(7)])
L1, L2 = MODEL.body('back_gripper_link1').id, MODEL.body('back_gripper_link2').id
GB = MODEL.body('back_gripper_base').id


def kin(q16):
    """Back gripper centre (world, m) and back_gripper_base rotation for a 16-vector [left7, lg, back7, bg]."""
    d = DATA
    d.qpos[:] = MODEL.qpos0
    for i, a in enumerate(QADR):
        d.qpos[a] = q16[i if i < 7 else i + 1]
    mujoco.mj_kinematics(MODEL, d)
    mujoco.mj_comPos(MODEL, d)
    return (d.xpos[L1] + d.xpos[L2]) / 2, d.xmat[GB].reshape(3, 3).copy()


def rotvec(R):
    """Rotation vector of a rotation matrix (small angles are all that occur here)."""
    cos = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(cos)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return v if ang < 1e-9 else v / np.sin(ang) * ang if np.sin(ang) > 1e-12 else v


def jacobian(q16):
    kin(q16)
    jp1, jp2, jr = np.zeros((3, MODEL.nv)), np.zeros((3, MODEL.nv)), np.zeros((3, MODEL.nv))
    mujoco.mj_jac(MODEL, DATA, jp1, None, DATA.xpos[L1].copy(), L1)
    mujoco.mj_jac(MODEL, DATA, jp2, None, DATA.xpos[L2].copy(), L2)
    mujoco.mj_jacBody(MODEL, DATA, None, jr, GB)
    return np.vstack([(jp1 + jp2)[:, BACK_DOF] / 2, jr[:, BACK_DOF]])


def jacobian_fd(q16, eps=1e-6):
    c0, R0 = kin(q16)
    J = np.zeros((6, 7))
    for j in range(7):
        q = np.array(q16, np.float64)
        q[8 + j] += eps
        c, R = kin(q)
        J[:3, j] = (c - c0) / eps
        J[3:, j] = rotvec(R @ R0.T) / eps
    return J


def dls(J, task):
    return J.T @ np.linalg.solve(J @ J.T + LAMBDA * np.eye(6), task)


# ---- per-episode relabel ------------------------------------------------------------------------------------------
def analyse(e, norm):
    guard(e)
    path = HDF / f'{e}.hdf5'
    with h5py.File(path, 'r') as f:
        lq = f['leader/qpos'][:].astype(np.float64)
        oq = f['observations/qpos'][:].astype(np.float64)
        blocks = f['sim/block_poses'][:].astype(np.float64)
        phase30 = f['sim/task_phase'][:]
        t30 = f['sim/time'][:]
        success = bool(f['sim/success'][-1])
        attrs = f['sim'].attrs
        tm = json.loads(attrs['target_mapping'])
        names = json.loads(attrs['phase_names'])
    assert names[RETREAT] == 'retreat'
    assert [x['block_index'] for x in tm] == [7, 6] and all(x['arm'] == 1 for x in tm), tm
    folder = SRC / e
    src = np.load(folder / 'source_indices.npy')
    times = np.load(folder / 'times.npy')
    actions = np.load(folder / 'actions.npy')
    state = np.load(folder / 'state.npy')
    assert np.array_equal(actions[:, :16], lq[src].astype(np.float32)) and np.array_equal(state[:, :16], oq[src].astype(np.float32))
    assert np.allclose(times, t30[src], atol=1e-9)
    T = len(t30)
    blocks_out, dq30 = [], np.zeros((T, 7))
    w30 = np.zeros((T, 2))
    for slot, x in enumerate(tm):
        k = x['block_index']
        goal = np.asarray(x['goal'], np.float64)
        z = blocks[:, k, 2] - blocks[0, k, 2]
        lift = int(np.argmax(z > LIFT_M))
        assert z[lift] > LIFT_M
        opened = lift + int(np.argmax(lq[lift:, 15] >= OPEN))
        assert lq[opened, 15] >= OPEN and opened > lift
        r = opened - 1
        assert (lq[lift:r + 1, 15] < OPEN).all()
        after = np.flatnonzero(phase30[r:] == RETREAT)
        assert len(after), f'{e}: no retreat after release of block {k}'
        ret = r + int(after[0])
        dp = goal[:2] - blocks[r, k, :2]
        raw_norm = float(np.linalg.norm(dp))
        dp = dp * min(1.0, CLIP_M / raw_norm) if raw_norm > 0 else dp
        q_r = lq[r]
        J = jacobian(q_r)
        J_fd = jacobian_fd(q_r)
        jac_err = float(np.abs(J - J_fd).max())
        assert jac_err < 1e-4, (e, k, jac_err)
        task = np.r_[dp, 0.0, 0.0, 0.0, 0.0]
        dq = dls(J, task)
        c0, R0 = kin(q_r)
        q1 = q_r.copy()
        q1[ARM] += dq
        c1, R1 = kin(q1)
        fk_res = (c1 - c0) - np.r_[dp, 0.0]
        assert np.linalg.norm(fk_res) < FK_TOL_M, (e, k, fk_res)
        co, _ = kin(oq[r])
        qo1 = oq[r].copy()
        qo1[ARM] += dq
        co1, _ = kin(qo1)
        tr, ta, tret = t30[r], t30[r] - RAMP_START_S, t30[ret]
        w = np.where(t30 < tr - RAMP_FULL_S, smoothstep((t30 - ta) / (RAMP_START_S - RAMP_FULL_S)),
                     np.where(t30 < tret, 1.0, 1.0 - smoothstep((t30 - tret) / RAMP_DOWN_S)))
        w[t30 < ta] = 0.0
        w30[:, slot] = w
        dq30 += w[:, None] * dq[None, :]
        support = np.flatnonzero(w > 0)
        blocks_out.append(dict(
            block_index=k, block_id=x['block_id'], order=slot + 1, lift_frame=lift, r=r, t_r=float(tr),
            phase_at_r=names[int(phase30[r])], retreat_frame=ret, retreat_after_r_s=float(tret - tr),
            goal_xy=goal[:2].tolist(), block_xy_r=blocks[r, k, :2].tolist(), block_z_above_goal_r_mm=float((blocks[r, k, 2] - goal[2]) * 1000),
            dp_mm=(dp * 1000).tolist(), dp_raw_norm_mm=raw_norm * 1000, clipped=bool(raw_norm > CLIP_M),
            dq_rad=dq.tolist(), dq_norm_rad=float(np.linalg.norm(dq)),
            fk_residual_mm=float(np.linalg.norm(fk_res) * 1000), fk_dz_mm=float((c1 - c0)[2] * 1000),
            fk_rotation_deg=float(np.degrees(np.linalg.norm(rotvec(R1 @ R0.T)))), jacobian_fd_max_abs=jac_err,
            fk_shift_at_observed_q_mm=((co1 - co) * 1000).tolist(),
            hand_minus_block_obs_mm=((co - blocks[r, k, :3]) * 1000).tolist(),
            hand_minus_block_leader_mm=((c0 - blocks[r, k, :3]) * 1000).tolist(),
            block_height_above_r_at_ramp_start_mm=float((blocks[int(np.searchsorted(t30, ta)), k, 2] - blocks[r, k, 2]) * 1000),
            block_height_above_r_at_ramp_full_mm=float((blocks[int(np.searchsorted(t30, tr - RAMP_FULL_S)), k, 2] - blocks[r, k, 2]) * 1000),
            support_raw=[int(support[0]), int(support[-1])], support_s=[float(t30[support[0]]), float(t30[support[-1]])],
            gripper_cmd_closed_until_r=bool((lq[support[0]:r + 1, 15] < OPEN).all())))
    assert w30[:, 0].nonzero()[0].max() < w30[:, 1].nonzero()[0].min(), f'{e}: relabel windows overlap'
    assert blocks_out[0]['retreat_after_r_s'] > RAMP_FULL_S and blocks_out[1]['retreat_after_r_s'] > RAMP_FULL_S
    dq10 = dq30[src]
    return dict(episode=e, frames_raw=T, frames_10hz=len(src), success=success, blocks=blocks_out), dq30, dq10, w30, actions, state


def tokens(x, norm, kind):
    st = np.clip((x - norm[f'{kind}_center']) / norm[f'{kind}_scale'], -1, 1)
    return np.digitize(st, bins=np.linspace(-1, 1, 257)[:-1]) - 1


def write_episode(split_dir, e, dq10, actions, state):
    folder = OUT / split_dir / e
    folder.mkdir(parents=True)
    rows = np.flatnonzero(np.abs(dq10).max(1) > 0)
    new = {}
    for name, arr in (('actions', actions), ('state', state)):
        out = np.array(arr, copy=True)
        out[rows, ARM] = (arr[rows, ARM].astype(np.float64) + dq10[rows]).astype(np.float32)
        np.save(folder / f'{name}.npy', out)
        new[name] = out
    for name in LINKED:
        os.symlink(SRC / e / name, folder / name)
    return new, rows


def verify_episode(split_dir, e, dq10, orig_a, orig_s, norm):
    folder = OUT / split_dir / e
    a, s = np.load(folder / 'actions.npy'), np.load(folder / 'state.npy')
    out = {}
    rows = np.abs(dq10).max(1) > 0
    for name, new, old in (('actions', a, orig_a), ('state', s, orig_s)):
        assert new.dtype == old.dtype == np.float32 and new.shape == old.shape
        assert np.array_equal(new[:, KEEP_COLS], old[:, KEEP_COLS]), f'{e} {name}: untouched columns changed'
        assert np.array_equal(new[~rows], old[~rows]), f'{e} {name}: rows outside the relabel windows changed'
        diff = new[:, ARM].astype(np.float64) - old[:, ARM].astype(np.float64)
        err = np.abs(diff - dq10).max()
        assert err < 1e-6, (e, name, err)
        out[f'{name}_max_abs_vs_dq_rad'] = float(err)
    f_old = episode_features(orig_a, norm['action_scale'], 'events')
    f_new = episode_features(a, norm['action_scale'], 'events')
    assert np.array_equal(f_old, f_new), f'{e}: events features changed'
    for name in LINKED:
        p = folder / name
        assert p.is_symlink() and Path(os.readlink(p)) == SRC / e / name
    tok_old, tok_new = tokens(orig_s, norm, 'state'), tokens(s, norm, 'state')
    bins = np.abs(tok_new.astype(int) - tok_old.astype(int))
    out.update(events_features_identical=True, relabel_rows=int(rows.sum()),
               state_token_rows_changed=int((bins.any(1)).sum()), state_token_shift_max_bins=bins.max(0)[ARM].tolist(),
               state_token_changes_outside_relabel_rows=int(bins[~rows].sum()))
    assert out['state_token_changes_outside_relabel_rows'] == 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='compute and check everything, write nothing')
    args = ap.parse_args()
    started = time.time()
    norm = dict(np.load(E1_NORM))
    norm_sha = sha256_file(E1_NORM)
    plan = {'train': SPLIT['train'], 'validation_eval': SPLIT['validation']}
    records, arrays = {}, {}
    for split_dir, eps in plan.items():
        for e in eps:
            rec, dq30, dq10, w30, a, s = analyse(e, norm)
            records[e] = dict(split=split_dir, **rec)
            arrays[e] = (dq30, dq10, w30, a, s)
            b1, b2 = rec['blocks']
            print('ANALYSED', split_dir, e[:14], 'dp1_mm', np.round(b1['dp_mm'], 2).tolist(), 'dp2_mm', np.round(b2['dp_mm'], 2).tolist(),
                  'fkres_um', round(b1['fk_residual_mm'] * 1000, 2), round(b2['fk_residual_mm'] * 1000, 2), flush=True)
    # hand-minus-block consistency (world-frame check): demo mean from split['train'] only, checked on every relabelled
    # demo. DEVIATION from the verifier spec (documented in README): the spec's per-demo 1 mm bound is not met by the
    # recorded data itself (natural in-hand grasp variation: block 1 train max 1.43 mm, 2/40 demos > 1 mm; block 2 max
    # 2.97 mm, 12/40 > 1 mm). The 1 mm bound is therefore reported as a soft check (every exceedance listed), and the hard
    # assert is a frame-consistency bound of 4 x the train RMS deviation of that block (a wrong frame or sign would
    # be off by tens to hundreds of mm). dp itself does not depend on this offset.
    mean = {o: np.mean([records[e]['blocks'][o]['hand_minus_block_obs_mm'] for e in SPLIT['train']], 0) for o in (0, 1)}
    sd = {o: np.std([records[e]['blocks'][o]['hand_minus_block_obs_mm'] for e in SPLIT['train']], 0) for o in (0, 1)}
    hard = {o: max(OFFSET_TOL_M * 1000, 4 * float(np.sqrt((sd[o] ** 2).sum()))) for o in (0, 1)}
    worst, soft_exceed = {}, []
    for e, rec in records.items():
        for o in (0, 1):
            dev = float(np.linalg.norm(np.asarray(rec['blocks'][o]['hand_minus_block_obs_mm']) - mean[o]))
            rec['blocks'][o]['hand_minus_block_dev_from_train_mean_mm'] = dev
            worst[(rec['split'], o)] = max(worst.get((rec['split'], o), 0.0), dev)
            if dev >= OFFSET_TOL_M * 1000:
                soft_exceed.append({'episode': e, 'split': rec['split'], 'block_order': o + 1, 'dev_mm': round(dev, 3),
                                    'dev_xyz_mm': np.round(np.asarray(rec['blocks'][o]['hand_minus_block_obs_mm']) - mean[o], 3).tolist()})
            assert dev < hard[o], (e, o, dev, hard[o])

    def agg(split_dir, o, key, fn):
        return fn(np.array([r['blocks'][o][key] for r in records.values() if r['split'] == split_dir]))

    summary = {
        'what': 'E6 goal-corrected release labels (PLACEMENT_PRECISION_PLAN_20261019.md rank 2)',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script': str(Path(__file__).resolve()), 'script_sha256': sha256_file(Path(__file__).resolve()),
        'interpreter': sys.executable, 'mujoco': mujoco.__version__, 'h5py': h5py.__version__, 'numpy': np.__version__,
        'scene_mjb_sha256': sha256_file(MJB), 'data_protocol_sha256': PROTOCOL_SHA,
        'pinned_normalization': {'path': str(E1_NORM), 'sha256': norm_sha, 'note': 'read only (events features, token-bin report); never recomputed'},
        'spec': {'lift_threshold_m': LIFT_M, 'open_threshold_m': OPEN, 'clip_m': CLIP_M, 'dls_lambda': LAMBDA,
                 'ramp_up_s': [-RAMP_START_S, -RAMP_FULL_S], 'hold_until': 'first sim/task_phase == retreat after r',
                 'ramp_down_s': RAMP_DOWN_S, 'fk_tolerance_m': FK_TOL_M, 'offset_tolerance_m': OFFSET_TOL_M,
                 'frame': 'world (sim/block_poses = MuJoCo proxy world)', 'jacobian_q': 'leader/qpos[r]',
                 'point': 'mean of back_gripper_link1/2 body origins', 'orientation_body': 'back_gripper_base'},
        'splits': {k: len(v) for k, v in plan.items()}, 'test_split_opened': False,
        'hand_minus_block_train_mean_mm': {f'block{o + 1}': mean[o].tolist() for o in (0, 1)},
        'hand_minus_block_train_sd_mm': {f'block{o + 1}': sd[o].tolist() for o in (0, 1)},
        'hand_minus_block_max_dev_mm': {f'{s}_block{o + 1}': v for (s, o), v in worst.items()},
        'hand_minus_block_hard_bound_mm': {f'block{o + 1}': hard[o] for o in (0, 1)},
        'hand_minus_block_soft_1mm_exceedances': soft_exceed,
    }
    for split_dir in plan:
        for o in (0, 1):
            dp = np.array([r['blocks'][o]['dp_mm'] for r in records.values() if r['split'] == split_dir])
            dq = np.array([r['blocks'][o]['dq_rad'] for r in records.values() if r['split'] == split_dir])
            summary[f'{split_dir}_block{o + 1}'] = {
                'n': len(dp), 'dp_mean_mm': dp.mean(0).tolist(), 'dp_sd_mm': dp.std(0).tolist(),
                'dp_norm_median_mm': float(np.median(np.linalg.norm(dp, axis=1))), 'dp_norm_max_mm': float(np.linalg.norm(dp, axis=1).max()),
                'clipped': int(agg(split_dir, o, 'clipped', np.sum)),
                'dq_abs_median_rad': np.median(np.abs(dq), 0).tolist(), 'dq_abs_max_rad': np.abs(dq).max(0).tolist(),
                'dq_state_bins_median': (np.median(np.abs(dq), 0) / (norm['state_scale'][ARM] * 2 / 256)).tolist(),
                'dq_state_bins_max': (np.abs(dq).max(0) / (norm['state_scale'][ARM] * 2 / 256)).tolist(),
                'fk_residual_max_mm': float(agg(split_dir, o, 'fk_residual_mm', np.max)),
                'fk_rotation_max_deg': float(agg(split_dir, o, 'fk_rotation_deg', np.max)),
                'retreat_after_r_s_range': [float(agg(split_dir, o, 'retreat_after_r_s', np.min)), float(agg(split_dir, o, 'retreat_after_r_s', np.max))],
                'block_height_above_r_at_ramp_start_mm_min': float(agg(split_dir, o, 'block_height_above_r_at_ramp_start_mm', np.min)),
                'block_height_above_r_at_ramp_full_mm_min': float(agg(split_dir, o, 'block_height_above_r_at_ramp_full_mm', np.min)),
                'gripper_closed_from_ramp_start_to_r_all': bool(agg(split_dir, o, 'gripper_cmd_closed_until_r', np.all)),
                'phase_at_r': sorted({r['blocks'][o]['phase_at_r'] for r in records.values() if r['split'] == split_dir}),
            }
    print('SUMMARY', json.dumps(summary), flush=True)
    if args.dry_run:
        assert not set(OPENED) & TEST
        print('DRY_RUN_OK episodes', len(OPENED), 'seconds', round(time.time() - started, 1), flush=True)
        return
    OUT.mkdir(exist_ok=False)
    checks = {}
    for e, rec in records.items():
        dq30, dq10, w30, a, s = arrays[e]
        split_dir = rec['split']
        write_episode(split_dir, e, dq10, a, s)
        rel = OUT / 'relabel' / split_dir / e
        rel.mkdir(parents=True)
        np.save(rel / 'delta_q30.npy', dq30)
        np.save(rel / 'w30.npy', w30)
        np.save(rel / 'delta_q10.npy', dq10)
        checks[e] = verify_episode(split_dir, e, dq10, a, s, norm)
        rec['verify'] = checks[e]
        rec['hdf5_sha256'] = sha256_file(HDF / f'{guard(e)}.hdf5')
        rec['prepared_audit_sha256'] = json.loads((SRC / e / 'audit.json').read_text()).get('sha256')
        (rel / 'info.json').write_text(json.dumps(rec, indent=1))
    summary['verify'] = {
        'episodes': len(checks), 'events_features_identical_all': all(c['events_features_identical'] for c in checks.values()),
        'relabel_rows_10hz_total': int(sum(c['relabel_rows'] for c in checks.values())),
        'state_token_rows_changed_total': int(sum(c['state_token_rows_changed'] for c in checks.values())),
        'state_token_shift_max_bins': np.max([c['state_token_shift_max_bins'] for c in checks.values()], 0).tolist(),
        'hdf5_sha_equals_prepared_audit_sha': all(r['hdf5_sha256'] == r['prepared_audit_sha256'] for r in records.values()),
    }
    summary['test_split_opened'] = bool(set(OPENED) & TEST)
    assert not summary['test_split_opened']
    (OUT / 'relabel_summary.json').write_text(json.dumps(summary, indent=1))
    # sha256 manifest of every file (symlinks hashed through to their target; target recorded)
    lines, files = [], {}
    for p in sorted(OUT.rglob('*')):
        if p.is_dir() and not p.is_symlink():
            continue
        rel = p.relative_to(OUT).as_posix()
        digest = sha256_file(p)
        lines.append(f'{digest}  {rel}')
        files[rel] = {'sha256': digest, 'symlink_to': os.readlink(p) if p.is_symlink() else None}
    (OUT / 'MANIFEST.sha256').write_text('\n'.join(lines) + '\n')
    (OUT / 'manifest.json').write_text(json.dumps({
        'dataset': 'prepared_relabel_v6', 'created_utc': summary['created_utc'], 'script_sha256': summary['script_sha256'],
        'data_protocol_sha256': PROTOCOL_SHA, 'pinned_normalization_sha256': norm_sha, 'pinned_normalization_path': str(E1_NORM),
        'layout': {'train/<episode>': 'training copy (split train, 40)', 'validation_eval/<episode>': 'eval-only copy (split validation, 7); never trained on',
                   'relabel/<split>/<episode>': 'delta_q30/w30/delta_q10 + info.json (per-demo r, dp, dq, asserts)'},
        'rewritten': REWRITTEN, 'symlinked': LINKED, 'files': files}, indent=1))
    print('RELABEL_DONE', json.dumps(summary['verify']), 'seconds', round(time.time() - started, 1), flush=True)


if __name__ == '__main__':
    main()
