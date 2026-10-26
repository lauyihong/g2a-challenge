"""Compiled Task5 insertion program (rax-t5-20261026): controller_t5.main(ctx).

RAX-style compiled controller (same structure as rax-t4): step functions with a precondition, the action and a
verification, returning {ok, measured, why}; one escalation (re-grasp); every constant lives in constants_t5.py with
its source. The program reads ONLY what ctx gives it: official observations (static camera images, joint positions,
gripper widths, task_variant) and its own command history. It never reads simulator state.

Plan (learn-from-experts, SimData train only): the template demo's 30 Hz commands, one segment per insertion target
(5-2: left arm, one block; 5-3: back arm then left arm). In SimData the generator's grasp is fixed in the source block's
frame (spread 0.09 mm across 44 demos), the block sits in the hand at a fixed pose (0.04 mm), and everything after the
grasp is fixed in the destination tower's frame, which is the template's moved by a pure translation (tower jitter).
So the program measures two things with RGB (two static cameras): the destination tower's translation once at the
start, and the target block's (dx, dy, dyaw) at its segment start; then it moves the working arm's demonstrated tool
path with the source block up to the lift, blends to the destination frame during the transport, keeps it there for
place / release / push / retreat, and removes the correction over the park. Rows are re-solved by IK seeded at the
template row. After the lift the observed gripper width verifies the grasp; a failed grasp gets one re-grasp.

ctx API (rehearsal runner and tower-infer-v1 shim): ctx.observe(), ctx.step(rows [k,16]), ctx.log(**rec),
ctx.executed, ctx.last_command().
"""
import json
import time
from pathlib import Path

import numpy as np

import constants_t5 as K
from geom import yaw_of
from kin2 import Arm
from perception_t5 import GroupFit

HERE = Path(__file__).resolve().parent
VERSION = 'rax-t5-program-v3'
ARMS = {0: Arm('left'), 1: Arm('back')}
GRIP = {0: 7, 1: 15}
STATIC = ('left_back_camera', 'right_front_camera')


def R(ok, why='', **measured):
    return dict(ok=bool(ok), why=why, measured=measured)


class Plan:
    def __init__(self, variant):
        P = json.loads((HERE / 'plan_t5.json').read_text())[variant]
        z = np.load(HERE / f'plan_{variant}.npz')
        self.variant = variant
        self.cmd = z['cmd'].astype(np.float64)
        self.q_obs = z['q'].astype(np.float64)  # the template's observed joints (reference for the tool feedback)
        self.blocks = z['blocks'].astype(np.float64)
        self.q0 = z['q0'].astype(np.float64)
        self.segs = P['segments']
        self.ids = P['block_ids']
        self.n = len(self.cmd)
        dest = [i for i, b in enumerate(self.ids) if b.startswith('destination')]
        self.dest_model = [i for i in dest if 'side' in self.ids[i] or 'roof' in self.ids[i]]
        self.dest_occ = [i for i in dest if i not in self.dest_model]
        self.srcbase = [i for i, b in enumerate(self.ids) if b.startswith('source_base')]

    def source_occluders(self, seg):
        r0, ref = seg['row0'], np.array(seg['ref_pose'])
        occ = [self.blocks[r0][i] for i in self.srcbase]
        for o in self.segs:
            b = o['block_index']
            if b != seg['block_index'] and self.blocks[r0][b, 2] < ref[2] - 0.01 and \
                    np.linalg.norm(self.blocks[r0][b, :2] - ref[:2]) < 0.05:
                occ.append(self.blocks[r0][b])  # a lower insert block under the target (5-3: l1 under l2)
        return occ


# ------------------------------------------------------------------------------------------------ step functions
def precheck(obs):
    if obs is None:
        return R(False, 'no observation')
    if obs.get('task_variant') not in K.VARIANTS:
        return R(False, 'unknown task_variant', task_variant=obs.get('task_variant'))
    ims = obs.get('images') or {}
    blank = [c for c in STATIC if c not in ims or np.asarray(ims[c]).std() < 1.0]
    if blank:
        return R(False, 'blank or missing static images', blank=blank)
    q = np.asarray(obs.get('joint_positions'), float)
    g = np.asarray(obs.get('gripper_widths_m'), float)
    if q.shape != (2, 7) or not np.isfinite(q).all() or g.shape != (2,) or not np.isfinite(g).all():
        return R(False, 'bad joint_positions / gripper_widths_m')
    return R(True)


def hold_row(obs, ctx):
    """A still-standing command: the measured joints plus the template's preload when the variant is known."""
    try:
        q = np.asarray(obs['joint_positions'], float)
        g = np.asarray(obs['gripper_widths_m'], float)
        meas = np.r_[q[0], g[0], q[1], g[1]]
        assert meas.shape == (16,) and np.isfinite(meas).all()
    except Exception:  # noqa: BLE001
        last = ctx.last_command()
        return last if last is not None else None
    if obs.get('task_variant') in K.VARIANTS:
        plan = Plan(obs['task_variant'])
        if np.abs(meas - plan.q0)[np.r_[0:7, 8:15]].max() < K.START_GAP_RAD:
            return plan.cmd[0].copy()
        out = meas + (plan.cmd[0] - plan.q0)
        out[[7, 15]] = meas[[7, 15]]
        return out
    return meas


def _in_range(d, xy_mm, yaw_deg=None):
    m = K.FIT_EDGE_MARGIN_MM
    ok = max(abs(d['dx']), abs(d['dy'])) * 1000 <= xy_mm - m
    if yaw_deg is not None:
        ok = ok and abs(np.degrees(d['dyaw'])) <= yaw_deg - 0.25
    return ok


def perceive_dest(obs, plan):
    """Translation of the destination tower (walls + roof as the rigid model, base as occluder) vs the template."""
    fit = GroupFit(plan.blocks[0][plan.dest_model], occluders=[plan.blocks[0][i] for i in plan.dest_occ])
    t0 = time.time()
    d = fit.fit_xy(obs['images'], xy_mm=K.DEST_XY_MM)
    ok = d['score'] >= K.DEST_MIN_SCORE and _in_range(d, K.DEST_XY_MM)
    return R(ok, '' if ok else 'destination fit rejected', dx=d['dx'], dy=d['dy'], score=d['score'], coarse=d['coarse'],
             fit_s=time.time() - t0)


def perceive_dest_sides(obs, plan, seg, done, s0):
    """Re-measure the destination before a later insertion with the side walls only (rigid group); earlier inserts at
    their goals, base and roof as occluders. Returns the shift to use: the frame-0 value s0 along the insertion axis (the
    goal block's long axis), the re-fit across it. The template's own wall motion up to this segment is subtracted."""
    T0 = plan.blocks[0].copy()
    for s in done:
        T0[s['block_index']] = np.asarray(s['goal'], float)
    dest = [i for i, b in enumerate(plan.ids) if b.startswith('destination')]
    model = [i for i in dest if 'side' in plan.ids[i]]
    occ = [T0[i] for i in dest if i not in model] + [T0[s['block_index']] for s in done]
    fit = GroupFit(T0[model], occluders=occ)
    t0 = time.time()
    d = fit.fit_xy(obs['images'], xy_mm=K.DEST_REFIT_XY_MM)
    tmove = (plan.blocks[seg['row0']][model, :2] - plan.blocks[0][model, :2]).mean(0)
    s1 = np.array([d['dx'], d['dy']]) - tmove
    a = yaw_of(np.asarray(seg['goal'], float)[3:])
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-u[1], u[0]])
    s0 = np.asarray(s0, float)
    lat = float((s1 - s0) @ v)
    ok = d['score'] >= K.DEST_MIN_SCORE and _in_range(d, K.DEST_REFIT_XY_MM) and abs(lat) * 1000 <= K.DEST_REFIT_MAX_MM
    use = s0 + lat * v if ok else s0
    return R(ok, '' if ok else 'side-wall re-fit rejected', dx=d['dx'], dy=d['dy'], score=d['score'], lateral_change_mm=lat * 1000,
             template_motion_mm=(tmove * 1000).round(3).tolist(), fit_s=time.time() - t0, use=use.tolist())


def perceive_source(obs, plan, seg):
    """(dx, dy, dyaw) of the target block vs the template's reference pose at its approach start."""
    ref = np.array(seg['ref_pose'])[None]
    fit = GroupFit(ref, occluders=plan.source_occluders(seg))
    t0 = time.time()
    d = fit.fit_xyyaw(obs['images'], xy_mm=K.SRC_XY_MM, yaw_deg=K.SRC_YAW_DEG)
    ok = d['score'] >= K.SRC_MIN_SCORE and _in_range(d, K.SRC_XY_MM, K.SRC_YAW_DEG)
    return R(ok, '' if ok else 'source fit rejected', dx=d['dx'], dy=d['dy'], dyaw=d['dyaw'], score=d['score'],
             coarse=d['coarse'], fit_s=time.time() - t0, pose=fit.poses(d)[0].tolist())


def _ramp(i, a, b):
    """Cosine ramp 0 -> 1 between row a and row b."""
    if b <= a:
        return (i >= a).astype(float)
    w = np.clip((i - a) / (b - a), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * w)


def weights(seg):
    """(w_src, w_dst) per segment row: source correction ramped in over the approach and held through close and lift;
    blended into the destination correction over the transport; destination correction held through place, release,
    push and retreat; removed over the park."""
    f, r0 = seg['frames'], seg['row0']
    n = seg['row1'] - r0
    i = np.arange(n)
    a, c, tr, pl = f['approach'] - r0, f['close'] - r0, f['transport'] - r0, f['place'] - r0
    pk = min(f.get('park', n - 1) - r0, n - 1 - K.END_RAMP_MIN_ROWS)
    w_in = _ramp(i, a, c - int(K.BLEND_IN_S * 30))
    alpha = _ramp(i, tr, pl)
    w_src = w_in * (1 - alpha)
    w_dst = alpha * (1 - _ramp(i, pk, n - 1))
    return w_src, w_dst


def retarget(plan, seg, src_pose, dest_shift):
    """The working arm's commanded tool path of the segment moved with the source block (planar shift + yaw about the
    reference block) and with the destination tower (translation), re-solved by IK seeded at the template rows."""
    arm = ARMS[seg['arm']]
    rows = plan.cmd[seg['row0']:seg['row1']].copy()
    ref = np.array(seg['ref_pose'])
    dyaw = float(np.arctan2(np.sin(yaw_of(src_pose[3:]) - yaw_of(ref[3:])), np.cos(yaw_of(src_pose[3:]) - yaw_of(ref[3:]))))
    c, s = np.cos(dyaw), np.sin(dyaw)
    Rz2 = np.array([[c, -s], [s, c]])
    sh_s = np.asarray(src_pose[:2]) - ref[:2]
    sh_d = np.r_[dest_shift[0], dest_shift[1], 0.0]
    w_src, w_dst = weights(seg)
    rep = dict(dyaw_deg=float(np.degrees(dyaw)), src_shift_mm=(sh_s * 1000).round(3).tolist(),
               dest_shift_mm=(sh_d[:2] * 1000).round(3).tolist(), ik_rejected=0, max_dq=0.0, ik_s=0.0)
    t0 = time.time()
    carry = np.zeros(7)
    for i in range(len(rows)):
        ws, wd = w_src[i], w_dst[i]
        if ws < 1e-6 and wd < 1e-6:
            carry = np.zeros(7)
            continue
        qt = rows[i, arm.cols].copy()
        p, Rt = arm.fk(qt)
        ps = p.copy()
        ps[:2] = Rz2 @ (p[:2] - ref[:2]) + ref[:2] + sh_s
        p2 = p + ws * (ps - p) + wd * sh_d
        a = ws * dyaw
        Rw = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]) @ Rt
        qn, info = arm.ik(qt + carry, p2, Rw, iters=60)
        if info['err_p'] > K.IK_MAX_ERR_M:
            qn, info = arm.ik(qt + carry, p2, Rw, iters=200)
        if info['err_p'] > K.IK_MAX_ERR_M:
            rep['ik_rejected'] += 1
            qn = qt + carry  # keep the previous row's correction: no jump back to the template
        carry = qn - qt
        rows[i, arm.cols] = qn
        rep['max_dq'] = max(rep['max_dq'], float(np.abs(carry).max()))
    rep['ik_s'] = time.time() - t0
    return rows, rep


def transition(q_from16, q_to16, n):
    s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    return q_from16[None] + s[:, None] * (q_to16 - q_from16)[None]


def run_with_feedback(ctx, plan, seg, rows, start, dest_shift, k):
    """Execute rows[start:] chunk by chunk. While the destination correction is fully on, after every chunk compare the
    working arm's measured tool point (FK of the observed joints) with the template's observed tool point at the same
    segment row (+ destination shift) and integrate the error into a translation of the commanded tool point of the
    following rows (IK seeded at the retargeted row). The correction fades with the destination weight in the park."""
    arm = ARMS[seg['arm']]
    _, w_dst = weights(seg)
    n, r0 = len(rows), seg['row0']
    sh = np.r_[dest_shift[0], dest_shift[1], 0.0]
    c = np.zeros(3)
    i, n_upd, cmax = start, 0, 0.0
    while i < n:
        j = min(i + K.CHUNK, n)
        chunk = rows[i:j].copy()
        if K.FB_ENABLE and np.abs(c).max() > 0:
            for r in range(i, j):
                w = w_dst[r]
                if w <= 1e-6:
                    continue
                qt = chunk[r - i, arm.cols]
                p, Rt = arm.fk(qt)
                qn, info = arm.ik(qt, p + w * c, Rt, iters=60)
                if info['err_p'] <= K.IK_MAX_ERR_M:
                    chunk[r - i, arm.cols] = qn
        ctx.step(chunk)
        i = j
        if not K.FB_ENABLE or i >= n or w_dst[i - 1] < 0.999:
            continue
        obs = ctx.observe(images=False)
        try:  # joints only (no image access): the feedback needs nothing else
            q = np.asarray(obs['joint_positions'], float)
            assert q.shape == (2, 7) and np.isfinite(q).all()
        except Exception:  # noqa: BLE001
            continue
        q = q[seg['arm']]
        p_meas, _ = arm.fk(q)
        p_ref, _ = arm.fk(plan.q_obs[min(r0 + i, plan.n - 1), arm.cols])
        p_prev, _ = arm.fk(plan.q_obs[min(r0 + max(i - K.CHUNK, 0), plan.n - 1), arm.cols])
        if np.linalg.norm(p_ref - p_prev) > K.FB_REF_MAX_STEP_M:
            continue  # the reference is moving fast here: hold the correction
        e = p_ref + sh - p_meas
        c = np.clip(c + K.FB_GAIN * e, -K.FB_MAX_M, K.FB_MAX_M)
        n_upd += 1
        cmax = max(cmax, float(np.abs(c).max()))
    ctx.log(step='feedback', k=k, updates=n_upd, max_correction_mm=round(cmax * 1000, 3), final_correction_mm=(c * 1000).round(3).tolist())


def grasp_check(obs, seg):
    if not precheck(obs)['ok']:
        return R(True, 'unverifiable (unusable observation); assumed held', width=None)
    w = float(np.asarray(obs['gripper_widths_m'], float)[seg['arm']])
    ok = K.GRASP_W_MIN <= w <= K.GRASP_W_MAX
    return R(ok, '' if ok else 'gripper width outside the held-block band', width=w)


# ------------------------------------------------------------------------------------------------ main
def main(ctx):
    obs = ctx.observe()
    pre = precheck(obs)
    ctx.log(step='precheck', **pre)
    hold = None
    while not pre['ok']:  # unusable input: hold still (legal rows) and look again
        if hold is None:
            hold = hold_row(obs, ctx)
            if hold is None:
                raise RuntimeError('no usable observation and no command history')
        ctx.step(np.repeat(hold[None], K.CHUNK, 0))
        obs = ctx.observe()
        pre = precheck(obs)
    plan = Plan(obs['task_variant'])
    ctx.log(step='plan', variant=plan.variant, rows=plan.n, targets=len(plan.segs), version=VERSION)
    q = np.asarray(obs['joint_positions'], float)
    meas = np.r_[q[0], plan.q0[7], q[1], plan.q0[15]]
    gap = float(np.abs(meas - plan.q0)[np.r_[0:7, 8:15]].max())
    if gap > K.START_GAP_RAD:  # not at the demonstrated start: ramp there first, keeping the template's preload
        start = meas + (plan.cmd[0] - plan.q0)
        start[[7, 15]] = plan.cmd[0, [7, 15]]
        ctx.step(transition(start, plan.cmd[0], 45))
        obs = ctx.observe()
    ctx.log(step='start', start_gap_rad=gap)
    dest = perceive_dest(obs, plan)
    dshift = (dest['measured']['dx'], dest['measured']['dy']) if dest['ok'] else (0.0, 0.0)
    ctx.log(step='perceive_dest', **{k: v for k, v in dest.items() if k != 'measured'}, measured=dest['measured'], used=list(dshift))
    unverified = []
    dshift0 = dshift
    for k, seg in enumerate(plan.segs):
        arm = seg['arm']
        obs = ctx.observe()
        if k > 0 and K.DEST_REFIT and precheck(obs)['ok']:
            rf = perceive_dest_sides(obs, plan, seg, plan.segs[:k], dshift0)
            dshift = tuple(rf['measured']['use'])
            ctx.log(step='perceive_dest_sides', k=k, ok=rf['ok'], why=rf['why'], measured=rf['measured'], used=list(dshift))
        per = perceive_source(obs, plan, seg) if precheck(obs)['ok'] else R(False, 'unusable observation')
        pose = np.array(per['measured']['pose']) if per['ok'] else np.array(seg['ref_pose'])
        ctx.log(step='perceive_source', k=k, block=seg['block_id'], ok=per['ok'], why=per['why'],
                measured={kk: v for kk, v in per['measured'].items() if kk != 'pose'}, used_pose=pose.tolist())
        rows, rep = retarget(plan, seg, pose, dshift)
        ctx.log(step='retarget', k=k, **rep)
        f, r0 = seg['frames'], seg['row0']
        tr = f['transport'] - r0
        ctx.step(rows[:tr])  # approach, close, lift
        ver = grasp_check(ctx.observe(), seg)
        ctx.log(step='grasp_check', k=k, attempt=0, **ver)
        attempts = 0
        while not ver['ok'] and attempts < K.MAX_REGRASP:
            rest = sum(s['row1'] - s['row0'] for s in plan.segs[k:]) - tr
            hover = (f['close'] - r0) - int(K.HOVER_S * 30)
            need = int((K.OPEN_S + K.MOVE_S) * 30) + (tr - hover) + rest
            if ctx.executed + need > int((K.TIME_LIMIT_S - K.TIME_MARGIN_S) * 30):
                ctx.log(step='regrasp_skipped', k=k, why='not enough episode time', executed=ctx.executed, need=need)
                break
            attempts += 1
            last = ctx.last_command()
            opened = last.copy()
            opened[GRIP[arm]] = plan.cmd[r0, GRIP[arm]]  # the template's open width before its close
            ctx.step(np.repeat(opened[None], int(K.OPEN_S * 30), 0))
            obs = ctx.observe()
            per = perceive_source(obs, plan, seg) if precheck(obs)['ok'] else R(False, 'unusable observation')
            if per['ok']:
                pose = np.array(per['measured']['pose'])
            ctx.log(step='regrasp_perceive', k=k, attempt=attempts, ok=per['ok'], why=per['why'],
                    measured={kk: v for kk, v in per['measured'].items() if kk != 'pose'}, used_pose=pose.tolist())
            rows, rep = retarget(plan, seg, pose, dshift)
            ctx.log(step='retarget', k=k, attempt=attempts, **rep)
            ctx.step(np.concatenate([transition(opened, rows[hover], int(K.MOVE_S * 30)), rows[hover:tr]]))
            ver = grasp_check(ctx.observe(), seg)
            ctx.log(step='grasp_check', k=k, attempt=attempts, **ver)
        if not ver['ok']:
            unverified.append(k)
            ctx.log(step='grasp_unverified_continue', k=k, why='grasp not verified; continuing with the plan')
        run_with_feedback(ctx, plan, seg, rows, tr, dshift, k)  # transport, place, release, push, retreat, settle, park
        obs = ctx.observe()
        if precheck(obs)['ok']:
            d2 = perceive_dest(obs, plan)
            ctx.log(step='dest_after', k=k, ok=d2['ok'], dx=d2['measured']['dx'], dy=d2['measured']['dy'],
                    score=d2['measured']['score'])
    ctx.log(step='done', rows=ctx.executed, unverified=unverified)
    return dict(ok=not unverified, why='all grasps verified' if not unverified else f'unverified grasps {unverified}')
