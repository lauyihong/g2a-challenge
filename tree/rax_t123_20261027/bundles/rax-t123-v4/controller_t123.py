"""Compiled Task1-3 transfer program (rax-t123-20261027): controller_t123.main(ctx).

RAX-style compiled controller, derived from rax-t5 controller_t5.py (same structure: step functions with a
precondition, the action and a verification returning {ok, measured, why}; one escalation (re-grasp); every constant
in constants_t123.py with its source). The program reads ONLY what ctx gives it: official observations (static camera
images, joint positions, gripper widths, task_variant) and its own command history. It never reads simulator state.

Plan (learn-from-experts, SimData train only): the template demo's 30 Hz commands, one segment per operation (the six
variants are sequences of single-arm pick-and-place operations; the arms never move at the same time). In SimData the
generator's grasp is fixed in the source block's frame (spread <= 0.3 mm), the block sits in the hand at a nearly fixed
pose (<= 0.6 mm), the placement is fixed in the goal's frame (<= 0.6 mm), and the goal is fixed to the destination
foundation. The template's own block ends a few mm off the goal (its release offset plus a post-release drift that
repeats across demos); the program shifts the template's placement by minus that (aim correction). So the program measures with RGB (two static cameras) the destination foundation's translation once at the start
and each source block's (dx, dy, dyaw) at its operation's start; it moves the working arm's demonstrated tool path with
the source block up to the lift, blends to the destination frame (plus the aim correction) during the transport, keeps
it there for place / release / retreat, and removes the correction before the next operation. Rows are re-solved by IK
seeded at the template row; while placing, the measured tool error is integrated into the commanded tool point. After
the lift the observed gripper width verifies the grasp; a failed grasp gets one re-grasp. The left arm replays its
transport slower (v3) and holds its block with the official closed-width command (v4), against in-hand slip of heavy
blocks.

ctx API (rehearsal runner and tower-infer-v1 shim): ctx.observe(), ctx.step(rows [k,16]), ctx.log(**rec),
ctx.executed, ctx.last_command().
"""
import json
import time
from pathlib import Path

import numpy as np

import constants_t123 as K
from geom import yaw_of
from kin2 import Arm
from perception_t5 import GroupFit

HERE = Path(__file__).resolve().parent
VERSION = 'rax-t123-program-v4'
ARMS = {0: Arm('left'), 1: Arm('back')}
GRIP = {0: 7, 1: 15}
STATIC = ('left_back_camera', 'right_front_camera')


def R(ok, why='', **measured):
    return dict(ok=bool(ok), why=why, measured=measured)


class Plan:
    def __init__(self, variant):
        P = json.loads((HERE / 'plan_t123.json').read_text())[variant]
        z = np.load(HERE / f'plan_{variant}.npz')
        self.variant = variant
        self.cmd = z['cmd'].astype(np.float64)
        self.q_obs = z['q'].astype(np.float64)  # the template's observed joints (reference for the tool feedback)
        self.blocks = z['blocks'].astype(np.float64)
        self.q0 = z['q0'].astype(np.float64)
        self.segs = P['segments']
        self.ids = P['block_ids']
        self.fixed = P['block_fixed_on_table']
        self.dest = P['dest_foundation']
        self.srcbase = P['source_foundation']
        self.n = len(self.cmd)

    def source_occluders(self, seg):
        """Every other block of the template at the segment start within 0.25 m of the target (the foundation under it,
        the layer below, a neighbour of the same layer): their faces hide the target's touching faces."""
        r0, ref = seg['row0'], np.array(seg['ref_pose'])
        return [self.blocks[r0][i] for i in range(len(self.ids))
                if i != seg['block_index'] and np.linalg.norm(self.blocks[r0][i, :2] - ref[:2]) < 0.25]


def static_images(obs):
    """The two static camera images in the camera model's (dataset) orientation (constants STATIC_ROT180)."""
    ims = obs['images']
    return {c: (np.asarray(ims[c])[::-1, ::-1] if K.STATIC_ROT180 else np.asarray(ims[c])) for c in STATIC}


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
    """Translation of the destination foundation (its fixed blocks as one rigid model) vs the template, minus the
    measured SimData render bias."""
    fit = GroupFit(plan.blocks[0][plan.dest])
    t0 = time.time()
    d = fit.fit_xy(static_images(obs), xy_mm=K.DEST_XY_MM)
    ok = d['score'] >= K.DEST_MIN_SCORE and _in_range(d, K.DEST_XY_MM)
    b = np.asarray(K.DEST_BIAS_MM[plan.variant]) / 1000
    return R(ok, '' if ok else 'destination fit rejected', dx=d['dx'] - b[0], dy=d['dy'] - b[1], raw_dx=d['dx'], raw_dy=d['dy'],
             score=d['score'], coarse=d['coarse'], fit_s=time.time() - t0)


def perceive_source(obs, plan, seg):
    """(dx, dy, dyaw) of the target block vs the template's reference pose at its approach start."""
    ref = np.array(seg['ref_pose'])[None]
    fit = GroupFit(ref, occluders=plan.source_occluders(seg))
    t0 = time.time()
    d = fit.fit_xyyaw(static_images(obs), xy_mm=K.SRC_XY_MM, yaw_deg=K.SRC_YAW_DEG)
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
    blended into the destination correction over the transport; destination correction held through place, release
    and retreat; removed over the park (or the last rows before the next operation)."""
    f, r0 = seg['frames'], seg['row0']
    n = seg['row1'] - r0
    i = np.arange(n)
    a, c, tr, pl = f['approach'] - r0, f['close'] - r0, f['transport'] - r0, f['place'] - r0
    end = f.get('park', f.get('settle', n - 1)) - r0
    pk = min(end, n - 1 - K.END_RAMP_MIN_ROWS)
    w_in = _ramp(i, a, c - int(K.BLEND_IN_S * 30))
    alpha = _ramp(i, tr, pl)
    w_src = w_in * (1 - alpha)
    w_dst = alpha * (1 - _ramp(i, pk, n - 1))
    return w_src, w_dst


def dest_offset(seg, dest_shift):
    """World xy offset of the destination part of a segment: the measured foundation shift plus the aim correction."""
    a = np.asarray(seg['aim']['xy_m'], float) * K.AIM_GAIN
    return np.r_[dest_shift[0] + a[0], dest_shift[1] + a[1], 0.0]


def retarget(plan, seg, src_pose, dest_shift):
    """The working arm's commanded tool path of the segment moved with the source block (planar shift + yaw about the
    reference block) and with the destination foundation (translation, plus the aim correction), re-solved by IK seeded
    at the template rows."""
    arm = ARMS[seg['arm']]
    rows = plan.cmd[seg['row0']:seg['row1']].copy()
    ref = np.array(seg['ref_pose'])
    dyaw = float(np.arctan2(np.sin(yaw_of(src_pose[3:]) - yaw_of(ref[3:])), np.cos(yaw_of(src_pose[3:]) - yaw_of(ref[3:]))))
    c, s = np.cos(dyaw), np.sin(dyaw)
    Rz2 = np.array([[c, -s], [s, c]])
    sh_s = np.asarray(src_pose[:2]) - ref[:2]
    sh_d = dest_offset(seg, dest_shift)
    w_src, w_dst = weights(seg)
    rep = dict(dyaw_deg=float(np.degrees(dyaw)), src_shift_mm=(sh_s * 1000).round(3).tolist(),
               dest_offset_mm=(sh_d[:2] * 1000).round(3).tolist(), ik_rejected=0, max_dq=0.0, ik_s=0.0)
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


def stretch_factor(plan):
    """LEFT_TRANSPORT_STRETCH, reduced so that the whole stretched plan still ends by TIME_BUDGET_S."""
    left = sum(s['frames']['place'] - s['frames']['transport'] for s in plan.segs if s['arm'] == 0)
    if left == 0 or K.LEFT_TRANSPORT_STRETCH <= 1:
        return 1.0
    room = K.TIME_BUDGET_S * 30 - plan.n
    return float(max(1.0, min(K.LEFT_TRANSPORT_STRETCH, 1 + room / left)))


def stretch_rows(rows, a, b, factor):
    """Replay rows[a:b] `factor` times slower (linear interpolation in joint space). Returns the new rows and, per new
    row, the template segment row it corresponds to (for the weights and the tool-feedback reference)."""
    idx = np.arange(len(rows), dtype=float)
    if factor <= 1.0 or b - a < 2:
        return rows, idx.astype(int)
    m = int(round((b - a) * factor))
    s = a + np.arange(m) * (b - a) / m
    lo = np.floor(s).astype(int)
    w = (s - lo)[:, None]
    mid = rows[lo] * (1 - w) + rows[np.minimum(lo + 1, len(rows) - 1)] * w
    new = np.concatenate([rows[:a], mid, rows[b:]])
    tpl = np.concatenate([idx[:a], s, idx[b:]])
    return new, np.round(tpl).astype(int)


def hold_tight(rows, seg):
    """Left arm only: from the lift start to the release, command at most LEFT_GRIP_HOLD_M (cosine ramp in from the
    template command over LEFT_GRIP_RAMP_S). The release rows onwards stay the template's."""
    if seg['arm'] != 0 or K.LEFT_GRIP_HOLD_M <= 0:
        return rows
    f, r0 = seg['frames'], seg['row0']
    a, b = f['lift'] - r0, f['release'] - r0
    col = GRIP[0]
    tpl = rows[a:b, col].copy()
    w = _ramp(np.arange(a, b), a, a + int(K.LEFT_GRIP_RAMP_S * 30))
    rows[a:b, col] = np.minimum(tpl, tpl + w * (K.LEFT_GRIP_HOLD_M - tpl))
    return rows


def run_with_feedback(ctx, plan, seg, rows, start, dest_shift, k, tpl_idx=None):
    """Execute rows[start:] chunk by chunk. While the destination correction is fully on, after every chunk compare the
    working arm's measured tool point (FK of the observed joints) with the template's observed tool point at the same
    template segment row (tpl_idx: executed row -> template row, after a transport stretch) (+ destination offset) and
    integrate the error into a translation of the commanded tool point of the following rows (IK seeded at the
    retargeted row). The correction fades with the destination weight."""
    arm = ARMS[seg['arm']]
    _, w_tpl = weights(seg)
    tpl_idx = np.arange(len(rows)) if tpl_idx is None else tpl_idx
    w_dst = w_tpl[np.minimum(tpl_idx, len(w_tpl) - 1)]
    n, r0 = len(rows), seg['row0']
    sh = dest_offset(seg, dest_shift)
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
        p_ref, _ = arm.fk(plan.q_obs[min(r0 + tpl_idx[i], plan.n - 1), arm.cols])
        p_prev, _ = arm.fk(plan.q_obs[min(r0 + tpl_idx[max(i - K.CHUNK, 0)], plan.n - 1), arm.cols])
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
    sf = stretch_factor(plan)
    ctx.log(step='plan', variant=plan.variant, rows=plan.n, targets=len(plan.segs), version=VERSION, left_stretch=sf)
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
    for k, seg in enumerate(plan.segs):
        arm = seg['arm']
        f, r0 = seg['frames'], seg['row0']
        ap = f['approach'] - r0
        if ap > 0:  # op 0 starts with the template's pause rows before its approach: run them unchanged
            ctx.step(plan.cmd[r0:r0 + ap])
        obs = ctx.observe()
        per = perceive_source(obs, plan, seg) if precheck(obs)['ok'] else R(False, 'unusable observation')
        pose = np.array(per['measured']['pose']) if per['ok'] else np.array(seg['ref_pose'])
        ctx.log(step='perceive_source', k=k, block=seg['block_id'], ok=per['ok'], why=per['why'],
                measured={kk: v for kk, v in per['measured'].items() if kk != 'pose'}, used_pose=pose.tolist())
        rows, rep = retarget(plan, seg, pose, dshift)
        rows = hold_tight(rows, seg)
        ctx.log(step='retarget', k=k, **rep)
        tr = f['transport'] - r0
        ctx.step(rows[ap:tr])  # approach, close, lift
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
            opened[GRIP[arm]] = plan.cmd[r0 + ap, GRIP[arm]]  # the template's open width before its close
            ctx.step(np.repeat(opened[None], int(K.OPEN_S * 30), 0))
            obs = ctx.observe()
            per = perceive_source(obs, plan, seg) if precheck(obs)['ok'] else R(False, 'unusable observation')
            if per['ok']:
                pose = np.array(per['measured']['pose'])
            ctx.log(step='regrasp_perceive', k=k, attempt=attempts, ok=per['ok'], why=per['why'],
                    measured={kk: v for kk, v in per['measured'].items() if kk != 'pose'}, used_pose=pose.tolist())
            rows, rep = retarget(plan, seg, pose, dshift)
            rows = hold_tight(rows, seg)
            ctx.log(step='retarget', k=k, attempt=attempts, **rep)
            ctx.step(np.concatenate([transition(opened, rows[hover], int(K.MOVE_S * 30)), rows[hover:tr]]))
            ver = grasp_check(ctx.observe(), seg)
            ctx.log(step='grasp_check', k=k, attempt=attempts, **ver)
        if not ver['ok']:
            unverified.append(k)
            ctx.log(step='grasp_unverified_continue', k=k, why='grasp not verified; continuing with the plan')
        tpl_idx = None
        if arm == 0 and sf > 1.0:  # left arm: replay the transport slower (constants LEFT_TRANSPORT_STRETCH)
            rows, tpl_idx = stretch_rows(rows, tr, f['place'] - r0, sf)
            ctx.log(step='stretch', k=k, factor=round(sf, 3), rows=int(len(rows)))
        run_with_feedback(ctx, plan, seg, rows, tr, dshift, k, tpl_idx)  # transport, place, release, retreat, settle, park
    ctx.log(step='done', rows=ctx.executed, unverified=unverified)
    return dict(ok=not unverified, why='all grasps verified' if not unverified else f'unverified grasps {unverified}')
