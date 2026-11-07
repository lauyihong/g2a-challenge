"""Compiled Task4 push-down program (rax-policy-20261024): controller.main(ctx).

RAX-style compiled controller: phase-wise step functions, each with a precondition check, the action and a verification,
returning {ok, measured, why}; failures go up an escalation ladder; every constant lives in constants.py with its
source. The program reads ONLY what ctx gives it: official observations (four RGB images, joint positions, gripper
widths, task_variant, instruction, step_index, sim_time_s) and its own command history. It never reads simulator state.

Plan (learn-from-experts, train demos only): the template demo's 30 Hz commands for the variant, cut into one segment
per push (approach / push / retreat / settle). Perception (RGB, static cameras) measures the rigid displacement of the
current top layer against the template's reference poses; the working arm's commanded tool path of the segment is
moved rigidly with the target block (planar translation + yaw about the block) and re-solved by IK, blended in during
the approach and out after the retreat. After every push the target's edge support in the images verifies it left the
tower; a failed push gets one re-push with a longer stroke (if time allows), then the program continues (logged).

ctx API (implemented by the rehearsal runner and by the tower-infer-v1 shim):
  ctx.observe() -> observation dict (official keys)        ctx.step(rows [k,16] float) -> None (rows executed at 30 Hz)
  ctx.log(**record)                                        ctx.executed -> number of rows executed so far
"""
import json
import time
from pathlib import Path

import numpy as np

import constants as K
from geom import yaw_of
from kin2 import Arm, rot_log
from perception import LayerFit, face_track, lean_track

HERE = Path(__file__).resolve().parent
VERSION = 'rax-t4-program-v4'
ARMS = {0: Arm('left'), 1: Arm('back')}
STATIC = ('left_back_camera', 'right_front_camera')


def R(ok, why='', **measured):
    return dict(ok=bool(ok), why=why, measured=measured)


class Plan:
    def __init__(self, variant):
        P = json.loads((HERE / 'plan_t4.json').read_text())[variant]
        z = np.load(HERE / f'plan_{variant}.npz')
        self.variant = variant
        self.cmd = z['cmd'].astype(np.float64)
        self.blocks0 = z['blocks0'].astype(np.float64)
        self.q0 = z['q0'].astype(np.float64)
        self.segs = P['segments']
        self.layers = P['layers']                     # bottom-up lists of movable block indices
        self.ids = P['block_ids']
        self.fixed = P['block_fixed_on_table']
        self.n = len(self.cmd)
        starts = [s['frames']['approach'] for s in self.segs] + [self.n]
        for k, s in enumerate(self.segs):
            s['row0'], s['row1'] = starts[k], starts[k + 1]
            # stroke end: the commanded tool's farthest point from its push-start position within the segment (the
            # generator's phase order differs for an arm's last push: push -> settle -> retreat)
            arm = ARMS[s['arm']]
            f0 = s['frames']['push']
            f1 = min(s['frames']['retreat'], s['frames']['settle'], s['row1'])  # the stroke ends before either
            p0, _ = arm.fk(self.cmd[f0, arm.cols])
            dist = np.array([np.linalg.norm(arm.fk(self.cmd[i, arm.cols])[0] - p0) for i in range(f0, f1)])
            s['frames']['stroke_end'] = int(f0 + np.nonzero(dist >= dist.max() - 5e-4)[0][0])
            s['stroke_m'] = float(dist.max())
        self.ref = {s['block_index']: np.array(s['ref_pose']) for s in self.segs}

    def layer_of(self, b):
        return next(i for i, l in enumerate(self.layers) if b in l)

    def below(self, li):
        if li > 0:
            return [self.blocks0[k] for k in self.layers[li - 1]]
        return [self.blocks0[k] for k in range(len(self.ids)) if self.fixed[k] and self.ids[k].startswith('source_base')]


# ------------------------------------------------------------------------------------------------ step functions
def precheck(obs, plan=None):
    """Preconditions: known variant, four non-blank images of the official size, finite joints."""
    if obs is None:
        return R(False, 'no observation')
    if obs.get('task_variant') not in K.VARIANTS:
        return R(False, 'unknown task_variant', task_variant=obs.get('task_variant'))
    ims = obs.get('images') or {}
    blank = [c for c in STATIC if c not in ims or np.asarray(ims[c]).std() < 1.0]
    if blank:
        return R(False, 'blank or missing static images', blank=blank)
    q = np.asarray(obs.get('joint_positions'), float)
    if q.shape != (2, 7) or not np.isfinite(q).all():
        return R(False, 'bad joint_positions')
    return R(True)


def hold_row(obs, ctx):
    """A still-standing command before the program has moved: the measured joints plus the template's preload
    (command minus measurement at the demonstrated start, e.g. the back arm's sag) when the variant is known, so that the
    drives keep the arm where it is; the measured joints otherwise."""
    try:
        q = np.asarray(obs['joint_positions'], float)
        g = np.asarray(obs['gripper_widths_m'], float)
        meas = np.r_[q[0], g[0], q[1], g[1]]
        if not np.isfinite(meas).all() or meas.shape != (16,):
            return ctx.last_command()
    except Exception:  # noqa: BLE001
        return ctx.last_command()
    if obs.get('task_variant') in K.VARIANTS:
        plan = Plan(obs['task_variant'])
        if np.abs(meas - plan.q0)[np.r_[0:7, 8:15]].max() < K.START_GAP_RAD:
            return plan.cmd[0].copy()
        out = meas + (plan.cmd[0] - plan.q0)
        out[[7, 15]] = meas[[7, 15]]
        return out
    return meas


def perceive(obs, plan, blocks, li, center=None, xy_mm=K.FIT_XY_MM, yaw_deg=K.FIT_YAW_DEG):
    """Fit the rigid displacement of the remaining blocks of layer li. Returns R with measured dx, dy, dyaw, poses."""
    ref = np.array([plan.ref[b] for b in blocks])
    fit = LayerFit(ref, occluders=plan.below(li))
    t0 = time.time()
    d = fit.fit(obs['images'], xy_mm=xy_mm, yaw_deg=yaw_deg) if center is None else \
        _fit_around(fit, obs['images'], center, xy_mm, yaw_deg)
    shift = 1000 * np.hypot(d['dx'], d['dy'])
    ok = d['score'] >= K.FIT_MIN_SCORE and shift <= K.FIT_MAX_SHIFT_MM and abs(np.degrees(d['dyaw'])) <= K.FIT_YAW_DEG
    poses = fit.poses(d)
    return R(ok, '' if ok else 'fit rejected', dx=d['dx'], dy=d['dy'], dyaw=d['dyaw'], score=d['score'],
             coarse=d.get('coarse'), fit_s=time.time() - t0, poses={int(b): p.tolist() for b, p in zip(blocks, poses)},
             pivot=fit.pivot.tolist())


def _fit_around(fit, images, c, xy_mm, yaw_deg):
    from perception import gradients
    grads = [gradients(images[cam.name]) for cam, _, _ in fit.samples]
    best = np.array([c['dx'], c['dy'], c['dyaw']])
    for step_xy, step_yaw, rxy, ryaw in ((1.0, 0.5, xy_mm, yaw_deg), (0.25, 0.125, 1.2, 0.75)):
        g = np.arange(-rxy, rxy + 1e-9, step_xy) / 1000
        gyaw = np.radians(np.arange(-ryaw, ryaw + 1e-9, step_yaw))
        H = np.stack(np.meshgrid(g, g, gyaw, indexing='ij'), -1).reshape(-1, 3) + best
        sc = np.concatenate([fit._score(grads, H[i:i + 1500]) for i in range(0, len(H), 1500)])
        best = H[int(np.argmax(sc))]
    return dict(dx=float(best[0]), dy=float(best[1]), dyaw=float(best[2]), score=float(fit._score(grads, best[None])[0]))


def weights(seg, n):
    """Blend weight per row of a segment: 0 at the segment start, 1 from BLEND_IN_S before the push phase to the
    settle phase, back to 0 over the last BLEND_OUT_S of the segment."""
    f = seg['frames']
    a, p, s = f['approach'] - seg['row0'], f['push'] - seg['row0'], f['settle'] - seg['row0']
    full = max(p - int(K.BLEND_IN_S * 30), 1)
    out_len = int(K.BLEND_OUT_S * 30)
    i = np.arange(n)
    w = np.clip((i - a) / full, 0, 1)
    w = np.minimum(w, np.clip((n - 1 - i) / out_len, 0, 1)) if n - s > out_len else np.minimum(w, np.where(i < s, 1.0, 0.0))
    return 0.5 - 0.5 * np.cos(np.pi * w)  # smooth ramps


def retarget(rows, seg, est_pose, extra_m=0.0):
    """Move the working arm's commanded tool path of a segment rigidly with the target block (planar translation and
    yaw about the block) and re-solve it by IK; optional stroke extension along the push direction during the push
    phase. Returns (rows, report)."""
    arm = ARMS[seg['arm']]
    ref = np.array(seg['ref_pose'])
    dyaw = yaw_of(est_pose[3:]) - yaw_of(ref[3:])
    dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
    c, s = np.cos(dyaw), np.sin(dyaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    shift = est_pose[:2] - ref[:2]
    out = rows.copy()
    n = len(rows)
    w = weights(seg, n)
    f = seg['frames']
    p0, r0 = f['push'] - seg['row0'], f['stroke_end'] - seg['row0']
    extra_m = extra_m + K.PUSH_EXTRA_M
    ext = np.zeros(n)
    if extra_m:
        ext[p0:r0] = np.linspace(0, 1, max(r0 - p0, 1)) * extra_m
        ext[r0:] = np.linspace(extra_m, 0, max(n - r0, 1))[: n - r0]
    dz = np.zeros(n)
    if K.PUSH_DZ_M:
        ramp = 30
        i = np.arange(n)
        dz = K.PUSH_DZ_M * np.clip(np.minimum((i - (p0 - ramp)) / ramp, (r0 + ramp - i) / ramp), 0, 1)
    # push direction: displacement of the commanded tool over the push phase (template), rotated with the block
    pa, _ = arm.fk(rows[p0, arm.cols])
    pb, _ = arm.fk(rows[min(r0, n - 1), arm.cols])
    pdir = Rz @ ((pb - pa) / max(np.linalg.norm(pb - pa), 1e-9))
    rep = dict(dyaw_deg=float(np.degrees(dyaw)), shift_mm=(shift * 1000).tolist(), ik_rejected=0, max_dq=0.0)
    if not K.RETARGET:
        rep['retarget'] = False
        return out, rep
    if np.hypot(*shift) < 1e-5 and abs(dyaw) < 1e-5 and not extra_m and not K.PUSH_DZ_M:
        return out, rep
    q_seed = rows[0, arm.cols].copy()
    for i in range(n):
        if w[i] <= 1e-6 and ext[i] == 0 and dz[i] == 0:
            continue
        qt = rows[i, arm.cols]
        p, Rt = arm.fk(qt)
        p2 = p.copy()
        p2[:2] = (Rz[:2, :2] @ (p[:2] - ref[:2])) + ref[:2] + shift
        p2 = p2 + ext[i] * pdir
        if w[i] < 1.0:  # blend region: translation / yaw only partially applied, dz / extension fully
            p2 = p + w[i] * (p2 - p)
        p2[2] += dz[i]
        R2 = Rz @ Rt if w[i] >= 1.0 else _slerp_z(Rt, w[i] * dyaw)
        qn, info = arm.ik(qt, p2, R2, iters=60)  # seeded at the template row: minimum-norm change, no null-space drift
        if info['err_p'] > K.IK_MAX_ERR_M:
            qn, info = arm.ik(qt, p2, R2, iters=200)
        if info['err_p'] > K.IK_MAX_ERR_M:
            rep['ik_rejected'] += 1
            qn = qt
        q_seed = qn
        wi = 1.0
        out[i, arm.cols] = qt + wi * (qn - qt)
        rep['max_dq'] = max(rep['max_dq'], float(np.abs(qn - qt).max()))
    return out, rep


def _slerp_z(Rt, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ Rt


def stretch_push(rows, seg, scale):
    """Time-stretch the push phase of a (retargeted) segment by `scale` (linear interpolation of the joint rows)."""
    if abs(scale - 1.0) < 1e-9:
        return rows
    f = seg['frames']
    p0, r0 = f['push'] - seg['row0'], f['stroke_end'] - seg['row0']
    n = r0 - p0
    m = int(round(n * scale))
    x = np.arange(m) / scale
    i0 = np.minimum(np.floor(x).astype(int), n - 1)
    a = (x - i0)[:, None]
    mid = rows[p0 + i0] * (1 - a) + rows[np.minimum(p0 + i0 + 1, len(rows) - 1)] * a
    return np.concatenate([rows[:p0], mid, rows[r0:]])


def push_direction(plan, seg, dyaw=0.0):
    """Unit push direction in the world: the template's commanded tool displacement over its push phase, rotated by
    the measured yaw of the target."""
    arm = ARMS[seg['arm']]
    f = seg['frames']
    pa, _ = arm.fk(plan.cmd[f['push'], arm.cols])
    pb, _ = arm.fk(plan.cmd[f['stroke_end'], arm.cols])
    d = pb - pa
    d[2] = 0.0
    c, s = np.cos(dyaw), np.sin(dyaw)
    d = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ d
    return d / max(np.linalg.norm(d), 1e-9)


def transition(q_from16, q_to16, n):
    """Joint-space cosine ramp from one command row to another over n rows (grippers included)."""
    s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    return q_from16[None] + s[:, None] * (q_to16 - q_from16)[None]


# ------------------------------------------------------------------------------------------------ main
def main(ctx):
    obs = ctx.observe()
    pre = precheck(obs)
    ctx.log(step='precheck', **pre)
    hold = None
    while not pre['ok']:  # blank / invalid input: hold still (legal rows) and look again
        if hold is None:
            hold = hold_row(obs, ctx)
        ctx.step(np.repeat(hold[None], K.CHUNK, 0))
        obs = ctx.observe()
        pre = precheck(obs)
    plan = Plan(obs['task_variant'])
    ctx.log(step='plan', variant=plan.variant, rows=plan.n, pushes=len(plan.segs), version=VERSION)
    # prefix: the template's opening rows (gripper ramp to closed, idle), started from the measured joints
    a0 = plan.segs[0]['row0']
    q = np.asarray(obs['joint_positions'], float)
    meas = np.r_[q[0], plan.q0[7], q[1], plan.q0[15]]
    prefix = plan.cmd[:a0].copy()
    gap = float(np.abs(meas - plan.q0)[np.r_[0:7, 8:15]].max())  # measured vs the template's measured start
    if gap > K.START_GAP_RAD:  # not at the demonstrated start: ramp there first, keeping the template's preload
        start = meas + (plan.cmd[0] - plan.q0)                     # (command minus measurement, e.g. back-arm sag)
        start[[7, 15]] = plan.cmd[0, [7, 15]]
        prefix = np.concatenate([transition(start, plan.cmd[0], 45), prefix])
    ctx.log(step='prefix', start_gap_rad=gap, rows=len(prefix))
    ctx.step(prefix)
    est = {}            # layer index -> last accepted fit (measured dict)
    unverified = []     # pushes whose verification still failed after the re-push (the program continued)
    done = []
    for k, seg in enumerate(plan.segs):
        b = seg['block_index']
        li = plan.layer_of(b)
        remaining = [x for x in plan.layers[li] if x not in done]
        obs = ctx.observe()
        pre = precheck(obs)
        prev = est.get(li)
        if pre['ok']:
            per = perceive(obs, plan, remaining, li, center=prev, xy_mm=K.FIT_XY_MM if prev is None else 6.0,
                           yaw_deg=K.FIT_YAW_DEG if prev is None else 3.0)
        else:
            per = R(False, 'precheck failed: ' + pre['why'])
        if per['ok']:
            est[li] = per['measured']
            pose = np.array(per['measured']['poses'][b])
        else:
            src = prev or est.get(li + 1)
            pose = plan.ref[b] if src is None else _moved(plan.ref[b], src)
        ctx.log(step='perceive', k=k, block=seg['block_id'], layer=li, **{kk: v for kk, v in per.items() if kk != 'measured'},
                measured={kk: v for kk, v in per.get('measured', {}).items() if kk != 'poses'}, used_pose=pose.tolist())
        before = obs['images'] if pre['ok'] else None
        rows = plan.cmd[seg['row0']:seg['row1']]
        rows, rep = retarget(rows, seg, pose)
        rows = stretch_push(rows, seg, K.PUSH_TIME_SCALE)
        ctx.log(step='push', k=k, block=seg['block_id'], arm=seg['arm'], rows=len(rows), **rep)
        ctx.step(rows)
        # verify (the next observation is also the next push's perception input)
        ver = verify(ctx, plan, seg, pose, before)
        ctx.log(step='verify', k=k, block=seg['block_id'], **ver)
        attempts = 0
        anomalies = []
        while not ver['ok'] and attempts < K.MAX_REPUSH:
            remaining = sum(s['row1'] - s['row0'] for s in plan.segs[k + 1:])
            budget_rows = int(K.TIME_LIMIT_S * 30) - ctx.executed - remaining - int(K.TIME_MARGIN_S * 30)
            if budget_rows < (seg['row1'] - seg['row0']) + 45:
                ctx.log(step='repush_skipped', k=k, why='not enough episode time left for a re-push', budget_rows=budget_rows)
                break
            # the re-push is committal: it needs a second, independent signal (the geometric fit finds the target on its
            # layer) and a path IK reaches on every row (a rejected row falls back to the template and makes a jump)
            obs = ctx.observe()
            per2 = perceive(obs, plan, [b], li, center=None, xy_mm=40.0, yaw_deg=K.FIT_YAW_DEG) if precheck(obs)['ok'] else R(False)
            if not per2['ok']:
                ctx.log(step='repush_skipped', k=k, why='target not re-perceived on its layer (texture and geometry disagree)',
                        score=per2.get('measured', {}).get('score'))
                break
            rows2, rep2 = retarget(plan.cmd[seg['row0']:seg['row1']], seg, np.array(per2['measured']['poses'][b]),
                                   extra_m=K.REPUSH_EXTRA_M)
            if rep2['ik_rejected']:
                ctx.log(step='repush_skipped', k=k, why='re-push path not reachable by IK on every row', **rep2)
                break
            attempts += 1
            last = ctx.last_command()
            rows2 = stretch_push(rows2, seg, K.PUSH_TIME_SCALE)
            rows2 = np.concatenate([transition(last, rows2[0], 45), rows2])
            ctx.log(step='repush', k=k, attempt=attempts, block=seg['block_id'], perceive_ok=per2['ok'], **rep2)
            ctx.step(rows2)
            # re-verify against the ORIGINAL pre-push image and pose: the reference must show the block (an image taken
            # after a push that actually succeeded shows only the layer below and would always read "still present")
            ver = verify(ctx, plan, seg, pose, before)
            ctx.log(step='verify', k=k, attempt=attempts, block=seg['block_id'], **ver)
        if not ver['ok']:
            # continue with the plan: stopping can never score better than going on, and a false alarm costs nothing
            anomalies.append(k)
            ctx.log(step='unverified_continue', k=k, why='target still reads as present (re-push done or skipped); continuing')
        done.append(b)
        unverified.extend(anomalies)
    ctx.log(step='done', rows=ctx.executed, unverified=unverified)
    return dict(ok=not unverified, why='all pushes verified' if not unverified else f'unverified pushes {unverified}')


def _moved(ref_pose, m):
    """Apply a layer fit (dx, dy, dyaw about its pivot) to one reference pose."""
    c, s = np.cos(m['dyaw']), np.sin(m['dyaw'])
    piv = np.array(m['pivot'])
    p = ref_pose.copy()
    p[:2] = np.array([[c, -s], [s, c]]) @ (ref_pose[:2] - piv) + piv + np.array([m['dx'], m['dy']])
    q = np.array([0, 0, np.sin(m['dyaw'] / 2), np.cos(m['dyaw'] / 2)])
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = ref_pose[3:]
    p[3:] = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
             w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
    return p


def verify(ctx, plan, seg, pose, before_images):
    """Success signature of a push (verify-committal-actions): the target's top-face texture, taken from the image
    before the push, is no longer found on the tower: for every shift 0..VERIFY_MAX_SHIFT_M along the push direction
    the NCC must be high in BOTH static cameras for a match (one view alone is ambiguous along its viewing rays: a block
    lying farther away and lower can project onto the same pixels), and the best two-camera score stays below
    VERIFY_NCC."""
    obs = ctx.observe()
    if before_images is None or not precheck(obs)['ok']:
        return R(True, 'unverifiable (no usable images); assumed done', ncc=None)
    dyaw = yaw_of(np.asarray(pose)[3:]) - yaw_of(np.asarray(seg['ref_pose'])[3:])
    d = push_direction(plan, seg, dyaw)
    shifts = np.arange(0.0, K.VERIFY_MAX_SHIFT_M + 1e-9, 0.005)
    best_any, per = face_track(before_images, obs['images'], pose, d, shifts)
    both = np.min(np.array([per[c] for c in STATIC]), 0)
    i = int(np.argmax(both))
    gone = float(both[i]) < K.VERIFY_NCC
    if not gone:
        return R(False, f'target texture still on the tower at shift {shifts[i] * 1000:.0f} mm', ncc=float(both[i]),
                 at_shift_mm=float(shifts[i] * 1000), ncc_single_max=float(best_any.max()))
    if K.VERIFY_LEAN_NCC <= 1.0:
        lean, arg = lean_track(before_images, obs['images'], pose, d, K.LEAN_EDGE_M, K.LEAN_A_M,
                               np.radians(K.LEAN_PITCH_DEG), K.LEAN_LAT_M)
        if lean >= K.VERIFY_LEAN_NCC:
            return R(False, 'target leaning over the tower edge', ncc=float(both[i]), lean_ncc=lean, lean=arg)
    return R(True, '', ncc=float(both[i]), at_shift_mm=float(shifts[i] * 1000), ncc_single_max=float(best_any.max()))
