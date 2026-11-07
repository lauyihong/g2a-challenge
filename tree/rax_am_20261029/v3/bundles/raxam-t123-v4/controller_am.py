"""RAX-AM (RAX Action Model) Task1-3 policy: controller_am.main(ctx) (rax-am-20261029 [t123]).

Two learned levels on top of classical perception:
  1. perception (classical, RAX-T123 v4 code copied read-only): destination foundation shift once at the start, and the
     target block's (dx, dy, dyaw) whenever a new op's approach begins (two static cameras, rotated 180 deg into the
     camera model's orientation; RAX's per-variant render bias subtracted from the foundation fit);
  2. skill selector (learned MLP, selector.npz): once per 16-row chunk it scores the skill the policy should be in; the
     decoder stays or advances one step along the skill cycle (approach, close, lift, transport, place, release, retreat,
     settle, [park], next op / done). A second head names the arm of the next op;
  3. skill executor (learned MLP, executor.npz): conditioned on skill, rows spent in it, op, arm, variant, the policy's
     own last command, the perceived source offset and destination shift, it outputs the next 16 rows of the working
     arm's 8 command columns as deltas. The idle arm holds its own last command.
  4. safety filter (classical): finite, published bounds, joint limits, per-row jump limit, tool-point workspace; a
     failing chunk becomes a HOLD of the last command (never a template replay).
  5. start ramp (classical, v4, task1-2 only): measured start > 0.03 rad from the T1-2 demos' start: 45 rows of a cosine
     ramp to the demos' first command before anything else (same test and curve as RAX-T123 v4). Fixed rows, not learned.
No demonstration command is read at inference (the bundle holds no demo commands). Inputs: official observation
(static images for perception, joint_positions, gripper_widths_m, task_variant) and the policy's own command history.
ctx API (runtime.ProgramRunner): ctx.observe(images=True|False), ctx.step(rows), ctx.log(**rec), ctx.executed,
ctx.last_command().
"""
import json
import time
from pathlib import Path

import numpy as np

import am_core as C
import constants_am as K
from perception_t5 import GroupFit

HERE = Path(__file__).resolve().parent
VERSION = 'rax-am-t123-v4'  # v1 models; v2 safety-filter gripper fix + executor ts clamp; v3 park grammar; v4 T1-2 start ramp, models loaded at import
ABL = getattr(K, 'ABLATION', None)  # None in delivered bundles; 'no_perception' only in the ablation bundle
STATIC = ('left_back_camera', 'right_front_camera')


def _load_models():
    return dict(sel=C.MLP(HERE / 'selector.npz'), exe=C.MLP(HERE / 'executor.npz'),
                st={k: v.astype(np.float64) for k, v in np.load(HERE / 'stats.npz').items()},
                pr=json.loads((HERE / 'percref_t123.json').read_text()))


# v4: loaded completely when this module is imported, so before the endpoint listens and before any episode thread exists. Up to v3 the
# dict was filled lazily by the first episode: a second episode starting during that load saw a partial dict, its program died with a
# KeyError and the episode held still until it timed out.
_M = _load_models()


def models():
    return _M


def R(ok, why='', **measured):
    return dict(ok=bool(ok), why=why, measured=measured)


def static_images(obs):
    ims = obs['images']
    return {c: (np.asarray(ims[c])[::-1, ::-1] if K.STATIC_ROT180 else np.asarray(ims[c])) for c in STATIC}


def precheck(obs, need_images=True):
    if obs is None:
        return R(False, 'no observation')
    if obs.get('task_variant') not in C.VARIANTS:
        return R(False, 'unknown task_variant', task_variant=obs.get('task_variant'))
    if need_images:
        ims = obs.get('images') or {}
        blank = [c for c in STATIC if c not in ims or np.asarray(ims[c]).std() < 1.0]
        if blank:
            return R(False, 'blank or missing static images', blank=blank)
    q = np.asarray(obs.get('joint_positions'), float)
    g = np.asarray(obs.get('gripper_widths_m'), float)
    if q.shape != (2, 7) or not np.isfinite(q).all() or g.shape != (2,) or not np.isfinite(g).all():
        return R(False, 'bad joint_positions / gripper_widths_m')
    return R(True)


def q16_of(obs):
    q = np.asarray(obs['joint_positions'], float)
    g = np.asarray(obs['gripper_widths_m'], float)
    return np.r_[q[0], g[0], q[1], g[1]]


def _in_range(d, xy_mm, yaw_deg=None):
    ok = max(abs(d['dx']), abs(d['dy'])) * 1000 <= xy_mm - K.FIT_EDGE_MARGIN_MM
    if yaw_deg is not None:
        ok = ok and abs(np.degrees(d['dyaw'])) <= yaw_deg - 0.25
    return ok


def perceive_dest(obs, pr):
    fit = GroupFit(np.array(pr['dest_blocks']))
    t0 = time.time()
    d = fit.fit_xy(static_images(obs), xy_mm=K.DEST_XY_MM)
    ok = d['score'] >= K.DEST_MIN_SCORE and _in_range(d, K.DEST_XY_MM)
    b = np.asarray(pr['dest_bias_mm']) / 1000
    return R(ok, '' if ok else 'destination fit rejected', dx=d['dx'] - b[0], dy=d['dy'] - b[1], score=d['score'],
             fit_s=time.time() - t0)


def perceive_source(obs, op):
    fit = GroupFit(np.array(op['ref_pose'])[None], occluders=[np.array(o) for o in op['occluders']])
    t0 = time.time()
    d = fit.fit_xyyaw(static_images(obs), xy_mm=K.SRC_XY_MM, yaw_deg=K.SRC_YAW_DEG)
    ok = d['score'] >= K.SRC_MIN_SCORE and _in_range(d, K.SRC_XY_MM, K.SRC_YAW_DEG)
    return R(ok, '' if ok else 'source fit rejected', dx=d['dx'], dy=d['dy'], dyaw=d['dyaw'], score=d['score'],
             fit_s=time.time() - t0)


def safety(rows, last, arm):
    """Classical filter: returns (ok, why). v2: the gripper columns are only clipped to the published bounds (an
    over-open command is harmless; v1 turned a 1 mm over-open release into a 16-row HOLD with the gripper still closed),
    and a gripper step may be as large as the teacher's release step (MAX_GRIP_STEP_M 0.03 m)."""
    if not np.isfinite(rows).all():
        return False, 'non-finite'
    jc = np.r_[0:7, 8:15]
    lo, hi = np.asarray(K.ACTION_LO), np.asarray(K.ACTION_HI)
    if (rows[:, jc] < lo[jc] - 1e-6).any() or (rows[:, jc] > hi[jc] + 1e-6).any():
        return False, 'published joint bounds'
    if (rows[:, [7, 15]] < -0.02).any() or (rows[:, [7, 15]] > 0.12).any():
        return False, 'gripper far outside bounds'
    cols = C.WCOLS[arm]
    fk = C.FK[arm]
    qj = rows[:, cols[:7]]
    if (qj < fk.lo - 1e-6).any() or (qj > fk.hi + 1e-6).any():
        return False, 'joint limits'
    seq = np.vstack([last[None], rows])
    d = np.abs(np.diff(seq, axis=0))
    if d[:, jc].max() > K.MAX_JOINT_STEP_RAD:
        return False, 'joint jump %.4f' % float(d[:, jc].max())
    if d[:, [7, 15]].max() > K.MAX_GRIP_STEP_M:
        return False, 'gripper jump %.4f' % float(d[:, [7, 15]].max())
    p, _ = C.tool_pose(arm, qj)
    w = K.WORKSPACE[str(arm)]
    if (p < np.asarray(w['lo'])).any() or (p > np.asarray(w['hi'])).any():
        return False, 'workspace'
    return True, ''


def main(ctx):
    M = models()
    obs = ctx.observe()
    pre = precheck(obs)
    ctx.log(step='precheck', **pre)
    while not pre['ok']:  # unusable input: hold still and look again
        try:
            hold = q16_of(obs)
            assert np.isfinite(hold).all()
        except Exception:  # noqa: BLE001
            hold = ctx.last_command()
        ctx.step(np.repeat(hold[None], C.H, 0))
        obs = ctx.observe()
        pre = precheck(obs)
    variant = obs['task_variant']
    vi = C.VARIANTS.index(variant)
    pr = M['pr'][variant]
    ops, n_ops = pr['ops'], pr['n_ops']
    st = M['st']
    q16 = q16_of(obs)
    last = q16.copy()
    jc = np.r_[0:7, 8:15]
    last[jc] = q16[jc] + np.asarray(pr['preload'])[jc]
    last[[7, 15]] = pr['grip0']
    start = K.START_RAMP.get(variant)  # v4: only task1-2 has a demonstrated start away from the official public start
    gap = None if start is None else float(np.abs(q16[jc] - np.asarray(start['qpos0'])[jc]).max())
    ramp = gap is not None and gap > K.START_GAP_RAD
    ctx.log(step='start_pose', variant=variant, q16=q16.tolist(), gap=gap, ramp=ramp)  # log only
    if ramp:  # same test and cosine curve as RAX-T123 v4 controller_t123.main: go to the demonstrated first command first
        c0 = np.asarray(start['cmd0'], float)
        sc = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, K.START_RAMP_ROWS + 1) / K.START_RAMP_ROWS)
        ctx.step(last[None] + sc[:, None] * (c0 - last)[None])
        obs = ctx.observe()
        q16 = q16_of(obs)
        last = c0.copy()
        last[[7, 15]] = pr['grip0']
    hist = [last.copy()]
    ctx.log(step='start', variant=variant, version=VERSION, n_ops=n_ops)
    dest = perceive_dest(obs, pr)
    dshift = np.array([dest['measured']['dx'], dest['measured']['dy']]) if dest['ok'] and ABL != 'no_perception' else np.zeros(2)
    ctx.log(step='perceive_dest', ok=dest['ok'], why=dest['why'], measured=dest['measured'], used=dshift.tolist())
    csrc = np.zeros((n_ops, 3))
    ref = np.array([o['ref'] for o in ops])
    goal = np.array([o['goal'] for o in ops])

    def look(k, o):
        per = perceive_source(o, ops[k]) if precheck(o)['ok'] else R(False, 'unusable observation')
        if per['ok']:
            if ABL != 'no_perception':  # ablation bundles only: perception measured and logged but not used
                csrc[k] = [per['measured']['dx'], per['measured']['dy'], per['measured']['dyaw']]
        ctx.log(step='perceive_source', k=k, block=ops[k]['block_id'], ok=per['ok'], why=per['why'],
                measured=per['measured'], used=csrc[k].tolist())
    skill, ts, n_rel = 'approach', 0, 0
    look(0, obs)
    stats = dict(chunks=0, holds=0, switches=[], arm_disagree=0)
    while True:
        k = n_rel if C.SK[skill] <= C.SK['release'] else n_rel - 1
        k = int(min(max(k, 0), n_ops - 1))
        arm = int(ops[k]['arm'])
        t = ctx.executed
        if t >= K.MAX_ROWS:
            ctx.log(step='time_limit', executed=t)
            break
        o = ctx.observe(images=False)
        if not precheck(o, need_images=False)['ok']:
            ctx.step(np.repeat(hist[-1][None], C.H, 0))
            hist.append(hist[-1].copy())
            ts += C.H
            continue
        q16 = q16_of(o)
        prev16 = hist[max(len(hist) - 1 - C.H, 0)]
        # ---- learned skill selector + monotone decoder
        xs = C.selector_features(np.array([vi]), np.array([n_rel]), np.array([C.SK[skill]]), np.array([ts]), q16[None],
                                 hist[-1][None], prev16[None], np.array([arm]), csrc[k][None], dshift[None],
                                 ref[k][None], goal[k][None], st)
        out = M['sel'](xs)[0]
        ps = C.softmax(out[:C.N_SKILL])
        pa = C.softmax(out[C.N_SKILL:])
        allowed = [skill] + [s for s in C.NEXT[skill]
                             if not (s == 'approach' and n_rel >= n_ops) and not (s == 'done' and n_rel < n_ops)]
        if skill == 'settle' and K.PARK_GRAMMAR:  # v3: task grammar from the op table (as in every train demo): after an
            # op the working arm parks iff the next op uses the other arm or no op is left; otherwise the next approach
            # follows. The learned selector still decides WHEN to leave 'settle'.
            must_park = n_rel >= n_ops or int(ops[n_rel]['arm']) != int(ops[n_rel - 1]['arm'])
            allowed = [s for s in allowed if s == 'settle' or s == ('park' if must_park else 'approach')]
        new = max(allowed, key=lambda s: ps[C.SK[s]])
        if new != skill:
            stats['switches'].append((t, skill, new))
            ctx.log(step='switch', frm=skill, to=new, ts=ts, p=round(float(ps[C.SK[new]]), 3), n_rel=n_rel)
            if skill == 'release':
                n_rel += 1
            skill, ts = new, 0
            if skill == 'done':
                break
            if skill == 'approach':
                k = n_rel
                arm_head = int(np.argmax(pa))
                if arm_head != int(ops[k]['arm']):
                    stats['arm_disagree'] += 1
                ctx.log(step='next_op', k=k, arm_head=arm_head, arm_table=int(ops[k]['arm']), p_arm=pa.round(3).tolist())
                look(k, ctx.observe())
            k = n_rel if C.SK[skill] <= C.SK['release'] else n_rel - 1
            k = int(min(max(k, 0), n_ops - 1))
            arm = int(ops[k]['arm'])
        # ---- learned skill executor
        cols = C.WCOLS[arm]
        last = hist[-1]
        xe = C.exec_features(np.array([vi]), np.array([k]), np.array([arm]), np.array([C.SK[skill]]), np.array([min(ts, K.TS_MAX[skill])]),
                             last[cols][None], csrc[k][None], dshift[None], ref[k][None], goal[k][None], st)
        delta = M['exe'](xe)[0].reshape(C.H, 8)
        rows = np.repeat(last[None], C.H, 0)
        rows[:, cols] = last[cols][None] + delta
        ok, why = safety(rows, last, arm)
        rows = np.clip(rows, K.ACTION_LO, K.ACTION_HI)
        if not ok:
            stats['holds'] += 1
            ctx.log(step='safety_hold', why=why, skill=skill, ts=ts, k=k)
            rows = np.repeat(last[None], C.H, 0)
        ctx.step(rows)
        hist.extend(list(rows))
        ts += C.H
        stats['chunks'] += 1
    ctx.log(step='done', rows=ctx.executed, n_rel=n_rel, holds=stats['holds'], arm_disagree=stats['arm_disagree'],
            switches=len(stats['switches']))
    return dict(ok=n_rel >= n_ops, why=f'n_rel {n_rel}/{n_ops}', holds=stats['holds'], arm_disagree=stats['arm_disagree'])
