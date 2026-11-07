"""RAX-AM Task4 policy (rax-am-20261029, t4): main(ctx) for the RAX thread-inversion runtime; one 16-row chunk per
evaluator request. Deterministic, CPU, numpy only, no external API.

Layers:
  1. perception (CLASSICAL, RAX code reused read-only from rax_lib/): at the start of every push's approach skill, the
     two static RGB cameras give the target block's rigid pose (LayerFit edge search) -> offset (dx, dy, dyaw) against
     the reference pose; the RAX NCC push check (face_track) of the previous push is computed and LOGGED only.
  2. skill selector (LEARNED MLP, selector.npz): from q16, current skill / push index / progress and the offset it
     predicts whether and at which row of the next chunk the current skill ends and which skill follows. The policy only
     enforces the legal skill order (approach -> push -> retreat/settle -> next approach | done).
  3. skill executor (LEARNED MLP, executor.npz): the next 16 rows of joint16 commands as deltas from the measured q16,
     conditioned on skill, push index, progress and the perceived offset.
  4. safety filter (CLASSICAL): finite, joint limits, per-row step limit (vs the previous command), tool height floor;
     any violation -> HOLD (the policy's own last command repeated), never a template replay. No demo command rows are
     stored in the bundle.
     v2: no limit changed. After SLEW_AFTER consecutive holds, a rejected chunk whose ONLY violation is its first row's jump from the last command
     is rewritten as a smooth rate-limited approach from the last command to the executor's rows (slew_rows, every row within the original limit,
     re-checked by safety()) and the skill state advances. Any other violation still holds. Without this the skill state never advanced: the chunk
     is q-relative, so re-anchoring left the jump unchanged and the chunk was rejected until the end of the episode.
Inputs read: observation images (left_back_camera, right_front_camera for perception / NCC; all four for the blank
check), joint_positions, gripper_widths_m, task_variant; plus the policy's own command / skill history.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rax_lib'))
sys.path.insert(0, str(HERE))
from geom import yaw_of  # noqa: E402
from kin2 import Arm  # noqa: E402
from perception import LayerFit, face_track, gradients  # noqa: E402
from t4am_feat import CHUNK, N_BOUND, SKILLS, NumpyMLP, features, wrap_half_pi  # noqa: E402

VERSION = 'rax-am-t4-v7p-k'  # v7p teacher k; v2: safety filter dead-lock fix (slew_rows); v1: first version
METHOD = "rax-am: learned MLP skill selector + learned MLP skill executor (joint deltas, 16 rows); classical RGB pose perception; classical safety filter: hold on any violation; a chunk rejected again after 3 held chunk(s), whose only violation is its first row's jump from the last command, is replaced by a classical rate-limited approach from the last command to the executor's rows (every row within the unchanged limits); no demonstration rows"
VARIANTS = ('task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3')
STATIC = ('left_back_camera', 'right_front_camera')
ARMS = {0: Arm('left'), 1: Arm('back')}
# perception constants (RAX v4 constants.py, same values)
FIT_XY_MM, FIT_YAW_DEG, FIT_MIN_SCORE, FIT_MAX_SHIFT_MM = 22.0, 12.0, 0.08, 20.0
VERIFY_MAX_SHIFT_M = 0.09
# safety filter constants
STEP_FACTOR, STEP_ADD = 2.0, 0.01       # per-row joint step limit = 2 x demo max step + 0.01 rad
ROW0_FACTOR = 2.0                        # looser limit for the chunk's first row
HOLD_REANCHOR = 3                        # consecutive holds before the hold row re-anchors to the measured joints
SLEW_AFTER = 3                           # v2: consecutive holds before a chunk rejected only for its first row is rate limited instead of held
LIMIT_MARGIN = 0.02                      # rad beyond the chain joint limits
TOOL_Z_MARGIN = 0.03                     # m below the lowest demonstrated tool height
TIME_LIMIT_ROWS = int(210 * 30)
# ablation switch (evaluation only): RAXAM_SELECTOR=fixed replaces the learned selector by fixed mean durations
SELECTOR_MODE = os.environ.get('RAXAM_SELECTOR', 'learned')
MODEL_DIR = Path(os.environ.get('RAXAM_MODELS', str(HERE / 'models')))
LEGAL = {0: {1}, 1: {2}, 2: {3, 4}, 3: {4, 1, 5}, 4: {3, 1, 5}}


def R(ok, why='', **measured):
    return dict(ok=bool(ok), why=why, measured=measured)


class Models:
    def __init__(self, variant):
        d = MODEL_DIR / variant
        self.ex = NumpyMLP(d / 'executor.npz')
        self.se = NumpyMLP(d / 'selector.npz')
        self.pc = json.loads((d / 'percept.json').read_text())
        self.qm, self.qs, self.ys = self.ex.extra['q_mean'], self.ex.extra['q_std'], self.ex.extra['y_scale']
        self.sqm, self.sqs = self.se.extra['q_mean'], self.se.extra['q_std']
        self.n_push = self.pc['n_push']
        self.pushes = self.pc['pushes']
        self.layers = self.pc['layers']
        self.ref = {p['block_index']: np.array(p['ref_pose']) for p in self.pushes}
        self.preload = np.array(self.pc['preload'])
        self.step_max = STEP_FACTOR * np.array(self.pc['demo_step_max']) + STEP_ADD
        self.z_floor = self.pc['tool_z_min'] - TOOL_Z_MARGIN
        fs = d / 'fixed_schedule.json'  # ABLATION data only (mean train durations); unused in 'learned' mode
        fs = json.loads(fs.read_text()) if fs.exists() else dict(durations={}, next={})
        self.fixed_dur = {tuple(map(int, k.split(','))): v for k, v in fs['durations'].items()}
        self.fixed_next = fs['next']

    def below(self, li):
        return [np.array(p) for p in self.pc['below'][li]]


def precheck(obs):
    if obs is None:
        return R(False, 'no observation')
    if obs.get('task_variant') not in VARIANTS:
        return R(False, 'unknown task_variant')
    ims = obs.get('images') or {}
    blank = [c for c in STATIC if c not in ims or np.asarray(ims[c]).std() < 1.0]
    if blank:
        return R(False, 'blank or missing static images', blank=blank)
    q = np.asarray(obs.get('joint_positions'), float)
    g = np.asarray(obs.get('gripper_widths_m'), float)
    if q.shape != (2, 7) or g.shape != (2,) or not (np.isfinite(q).all() and np.isfinite(g).all()):
        return R(False, 'bad joint_positions / gripper_widths_m')
    return R(True)


def q16_of(obs):
    q = np.asarray(obs['joint_positions'], float)
    g = np.asarray(obs['gripper_widths_m'], float)
    return np.r_[q[0], g[0], q[1], g[1]]


# ------------------------------------------------------------------ perception (RAX v4 perceive / _fit_around, reused)
def _fit_around(fit, images, c, xy_mm, yaw_deg):
    grads = [gradients(images[cam.name]) for cam, _, _ in fit.samples]
    best = np.array([c['dx'], c['dy'], c['dyaw']])
    for step_xy, step_yaw, rxy, ryaw in ((1.0, 0.5, xy_mm, yaw_deg), (0.25, 0.125, 1.2, 0.75)):
        g = np.arange(-rxy, rxy + 1e-9, step_xy) / 1000
        gyaw = np.radians(np.arange(-ryaw, ryaw + 1e-9, step_yaw))
        H = np.stack(np.meshgrid(g, g, gyaw, indexing='ij'), -1).reshape(-1, 3) + best
        sc = np.concatenate([fit._score(grads, H[i:i + 1500]) for i in range(0, len(H), 1500)])
        best = H[int(np.argmax(sc))]
    return dict(dx=float(best[0]), dy=float(best[1]), dyaw=float(best[2]), score=float(fit._score(grads, best[None])[0]))


def perceive(obs, M, blocks, li, center=None, xy_mm=FIT_XY_MM, yaw_deg=FIT_YAW_DEG):
    ref = np.array([M.ref[b] for b in blocks])
    fit = LayerFit(ref, occluders=M.below(li))
    t0 = time.time()
    d = fit.fit(obs['images'], xy_mm=xy_mm, yaw_deg=yaw_deg) if center is None else \
        _fit_around(fit, obs['images'], center, xy_mm, yaw_deg)
    shift = 1000 * np.hypot(d['dx'], d['dy'])
    ok = d['score'] >= FIT_MIN_SCORE and shift <= FIT_MAX_SHIFT_MM and abs(np.degrees(d['dyaw'])) <= FIT_YAW_DEG
    poses = fit.poses(d)
    return R(ok, '' if ok else 'fit rejected', dx=d['dx'], dy=d['dy'], dyaw=d['dyaw'], score=d['score'],
             fit_s=time.time() - t0, poses={int(b): p.tolist() for b, p in zip(blocks, poses)}, pivot=fit.pivot.tolist())


def _moved(ref_pose, m):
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


def offset_of(M, k, pose):
    r = np.array(M.pushes[k]['ref_pose'])
    return np.array([pose[0] - r[0], pose[1] - r[1], float(wrap_half_pi(yaw_of(pose[3:]) - yaw_of(r[3:])))])


def ncc_check(M, k, pose, before, obs):
    """RAX's push check, logged only: max over shifts 0..90 mm along the push direction of the two-camera min NCC of
    the target's top-face texture (pre-push image) in the current image. < 0.5 reads 'target left the tower'."""
    if before is None or not precheck(obs)['ok']:
        return None
    dyaw = yaw_of(np.asarray(pose)[3:]) - yaw_of(np.asarray(M.pushes[k]['ref_pose'])[3:])
    d = np.array(M.pushes[k]['direction'], float)
    d[2] = 0.0
    c, s = np.cos(dyaw), np.sin(dyaw)
    d = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ d
    d /= max(np.linalg.norm(d), 1e-9)
    shifts = np.arange(0.0, VERIFY_MAX_SHIFT_M + 1e-9, 0.005)
    _, per = face_track(before, obs['images'], pose, d, shifts)
    both = np.min(np.array([per[c] for c in STATIC]), 0)
    return float(both.max())


# ------------------------------------------------------------------ learned layers + safety
def select(M, x, s, k, visited, p, surv=1.0):
    """Learned selector -> (boundary row 0..16, next skill, survival). Only the legal-order constraint is classical.
    The boundary head is read as a hazard: the skill ends at the arg-max boundary row, or, when the learned probability
    that the skill is still running (product over the chunks of the skill of P(no boundary)) drops below 0.5, at the
    most probable boundary row (a skill whose end the inputs cannot pinpoint, e.g. the demos' variable wait at the
    stroke end, then ends at its learned median duration instead of never)."""
    if SELECTOR_MODE == 'fixed':  # ABLATION: fixed mean durations per (k, skill) from the train demos
        L = M.fixed_dur.get((k, s), 1e9)
        if L - p > CHUNK:
            return 0, None, surv
        bi = int(min(max(np.ceil(L - p), 1), CHUNK))
        nx = M.fixed_next[f'{k},{s}']
        return bi, nx, surv
    o = M.se(x)[0]
    lb = o[:N_BOUND] - o[:N_BOUND].max()
    pb = np.exp(lb) / np.exp(lb).sum()
    bi = int(np.argmax(pb))
    surv = surv * float(pb[0])
    if bi == 0 and surv < 0.5:
        bi = 1 + int(np.argmax(pb[1:]))
    if bi == 0:
        return 0, None, surv
    logits = o[N_BOUND:]
    legal = set(LEGAL[s]) - (visited & {3, 4})
    if s != 0:
        legal = {n for n in legal if not (n == 1 and k + 1 >= M.n_push) and not (n == 5 and k + 1 < M.n_push)}
    if not legal:
        return 0, None, surv
    nx = max(legal, key=lambda n: logits[n])
    return bi, nx, surv


def safety(M, rows, prev):
    """Returns (ok, why). prev: previous command row (or the measured hold row before the first chunk)."""
    if rows.shape != (CHUNK, 16) or not np.isfinite(rows).all():
        return False, 'non-finite'
    steps = np.abs(np.diff(np.vstack([prev[None], rows]), axis=0))
    j = np.r_[0:7, 8:15]
    lim = np.tile(M.step_max, (CHUNK, 1))
    lim[0] *= ROW0_FACTOR  # first row vs the previous chunk's last command: the q-relative chunk may re-anchor a little
    if (steps[:, j] > lim[:, j]).any():
        i, c = np.unravel_index(np.argmax(steps[:, j] - lim[:, j]), steps[:, j].shape)
        return False, f'step limit row {i} col {j[c]}: {steps[i, j[c]]:.4f} > {lim[i, j[c]]:.4f}'
    for a in ARMS.values():
        qa = rows[:, a.cols]
        if (qa < a.lo - LIMIT_MARGIN).any() or (qa > a.hi + LIMIT_MARGIN).any():
            return False, f'joint limit ({a.side})'
        for r in (0, CHUNK // 2, CHUNK - 1):
            if a.fk(qa[r])[0][2] < M.z_floor:
                return False, f'tool below floor ({a.side})'
    return True, ''


def first_row_only(M, rows, prev):
    """v2: True when the first row's jump from the last command is the chunk's ONLY violation of safety(): rows finite, rows 1.. within the per-row
    limit, joint limits and tool floor respected, and row 0 over its limit."""
    if rows.shape != (CHUNK, 16) or not np.isfinite(rows).all():
        return False
    steps = np.abs(np.diff(np.vstack([prev[None], rows]), axis=0))
    j = np.r_[0:7, 8:15]
    if not (steps[0, j] > ROW0_FACTOR * M.step_max[j]).any() or (steps[1:][:, j] > M.step_max[j]).any():
        return False
    for a in ARMS.values():
        qa = rows[:, a.cols]
        if (qa < a.lo - LIMIT_MARGIN).any() or (qa > a.hi + LIMIT_MARGIN).any():
            return False
        for r in (0, CHUNK // 2, CHUNK - 1):
            if a.fk(qa[r])[0][2] < M.z_floor:
                return False
    return True


def slew_rows(M, rows, prev):
    """v2: the chunk as an approach from the last command: the first row's offset from it fades linearly to zero over the chunk (so a jump within reach ends exactly on
    the executor's last row), each arm joint's step clipped to the per-row limit (M.step_max, also for row 0, where safety() would allow twice that). Grippers unchanged."""
    out = rows.copy()
    j = np.r_[0:7, 8:15]
    e = prev[j] - rows[0, j]
    cur = prev[j].copy()
    lim = M.step_max[j] * (1.0 - 1e-9)  # a hair inside the limit: a step clipped exactly to it could round above it and fail the filter's re-check
    for i in range(CHUNK):
        cur = cur + np.clip(rows[i, j] + e * (CHUNK - 1 - i) / CHUNK - cur, -lim, lim)
        out[i, j] = cur
    return out


def main(ctx):
    obs = ctx.observe()
    pre = precheck(obs)
    ctx.log(step='precheck', **pre)
    while not pre['ok']:
        try:
            hold = q16_of(obs)
            assert np.isfinite(hold).all() and hold.shape == (16,)
        except Exception:  # noqa: BLE001
            hold = ctx.last_command()
        ctx.step(np.repeat(hold[None], CHUNK, 0))
        obs = ctx.observe()
        pre = precheck(obs)
    M = Models(obs['task_variant'])
    ctx.log(step='models', variant=obs['task_variant'], version=VERSION, selector_mode=SELECTOR_MODE, pushes=M.n_push)
    s, k, p = 0, 0, 0
    visited = set()
    offset = np.zeros(3)
    est = {}
    perceived_k, before, pose_k = -1, None, None
    prev = q16_of(obs) + M.preload
    prev[[7, 15]] = q16_of(obs)[[7, 15]]
    holds = 0
    surv = 1.0
    hstreak = 0
    slews = 0
    while ctx.executed < TIME_LIMIT_ROWS:
        obs = ctx.observe()
        ok_obs = precheck(obs)['ok']
        if not ok_obs:
            ctx.step(np.repeat(prev[None], CHUNK, 0))
            holds += 1
            continue
        q16 = q16_of(obs)
        if s in (1, 2, 3, 4) and perceived_k != k:
            # skill start of push k: check the previous push (logged only), then perceive the new target
            if perceived_k >= 0:
                ctx.log(step='ncc_check', k=perceived_k, ncc=ncc_check(M, perceived_k, pose_k, before, obs))
            P = M.pushes[k]
            b, li = P['block_index'], P['layer']
            done_b = [M.pushes[j]['block_index'] for j in range(k)]
            remaining = [x for x in M.layers[li] if x not in done_b]
            prv = est.get(li)
            per = perceive(obs, M, remaining, li, center=prv, xy_mm=FIT_XY_MM if prv is None else 6.0,
                           yaw_deg=FIT_YAW_DEG if prv is None else 3.0)
            if per['ok']:
                est[li] = per['measured']
                pose = np.array(per['measured']['poses'][b])
            else:
                src = prv or est.get(li + 1)
                pose = M.ref[b] if src is None else _moved(M.ref[b], src)
            offset = offset_of(M, k, pose)
            perceived_k, before, pose_k = k, obs['images'], pose
            ctx.log(step='perceive', k=k, block=P['block_id'], ok=per['ok'], why=per['why'],
                    score=per['measured'].get('score'), fit_s=per['measured'].get('fit_s'),
                    offset_mm_deg=[offset[0] * 1000, offset[1] * 1000, float(np.degrees(offset[2]))])
        x = features(q16, s, k, p, offset, M.qm, M.qs)
        rows = q16[None] + (M.ex(x)[0] * M.ys).reshape(CHUNK, 16)
        rows[:, [7, 15]] = np.clip(rows[:, [7, 15]], 0.0, 0.1)
        ok, why = safety(M, rows, prev)
        if not ok and hstreak >= SLEW_AFTER and first_row_only(M, rows, prev):  # v2: dead-lock fix, see the module docstring
            sl = slew_rows(M, rows, prev)
            ok_sl, why_sl = safety(M, sl, prev)
            ctx.log(step='slew', accepted=ok_sl, why=why, why_slew=why_sl, skill=SKILLS[s], k=k, progress=p, streak=hstreak,
                    end_residual=float(np.abs(sl[-1] - rows[-1]).max()))
            if ok_sl:
                rows, ok = sl, True
                slews += 1
        if not ok:
            # HOLD: repeat the policy's own last command; the skill state does not advance. After HOLD_REANCHOR
            # consecutive holds the hold row becomes the measured joints (+ the demonstrated drive preload): still a
            # hold where the arm is, and the next chunk is checked against it (no dead-lock on a stale command)
            holds += 1
            hstreak += 1
            ctx.log(step='hold', why=why, skill=SKILLS[s], k=k, progress=p, streak=hstreak)
            if hstreak >= HOLD_REANCHOR:
                h = q16 + M.preload
                h[[7, 15]] = prev[[7, 15]]
                if np.isfinite(h).all():
                    prev = h
            ctx.step(np.repeat(prev[None], CHUNK, 0))
            continue
        hstreak = 0
        xs = x if SELECTOR_MODE == 'fixed' else features(q16, s, k, p, offset, M.sqm, M.sqs)
        bi, nx, surv = select(M, xs, s, k, visited, p, surv)
        ctx.step(rows)
        prev = rows[-1].copy()
        if bi > 0 and nx is not None:
            surv = 1.0
            ctx.log(step='switch', frm=SKILLS[s], to=SKILLS[nx], k=k, at_progress=p + bi)
            if nx == 5:
                ctx.log(step='done', k=k, holds=holds, slews=slews)
                if pose_k is not None:
                    ctx.log(step='ncc_check', k=k, ncc=ncc_check(M, k, pose_k, before, ctx.observe()))
                return dict(ok=True, why='selector: done', holds=holds)
            if nx == 1 and s != 0:
                k += 1
                visited = set()
            visited.add(nx)
            s, p = nx, CHUNK - bi
        else:
            p += CHUNK
    ctx.log(step='time_limit', k=k, skill=SKILLS[s], holds=holds)
    return dict(ok=False, why='time limit', holds=holds)
