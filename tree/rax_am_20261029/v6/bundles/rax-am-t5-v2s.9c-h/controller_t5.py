"""RAX-AM Task5 policy (rax-am-20261029 / t5): main(ctx) for the thread-inversion runtime (runtime.py, unchanged from
rax-t5) used by the tower-infer-v1 shim and by the in-process replica harness.

Three layers:
  1. classical perception (RAX GroupFit, am_perception.py): destination tower translation at the start; at the start of
     every target its source block (dx, dy, dyaw) and, from the second target on, the side-wall lateral re-fit;
  2. LEARNED skill selector (models/selcls_*, selrem_*): a classifier of the current skill from the observation
     (joints, widths, own command history features, offsets, time) and a remaining-rows head for the current skill
     pointer. The pointer only advances: when the remaining-rows head says the skill ends within this chunk, the chunk
     is cut there and the next skill starts at the next request; the classifier advances the pointer when it is
     confident (p > P_ADVANCE) that the arm is already in the next skill;
  3. LEARNED skill executor (models/exec_*): 16 rows of joint16 commands as deltas to the measured joints / widths,
     conditioned on skill id, progress, measured state, own last command, events3 and the perceived offsets.
  Classical safety filter (am_safety.py): bounds, per-row jump, tool workspace; a violation -> HOLD the last command
  (never a demonstration row).
  v1.4-h (T5-3 only): classical arm height loop while a block is held in the align / insert skills (am_height.py); it adds a
  small vertical correction to the working arm's rows and shows the learned models a view with that correction taken out.
  v1.5: safety filter dead-lock fix. No limit changed. After S.SLEW_AFTER consecutive holds, a rejected chunk whose ONLY violation is its first row's jump from the
  last command is rewritten as a smooth rate-limited approach from the last command to the executor's rows (am_safety.Safety.slew, every row within the original limit,
  re-checked by the unchanged filter) and the skill state advances. Every other violation still holds.
  v1.8: fixed slow-down of the first target's push in a window of the skill progress (am_slow.py); before the window every row is the earlier row.
  v1.9: at the start of the second target of T5-3, RGB measurement of the slot's near corners; the lateral offset changes only below 0.35 mm of predicted clearance (am_slot.py).
  v1.9c: fixed hand height compensation of the slowed push of T5-3's first target (am_drop.py).
Reads only: the two static images (perception) and all four (blank check), joint_positions, gripper_widths_m,
task_variant, and its own command history. No simulator state, no demonstration commands.
"""
import json
import time
from pathlib import Path

import numpy as np

import am_common as C
import am_drop
import am_height
import am_slot
import am_slow
import am_safety as S
import phase3
from am_perception import PercRef, perceive_dest, perceive_dest_sides, perceive_source

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
METHOD = "rax-am: learned skill selector + learned skill executor (numpy MLPs); classical RGB perception; classical safety filter: hold on any violation; a chunk rejected again after 2 held chunk(s), whose only violation is its first row's jump from the last command, is replaced by a classical rate-limited approach from the last command to the executor's rows (every row within the unchanged limits); no demonstration rows; classical arm height loop while a block is held in the align and insert skills of task 5-3 (feedback from FK of the measured joints, vertical correction of at most 4 mm); classical slow-down to one third speed of the first target's push skill inside a fixed window of the skill progress (no measurement, the rows still pass the unchanged safety filter); classical RGB measurement of the two near corners of the slot at the start of the second target of task 5-3, which changes the lateral destination offset given to the learned executor only when the predicted clearance is below 0.35 mm (at most 4 mm); fixed vertical correction of the slowed push of task 5-3's first target, at most 3 mm, because the arm lags less when slowed (the rows still pass the unchanged safety filter)"
VERSION = 'rax-am-t5-v1.9c-h'  # v1.5: safety filter dead-lock fix (am_safety.Safety.slew); v1.4-h: T5-3 classical height loop (am_height.py), T5-2 unchanged; v1.3: clip to the track bounds before the closing-onset limit; v1.1: gripper closing onset limit; v1.2: onset cap from the demos' closing profile, jitter ignored
STATIC = ('left_back_camera', 'right_front_camera')
P_ADVANCE = 0.9
CLS_AGREE_ROWS = 48  # the classifier may advance the pointer early only when the remaining-rows head says < 48 rows
MIN_SKILL_ROWS = 8
MAX_CONSEC_HOLDS = 30  # 30 rejected chunks in a row (16 s): stop and hold to the end
WATCHDOG_FACTOR = 2.5  #a skill running this many times its median demo length (+64 rows) is ended (logged)
_CACHE = {}
ABLATION = {}  # tests / ablations only: e.g. {'selector': 'off'} -> median-duration timing instead of the learned selector


def R(ok, why='', **measured):
    return dict(ok=bool(ok), why=why, measured=measured)


def precheck(obs):
    if obs is None:
        return R(False, 'no observation')
    if obs.get('task_variant') not in C.VARIANTS:
        return R(False, 'unknown task_variant')
    ims = obs.get('images') or {}
    blank = [c for c in STATIC if c not in ims or np.asarray(ims[c]).std() < 1.0]
    if blank:
        return R(False, 'blank or missing static images', blank=blank)
    q = np.asarray(obs.get('joint_positions'), float)
    g = np.asarray(obs.get('gripper_widths_m'), float)
    if q.shape != (2, 7) or not np.isfinite(q).all() or g.shape != (2,) or not np.isfinite(g).all():
        return R(False, 'bad joint_positions / gripper_widths_m')
    return R(True)


def meas16(obs):
    q = np.asarray(obs['joint_positions'], float)
    g = np.asarray(obs['gripper_widths_m'], float)
    out = np.r_[q[0], g[0], q[1], g[1]]
    assert out.shape == (16,) and np.isfinite(out).all()
    return out


class Models:
    def __init__(self, variant):
        self.variant = variant
        self.ex = C.NumpyMLP(MODELS / f'exec_{variant}.npz')
        self.cls = C.NumpyMLP(MODELS / f'selcls_{variant}.npz')
        self.rem = C.NumpyMLP(MODELS / f'selrem_{variant}.npz')
        self.out_mu = self.ex.p['out_mu']
        self.out_sd = self.ex.p['out_sd']
        self.dur_med = self.ex.p['dur_med']
        self.G = C.n_skills(variant)
        self.ref = PercRef(variant, MODELS)
        self.safety = S.Safety(variant)

    def execute(self, g, ks, q16, gap, ev3, off5):
        x = C.exec_features(self.variant, g, ks, self.dur_med, q16, gap, ev3, off5)
        y = self.ex(x)[0] * self.out_sd[g] + self.out_mu[g]
        return y.reshape(C.CHUNK, 16) + q16[None]

    def select(self, g, ks, q16, gap, ev3, off5, t):
        logits = self.cls(C.cls_features(q16, gap, ev3, off5, t))[0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        r = float(self.rem(C.rem_features(self.variant, g, ks, self.dur_med, q16, gap, ev3, off5, t))[0, 0]) * C.REM_CAP
        return p, r


def get_models(variant):
    if variant not in _CACHE:
        _CACHE[variant] = Models(variant)
    return _CACHE[variant]


def main(ctx):
    obs = ctx.observe()
    pre = precheck(obs)
    ctx.log(step='precheck', **pre)
    while not pre['ok']:  # unusable input: hold the measured pose and look again
        try:
            hold = meas16(obs)
        except Exception:  # noqa: BLE001
            hold = ctx.last_command()
        ctx.step(np.repeat(hold[None], C.CHUNK, 0))
        obs = ctx.observe()
        pre = precheck(obs)
    V = obs['task_variant']
    M = get_models(V)
    ctx.log(step='plan', variant=V, version=VERSION, skills=M.G)
    d = perceive_dest(obs['images'], M.ref)
    dshift0 = (d['dx'], d['dy']) if d['ok'] else (0.0, 0.0)
    dshift = dshift0
    ctx.log(step='perceive_dest', **d)
    ev = phase3.EventCounters()
    last = meas16(obs)
    src = {}
    g, ks, consec = 0, 0, 0
    n_closing = {c: 0 for c in S.GRIP_COLS}
    stats = dict(holds=0, chunks=0, switches=[], watchdog=0, cls_advance=0, slews=0, slow=0)
    slow_rows = 0  # rows sent in slow chunks; the events3 clock takes every am_slow.SPEED-th of them
    H = am_height.HeightLoop() if V == am_height.VARIANT else None  # None on T5-2: every line below then runs as in v1.3
    last_raw = last.copy()
    D = am_drop.Drop() if V == am_drop.VARIANT else None
    if H is not None:
        stats['height'] = H.log
    while g < M.G:
        k = g // C.NP
        if g % C.NP == 0 and ks == 0 and k not in src:
            obs = ctx.observe()
            seg = M.ref.segs[k]
            if precheck(obs)['ok']:
                if k > 0:
                    rf = perceive_dest_sides(obs['images'], M.ref, seg, M.ref.segs[:k], dshift0)
                    dshift = tuple(rf['use'])
                    ctx.log(step='perceive_dest_sides', k=k, **rf)
                    try:
                        sl = am_slot.adjust(obs['images'], M.ref, seg, dshift0, dshift)
                        dshift = tuple(sl['use'])
                        ctx.log(step='slot', k=k, **sl)
                    except Exception as exc:  # noqa: BLE001  (the offset stays as it was)
                        ctx.log(step='slot', k=k, error=repr(exc)[:200])
                ps = perceive_source(obs['images'], M.ref, seg)
            else:
                ps = dict(ok=False, why='unusable observation')
            src[k] = np.array([ps['dx'], ps['dy'], ps['dyaw']]) if ps['ok'] else np.zeros(3)
            ctx.log(step='perceive_source', k=k, used=src[k].tolist(), **ps)
        obs = ctx.observe(images=False)
        try:
            q16 = meas16(obs)
        except Exception:  # noqa: BLE001
            ctx.step(np.repeat(last[None], C.CHUNK, 0))
            stats['holds'] += 1
            continue
        gap = last - q16
        q16_m = q16  # what the learned models see
        if H is not None:
            H.update(g, ctx.executed, q16)
            q16_m, gap = H.model_view(q16, last_raw)
        if D is not None:
            mv = D.model_view(q16, last_raw)
            if mv is not None:
                q16_m, gap = mv
        ev3 = ev.features()
        off5 = np.r_[src[k], dshift]
        if ABLATION.get('perception') == 'off':  # ablation: the learned models get zero offsets
            off5 = np.zeros(5)
        t = ctx.executed - am_slow.extra_rows(stats['slow'])  # the models' clock: equals the rows executed until the slow window
        p, r = M.select(g, ks, q16_m, gap, ev3, off5, t)
        if ABLATION.get('selector') == 'off':  # ablation: fixed median-duration timing, classifier ignored
            r, p = float(M.dur_med[g] - ks), np.zeros(M.G)
        n = C.CHUNK
        why = None
        if g + 1 < M.G and p[g + 1] > P_ADVANCE and r < CLS_AGREE_ROWS:  # both learned heads agree
            n, why = 0, 'classifier'
        elif r < C.CHUNK - 0.5:
            n, why = max(0, int(round(r))), 'remaining'
        if ks + n < MIN_SKILL_ROWS:  # every demonstrated skill lasts >= 34 rows: no skill ends before 8 rows
            n, why = MIN_SKILL_ROWS - ks, None
        if ks > WATCHDOG_FACTOR * M.dur_med[g] + 64:
            n, why = 0, 'watchdog'
            stats['watchdog'] += 1
        if n == 0:
            stats['switches'].append((C.skill_name(g), int(ks), int(ctx.executed), why))
            stats['cls_advance'] += why == 'classifier'
            g, ks = g + 1, 0
            continue
        rows = M.execute(g, ks, q16_m, gap, ev3, off5)[:n]
        rows = S.grip_slew(np.clip(rows, M.safety.lo, M.safety.hi), last, n_closing)  # v1.3: bounds first
        slow = n == C.CHUNK and am_slow.active(V, g, ks)
        if slow:
            rows = am_slow.stretch(rows, last_raw)
        raw_end = rows[-1].copy()
        if H is not None:
            rows, c_end = H.apply(rows)
        if D is not None:
            rows, d_end = D.apply(rows, g, ks, slow, q16)
        rows, ok, sw = M.safety.filter(rows, last, first=stats['chunks'] == 0)
        if not ok and consec >= S.SLEW_AFTER and M.safety.only_first_row_jump(rows, last):  # v1.5: dead-lock fix, see the module docstring
            slewed, ok_sl, why_sl = M.safety.filter(M.safety.slew(rows, last), last)
            ctx.log(step='safety_slew', accepted=ok_sl, why=sw, why_slew=why_sl, skill=C.skill_name(g), ks=int(ks), consec=consec,
                    end_residual=float(np.abs(slewed[-1] - rows[-1]).max()))
            if ok_sl:
                raw_end = raw_end + slewed[-1] - rows[-1]  # the models' view of the own last row follows the row actually commanded
                rows, ok = slewed, True
                stats['slews'] += 1
        if not ok:
            stats['holds'] += 1
            consec += 1
            ctx.log(step='safety_hold', skill=C.skill_name(g), ks=int(ks), why=sw)
            if consec > MAX_CONSEC_HOLDS:
                ctx.log(step='stopped', why='safety filter rejected every chunk; holding until the end', **stats)
                return dict(ok=False, why='safety hold', holds=stats['holds'])
            rows = np.repeat(last[None], C.CHUNK, 0)
            n_closing = {c: 0 for c in S.GRIP_COLS}
            ctx.step(rows)
            for row in rows:
                ev.push(row)
            continue
        ctx.step(rows)
        for row in rows:
            if slow:
                slow_rows += 1
                if slow_rows % am_slow.SPEED:
                    continue
            ev.push(row)
        last = rows[-1].copy()
        last_raw = raw_end
        if H is not None:
            H.commit(c_end)
        if D is not None:
            D.commit(d_end)
        consec = 0
        stats['chunks'] += 1
        if slow:
            ks = am_slow.ks_after(ks, n)
            stats['slow'] += 1
            ctx.log(step='slow', ks=float(ks), extra=am_slow.extra_rows(stats['slow']))
        else:
            ks += n
        if n < C.CHUNK:
            stats['switches'].append((C.skill_name(g), int(ks), int(ctx.executed), why))
            g, ks = g + 1, 0
    ctx.log(step='done', rows=ctx.executed, **stats)
    return dict(ok=True, why='all skills completed', holds=stats['holds'])
