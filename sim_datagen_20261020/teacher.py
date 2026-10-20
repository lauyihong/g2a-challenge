"""Privileged scripted teacher for D1 (Mimic-like: demo template + block-referenced joint corrections).

Pure numpy; runs inside the Isaac process (one Teacher per env slot) and in CPU unit tests.

Idea (same family as E6 relabel_v6, which is validated): the label at 10 Hz frame i is
    cmd(i) = template_cmd(ptr) + [0]*8 ++ delta(ptr, t) ++ [template gripper]
where template = the train demo of the scene's base episode (timing, gripper profile, approach shape, sag offsets
all copied), and delta (7 back-arm joints) moves the two operation endpoints:
  * grasp  (per block): IK so that the gripper reaches the block's *measured* pose with the template's in-hand
             geometry (gripper-frame vector block-gc at close) and the block's yaw change applied about world z;
  * place  (per block): registered at transport start from the *measured* in-hand pose (like the official expert's
             payload registration), predicted forward with the template's contact drift, so that the block lands on
             goal xy/yaw (no demo bias), with template heights;
  * gates  (insurance, logged): before close if |horizontal gc error| > tol, and at transport end if the predicted
             landing error > tol, a short correction is inserted (pointer frozen, 0.5 s ramp + 0.3 s hold).
The left arm and lifter follow the template (constant).  Labels are the clean teacher commands; optional DART noise
is added only to the *executed* back-arm joints (never the grippers) and is OFF unless cfg.dart_sigma > 0.
"""
from dataclasses import dataclass, field

import numpy as np

from kin_np import BackArm, rot_log, rz

ARM = slice(8, 15)
PH = dict(pause=0, approach=1, descend=2, close=3, verify=4, lift=5, transport=6, place=7, release=8, retreat=9,
          settle=10, regrasp=11, park=12, done=13)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def quat_xyzw_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of_mat(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


@dataclass
class TeacherCfg:
    approach_full_frac: float = 0.7      # grasp delta fully applied by 70 % of the approach segment
    grasp_gate_tol_m: float = 0.0010     # horizontal gc error that triggers a pre-close correction
    place_gate_tol_m: float = float('inf')  # pre-place gate OFF (v007 pilot 10-20: transport-end tracking lag made it
    #                                         mispredict by ~3 mm; registration at transport start is kept)
    gate_ramp_frames: int = 5
    gate_hold_frames: int = 3
    gate_max_iters: int = 3
    max_delta_rad: float = 0.35          # refuse plans that move any joint further than this from the template
    dart_sigma: float = 0.0              # rad, executed-only noise on back-arm joints (needs user approval)
    dart_seed: int = 0


@dataclass
class Template:
    cmd10: np.ndarray        # [T,16] leader commands at 10 Hz
    q10: np.ndarray          # [T,16] observed joints
    blocks10: np.ndarray     # [T,8,7] xyzw
    phase10: np.ndarray      # [T]
    order: list              # [(block_index, goal7)] in placement order

    @classmethod
    def load(cls, npz_path, target_mapping):
        d = np.load(npz_path)
        return cls(d['cmd10'], d['q10'], d['blocks10'], d['phase10'],
                   [(int(x['block_index']), np.asarray(x['goal'], float)) for x in target_mapping])


def segments(phase10):
    out, s = [], 0
    for i in range(1, len(phase10) + 1):
        if i == len(phase10) or phase10[i] != phase10[s]:
            out.append((int(phase10[s]), s, i))
            s = i
    return out


@dataclass
class Op:
    block: int
    goal: np.ndarray
    a: int    # approach start
    c: int    # close start
    ts: int   # transport start
    ps: int   # place start
    rs: int   # release start
    re: int   # retreat start
    end: int  # end of settle (next approach / pause / park start)
    r: int    # last frame before the gripper command opens (template release reference)
    dg: np.ndarray = field(default_factory=lambda: np.zeros(7))
    dp: np.ndarray = field(default_factory=lambda: np.zeros(7))


class Teacher:
    def __init__(self, tpl: Template, arm: BackArm, cfg: TeacherCfg = TeacherCfg()):
        self.t, self.arm, self.cfg = tpl, arm, cfg
        self.ops = self._parse_ops()
        self.ptr = 0
        self.gate = None          # active correction: dict(op, kind, d0, d1, k, n)
        self.done_gates = set()
        self.log = dict(ops=[], gates=[], warnings=[])
        self.rng = np.random.default_rng(cfg.dart_seed)
        self.T = len(tpl.cmd10)

    # ---- template parsing ---------------------------------------------------------------------------------------
    def _parse_ops(self):
        segs = segments(self.t.phase10)
        ops, k = [], 0
        for n, (code, s, e) in enumerate(segs):
            if code != PH['approach']:
                continue
            nxt = {c: (s2, e2) for c, s2, e2 in segs[n:n + 9][::-1]}  # first occurrence after this approach
            seq = [c for c, _, _ in segs[n:n + 8]]
            assert seq == [PH[x] for x in ('approach', 'close', 'lift', 'transport', 'place', 'release', 'retreat',
                                           'settle')], seq
            block, goal = self.t.order[k]
            rs = nxt[PH['release']][0]
            opn = rs + int(np.argmax(self.t.cmd10[rs:, 15] >= 0.06))
            ops.append(Op(block=block, goal=goal, a=s, c=nxt[PH['close']][0], ts=nxt[PH['transport']][0],
                          ps=nxt[PH['place']][0], rs=rs, re=nxt[PH['retreat']][0], end=nxt[PH['settle']][1],
                          r=opn - 1))
            k += 1
        assert len(ops) == len(self.t.order) == 2
        return ops

    # ---- geometry ------------------------------------------------------------------------------------------------
    def _tpl_pose(self, i):
        return self.arm.fk(self.t.q10[i, ARM])

    def _grasp_delta(self, op, block_pose):
        """IK delta so the gripper meets the measured block with the template's in-hand geometry at close."""
        i = op.c
        pg, Rg = self._tpl_pose(i)
        bt = self.t.blocks10[i, op.block]
        v = Rg.T @ (bt[:3] - pg)                                   # block centre in gripper frame (template)
        dyaw = yaw_of_mat(quat_xyzw_to_mat(block_pose[3:])) - yaw_of_mat(quat_xyzw_to_mat(bt[3:]))
        dyaw = (dyaw + np.pi / 2) % np.pi - np.pi / 2              # block is symmetric under 180 deg yaw
        R_t = rz(dyaw) @ Rg
        p_t = block_pose[:3] - R_t @ v
        q, info = self.arm.ik(self.t.q10[i, ARM], p_t, R_t)
        return q - self.t.q10[i, ARM], dict(info, dyaw_deg=float(np.degrees(dyaw)), target=p_t.tolist())

    def _inhand(self, q_obs16, block_pose):
        pg, Rg = self.arm.fk(q_obs16[ARM])
        Rb = quat_xyzw_to_mat(block_pose[3:])
        return Rg.T @ (block_pose[:3] - pg), Rg.T @ Rb

    def _place_delta(self, op, q_obs16, block_pose, i_meas):
        """Register the payload now (measured), predict it to the template release frame, IK onto the goal."""
        v_m, Rbg = self._inhand(q_obs16, block_pose)
        # template in-hand drift between the measurement frame and the release reference (contact effects)
        v_t0, _ = self._inhand(self.t.q10[i_meas], self.t.blocks10[i_meas, op.block])
        v_t1, _ = self._inhand(self.t.q10[op.r], self.t.blocks10[op.r, op.block])
        v_pred = v_m + (v_t1 - v_t0)
        b_des = np.array([op.goal[0], op.goal[1], self.t.blocks10[op.r, op.block, 2]])
        Rb_des = quat_xyzw_to_mat(op.goal[3:])
        # keep the block's in-hand rotation; rotate the gripper so that the block yaw equals the goal yaw (mod 180)
        Rg_des0 = Rb_des @ Rbg.T
        _, Rg_tpl = self._tpl_pose(op.r)
        dyaw = yaw_of_mat(Rg_des0) - yaw_of_mat(Rg_tpl)
        dyaw = (dyaw + np.pi / 2) % np.pi - np.pi / 2
        R_t = rz(dyaw) @ Rg_tpl
        p_t = b_des - R_t @ v_pred
        q, info = self.arm.ik(self.t.q10[op.r, ARM], p_t, R_t)
        return q - self.t.q10[op.r, ARM], dict(info, dyaw_deg=float(np.degrees(dyaw)), v_meas_mm=(v_m * 1e3).tolist(), target=p_t.tolist(),
                                              v_pred_mm=(v_pred * 1e3).tolist())

    # ---- schedule ------------------------------------------------------------------------------------------------
    def _delta(self, i):
        d = np.zeros(7)
        for op in self.ops:
            if op.a <= i < op.c:
                d = smooth((i - op.a) / max(1.0, self.cfg.approach_full_frac * (op.c - op.a))) * op.dg
            elif op.c <= i < op.ts:
                d = op.dg
            elif op.ts <= i < op.ps:
                d = op.dg + smooth((i - op.ts) / max(1, op.ps - op.ts)) * (op.dp - op.dg)
            elif op.ps <= i < op.re:
                d = op.dp
            elif op.re <= i < op.end:
                d = (1 - smooth((i - op.re) / max(1, op.end - op.re))) * op.dp
        return d

    def _check(self, d, what):
        if np.abs(d).max() > self.cfg.max_delta_rad:
            raise RuntimeError(f'{what}: joint delta {np.abs(d).max():.3f} rad exceeds limit')

    # ---- main step -----------------------------------------------------------------------------------------------
    def finished(self):
        return self.ptr >= self.T and self.gate is None

    def act(self, q_obs16, blocks):
        """One 10 Hz step. q_obs16: measured [16]; blocks: measured [8,7] xyzw. Returns (label16, executed16, info)."""
        i = min(self.ptr, self.T - 1)
        info = dict(ptr=self.ptr, gate=None)
        # events at segment boundaries (measured state, privileged)
        for n, op in enumerate(self.ops):
            if self.gate is None and self.ptr == op.a and ('grasp', n) not in self.done_gates:
                op.dg, gi = self._grasp_delta(op, blocks[op.block])
                self._check(op.dg, 'grasp')
                self.log['ops'].append(dict(op=n, event='grasp_plan', **gi))
                self.done_gates.add(('grasp', n))
            if self.gate is None and self.ptr == op.ts and ('reg', n) not in self.done_gates:
                op.dp, pi = self._place_delta(op, q_obs16, blocks[op.block], op.ts - 1)  # state after frame ts-1
                self._check(op.dp, 'place')
                self.log['ops'].append(dict(op=n, event='place_registration', **pi))
                self.done_gates.add(('reg', n))
            if self.gate is None and self.ptr == op.c and self._gate_needed(n, op, 'grasp', q_obs16, blocks):
                pass
            if self.gate is None and self.ptr == op.ps and self._gate_needed(n, op, 'place', q_obs16, blocks):
                pass
        if self.gate is not None:
            g = self.gate
            g['k'] += 1
            w = smooth(g['k'] / self.cfg.gate_ramp_frames)
            d_now = g['d0'] + w * (g['d1'] - g['d0'])
            setattr(g['op'], g['field'], d_now)
            frame = g['frame']
            label = self.t.cmd10[frame].copy()
            label[ARM] += self._delta(frame)
            self.last_frame = frame
            info['gate'] = g['kind']
            if g['k'] >= self.cfg.gate_ramp_frames + self.cfg.gate_hold_frames:
                setattr(g['op'], g['field'], g['d1'])
                self.gate = None  # re-evaluated on the next call at the same pointer (iterative)
        else:
            label = self.t.cmd10[i].copy()
            label[ARM] += self._delta(i)
            self.last_frame = i
            self.ptr += 1
        executed = label.copy()
        if self.cfg.dart_sigma > 0:
            executed[ARM] += self.rng.normal(0, self.cfg.dart_sigma, 7)
        return label, executed, info

    # ---- DAgger: take over from an arbitrary (student) state ------------------------------------------------------
    def resume(self, q_obs16, blocks, cmd_hist, blocks0, lift_m=0.010):
        """Place the template pointer at the student's progress and re-plan the corrections from the measured state.

        Progress comes from privileged state + the executed command history (same event definitions as the policy's
        counters: closed < 0.05 m, release = command crossing 0.06 m upwards).  Within the admissible template window
        the pointer is the frame whose planned gripper-centre position is nearest to the measured one.
        Returns info (or raises ValueError for states the teacher does not cover, e.g. a dropped block)."""
        hist = np.asarray(cmd_hist)
        g = hist[:, 15] if len(hist) else np.array([0.1])
        releases = int(np.sum((g[:-1] < 0.06) & (g[1:] >= 0.06)))
        closed = bool(g[-1] < 0.05)
        z0 = {op.block: self.t.blocks10[0, op.block, 2] for op in self.ops}

        def placed(o):
            b = blocks[o.block]
            return np.linalg.norm(b[:2] - o.goal[:2]) < 0.015 and abs(b[2] - o.goal[2]) < 0.015

        if releases >= 2:
            n, lo, hi, kind = 1, self.ops[1].rs, self.T, 'after'
        else:
            n = releases
            op = self.ops[n]
            lifted = np.linalg.norm(blocks[op.block, :3] - np.asarray(blocks0)[op.block, :3]) > lift_m and not placed(op)
            if placed(op) and not closed:
                lo, hi, kind = op.rs, op.end, 'release'          # opening, not yet past 0.06 m
            elif not closed:
                if lifted:
                    raise ValueError('block lifted while the gripper is open (dropped / pushed)')
                lo = self.ops[0].re if n == 1 else 0
                hi, kind = op.c, 'approach'
            elif not lifted and not placed(op):
                lo, hi, kind = op.c, op.ts, 'grasped'
            else:
                lo, hi, kind = op.ts, op.r + 1, 'carry'
        for m, o in enumerate(self.ops):
            moved = np.linalg.norm(blocks[o.block, :2] - self.t.blocks10[0, o.block, :2]) > 0.03
            if (m > n or (m == n and kind == 'approach')) and moved:
                raise ValueError(f'block {o.block} displaced before its operation')
        op = self.ops[n]
        # corrections from the measured state
        if kind == 'approach':
            op.dg, gi = self._grasp_delta(op, blocks[op.block])
            self._check(op.dg, 'grasp')
        if kind in ('grasped', 'carry', 'release'):
            op.dg = np.zeros(7)
        cand = np.arange(lo, hi)
        if kind == 'carry':
            # register with the template frame of the nearest planned position (iterate once: pointer -> dp -> pointer)
            op.dp = np.zeros(7)
            for _ in range(2):
                ptr = int(cand[np.argmin(self._match_cost(cand, hist, q_obs16))])
                op.dp, _ = self._place_delta(op, q_obs16, blocks[op.block], ptr)
                self._check(op.dp, 'place')
            op.dg = op.dp.copy()        # transport blend collapses: go straight for the place-corrected plan
        d = self._match_cost(cand, hist, q_obs16)
        # the matched frame is the one the student's LAST command corresponds to; the next label is the frame after it
        self.ptr = int(min(cand[np.argmin(d)] + (1 if len(hist) else 0), hi - 1 if kind != 'after' else self.T - 1))
        if kind in ('grasped', 'release', 'after') and len(hist):
            # continue from where the student's command actually is (the residual is held, then ramps out as planned)
            res = hist[-1][ARM] - self.t.cmd10[self.ptr, ARM]
            if np.abs(res).max() <= self.cfg.max_delta_rad:
                if kind == 'grasped':
                    op.dg = res
                else:
                    op.dp = res
        for m, o in enumerate(self.ops):
            if m < n or (m == n and kind != 'approach') or self.ptr > o.a:
                self.done_gates.add(('grasp', m))
            if m < n or (m == n and kind in ('carry', 'release')) or self.ptr > o.ts:
                self.done_gates.add(('reg', m))
        self.gate = None
        return dict(op=n, kind=kind, ptr=self.ptr, cost_mm=float(d.min() * 1e3), releases=releases, closed=closed)

    def _match_cost(self, cand, hist, q_obs16, w_grip=0.5):
        """Distance between the student's last executed command and the planned template commands (command space, so
        tracking lag cancels), in gripper-centre metres, plus w_grip x gripper-command difference."""
        if len(hist):
            pc, _ = self.arm.fk(hist[-1][ARM])
            gl = hist[-1][15]
            P = np.array([self.arm.fk(self.t.cmd10[i, ARM] + self._delta(i))[0] for i in cand])
            G = self.t.cmd10[cand, 15]
        else:
            pc, _ = self.arm.fk(q_obs16[ARM])
            gl = 0.1
            P = np.array([self.arm.fk(self.t.q10[i, ARM] + self._delta(i))[0] for i in cand])
            G = self.t.cmd10[cand, 15]
        cost = np.linalg.norm(P - pc, axis=1) + w_grip * np.abs(G - gl)
        # ties (static segments): prefer the candidate whose steps-since-last-gripper-event matches the student's
        near = cost <= cost.min() + 5e-4
        if near.sum() > 1:
            s_stu = self._since(hist[:, 15]) if len(hist) else 0
            s_tpl = np.array([self._since(self.t.cmd10[:i + 1, 15]) for i in cand])
            cost = np.where(near, cost.min() + 1e-6 * np.abs(s_tpl - s_stu), np.inf)
        return cost

    @staticmethod
    def _since(g):
        """Steps since the last gripper event (close: crossing below 0.05 m; release: crossing 0.06 m upwards)."""
        g = np.asarray(g)
        ev = np.flatnonzero(((g[:-1] >= 0.05) & (g[1:] < 0.05)) | ((g[:-1] < 0.06) & (g[1:] >= 0.06)))
        return len(g) - 1 - (ev[-1] + 1) if len(ev) else len(g) - 1

    def label_chunk(self, q_obs16, blocks, cmd_hist, blocks0, H=16):
        """DAgger label: resume at the measured state, then the next H teacher commands (gates disabled, open loop)."""
        self.cfg = TeacherCfg(**{**self.cfg.__dict__, 'grasp_gate_tol_m': float('inf'), 'place_gate_tol_m': float('inf'),
                                 'dart_sigma': 0.0})
        info = self.resume(q_obs16, blocks, cmd_hist, blocks0)
        out = []
        for _ in range(H):
            lab, _, _ = self.act(q_obs16, blocks)
            out.append(lab)
        return np.array(out), info

    def _gate_needed(self, n, op, kind, q_obs16, blocks):
        it = sum(1 for g in self.log['gates'] if g['op'] == n and g['kind'] == kind and g['applied'])
        if it >= self.cfg.gate_max_iters:
            if it == self.cfg.gate_max_iters and ('gate_exhausted', kind, n) not in self.done_gates:
                self.log['warnings'].append(dict(op=n, kind=kind, msg='gate iterations exhausted'))
                self.done_gates.add(('gate_exhausted', kind, n))
            return False
        frame = max(self.ptr - 1, 0)
        pg, Rg = self.arm.fk(q_obs16[ARM])
        b = blocks[op.block]
        if kind == 'grasp':
            tpl_pg, tpl_Rg = self._tpl_pose(op.c)
            v = tpl_Rg.T @ (self.t.blocks10[op.c, op.block, :3] - tpl_pg)
            p_des = b[:3] - Rg @ v
            err = p_des - pg
            err_h = float(np.linalg.norm(err[:2]))
            tol = self.cfg.grasp_gate_tol_m
            task = np.r_[err[:2], 0.0]
            field_ = 'dg'
        else:
            # predict the block at the template release reference: measured joints + the remaining planned joint motion
            # (absorbs tracking error), measured in-hand pose + template in-hand drift (contact effects)
            m = op.ps - 1  # the measured state is the one after executing template frame ps-1
            v_m, _ = self._inhand(q_obs16, b)
            v_t0, _ = self._inhand(self.t.q10[m], self.t.blocks10[m, op.block])
            v_t1, _ = self._inhand(self.t.q10[op.r], self.t.blocks10[op.r, op.block])
            q_pred = q_obs16[ARM] + (self.t.q10[op.r, ARM] + op.dp) - (self.t.q10[m, ARM] + self._delta(m))
            J, pg_r, R_r = self.arm.jacobian(q_pred)
            b_pred = pg_r + R_r @ (v_m + (v_t1 - v_t0))
            err = np.r_[op.goal[:2] - b_pred[:2], 0.0]
            err_h = float(np.linalg.norm(err[:2]))
            tol = self.cfg.place_gate_tol_m
            task = err
            field_ = 'dp'
        rec = dict(op=n, kind=kind, ptr=self.ptr, err_h_mm=err_h * 1e3, err_mm=(err * 1e3).tolist(), applied=False)
        if err_h <= tol:
            self.log['gates'].append(rec)
            return False
        if kind == 'grasp':
            J, _, _ = self.arm.jacobian(q_obs16[ARM])
        Jp = J[:3]
        dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-6 * np.eye(3), task)
        d0 = getattr(op, field_).copy()
        d1 = d0 + dq
        self._check(d1, f'{kind} gate')
        rec.update(applied=True, dq_max_rad=float(np.abs(dq).max()))
        self.log['gates'].append(rec)
        self.gate = dict(op=op, kind=kind, field=field_, d0=d0, d1=d1, k=0, frame=frame)
        return True
