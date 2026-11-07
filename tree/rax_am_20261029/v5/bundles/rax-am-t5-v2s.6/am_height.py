"""CLASSICAL arm height loop of RAX-AM T5-2 (v5, numpy only; to be declared as classical feedback in the method note). Same law as the T5-3 loop (v2h), other constants.
It adds a small vertical correction to the working arm's rows while the block is held in the align and insert skills of T5-2;
the learned models stay as they are. The controller constructs this object only when triggered() is true for the source perception of the target.

Measured quantity, from official observations only (joint_positions, through FK of the robot's chain):
    h = z_tool(now) - z_tool(grasp) + Z_SRC + HX * sin(pitch)
  z_tool(grasp)   FK tool height at the last request of the 'close' skill (the block still rests on its support, so the
                  hand-to-block height offset, which differs by up to 3 mm between runs, is measured there);
  Z_SRC           resting height of the block at the source (a fixed scene constant);
  pitch           rotation of the gripper since the grasp, about the horizontal axis normal to the travel direction;
  h is the height of the centre of the block's leading end. On train demos and replica runs (privileged poses, offline)
  it matches the truth within 0.09 mm before any contact.

Reference: a few constants per skill, H_TARGET, the median of h over each skill in the 44 train demos (tools: v2h/
height_constants.py). No demonstration row or trajectory is used or stored.

Law, once per request while the target's align / insert skill runs (the chunk length is 16 rows, 0.53 s):
    c_target += clip(GAIN * (H_TARGET - h) * rows_since_last_update / 16, +-STEP_MAX),  clipped to +-C_MAX
    the applied correction c moves to c_target linearly over 16 rows; each row gets dq = c * d, d = the damped least-squares
    joint direction that moves the tool point straight up while keeping its orientation, at the measured joints.
From the first request of that target's 'release' on, c fades linearly to zero over FADE_ROWS rows (open loop, no feedback),
so nothing of it reaches the fingers' later push.

The learned models get a 'virtual' view with the correction taken out (q - c d, own last uncorrected row): for them the arm
behaves as if no correction existed, so their own gap-based sag handling cannot add the correction a second time.
With c == 0 this view equals the true measurement and the row passes unchanged.
"""
import numpy as np

import am_common as C
from kin2 import Arm, rot_log

VARIANT = C.VARIANTS[0]
HX = 0.075           # m, half length of the block
GAIN = 0.5           # per 16 rows (same as RAX v3's feedback gain)
STEP_MAX = 0.00075   # m per 16 rows
C_MAX = 0.004        # m
FADE_ROWS = 32
LAMBDA = 1e-4
ACTIVE = ('align', 'insert')
ROWS_REF = 16.0
# per target: working arm (official index), block's resting height at the source, unit axis u (a positive rotation about u lifts the
# travel-direction end of the block), target height of the leading end by skill. Medians over the 44 train demos.
TARGETS = {0: dict(arm=0, z_src=0.04415, u=(0.0, -1.0, 0.0), h=dict(align=0.04497, insert=0.04507))}
# trigger: source offset far from the train median (train demos reach at most 4.9 mm and 0 degrees)
SRC_MEDIAN = (0.00007, 0.00196)  # m, perception dx, dy
TRIGGER_DIST = 0.006             # m
TRIGGER_YAW = float(np.radians(2.0))


def triggered(dx, dy, dyaw):
    return bool(np.hypot(dx - SRC_MEDIAN[0], dy - SRC_MEDIAN[1]) > TRIGGER_DIST or abs(dyaw) > TRIGGER_YAW)


class HeightLoop:
    def __init__(self):
        self.arms = {k: Arm('back' if t['arm'] == 1 else 'left') for k, t in TARGETS.items()}
        self.grasp = {}               # k -> (z_tool, R_gripper) at the last request of the 'close' skill
        self.c, self.c_target = 0.0, 0.0  # m: applied at the last executed row; set point
        self.d = np.zeros(7)          # joint direction per metre of height, at the last update
        self.k_active = None          # target whose correction is in force
        self.fade_rate = None         # m per row while fading
        self.last_update = None       # executed rows at the last integration
        self.log = []                 # [executed rows, skill id, h mm, error mm, c_target mm, c mm]

    def measure(self, k, q7):
        """Height of the leading end's centre (m) from FK of the measured joints, and the pitch since the grasp (rad)."""
        z0, R0 = self.grasp[k]
        p, R = self.arms[k].fk(q7)
        pitch = float(rot_log(R @ R0.T) @ np.array(TARGETS[k]['u']))
        return p[2] - z0 + TARGETS[k]['z_src'] + HX * np.sin(pitch), pitch

    def direction(self, k, q7):
        """Joint direction per metre: pure +z of the tool point, orientation held (damped least squares)."""
        J, _, _ = self.arms[k].jacobian(q7)
        e = np.r_[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        return J.T @ np.linalg.solve(J @ J.T + LAMBDA * np.eye(6), e)

    def _cols(self, k):
        return C.ARM_COLS[TARGETS[k]['arm']]

    def update(self, g, executed, q16):
        """Call once per request with the skill pointer, the rows executed so far and the true measured joints."""
        k, ph = g // C.NP, C.PHASES[g % C.NP]
        if k not in TARGETS:
            return
        q7 = q16[self._cols(k)]
        if ph == 'close':
            p, R = self.arms[k].fk(q7)
            self.grasp[k] = (float(p[2]), R)
            return
        if ph in ACTIVE and k in self.grasp:
            if self.k_active is None:
                self.k_active, self.last_update = k, executed - int(ROWS_REF)
            if self.fade_rate is None and executed > self.last_update:
                h, _ = self.measure(k, q7)
                err = TARGETS[k]['h'][ph] - h
                frac = min(1.0, (executed - self.last_update) / ROWS_REF)
                step = float(np.clip(GAIN * err * frac, -STEP_MAX, STEP_MAX))
                self.c_target = float(np.clip(self.c_target + step, -C_MAX, C_MAX))
                self.d = self.direction(k, q7)
                self.last_update = executed
                self.log.append([int(executed), int(g), round(h * 1000, 3), round(err * 1000, 3), round(self.c_target * 1000, 3), round(self.c * 1000, 3)])
        elif self.k_active == k and g % C.NP >= C.PHASES.index('release') and self.fade_rate is None:
            self.fade_rate = abs(self.c) / FADE_ROWS
            self.c_target = 0.0
            self.log.append([int(executed), int(g), None, None, 0.0, round(self.c * 1000, 3)])

    def model_view(self, q16, last_raw):
        """(measured joints, own last row minus measured) as the learned models must see them. No correction: the true values."""
        if self.k_active is None or self.c == 0.0:
            return q16, last_raw - q16
        v = q16.copy()
        v[self._cols(self.k_active)] -= self.c * self.d
        return v, last_raw - v

    def apply(self, rows):
        """-> (rows with the correction, value of c after the last row). The caller commits it when the rows are executed."""
        if self.k_active is None:
            return rows, 0.0
        rows = np.array(rows, float)
        cols = self._cols(self.k_active)
        if self.fade_rate is not None:
            sl = self.fade_rate
        else:
            sl = abs(self.c_target - self.c) / ROWS_REF
        c = self.c
        for i in range(len(rows)):
            c += float(np.clip(self.c_target - c, -sl, sl))
            rows[i, cols] += c * self.d
        return rows, c

    def commit(self, c):
        self.c = c
        if self.k_active is not None and self.fade_rate is not None and c == 0.0:
            self.k_active, self.fade_rate, self.c_target, self.last_update = None, None, 0.0, None
