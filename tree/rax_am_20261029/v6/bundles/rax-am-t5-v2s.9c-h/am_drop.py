"""CLASSICAL hand height compensation of the slowed push of T5-3's first target (RAX-AM T5, v6, numpy only; declared in the method note). Fixed profile, no measurement of the blocks.
Slowed down, the arm lags less and rides about 3.5 mm higher than at full speed at the same progress (replica, v6/t5iter/zprofile.py). So the working arm's rows get a small vertical correction c(ks): 0 at ks 128, linearly to -DROP at ks 160, held
to ks 192 (the nose has crossed onto the far side block by then), then back to 0 over FADE_ROWS rows. dq = c * d, d = the damped least-squares joint direction that moves the tool point straight up while keeping its orientation, at the measured joints.
The learned models get a view with the correction taken out, the same way as the height loop in am_height.py. With c == 0 every row is the row without this module. No limit is changed: the rows pass the unchanged safety filter.
"""
import numpy as np

import am_common as C
import am_slow
from kin2 import Arm

VARIANT = C.VARIANTS[1]
G_PUSH = C.PHASES.index('push')  # first target only
DROP = 0.003      # m
KS0, KS1, KS2 = 128.0, 160.0, 192.0
FADE_ROWS = 32
LAMBDA = 1e-4


class Drop:
    def __init__(self):
        self.arm = Arm('back')
        self.cols = C.ARM_COLS[1]
        self.c = 0.0
        self.d = np.zeros(7)

    def direction(self, q7):
        J, _, _ = self.arm.jacobian(q7)
        e = np.r_[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        return J.T @ np.linalg.solve(J @ J.T + LAMBDA * np.eye(6), e)

    def model_view(self, q16, last_raw):
        """(measured joints, own last row minus measured) as the learned models must see them; None without a correction."""
        if self.c == 0.0:
            return None
        v = q16.copy()
        v[self.cols] -= self.c * self.d
        return v, last_raw - v

    def apply(self, rows, g, ks, slow, q16):
        """-> (rows with the correction, value of c after the last row). The caller commits it when the rows are executed."""
        if g != G_PUSH or (self.c == 0.0 and ks < KS0):
            return rows, self.c
        n = len(rows)
        ks_end = ks + n / am_slow.SPEED if slow else ks + n
        if ks_end <= KS1:
            c_end = -DROP * max(0.0, ks_end - KS0) / (KS1 - KS0)
        elif ks_end <= KS2:
            c_end = -DROP
        else:
            c_end = min(0.0, self.c + DROP / FADE_ROWS * n)
        if c_end == 0.0 and self.c == 0.0:
            return rows, 0.0
        self.d = self.direction(q16[self.cols])
        rows = np.array(rows, float)
        for i in range(n):
            rows[i, self.cols] += (self.c + (c_end - self.c) * (i + 1) / n) * self.d
        return rows, float(c_end)

    def commit(self, c):
        self.c = c
