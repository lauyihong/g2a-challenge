"""Classical safety filter for RAX-AM Task5 (numpy only). It never produces motion of its own: rows are clipped to the
official track bounds; a chunk whose arm-joint rows jump more than JUMP_FACTOR x the largest per-row command step of
the train demos (plus JUMP_MARGIN), or whose commanded tool point (FK) leaves the demos' tool workspace box grown by
BOX_MARGIN, is rejected and the caller HOLDS its last command. Constants: safety_t5.json (tools/safety_stats_t5.py,
train demos + official T5 30 Hz track files).
v1.5: filter() is unchanged. only_first_row_jump() and slew() serve the caller's dead-lock fix: it may replace a chunk rejected only for its first row's jump, after
SLEW_AFTER consecutive holds, by the approach slew() computes, which then goes through filter() like any other chunk."""
import json
from pathlib import Path

import numpy as np

from kin2 import Arm

HERE = Path(__file__).resolve().parent
JUMP_FACTOR = 2.5
JUMP_MARGIN = 0.005   # rad per row
BOX_MARGIN = 0.05     # m (z lower bound: 0.03)
FIRST_ROW_TOL = 0.12  # rad: first chunk of an episode, row 0 vs the measured pose (train-demo start preload <= 0.085)
ARMS = {0: (Arm('left'), slice(0, 7)), 1: (Arm('back'), slice(8, 15))}
ARM_IDX = np.r_[0:7, 8:15]
SLEW_AFTER = 2  # v1.5: consecutive holds before a chunk rejected only for its first row is rate limited instead of held


GRIP_COLS = (7, 15)
# closing-onset rate cap per consecutive closing row (mm): the train demos' commanded closing onset (5-3 val demo
# check: 0.08, 0.53, 1.31, 2.31, 3.41, 4.55, 5.62, 6.58, 7.35, 7.93, 8.25 mm per row), then 9 mm per row at most.
GRIP_ONSET_CAP_MM = (0.08, 0.55, 1.3, 2.3, 3.4, 4.5, 5.6, 6.5, 7.3, 7.9, 8.2)
GRIP_MAX_MM = 9.0
GRIP_JITTER_M = 0.00005  # decreases below 0.05 mm are command jitter, not a closing motion (counter reset)


def grip_slew(rows, last, n_closing):
    """Jerk-limited closing onset of the commanded gripper widths (train demos start closing with 0.08, 0.53, 1.31 mm
    per row: a gripper whose first closing step is > 1 mm while the fingers are still at rest is read as 'contact' by
    the gripper controller and stops short of the block). Only slows a closing command; opening / holding pass
    unchanged. n_closing: per gripper column, consecutive closing rows so far (updated in place)."""
    rows = np.array(rows, float)
    prev = np.asarray(last, float).copy()
    for i in range(len(rows)):
        for c in GRIP_COLS:
            dec = prev[c] - rows[i, c]
            if dec > GRIP_JITTER_M:
                n_closing[c] += 1
                n = n_closing[c]
                lim = (GRIP_ONSET_CAP_MM[n - 1] if n <= len(GRIP_ONSET_CAP_MM) else GRIP_MAX_MM) / 1000.0
                if dec > lim:
                    rows[i, c] = prev[c] - lim
            else:
                n_closing[c] = 0
        prev = rows[i]
    return rows


class Safety:
    def __init__(self, variant):
        c = json.loads((HERE / 'safety_t5.json').read_text())[variant]
        self.lo = np.array(c['action_lower'], float)
        self.hi = np.array(c['action_upper'], float)
        self.max_step = JUMP_FACTOR * np.array(c['max_row_step_rad']) + JUMP_MARGIN
        self.box = {int(a): (np.array(b['lo']) - np.r_[BOX_MARGIN, BOX_MARGIN, 0.03], np.array(b['hi']) + BOX_MARGIN)
                    for a, b in c['tool_box'].items()}

    def filter(self, rows, last, first=False):
        """-> (rows clipped to the bounds, ok, reason). first=True: no command executed yet, `last` is the measured
        pose, so row 0 may differ from it by the demos' command-minus-measured preload (up to 0.085 rad at the
        start of the train demos): row 0 is then checked against FIRST_ROW_TOL instead of the per-row step."""
        rows = np.asarray(rows, float)
        if rows.ndim != 2 or rows.shape[1] != 16 or not np.isfinite(rows).all():
            return rows, False, 'invalid rows'
        rows = np.clip(rows, self.lo, self.hi)
        seq = np.vstack([np.asarray(last, float)[None], rows])
        step = np.abs(np.diff(seq, axis=0))[:, ARM_IDX]
        if first:
            step[0] = np.where(step[0] <= FIRST_ROW_TOL, 0.0, step[0])
        if (step > self.max_step[None]).any():
            i, j = np.unravel_index(np.argmax(step - self.max_step[None]), step.shape)
            return rows, False, f'jump row {i} joint {j}: {step[i, j]:.4f} rad'
        for a, (arm, cols) in ARMS.items():
            lo, hi = self.box[a]
            for r in (rows[0], rows[-1]):
                p, _ = arm.fk(r[cols])
                if (p < lo).any() or (p > hi).any():
                    return rows, False, f'arm {a} tool {np.round(p, 3).tolist()} outside the workspace box'
        return rows, True, ''

    def only_first_row_jump(self, rows, last):
        """True when the first row's jump from `last` is the chunk's ONLY violation of filter(): rows finite, rows 1.. within the per-row limit, tool inside the box at the
        two rows filter() checks, and row 0 over the limit."""
        rows = np.asarray(rows, float)
        if rows.ndim != 2 or rows.shape[1] != 16 or not np.isfinite(rows).all():
            return False
        rows = np.clip(rows, self.lo, self.hi)
        step = np.abs(np.diff(np.vstack([np.asarray(last, float)[None], rows]), axis=0))[:, ARM_IDX]
        if not (step[0] > self.max_step).any() or (step[1:] > self.max_step[None]).any():
            return False
        for a, (arm, cols) in ARMS.items():
            lo, hi = self.box[a]
            for r in (rows[0], rows[-1]):
                p, _ = arm.fk(r[cols])
                if (p < lo).any() or (p > hi).any():
                    return False
        return True

    def slew(self, rows, last):
        """The chunk as an approach from `last`: the first row's offset from it fades linearly to zero over the chunk (a jump within reach ends exactly on the executor's last
        row), each arm joint's step clipped to the per-row limit. Grippers unchanged. Never produces motion the executor did not ask for beyond this fade."""
        rows = np.clip(np.asarray(rows, float), self.lo, self.hi)
        out = rows.copy()
        last = np.asarray(last, float)
        n = len(rows)
        e = last[ARM_IDX] - rows[0, ARM_IDX]
        cur = last[ARM_IDX].copy()
        lim = self.max_step * (1.0 - 1e-9)  # a hair inside the limit: a step clipped exactly to it could round above it and fail the filter's re-check
        for i in range(n):
            cur = cur + np.clip(rows[i, ARM_IDX] + e * (n - 1 - i) / n - cur, -lim, lim)
            out[i, ARM_IDX] = cur
        return out
