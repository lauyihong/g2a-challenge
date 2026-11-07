"""CLASSICAL slow-down of the push while the block tips flat and its nose crosses onto the far side block (RAX-AM T5, v6, numpy only; declared in the method note).
While the learned executor's progress clock ks of the first target's 'push' skill is inside a fixed window, a chunk's 16 rows are replaced by 16 rows that cover only the first 16/SPEED
of the executor's rows, linear in time from the last command. All three clocks the learned models read keep demonstration time: ks advances by 16/SPEED per chunk, the global time leaves out
the extra rows, and the events3 'since' counter takes every SPEED-th row only. The windows start and end on the 16-row chunk grid, and a window is a whole number of slow chunks, so ks is back on
the grid when it ends. Outside the window every row is unchanged. No limit is changed: the rows still pass the unchanged safety filter. Fixed constants, no measurement, no demonstration data.
"""
import numpy as np

import am_common as C

SPEED = 3
PUSH = C.PHASES.index('push')
WINDOWS = {(C.VARIANTS[0], 0): (112, 160), (C.VARIANTS[1], 0): (128, 192)}  # (variant, target) -> ks window; from v6/t5recon/out/ks.txt, v6/t5iter/kick.py, catch_table.py


def active(variant, g, ks):
    w = WINDOWS.get((variant, g // C.NP))
    return w is not None and g % C.NP == PUSH and w[0] <= ks < w[1]


def stretch(rows, last):
    """rows (n, 16): model rows 1..n, last (16,): model row 0 -> n rows at model times i / SPEED, i = 1..n, linear between model rows."""
    src = np.vstack([np.asarray(last, float)[None], np.asarray(rows, float)])
    s = np.arange(1, len(rows) + 1) / SPEED
    j = np.floor(s).astype(int)
    a = (s - j)[:, None]
    return (1.0 - a) * src[j] + a * src[np.minimum(j + 1, len(rows))]


def ks_after(ks, n):
    """ks after a slow chunk of n rows, exact in units of 1/SPEED (no accumulated rounding, so the window ends where it should)."""
    return (round(ks * SPEED) + n) / SPEED


def extra_rows(chunks):
    """Rows executed beyond the models' clock after this many slow chunks."""
    return chunks * C.CHUNK * (SPEED - 1) / SPEED
