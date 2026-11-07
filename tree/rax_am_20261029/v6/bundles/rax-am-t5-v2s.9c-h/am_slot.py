"""CLASSICAL lateral aim at the slot of T5-3's second target (RAX-AM T5, v6, numpy only; declared in the method note).
The first target's push can drag the two side blocks of the bottom layer, so their near corners stand where the rigid re-fit of the tower does not say. l1 has about 1 mm of clearance per side, and if its nose meets a
near corner's end face it carries that block, and the layers on it, along. At the start of the second target this module measures the two near corners in the left_back static image (official observation only):
for a hypothetical corner y it compares the image brightness just on either side of the vertical corner edge, and takes the y of the strongest step of the expected sign (bright end face against the dark slot).
If the path the program would follow leaves less than TRIGGER on either side, the lateral destination offset given to the learned executor is changed, by the least that leaves MARGIN per side, or to the middle of
the slot if it is too narrow for that, at most MAX_SHIFT. Otherwise, or if a corner is not found clearly, or if the slot measures narrower than the block, the offset is returned unchanged and every row is the earlier row. No limit is changed.
"""
import numpy as np

from camera import Camera

CAM = 'left_back_camera'
HX, HY = 0.075, 0.025      # m, half length and half width of a block
Z0, Z1, DZ = 0.034, 0.058, 0.002  # m, heights sampled along the vertical corner edge (the side blocks span 0.030-0.062)
H_STEP = 0.0025            # m, the brightness is compared this far on either side of the edge
RANGE = 0.009              # m, search range of a corner around where the rigid tower puts it
Y_STEP = 0.00025           # m
MIN_STEP = 12.0            # grey levels (0-255): a corner must show at least this step
MIN_RATIO = 2.0            # ... and this many times the profile's median
EDGE_GUARD = 0.0005        # m: a peak this close to the end of the search range is not a corner found
PATH_BIAS = 0.00039        # m, nose y minus (goal y + offset) at the slot entry; median of 51 validation-scene replica runs, std 0.19 mm (v6/t5iter/paths.py)
TRIGGER = 0.00035          # m, predicted clearance below which the offset is changed
MARGIN = 0.001             # m, clearance per side aimed at
MAX_SHIFT = 0.004          # m
DU = 0.0                   # px, added to the projected u. Zero for the official renders the camera model was calibrated on; the local replica's left_back render sits 24.0 px off, and only its test copy sets 24.0


def _gray(img):
    return np.asarray(img, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def _bil(g, u, v):
    H, W = g.shape
    u = np.clip(u, 0, W - 1.001)
    v = np.clip(v, 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - u0, v - v0
    return (1 - a) * (1 - b) * g[v0, u0] + a * (1 - b) * g[v0, u0 + 1] + (1 - a) * b * g[v0 + 1, u0] + a * b * g[v0 + 1, u0 + 1]


def _profile(g, cam, x, ys):
    zs = np.arange(Z0, Z1 + 1e-9, DZ)
    out = np.zeros(len(ys))
    for i, y in enumerate(ys):
        P = np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], 1)
        up, _ = cam.project(P + np.array([0.0, H_STEP, 0.0]))
        um, _ = cam.project(P - np.array([0.0, H_STEP, 0.0]))
        out[i] = float(np.mean(_bil(g, up[:, 0] + DU, up[:, 1]) - _bil(g, um[:, 0] + DU, um[:, 1])))
    return out


def _corner(g, cam, x, y0, sign):
    ys = np.arange(y0 - RANGE, y0 + RANGE + 1e-9, Y_STEP)
    s = sign * _profile(g, cam, x, ys)
    i = int(np.argmax(s))
    j = min(max(i, 1), len(ys) - 2)
    d = s[j - 1] - 2 * s[j] + s[j + 1]
    off = float(np.clip(0.5 * (s[j - 1] - s[j + 1]) / d, -1.0, 1.0)) if d < 0 else 0.0
    y = float(ys[j] + off * Y_STEP)
    step, med = float(s[i]), float(np.median(np.abs(s)))
    ok = step >= MIN_STEP and step >= MIN_RATIO * med and abs(y - y0) <= RANGE - EDGE_GUARD
    return dict(y=y, step=step, med=med, ok=bool(ok))


def measure(images, x_near, y_m, y_p):
    """Corner y of the -1 block (its +y near corner) and of the +1 block (its -y near corner), m."""
    cam = Camera.static(CAM)
    g = _gray(images[CAM])
    return _corner(g, cam, x_near, y_m, -1.0), _corner(g, cam, x_near, y_p, +1.0)


def aim(c_m, c_p, y_goal, use_y):
    """-> new lateral offset (m) and the numbers behind it. Only a corner found clearly constrains the path."""
    nose = y_goal + use_y + PATH_BIAS
    gap_m = nose - HY - c_m['y'] if c_m['ok'] else None
    gap_p = c_p['y'] - nose - HY if c_p['ok'] else None
    gaps = [g for g in (gap_m, gap_p) if g is not None]
    out = dict(gap_m=gap_m, gap_p=gap_p, shift=0.0, triggered=False)
    if not gaps or min(gaps) >= TRIGGER:
        return use_y, out
    if c_m['ok'] and c_p['ok'] and c_p['y'] - c_m['y'] < 2 * HY:  # the block cannot pass; in the middle it would meet both end faces, which carries both side blocks along
        out.update(too_narrow=True)
        return use_y, out
    lo = c_m['y'] + HY + MARGIN if c_m['ok'] else -np.inf
    hi = c_p['y'] - HY - MARGIN if c_p['ok'] else np.inf
    target = 0.5 * (lo + hi) if lo > hi else float(np.clip(nose, lo, hi))
    shift = float(np.clip(target - nose, -MAX_SHIFT, MAX_SHIFT))
    out.update(shift=shift, triggered=True)
    return use_y + shift, out


def adjust(images, ref, seg, s0, use):
    """Start of the second target. s0: the tower's (dx, dy) from the first look; use: the offset from the rigid re-fit. -> dict with 'use', the offset to give the executor, and a log."""
    ix = {b: i for i, b in enumerate(ref.ids)}
    t = ref.blocks[0]
    wm, wp = t[ix['destination_l1_side_-1']], t[ix['destination_l1_side_+1']]
    x_near = wm[0] - HX + float(s0[0])
    c_m, c_p = measure(images, x_near, wm[1] + HY + float(s0[1]), wp[1] - HY + float(s0[1]))
    y_goal = float(np.asarray(seg['goal'], float)[1])
    y_new, info = aim(c_m, c_p, y_goal, float(use[1]))
    return dict(use=[float(use[0]), float(y_new)], corner_m=c_m, corner_p=c_p, **info)
