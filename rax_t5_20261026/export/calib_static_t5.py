"""Principal-point refinement of the two static cameras from the official TRAIN demo renders (rax-t5-20261026, CPU).

learn-from-experts calibration: in frame 0 of every SimData train demo the block poses are recorded (sim/block_poses).
For each static camera, find the image-space offset (du, dv) of its principal point that best aligns the projected box
edges of all blocks (both towers) with the image gradient (same orientation-weighted score as the perception, bilinear).
Fit on the even-indexed train demos of both variants, report the score profile and the held-out odd-indexed demos'
optimum, so the offset is a property of the camera, not of a demo. Output: program/cameras_t5.json = cameras_t4.json
with K[0][2] += du, K[1][2] += dv in the OFFICIAL image orientation (handled through the 180 deg flip).
usage: python calib_static_t5.py KEYFRAME_DIR PROGRAM_DIR OUT_JSON
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, sys.argv[2])
from camera import Camera  # noqa: E402
from perception import gradients, sample_edges, visible_edges  # noqa: E402
from perception_t5 import _bilinear  # noqa: E402

STATIC = ('left_back_camera', 'right_front_camera')
VARIANTS = ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3')


def score(cam, frames, du, dv):
    s = 0.0
    for (P, D, g) in frames:
        gx, gy, mag = g
        uv, z = cam.project(P)
        uv2, _ = cam.project(P + 0.002 * D)
        t = uv2 - uv
        t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
        nrm = np.stack([-t[:, 1], t[:, 0]], -1)
        u, v = uv[:, 0] + du, uv[:, 1] + dv
        ok = (z > 0.05) & (u >= 0) & (u < cam.W - 1) & (v >= 0) & (v < cam.H - 1)
        gxx, gyy, mm = _bilinear(gx, u, v), _bilinear(gy, u, v), _bilinear(mag, u, v)
        al = np.abs(gxx * nrm[:, 0] + gyy * nrm[:, 1]) / np.maximum(np.hypot(gxx, gyy), 1e-6)
        s += float(np.where(ok, mm * al, 0).sum() / len(P))
    return s / len(frames)


def main(kdir, prog, outp):
    prog = Path(prog)
    cams_json = json.loads((prog / 'cameras_t4.json').read_text())
    res, offsets = {}, {}
    grid = np.arange(-4.0, 4.0 + 1e-9, 0.25)
    for name in STATIC:
        cam = Camera.static(name)
        sets = {'fit': [], 'held': []}
        for v in VARIANTS:
            for n, f in enumerate(sorted((Path(kdir) / v).glob('*.npz'))):
                z = np.load(f, allow_pickle=True)
                B = z['blocks'][0].astype(float)
                P, D = sample_edges(visible_edges(B, cam.c))
                img = np.asarray(Image.open(io.BytesIO(z['jpeg_' + name][0])).convert('RGB'))
                sets['fit' if n % 2 == 0 else 'held'].append((P, D, gradients(img)))
        out = {}
        for k, fr in sets.items():
            S = np.array([[score(cam, fr, du, dv) for dv in grid] for du in grid])
            i, j = np.unravel_index(int(np.argmax(S)), S.shape)
            out[k] = dict(n=len(fr), du=float(grid[i]), dv=float(grid[j]), score=float(S[i, j]),
                          score_at_zero=float(S[len(grid) // 2, len(grid) // 2]))
        res[name] = out
        offsets[name] = (out['fit']['du'], out['fit']['dv'])
        print(name, json.dumps(out), flush=True)
    # offsets are measured in the official (displayed) orientation; for a rot180 camera K applies before the flip
    new = json.loads(json.dumps(cams_json))
    for name, (du, dv) in offsets.items():
        sgn = -1.0 if new[name]['rotate_180'] else 1.0
        new[name]['K'][0][2] += sgn * du
        new[name]['K'][1][2] += sgn * dv
        new[name]['principal_point_refinement_px_official_orientation'] = [du, dv]
    new['meta']['refinement'] = ('static principal points refined on SimData train demo renders (even-indexed demos of '
                                 'both T5 variants, frame 0, recorded block poses); export/calib_static_t5.py')
    (prog / 'cameras_t5.json').write_text(json.dumps(new, indent=1))
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
