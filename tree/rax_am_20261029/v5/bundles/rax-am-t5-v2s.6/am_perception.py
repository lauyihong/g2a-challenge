"""Classical RGB perception for RAX-AM Task5 (copied from rax_t5_20261026 bundle rax-t5-v3 controller_t5.py:
perceive_dest / perceive_dest_sides / perceive_source and their constants; the GroupFit edge-alignment fit itself is the
unchanged rax-t5 perception_t5.py). Only the template's BLOCK POSES and segment metadata are used as the geometric
reference (models/perc_ref_<variant>.npz, exported from the RAX plan by tools/build_data_t5.py); no demonstration
command is stored in the bundle.
Inputs: the two static camera images of an official observation.
"""
import json
import time
from pathlib import Path

import numpy as np

from geom import yaw_of
from perception_t5 import GroupFit

HERE = Path(__file__).resolve().parent
# constants copied from rax_t5_20261026 constants_t5.py (sources documented there)
DEST_XY_MM = 6.0
DEST_MIN_SCORE = 0.08
DEST_REFIT_XY_MM = 8.0
DEST_REFIT_MAX_MM = 4.0
SRC_XY_MM = 22.0
SRC_YAW_DEG = 12.0
SRC_MIN_SCORE = 0.15
FIT_EDGE_MARGIN_MM = 0.5
STATIC = ('left_back_camera', 'right_front_camera')


class PercRef:
    def __init__(self, variant, model_dir):
        z = np.load(Path(model_dir) / f'perc_ref_{variant}.npz')
        self.ids = json.loads(str(z['ids']))
        self.segs = json.loads(str(z['segs']))
        self.blocks = {0: z['blocks0'].astype(np.float64)}
        for s, b in zip(self.segs, z['blocks_row']):
            self.blocks[s['row0']] = b.astype(np.float64)
        dest = [i for i, b in enumerate(self.ids) if b.startswith('destination')]
        self.dest_model = [i for i in dest if 'side' in self.ids[i] or 'roof' in self.ids[i]]
        self.dest_occ = [i for i in dest if i not in self.dest_model]
        self.srcbase = [i for i, b in enumerate(self.ids) if b.startswith('source_base')]

    def source_occluders(self, seg):
        r0, ref = seg['row0'], np.array(seg['ref_pose'])
        occ = [self.blocks[r0][i] for i in self.srcbase]
        for o in self.segs:
            b = o['block_index']
            if b != seg['block_index'] and self.blocks[r0][b, 2] < ref[2] - 0.01 and \
                    np.linalg.norm(self.blocks[r0][b, :2] - ref[:2]) < 0.05:
                occ.append(self.blocks[r0][b])
        return occ


def _in_range(d, xy_mm, yaw_deg=None):
    m = FIT_EDGE_MARGIN_MM
    ok = max(abs(d['dx']), abs(d['dy'])) * 1000 <= xy_mm - m
    if yaw_deg is not None:
        ok = ok and abs(np.degrees(d['dyaw'])) <= yaw_deg - 0.25
    return ok


def perceive_dest(images, ref):
    fit = GroupFit(ref.blocks[0][ref.dest_model], occluders=[ref.blocks[0][i] for i in ref.dest_occ])
    t0 = time.time()
    d = fit.fit_xy(images, xy_mm=DEST_XY_MM)
    ok = d['score'] >= DEST_MIN_SCORE and _in_range(d, DEST_XY_MM)
    return dict(ok=bool(ok), dx=d['dx'], dy=d['dy'], score=d['score'], fit_s=time.time() - t0)


def perceive_dest_sides(images, ref, seg, done, s0):
    T0 = ref.blocks[0].copy()
    for s in done:
        T0[s['block_index']] = np.asarray(s['goal'], float)
    dest = [i for i, b in enumerate(ref.ids) if b.startswith('destination')]
    model = [i for i in dest if 'side' in ref.ids[i]]
    occ = [T0[i] for i in dest if i not in model] + [T0[s['block_index']] for s in done]
    fit = GroupFit(T0[model], occluders=occ)
    t0 = time.time()
    d = fit.fit_xy(images, xy_mm=DEST_REFIT_XY_MM)
    tmove = (ref.blocks[seg['row0']][model, :2] - ref.blocks[0][model, :2]).mean(0)
    s1 = np.array([d['dx'], d['dy']]) - tmove
    a = yaw_of(np.asarray(seg['goal'], float)[3:])
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-u[1], u[0]])
    s0 = np.asarray(s0, float)
    lat = float((s1 - s0) @ v)
    ok = d['score'] >= DEST_MIN_SCORE and _in_range(d, DEST_REFIT_XY_MM) and abs(lat) * 1000 <= DEST_REFIT_MAX_MM
    use = s0 + lat * v if ok else s0
    return dict(ok=bool(ok), dx=d['dx'], dy=d['dy'], score=d['score'], lateral_change_mm=lat * 1000, use=use.tolist(),
                fit_s=time.time() - t0)


def perceive_source(images, ref, seg):
    """(dx, dy, dyaw) of the target block vs the template's reference pose at its approach start."""
    r = np.array(seg['ref_pose'])[None]
    fit = GroupFit(r, occluders=ref.source_occluders(seg))
    t0 = time.time()
    d = fit.fit_xyyaw(images, xy_mm=SRC_XY_MM, yaw_deg=SRC_YAW_DEG)
    ok = d['score'] >= SRC_MIN_SCORE and _in_range(d, SRC_XY_MM, SRC_YAW_DEG)
    pose = fit.poses(d)[0]
    r0 = r[0]
    dyaw = float(np.arctan2(np.sin(yaw_of(pose[3:]) - yaw_of(r0[3:])), np.cos(yaw_of(pose[3:]) - yaw_of(r0[3:]))))
    return dict(ok=bool(ok), dx=float(pose[0] - r0[0]), dy=float(pose[1] - r0[1]), dyaw=dyaw, score=d['score'],
                fit_s=time.time() - t0)
