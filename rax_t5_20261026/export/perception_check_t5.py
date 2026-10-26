"""Offline check of RGB perception for Task5 on the official TRAIN demo renders (rax-t5-20261026, CPU, development only).

Two fits per demo, both with program/perception.py LayerFit (two static cameras, fixed official calibration, known block
boxes), relative to the plan's template poses:
  dest   : the whole destination tower (base + walls + roof, rigid group) at frame 0: (dx, dy, dyaw);
  source : each insertion target block at its own approach frame (5-3: l2 at frame 0, l1 after l2 was taken away).
Truth comes from the demo's sim/block_poses (privileged, used here only to measure the error).
usage: python perception_check_t5.py KEYFRAME_DIR PROGRAM_DIR OUT_JSON [max_episodes] [dest_xy_mm dest_yaw_deg src_xy_mm src_yaw_deg]
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, sys.argv[2])
from geom import yaw_of  # noqa: E402
from perception import LayerFit  # noqa: E402
from perception_t5 import GroupFit  # noqa: E402

MODE = 'v1'  # v1 = rax-t4 LayerFit (nearest pixel, dest yaw searched); t5 = GroupFit (bilinear; dest translation only)
STATIC = ('left_back_camera', 'right_front_camera')


def truth_delta(ref, act, pivot):
    dyaw = float(np.mean([np.arctan2(np.sin(yaw_of(a[3:]) - yaw_of(r[3:])), np.cos(yaw_of(a[3:]) - yaw_of(r[3:]))) for r, a in zip(ref, act)]))
    c, s = np.cos(dyaw), np.sin(dyaw)
    pred = (ref[:, :2] - pivot) @ np.array([[c, -s], [s, c]]).T + pivot
    d = (act[:, :2] - pred).mean(0)
    return dict(dx=float(d[0]), dy=float(d[1]), dyaw=dyaw)


def main(kdir, prog, outp, max_ep=44, dxy=6.0, dyaw=1.0, sxy=22.0, syaw=12.0, mode='v1'):
    global MODE
    MODE = mode
    max_ep, dxy, dyaw, sxy, syaw = int(max_ep), float(dxy), float(dyaw), float(sxy), float(syaw)
    plan = json.loads((Path(prog) / 'plan_t5.json').read_text())
    res = {}
    for v, P in plan.items():
        tB = np.load(Path(prog) / f'plan_{v}.npz')['blocks']
        ids, fixed = P['block_ids'], P['block_fixed_on_table']
        dest = [i for i, b in enumerate(ids) if b.startswith('destination')]
        srcbase = [i for i, b in enumerate(ids) if b.startswith('source_base')]
        rows = []
        for f in sorted((Path(kdir) / v).glob('*.npz'))[:max_ep]:
            z = np.load(f, allow_pickle=True)
            kf = list(z['key_frames'])

            def imgs(fr):
                j = kf.index(fr)
                return {c: np.asarray(Image.open(io.BytesIO(z['jpeg_' + c][j])).convert('RGB')) for c in STATIC}
            # destination tower at frame 0
            if MODE == 'v1':
                ref = tB[0][dest]
                fit = LayerFit(ref)
            else:  # the destination's movable blocks (walls + roof) as the rigid model, the base as occluder
                sub = [i for i in dest if 'side' in ids[i] or 'roof' in ids[i]]
                ref = tB[0][sub]
                fit = GroupFit(ref, occluders=[tB[0][i] for i in dest if i not in sub])
                dest = sub
            t0 = time.time()
            d = fit.fit(imgs(0), xy_mm=dxy, yaw_deg=dyaw) if MODE == 'v1' else fit.fit_xy(imgs(0), xy_mm=dxy)
            tr = truth_delta(ref, z['blocks'][0][dest].astype(float), fit.pivot)
            rows.append(dict(file=f.stem[:14], what='dest', est=d, truth=tr, fit_s=time.time() - t0,
                             err=dict(dx_mm=(d['dx'] - tr['dx']) * 1000, dy_mm=(d['dy'] - tr['dy']) * 1000,
                                      dyaw_deg=float(np.degrees(d['dyaw'] - tr['dyaw'])))))
            A = json.loads(str(z['attrs_json']))
            for k, s in enumerate(P['segments']):
                bid, bi = s['block_id'], s['block_index']
                fr = next(int(round(x['time'] * 30)) for x in A['events_json']
                          if x.get('block_id') == bid and x.get('event') == 'phase' and x['phase'] == 'approach')
                if fr not in kf:
                    continue
                ref = np.array(s['ref_pose'])[None]
                below = [tB[s['row0']][i] for i in srcbase] + [tB[s['row0']][o['block_index']] for o in P['segments']
                                                               if o['block_index'] != bi and tB[s['row0']][o['block_index'], 2] < ref[0, 2] - 0.01
                                                               and np.linalg.norm(tB[s['row0']][o['block_index'], :2] - ref[0, :2]) < 0.05]
                fit = LayerFit(ref, occluders=below) if MODE == 'v1' else GroupFit(ref, occluders=below)
                t0 = time.time()
                d = fit.fit(imgs(fr), xy_mm=sxy, yaw_deg=syaw) if MODE == 'v1' else fit.fit_xyyaw(imgs(fr), xy_mm=sxy, yaw_deg=syaw)
                tr = truth_delta(ref, z['blocks'][kf.index(fr)][[bi]].astype(float), fit.pivot)
                rows.append(dict(file=f.stem[:14], what=f'source_k{k}', frame=fr, est=d, truth=tr, fit_s=time.time() - t0,
                                 err=dict(dx_mm=(d['dx'] - tr['dx']) * 1000, dy_mm=(d['dy'] - tr['dy']) * 1000,
                                          dyaw_deg=float(np.degrees(d['dyaw'] - tr['dyaw'])))))
        summ = {}
        for w in sorted({r['what'] for r in rows}):
            E = np.array([[r['err']['dx_mm'], r['err']['dy_mm'], r['err']['dyaw_deg']] for r in rows if r['what'] == w])
            T = np.array([[r['truth']['dx'] * 1000, r['truth']['dy'] * 1000, np.degrees(r['truth']['dyaw'])] for r in rows if r['what'] == w])
            summ[w] = dict(n=len(E), abs_p50=np.median(np.abs(E), 0).round(3).tolist(), abs_p90=np.percentile(np.abs(E), 90, 0).round(3).tolist(),
                           abs_max=np.abs(E).max(0).round(3).tolist(), truth_absmax=np.abs(T).max(0).round(2).tolist(),
                           fit_s_mean=float(np.mean([r['fit_s'] for r in rows if r['what'] == w])),
                           score_min=float(min(r['est']['score'] for r in rows if r['what'] == w)))
        res[v] = dict(summary=summ, rows=rows)
        print(v, json.dumps(summ), flush=True)
    Path(outp).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main(*sys.argv[1:])
