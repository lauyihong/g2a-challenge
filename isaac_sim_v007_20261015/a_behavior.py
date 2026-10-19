"""Behaviour statistics of v007 closed loops in the form of the official A15000 gateway observation log
(G2A main session, a_official_obslog_stats.json; passive gateway log, not the official scorer).

Per episode, from the 10 Hz commands and states saved by closed_loop_v007.py:
- releases: back-gripper command crossing 60 mm upwards (times, s)
- closes after the 2nd release: back-gripper command crossing 60 mm downwards after the 2nd release
- final observed back-gripper width (mm)
- back-arm joint range over the last 60 s (max over joints of max-min, rad)
usage: python a_behavior.py RESULTS_DIR TAG [TAG ...]
"""
import json
import pathlib
import sys

import numpy as np

OFFICIAL_A = {'release1_s': [23.9, 25.2], 'release2_s': [47.8, 49.4], 'later_releases_s': [[99.6, 103.3], [141.0, 145.6]],
              'closes_after_release2': '5 (11 eps), 6 (1 ep)', 'first_close_after_release2_s': [71.8, 73.2],
              'final_back_width_mm': '7 eps ~100, 5 eps 43.5-60', 'last60s_back_arm_range_rad': [1.38, 1.78]}


def crossings(x, thr, up=True):
    a, b = x[:-1], x[1:]
    idx = np.nonzero((a < thr) & (b >= thr))[0] if up else np.nonzero((a >= thr) & (b < thr))[0]
    return idx + 1


def episode(npz):
    d = np.load(npz)
    act, q, t = d['actions'], d['q'], d['t']
    g = act[:, 15]
    ups = crossings(g, 0.060, True)
    rel = [float(t[i]) for i in ups]
    closes = [float(t[i]) for i in crossings(g, 0.060, False) if len(ups) >= 2 and i > ups[1]]
    last = q[-600:, 8:15]
    return {'releases_s': rel, 'closes_after_release2': len(closes), 'first_close_after_release2_s': closes[0] if closes else None,
            'final_back_width_mm': float(q[-1, 15] * 1000), 'last60s_back_arm_range_rad': float((last.max(0) - last.min(0)).max())}


def main(root, *tags):
    out = {'official_A15000_gateway': OFFICIAL_A}
    for tag in tags:
        rows = {p.stem: episode(p) for p in sorted((pathlib.Path(root) / tag).glob('0*.npz'))}
        out[tag] = rows
        print('==', tag)
        for e, r in rows.items():
            print(f"  {e} releases {[round(x, 1) for x in r['releases_s']]} closes_after_r2 {r['closes_after_release2']} "
                  f"first_close {r['first_close_after_release2_s']} final_back_width {r['final_back_width_mm']:.0f}mm "
                  f"last60s_range {r['last60s_back_arm_range_rad']:.2f}rad")
    pathlib.Path(root, 'a_behavior.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
