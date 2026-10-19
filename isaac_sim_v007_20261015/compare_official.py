"""Compare v007 closed-loop aggregates with the official site results (G15000events-hold100 run d3adef0d, ACT f4af9e21).

Official stop-moving reference (official_results videos, ffmpeg freezedetect, PROJECT_LOG 2026-10-15): G-hold's
10 episodes freeze after 57-76 s; ACT keeps moving to 210 s.
usage: python compare_official.py RESULTS_DIR OUT_JSON
"""
import json
import pathlib
import sys

OFFICIAL = {
    'task32-pi05-G15000events-hold100-v1': {'TSR': 0.0, 'GSR': 1.0, 'PSR': 0.10, 'LHPR': 0.55, 'ODR': 0.03125,
                                            'episodes': 10, 'stop_moving': 'all 10 freeze after 57-76 s'},
    'task32-act-s43-v1': {'TSR': 0.0, 'GSR': 0.65, 'PSR': 0.05, 'LHPR': 0.35, 'ODR': 0.0417,
                          'episodes': 10, 'stop_moving': 'all 10 still moving at 210 s'},
}


def main(root, out):
    rows = []
    for tag in ['cl_G_official', 'cl_ACT_official', 'cl_G_dataset', 'cl_ACT_dataset']:
        p = pathlib.Path(root) / tag
        if not (p / 'aggregate.json').exists():
            continue
        agg = json.loads((p / 'aggregate.json').read_text())
        summ = json.loads((p / 'summary.json').read_text())
        pid = summ[0]['policy_id']
        a = agg['aggregate']
        lm = a['last_motion_s']
        rows.append({'tag': tag, 'policy_id': pid, 'orientation': summ[0]['image_orientation'],
                     'v007': {k: a[k] for k in ['episodes', 'TSR', 'GSR', 'PSR', 'LHPR', 'ODR', 'PSR_10mm', 'PSR_15mm']},
                     'v007_last_motion_s': {'min': min(lm), 'max': max(lm), 'n_still_before_150s': sum(x < 150 for x in lm), 'all': lm},
                     'official': OFFICIAL[pid]})
    pathlib.Path(out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        v, o = r['v007'], r['official']
        print(f"{r['tag']:16s} v007 GSR {v['GSR']:.2f} PSR {v['PSR']:.2f} (10mm {v['PSR_10mm']:.2f}) LHPR {v['LHPR']:.2f} ODR {v['ODR']:.3f} "
              f"| official GSR {o['GSR']:.2f} PSR {o['PSR']:.2f} LHPR {o['LHPR']:.2f} ODR {o['ODR']:.3f} "
              f"| last motion {r['v007_last_motion_s']['min']:.0f}-{r['v007_last_motion_s']['max']:.0f}s vs {o['stop_moving']}")


if __name__ == '__main__':
    main(*sys.argv[1:])
