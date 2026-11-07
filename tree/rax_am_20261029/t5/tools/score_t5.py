"""Official-style metrics + formula score for RAX-AM Task5 runs (AutoDL, CPU). Uses rax_t5_20261026
eval/official_metrics_t5.episode_metrics (read-only import; same approximation as every RAX / BC T5 table) and sums
counts within a variant over several result directories (e.g. rep00 nine cases + lighting_00) before dividing.
Formula (docs/OFFICIAL_SCORING.md): s = 60 LHPR + 30 TSR + 10 P / (1 + ODR), P = (2 LHPR + TSR) / 3.
usage: score_t5.py OUT_JSON VARIANT_DIR [VARIANT_DIR ...]   (dirs of the same variant are merged)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, '/root/autodl-tmp/tower_sim/rax_t5_20261026/eval')
from official_metrics_t5 import episode_metrics  # noqa: E402


def formula(m):
    P = (2 * m['LHPR'] + m['TSR']) / 3
    return 60 * m['LHPR'] + 30 * m['TSR'] + 10 * P / (1 + m['ODR'])


def agg(rows):
    tot = {k: sum(r[k] for r in rows) for k in ('G_planned', 'P_planned', 'G_ok', 'P_ok', 'disturbed', 'steps')}
    n = len(rows)
    m = dict(episodes=n, success=sum(r['success'] for r in rows), TSR=sum(r['success'] for r in rows) / n,
             GSR=tot['G_ok'] / tot['G_planned'], PSR=tot['P_ok'] / tot['P_planned'],
             LHPR=(tot['G_ok'] + tot['P_ok']) / (tot['G_planned'] + tot['P_planned']), ODR=tot['disturbed'] / tot['steps'])
    m['score'] = formula(m)
    return m


out = {}
by_v = defaultdict(list)
for d in map(Path, sys.argv[2:]):
    S = json.loads((d / 'summary.json').read_text())
    for s in S:
        key = s.get('scene', s.get('episode'))
        m = episode_metrics(d / f'{key}.npz', s['episode'], d.name, s['success_final'])
        by_v[d.name].append(dict(scene=key, case=s.get('case'), dir=str(d), goal_err=s.get('goal_err'),
                                 walls_disp_max_mm=s.get('walls_disp_max_mm'), **m))
for v, rows in by_v.items():
    out[v] = dict(**agg(rows), per_episode=rows)
    print(v, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in out[v].items() if k != 'per_episode'}))
if len(by_v) == 2:
    out['mean_score_T5'] = sum(out[v]['score'] for v in by_v) / 2
    print('T5 mean score', round(out['mean_score_T5'], 2))
out['note'] = 'approximation of the official scorer; local replica, not an official score'
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))
