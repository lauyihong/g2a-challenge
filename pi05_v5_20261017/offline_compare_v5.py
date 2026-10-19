"""E4 / E2b offline comparison with E1 / E2 on identical validation windows (2026-10-17).

E1's trainer (v3) records no placement-window metrics, and E2b's trainer used place-only windows (14) while E2/E4
used place+release (21). This script recomputes, for every run's best checkpoint (best = final = step 7500 for all
four), the uniform validation metrics on the 7 x 16 fixed windows with the training-time rng keys, plus the
placement-window subsets {place, release} and {place}. Restore parity against each run's recorded best_metrics.json
is reported (must be < 1e-6). Offline numbers are not closed-loop results.
Writes evaluation/pi05_v5_20261017/offline_compare_v5.json.
"""
import json
import pathlib
import sys
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
import numpy as np
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_phase import episode_features
from comparison_metrics import metrics
import comparison_pi05_v4_place as v4

RUNS = {'E1': 'pi05v3_G_events_s42_cont7500_lr5e6_20261015',
        'E2': 'pi05v4_G_events_place3_s42_cont7500_lr5e6_20261015',
        'E4': 'pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017',
        'E2b': 'pi05v4_G_events_place3only_s42_cont7500_lr5e6_20261017'}
OUT = B / 'evaluation/pi05_v5_20261017'
protocol = json.loads((R / 'data_protocol.json').read_text())
val = protocol['split']['validation']
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']}
         for e in val}
names, codes = v4.verified_phases({e: items[e]['phase'] for e in val}, val)
ids = [(e, int(i)) for e in val for i in np.linspace(0, len(items[e]['state']) - 16, 16, dtype=int)]
contains = v4.phase_membership(ids, codes, len(names))[0]
subsets = {'place_release': contains[:, [names.index('place'), names.index('release')]].any(1),
           'place_only': contains[:, [names.index('place')]].any(1)}
out = {'validation_episodes': val, 'windows': len(ids), 'phase_names': names,
       'subset_windows': {k: int(v.sum()) for k, v in subsets.items()}, 'runs': {}}
per_window = {}
for tag, run in RUNS.items():
    p = V3Predictor(run, 'best')
    assert p.phase_input == 'events'
    recorded = json.loads((p.run / 'best_metrics.json').read_text())
    feats = {e: episode_features(np.asarray(items[e]['actions']), p.q['action_scale'], p.phase_input) for e in val}
    pred, target, states = [], [], []
    for offset in range(0, len(ids), 8):
        sub = ids[offset:offset + 8]
        st = np.stack([items[e]['state'][i] for e, i in sub])
        pred.append(p.predict(np.stack([items[e]['images'][i] for e, i in sub]), st, jax.random.key(100 + offset), None,
                              np.stack([feats[e][i] for e, i in sub])))
        target += [items[e]['actions'][i:i + 16] for e, i in sub]
        states += list(st)
    pred, target, states = np.concatenate(pred), np.asarray(target), np.asarray(states)
    res = metrics(pred, target, states, p.norm)
    r = {'run': run, 'best_step': recorded['step'],
         'uniform': {k: res[k] for k in ('normalized_active_mse', 'active_joint_rmse_rad', 'first_action_joint_rmse_rad',
                                         'gripper_mae')},
         'restore_abs_diff_normalized_active_mse': abs(res['normalized_active_mse'] - recorded['normalized_active_mse'])}
    for name, pv in subsets.items():
        m = metrics(pred[pv], target[pv], states[pv], p.norm)
        r[name] = {k: m[k] for k in ('normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae')}
    if 'place_normalized_active_mse' in recorded:
        own = 'place_only' if recorded['place_eval_windows'] == int(subsets['place_only'].sum()) else 'place_release'
        r['restore_abs_diff_place'] = abs(r[own]['normalized_active_mse'] - recorded['place_normalized_active_mse'])
        r['recorded_place_subset'] = own
    # per-window normalized active MSE for paired comparison
    per_window[tag] = (((pred - target) / p.norm['action_std'])[:, :, p.norm['active']] ** 2).mean((1, 2))
    out['runs'][tag] = r
    print(tag, json.dumps(r), flush=True)
    del p

from scipy.stats import wilcoxon
out['paired_vs_E1'] = {}
for tag in ('E2', 'E4', 'E2b'):
    d = {}
    for name, pv in [('all', np.ones(len(ids), bool)), *subsets.items()]:
        a, b = per_window[tag][pv], per_window['E1'][pv]
        d[name] = {'n': int(pv.sum()), 'lower_than_E1': int((a < b).sum()),
                   'wilcoxon_p': float(wilcoxon(a, b).pvalue)}
    out['paired_vs_E1'][tag] = d
out['note'] = ('per-window statistic = normalized_active_mse of comparison_metrics restricted to one window '
               '(mean over 16 steps and active dims of ((pred-target)/action_std)^2); used for the paired test.')
(OUT / 'offline_compare_v5.json').write_text(json.dumps(out, indent=2))
print('OFFLINE_COMPARE_DONE', flush=True)
