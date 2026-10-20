"""E4-PC preflight check (run by run_e4pc.sh GPU NAME preflight after the 3-step real-optimizer run, same GPU).
Exit 0 only if every check passes. Adapted from evaluation/pi05_v5_20261017/preflight_placeloss_v5.py (not modified).

1. The 3-step run finished, saved its final parameters, used weighted_train_step, sampled uniformly (E1's sampler),
   carries the e4pc block with the frozen window manifest sha256, and has E1's settings.
2. Same forward pass as E1: the step-1 unweighted loss must equal E1's recorded step-1 train_loss BITWISE (E4's own
   preflight reached rel. diff 0.0 on this path; the 1e-5 tolerance verdict is reported as passed_tolerance_1e-5).
3. The mask statistics in config.json equal the CPU test's (results/test_cpu.json, anchor obs, W=3).
4. Restore parity: the saved parameters served through the unchanged V3Predictor reproduce the validation numbers
   computed inside training (< 1e-6), incl. the placement-window diagnostics.
Writes results/preflight_<NAME>.json (+ .sha256).
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
sys.path.insert(0, str(HERE))
import pc_windows as W
W.install_test_guard()
import numpy as np
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_phase import episode_features
from comparison_metrics import metrics
import comparison_pi05_v4_place as v4

PRE = sys.argv[1]
E1 = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
run = R / 'runs' / PRE
cfg = json.loads((run / 'config.json').read_text())
complete = json.loads((run / 'complete.json').read_text())
step1 = json.loads((run / 'progress.jsonl').read_text().splitlines()[0])
e1_step1 = json.loads((R / 'runs' / E1 / 'progress.jsonl').read_text().splitlines()[0])
e1_cfg = json.loads((R / 'runs' / E1 / 'config.json').read_text())
cpu = json.loads((HERE / 'results' / 'test_cpu.json').read_text())['mask']['obs']
_, manifest_sha = W.read_with_sha(HERE / 'e4pc_windows_train.json')
res = {
    'run': PRE,
    'complete': {k: complete[k] for k in ('steps', 'planned_steps', 'stopped_early', 'final_checkpoint_saved')},
    'code_sha256_matches_file': cfg['code_sha256'].get('train_e4pc.py') == W.sha256_file(HERE / 'train_e4pc.py'),
    'e4pc': cfg.get('e4pc'),
    'manifest_sha256_matches': (cfg.get('e4pc') or {}).get('windows_manifest_sha256') == manifest_sha,
    'same_settings_as_E1': {k: [cfg[k], e1_cfg[k]] for k in ('seed', 'batch_size', 'peak_lr', 'warmup_steps', 'phase_input',
                                                            'state_mode', 'transition_weight', 'init_params')},
    'mask': {'config_c': cfg['place_loss_normalizer_c'], 'cpu_c': cpu['c_W3'],
             'config_step_share': cfg['place_loss_step_share'], 'cpu_step_share': cpu['step_share'],
             'config_weight_share': cfg['place_loss_weight_share'], 'cpu_weight_share': cpu['weight_share_W3']},
    'step1': {'weighted_loss': step1['train_loss'], 'unweighted_loss': step1.get('unweighted_train_loss'),
              'batch_mean_loss_weight': step1.get('batch_mean_loss_weight'), 'E1_train_loss': e1_step1['train_loss'],
              'grad_norm': step1['grad_norm'], 'E1_grad_norm': e1_step1['grad_norm']},
    'gpu_visible': [str(d) for d in jax.devices()],
}
u = res['step1']['unweighted_loss']
res['step1']['unweighted_equals_E1_bitwise'] = u == e1_step1['train_loss']
res['step1']['unweighted_rel_diff_to_E1'] = abs(u - e1_step1['train_loss']) / e1_step1['train_loss']

p = V3Predictor(PRE, 'final')
assert p.phase_input == 'events'
recorded = json.loads((p.run / 'final_metrics.json').read_text())
val = list(W.VALIDATION)
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']} for e in val}
names, codes = v4.verified_phases({e: items[e]['phase'] for e in val}, val)
feats = {e: episode_features(np.asarray(items[e]['actions']), p.q['action_scale'], p.phase_input) for e in val}
ids = [(e, int(i)) for e in val for i in np.linspace(0, len(items[e]['state']) - 16, 16, dtype=int)]
pred, target, states = [], [], []
for offset in range(0, len(ids), 8):
    sub = ids[offset:offset + 8]
    st = np.stack([items[e]['state'][i] for e, i in sub])
    pred.append(p.predict(np.stack([items[e]['images'][i] for e, i in sub]), st, jax.random.key(100 + offset), None,
                          np.stack([feats[e][i] for e, i in sub])))
    target += [items[e]['actions'][i:i + 16] for e, i in sub]
    states += list(st)
pred, target, states = np.concatenate(pred), np.asarray(target), np.asarray(states)
m = metrics(pred, target, states, p.norm)
place_codes = [names.index('place'), names.index('release')]
pv = v4.phase_membership(ids, codes, len(names))[0][:, place_codes].any(1)
place = metrics(pred[pv], target[pv], states[pv], p.norm)
m.update({f'place_{k}': place[k] for k in ('normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae')})
keys = ['active_joint_rmse_rad', 'gripper_mae', 'normalized_active_mse',
        'place_normalized_active_mse', 'place_active_joint_rmse_rad', 'place_gripper_mae']
res['restore_abs_diff'] = {k: abs(m[k] - recorded[k]) for k in keys}
mk = res['mask']
others = (res['complete']['steps'] == 3 and res['complete']['final_checkpoint_saved']
          and res['code_sha256_matches_file'] and res['manifest_sha256_matches']
          and cfg['train_step'].startswith('weighted_train_step') and cfg['place_weight'] == 1
          and cfg['sampling'].startswith('numpy Generator.integers') and cfg['place_loss_weight'] == 3
          and (cfg.get('e4pc') or {}).get('anchor') == 'obs'
          and all(a == b for a, b in res['same_settings_as_E1'].values())
          and abs(mk['config_c'] - mk['cpu_c']) < 1e-9 and abs(mk['config_step_share'] - mk['cpu_step_share']) < 1e-9
          and abs(mk['config_weight_share'] - mk['cpu_weight_share']) < 1e-9
          and max(res['restore_abs_diff'].values()) < 1e-6)
passed = bool(others and res['step1']['unweighted_equals_E1_bitwise'])
res['passed'] = passed
res['passed_tolerance_1e-5'] = bool(others and res['step1']['unweighted_rel_diff_to_E1'] < 1e-5)
res['test_guard'] = W.guard_status()
(HERE / 'results').mkdir(exist_ok=True)
W.write_with_sha(HERE / 'results' / f'preflight_{PRE}.json', res)
print('PREFLIGHT_E4PC', json.dumps(res), flush=True)
sys.exit(0 if passed else 1)
