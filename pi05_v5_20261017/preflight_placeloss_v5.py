"""E4 preflight (2026-10-17). Exit code 0 only if every check passes.

Run after a 3-step comparison_pi05_v5_placeloss.py run (--steps 3 --eval-every 3, E1 settings, --place-loss-weight != 1):
1. The run finished, saved its parameters, logged the loss-weighting summary and used weighted_train_step.
2. Same forward pass as E1: step 1 starts from the same parameters with the same batch (check_placeloss_v5.py) and
   the same rng, so its unweighted loss must equal E1's recorded step-1 train_loss.
3. Restore parity: the saved parameters, served through the existing V3Predictor (round-3 policy class, unchanged),
   with the event counters computed from the recorded commands, reproduce the validation numbers computed inside
   training, including the placement-window diagnostics (< 1e-6).
Writes evaluation/pi05_v5_20261017/preflight_placeloss.json. The caller deletes the preflight run afterwards.
"""
import hashlib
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

PRE = sys.argv[1]
E1 = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
OUT = B / 'evaluation/pi05_v5_20261017'
run = R / 'runs' / PRE
cfg = json.loads((run / 'config.json').read_text())
complete = json.loads((run / 'complete.json').read_text())
log = (OUT / 'logs' / f'{PRE}.log').read_text()
step1 = json.loads((run / 'progress.jsonl').read_text().splitlines()[0])
e1_step1 = json.loads((R / 'runs' / E1 / 'progress.jsonl').read_text().splitlines()[0])
e1_cfg = json.loads((R / 'runs' / E1 / 'config.json').read_text())
results = {
    'run': PRE,
    'complete': {k: complete[k] for k in ('steps', 'planned_steps', 'stopped_early', 'final_checkpoint_saved', 'best_step')},
    'code_sha256_matches_file': cfg['code_sha256']['comparison_pi05_v5_placeloss.py']
                                == hashlib.sha256((B / 'comparison_pi05_v5_placeloss.py').read_bytes()).hexdigest(),
    'log_has_place_loss_weighting': 'PLACE_LOSS_WEIGHTING ' in log,
    'config_place_loss': {k: cfg[k] for k in ('place_loss_weight', 'place_loss_phase_codes', 'place_loss_normalizer_c',
                                              'place_loss_step_share', 'place_loss_weight_share', 'train_step', 'sampling',
                                              'place_weight', 'train_windows')},
    'same_settings_as_E1': {k: [cfg[k], e1_cfg[k]] for k in ('seed', 'batch_size', 'peak_lr', 'warmup_steps', 'phase_input',
                                                            'state_mode', 'transition_weight', 'init_params')},
    'step1': {'weighted_loss': step1['train_loss'], 'unweighted_loss': step1['unweighted_train_loss'],
              'batch_mean_loss_weight': step1['batch_mean_loss_weight'], 'E1_train_loss': e1_step1['train_loss'],
              'E1_grad_norm': e1_step1['grad_norm'], 'grad_norm': step1['grad_norm']},
    'gpu_visible': [str(d) for d in jax.devices()],
}
results['step1']['unweighted_rel_diff_to_E1'] = abs(step1['unweighted_train_loss'] - e1_step1['train_loss']) / e1_step1['train_loss']

p = V3Predictor(PRE, 'best')
assert p.phase_input == 'events'
recorded = json.loads((p.run / 'best_metrics.json').read_text())
protocol = json.loads((R / 'data_protocol.json').read_text())
val = protocol['split']['validation']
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
res = metrics(pred, target, states, p.norm)
pv = v4.phase_membership(ids, codes, len(names))[0][:, list(cfg['place_phase_codes'].values())].any(1)
place = metrics(pred[pv], target[pv], states[pv], p.norm)
res.update({f'place_{k}': place[k] for k in ('normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae')})
keys = ['active_joint_rmse_rad', 'gripper_mae', 'normalized_active_mse',
        'place_normalized_active_mse', 'place_active_joint_rmse_rad', 'place_gripper_mae']
results['restore_abs_diff'] = {k: abs(res[k] - recorded[k]) for k in keys}
results['place_eval_windows'] = [int(pv.sum()), recorded['place_eval_windows']]
passed = (results['complete']['steps'] == 3 and results['complete']['final_checkpoint_saved']
          and results['code_sha256_matches_file'] and results['log_has_place_loss_weighting']
          and cfg['train_step'].startswith('weighted_train_step') and cfg['place_weight'] == 1
          and cfg['sampling'].startswith('numpy Generator.integers')
          and all(a == b for a, b in results['same_settings_as_E1'].values())
          and results['step1']['unweighted_rel_diff_to_E1'] < 1e-5
          and max(results['restore_abs_diff'].values()) < 1e-6
          and results['place_eval_windows'][0] == results['place_eval_windows'][1])
results['passed'] = bool(passed)
(OUT / 'preflight_placeloss.json').write_text(json.dumps(results, indent=2))
print('PREFLIGHT_PLACELOSS', json.dumps(results), flush=True)
sys.exit(0 if passed else 1)
