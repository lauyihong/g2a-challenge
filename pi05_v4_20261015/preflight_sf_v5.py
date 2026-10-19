"""E3 preflight check (2026-10-15), GPU6 only (run_e3_chain.sh sets CUDA_VISIBLE_DEVICES=6). Exit 0 only if every check passes.

Run after a 3-step comparison_pi05_v5_sf.py run with E1's settings (--steps 3 --eval-every 3 --sf-compare-run <E1>
--sf-compare-ignore steps,eval_every):
1. The run finished 3 steps, saved its final parameters, and its code sha256 equals the files on disk.
2. SF startup checks passed: augmentation copy == openpi preprocess (pixel identity), split llm == compute_loss,
   prefix tap == joint tap, step-1 action loss == E1's step-1 loss (same batch, rng and initial parameters).
3. Alignment loss, projector gradient and validation cosine are finite; the projector was saved apart
   (sf_projector/{prefit,best,final}.npz) and the checkpoint directory holds only 'params'.
4. Restore parity: the saved parameters, served through the existing V3Predictor (round-3 policy class, unchanged) with the
   event counters from the recorded commands, reproduce the validation numbers computed inside training (< 1e-6), i.e. the
   existing servers load E3 checkpoints unchanged.
Writes evaluation/pi05_v4_20261015/preflight_sf_v5.json, including the sha256 of the three code files it vetted. The caller
deletes the preflight checkpoints afterwards.

Helper modes for run_e3_chain.sh (no jax import, no GPU, nothing written):
  preflight_sf_v5.py --is-current [JSON]  exit 0 only if JSON (default: preflight_sf_v5.json) passed AND its code sha256
                                          equal the files on disk now, i.e. a passed preflight is never reused for edited code
  preflight_sf_v5.py --tap-mode [JSON]    print the tap mode the preflight trainer selected (split / separate)
"""
import hashlib
import json
import pathlib
import sys

B = pathlib.Path('/nvme4/tower-challenge-training')
OUT = B / 'evaluation/pi05_v4_20261015'
FILES = {'comparison_pi05_v5_sf.py': B / 'comparison_pi05_v5_sf.py',
         'evaluation/pi05_v4_20261015/sf_jax.py': OUT / 'sf_jax.py',
         'evaluation/pi05_v4_20261015/sf_store.py': OUT / 'sf_store.py'}


def code_sha256():
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in FILES.items()}


if len(sys.argv) >= 2 and sys.argv[1] in ('--is-current', '--tap-mode'):
    path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / 'preflight_sf_v5.json'
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        print('PREFLIGHT_RECORD_UNREADABLE', path, type(error).__name__, flush=True)
        sys.exit(1)
    if sys.argv[1] == '--tap-mode':
        mode = (record.get('spatial_forcing') or {}).get('tap_mode')
        print(mode or '')
        sys.exit(0 if record.get('passed') is True and mode in ('split', 'separate') else 1)
    now, vetted = code_sha256(), record.get('code_sha256')
    stale = sorted(k for k in FILES if not isinstance(vetted, dict) or vetted.get(k) != now[k])
    current = record.get('passed') is True and not stale
    print('PREFLIGHT_CURRENT' if current else 'PREFLIGHT_NOT_CURRENT',
          json.dumps({'record': str(path), 'passed': record.get('passed'), 'changed_or_unrecorded': stale}), flush=True)
    sys.exit(0 if current else 1)

sys.path.insert(0, str(B))
import numpy as np  # noqa: E402
from pi05_v3_policy import V3Predictor, R, jax  # noqa: E402
from pi05_v3_phase import episode_features  # noqa: E402
from comparison_metrics import metrics  # noqa: E402

PRE = sys.argv[1]
run = R / 'runs' / PRE
cfg = json.loads((run / 'config.json').read_text())
complete = json.loads((run / 'complete.json').read_text())
start = json.loads((run / 'sf_start.json').read_text())
rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines() if x.strip()]
progress = [json.loads(x) for x in (run / 'progress.jsonl').read_text().splitlines() if x.strip()]
log = (OUT / 'logs' / f'{PRE}.log').read_text()
sf = cfg['spatial_forcing']
checks = start['startup_checks']
code_now = code_sha256()
results = {
    'run': PRE,
    'complete': {k: complete.get(k) for k in ('steps', 'planned_steps', 'stopped_early', 'stop_reason', 'final_checkpoint_saved',
                                              'best_step', 'sf_step1_vs_control', 'sf_clipped_steps', 'sf_final_val_align_cos')},
    'code_sha256_matches_files': all(cfg['code_sha256'][k] == code_now[k] for k in FILES),
    'code_sha256': code_now,  # what run_e3_chain.sh compares with the disk before reusing this preflight or starting E3
    'spatial_forcing': {k: sf.get(k) for k in ('weight', 'layer', 'tap_mode', 'feature_dim', 'vggt', 'compare_run', 'prefit_steps',
                                               'proj_lr', 'projector_params')},
    'startup_checks': {k: v for k, v in checks.items() if not k.endswith('losses')},
    'after_prefit': start['after_prefit'],
    'train_rows': progress,
    'validation_row': {k: v for k, v in rows[-1].items() if k != 'device_memory'} if rows else None,
    'peak_memory_GiB': (complete.get('memory') or {}).get('peak_bytes_in_use', 0) / 2**30,
    'log_markers': {m: m in log for m in ('SF_FEATURES_READY', 'SF_STARTUP_CHECKS', 'SF_STEP1_VS_CONTROL', 'PI05_V2_COMPLETE')},
    'projector_files': sorted(p.name for p in (run / 'sf_projector').glob('*.npz')),
    'checkpoint_contents': sorted(p.name for p in (run / 'checkpoints').glob('*/*')),
    'gpu_visible': [str(d) for d in jax.devices()],
}

p = V3Predictor(PRE, 'best')
assert p.phase_input == 'events'
recorded = json.loads((p.run / 'best_metrics.json').read_text())
protocol = json.loads((R / 'data_protocol.json').read_text())
val = protocol['split']['validation']
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions']} for e in val}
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
keys = ['active_joint_rmse_rad', 'gripper_mae', 'normalized_active_mse']
results['restore_abs_diff'] = {k: abs(res[k] - recorded[k]) for k in keys}
results['recorded_validation'] = {k: recorded[k] for k in keys + ['transition_gripper_mae', 'val_align_cos']}

finite = all(np.isfinite(r.get(k, np.nan)) for r in progress
             for k in ('train_loss', 'grad_norm_total', 'align_loss', 'align_cos', 'proj_grad_norm'))
finite = finite and not any('grad_norm' in r for r in progress + rows)  # SF rows carry grad_norm_total only
passed = (results['complete']['steps'] == 3 and results['complete']['final_checkpoint_saved']
          and not results['complete']['stopped_early'] and results['code_sha256_matches_files']
          and all(results['log_markers'].values())
          and checks['augmentation_max_abs_diff'] <= 1e-4 and checks['prefix_vs_joint_hidden_rel_norm'] <= 0.1
          and (checks['split_ok'] or sf['tap_mode'] == 'separate')
          and results['complete']['sf_step1_vs_control'] is not None and results['complete']['sf_step1_vs_control']['rel_diff'] <= 0.05
          and finite and np.isfinite(results['complete']['sf_final_val_align_cos'])
          and {'prefit.npz', 'best.npz', 'final.npz'} <= set(results['projector_files'])
          and all(name == 'params' for name in results['checkpoint_contents'])
          and max(results['restore_abs_diff'].values()) < 1e-6
          and sf['weight'] > 0 and sf['compare_run'] is not None)
results['passed'] = bool(passed)
(OUT / 'preflight_sf_v5.json').write_text(json.dumps(results, indent=2))
print('PREFLIGHT_SF', json.dumps(results), flush=True)
sys.exit(0 if passed else 1)
