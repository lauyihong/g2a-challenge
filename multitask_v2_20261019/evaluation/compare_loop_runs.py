"""Checks of test_v2_loop.sh's CPU runs (see there); writes results/test_v2_loop.json, then deletes the test runs.
Usage: JAX_PLATFORMS=cpu comparison/vendor/openpi/.venv/bin/python -B evaluation/mt_v2_20261019/compare_loop_runs.py"""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp
import jax

V2 = Path('/nvme4/tower-challenge-training/evaluation/mt_v2_20261019')
RUNS, REP, LOG = V2 / 'test_runs', V2 / 'reports/cpu_tests', V2 / 'logs'
results, details = {}, {}


def check(name, cond, info=None):
    results[name] = bool(cond)
    if info is not None:
        details[name] = info
    print(('PASS ' if cond else 'FAIL ') + name + ('' if info is None else ' ' + json.dumps(info, default=str)[:1500]),
          flush=True)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def params(run, step):
    with ocp.PyTreeCheckpointer() as c:
        tree = c.restore(str(RUNS / run / 'checkpoints' / str(step) / 'params'))
    return {jax.tree_util.keystr(p): np.asarray(x) for p, x in jax.tree_util.tree_flatten_with_path(tree)[0]}


def latest_report(kind, name):
    files = sorted(glob.glob(str(REP / f'{kind}_report_{name}_*.json')))
    return json.loads(Path(files[-1]).read_text()) if files else None


status = dict(line.split(' exit=') for line in (LOG / 'loop_status.txt').read_text().split('\n') if ' exit=' in line)
status = {k: int(v) for k, v in status.items()}
want = {'L1_full': 0, 'L2a_stop_expect4': 4, 'L2b_resume': 0, 'L3_preflight': 0, 'L4_smoke': 0, 'L5_stage2': 0}
check('exit_codes', all(status.get(k) == v for k, v in want.items())
      and all(status.get(k, 0) != 0 for k in ('L6a_expect_nonzero', 'L6b_expect_nonzero', 'L6c_expect_nonzero',
                                              'L6d_expect_nonzero')), status)

# ------------------------------------------------------------------ L1 vs L2 (stopped after 5, resumed from 4)
full, res = RUNS / 'cpu_full', RUNS / 'cpu_resume'
if (full / 'complete.json').exists() and (res / 'complete.json').exists():
    cf, cr = json.loads((full / 'complete.json').read_text()), json.loads((res / 'complete.json').read_text())
    pf, pr = params('cpu_full', cf['steps']), params('cpu_resume', cr['steps'])
    same_params = pf.keys() == pr.keys() and all(np.array_equal(pf[k], pr[k]) for k in pf)
    skip = {'elapsed_seconds', 'eval_seconds', 'device_memory'}
    mf, mr = rows(full / 'metrics.jsonl'), rows(res / 'metrics.jsonl')
    same_metrics = [{k: v for k, v in r.items() if k not in skip} for r in mf] == \
                   [{k: v for k, v in r.items() if k not in skip} for r in mr]
    keys = ('step', 'train_loss', 'grad_norm', 'learning_rate', 'task_counts', 'lighting_aug')
    gf, gr = rows(full / 'progress.jsonl'), rows(res / 'progress.jsonl')
    same_progress = [{k: r[k] for k in keys} for r in gf] == [{k: r[k] for k in keys} for r in gr]
    comp = {k: (cf[k], cr[k]) for k in ('ok', 'steps', 'task_counts', 'best_step', 'checkpoints', 'lighting_aug',
                                         'lighting_augmented_batches', 'final_loss', 'final_grad_norm',
                                         'best_full_mean_normalized_active_mse', 'final_full_mean_normalized_active_mse')}
    same_complete = all(a == b for a, b in comp.values())
    check('L1_vs_L2_resume_bit_identical',
          cf['ok'] and cr['ok'] and same_params and same_metrics and same_progress and same_complete
          and cr['resumed_from'] == 4 and cf['resumed_from'] is None and cf['resume_checkpoints_deleted']
          and cr['resume_checkpoints_deleted'] and not (res / 'resume').exists(),
          {'params_leaves': len(pf), 'params_identical': same_params, 'metrics_rows': [len(mf), len(mr)],
           'metrics_identical': same_metrics, 'progress_rows': [len(gf), len(gr)], 'progress_identical': same_progress,
           'complete_fields': {k: v[0] == v[1] for k, v in comp.items()}, 'resumed_from': cr['resumed_from'],
           'resume_saves': [cf['resume_saves'], cr['resume_saves']], 'checkpoints': cf['checkpoints'],
           'final_loss': cf['final_loss'], 'restore_check': [cf['restore_check'], cr['restore_check']]})
    stop_dirs = (LOG / 'loop_L2a_dirs.txt').read_text()
    check('L2a_state_at_stop', '/resume/2:' in stop_dirs and '/resume/4:' in stop_dirs, {'listing': stop_dirs[:800]})
    log_b = (LOG / 'loop_L2b_resume.log').read_text()
    check('L2b_resumed_and_cleaned', 'RESUMED' in log_b and '"from_step": 4' in log_b,
          {'resumed_line': next((x for x in log_b.splitlines() if x.startswith('RESUMED')), None)})
    log_a = (LOG / 'loop_L1_full.log').read_text()
    check('L1_resume_checkpoints_kept_last_2', '"kept": [2, 4]' in log_a,
          {'lines': [x[:200] for x in log_a.splitlines() if x.startswith('RESUME_CHECKPOINT')]})
else:
    check('L1_vs_L2_resume_bit_identical', False, {'missing': [str(p) for p in (full, res) if not (p / 'complete.json').exists()]})

# ------------------------------------------------------------------ L3 preflight, L4 smoke
pf_rep = latest_report('preflight', 'cpu_pf')
check('L3_preflight_passed', pf_rep is not None and pf_rep['passed'] and pf_rep['grad_accum_check']['ok']
      and pf_rep['resume_roundtrip']['ok'],
      None if pf_rep is None else {k: pf_rep.get(k) for k in ('passed', 'grad_accum_check', 'resume_roundtrip',
                                                               'reload_identical', 'sampler_ok', 'prompt_mask_ok',
                                                               'probe_loss_decreasing', 'devices', 'grad_accum')})
sm_rep = latest_report('smoke', 'cpu_smoke')
check('L4_smoke_passed', sm_rep is not None and sm_rep['passed'],
      None if sm_rep is None else {'passed': sm_rep['passed'],
                                   'checks': {k: v for k, v in sm_rep.get('smoke_checks', {}).items()
                                              if k in ('checkpoints', 'checkpoints_expected', 'best_rotations',
                                                       'validations', 'lighting_aug_ok', 'metrics_finite')}})

# ------------------------------------------------------------------ L5 stage 2
s2 = RUNS / 'cpu_stage2'
if (s2 / 'complete.json').exists():
    c2, g2 = json.loads((s2 / 'complete.json').read_text()), json.loads((s2 / 'config.json').read_text())
    check('L5_stage2_init_from_run', c2['ok'] and g2['init_params_check']['identical']
          and g2['init_from_run']['phase_input'] == 'events' and g2['learning_rate']['peak'] == 1e-5
          and abs(g2['learning_rate']['decay_lr'] - 1e-6) < 1e-15 and g2['devices'] == 1,
          {'init_params_check': g2['init_params_check'], 'init_from_run': g2['init_from_run'],
           'learning_rate': g2['learning_rate'], 'ok': c2['ok']})
else:
    check('L5_stage2_init_from_run', False, {'missing': str(s2)})
for name, pattern in (('L6a', 'arguments differ'), ('L6b', 'phase input'), ('L6c', 'may use only GPUs'),
                      ('L6d', 'may use only GPUs')):
    text = next(iter(sorted(LOG.glob(f'loop_{name}_*.log')))).read_text()
    check(f'{name}_refused_with_reason', pattern in text, {'tail': text.strip().splitlines()[-1][:300] if text.strip() else ''})

summary = {'test': 'test_v2_loop', 'results': results, 'details': details, 'all_passed': all(results.values())}
(V2 / 'results').mkdir(exist_ok=True)
(V2 / 'results/test_v2_loop.json').write_text(json.dumps(summary, indent=1, default=str))
if summary['all_passed']:
    for r in ('cpu_full', 'cpu_resume', 'cpu_stage2'):
        shutil.rmtree(RUNS / r, ignore_errors=True)
print('SUMMARY', json.dumps({'all_passed': summary['all_passed'], 'test_runs_deleted': summary['all_passed']}), flush=True)
sys.exit(0 if summary['all_passed'] else 1)
