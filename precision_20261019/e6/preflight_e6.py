"""E6 GPU preflight summary (run by run_e6.sh preflight after two 3-step scratch runs on GPU4 under gpu4.lock).

Checks: the 'e1ref' scratch run (wrapper with E1's own data) reproduces E1's recorded first-step training loss
(comparison/runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015/progress.jsonl, step 1) -> the wrapper's model, optimizer,
rng and batch path are E1's; the 'e6' run has finite losses, the same first-step learning rate and an 'e6' config block.
Writes e6/preflight_<tag>.json, then removes the two scratch checkpoint directories (12 GB each; only paths inside
e6/scratch/ are ever removed).
  usage: python preflight_e6.py SCRATCH_ROOT
"""
import json
import shutil
import sys
from pathlib import Path

E6 = Path('/nvme4/tower-challenge-training/evaluation/precision_20261019/e6')
E1_PROGRESS = Path('/nvme4/tower-challenge-training/comparison/runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015/progress.jsonl')
root = Path(sys.argv[1]).resolve()
assert str(root).startswith(str(E6 / 'scratch') + '/'), root


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


e1 = {r['step']: r for r in rows(E1_PROGRESS)}
ref = {r['step']: r for r in rows(root / 'runs/e1ref/progress.jsonl')}
e6 = {r['step']: r for r in rows(root / 'runs/e6/progress.jsonl')}
cfg6 = json.loads((root / 'runs/e6/config.json').read_text())
out = {
    'scratch_root': str(root),
    'e1_step1_loss': e1[1]['train_loss'], 'e1ref_step1_loss': ref[1]['train_loss'], 'e6_step1_loss': e6[1]['train_loss'],
    'e1ref_equals_e1_bitwise': ref[1]['train_loss'] == e1[1]['train_loss'],
    'e1ref_rel_diff': abs(ref[1]['train_loss'] - e1[1]['train_loss']) / abs(e1[1]['train_loss']),
    'e1ref_step2_loss': ref.get(2, {}).get('train_loss'), 'e1_step2_loss': e1[2]['train_loss'],
    'learning_rate_step1': [e1[1]['learning_rate'], ref[1]['learning_rate'], e6[1]['learning_rate']],
    'e6_losses_finite': all(r['train_loss'] == r['train_loss'] for r in e6.values()),
    'e6_config_block': cfg6.get('e6') is not None,
    'note': "batch 1 of E6 contains 1 window touching relabel frames (check_e6.json), so e6_step1_loss is not expected to equal E1's",
}
out['passed'] = bool(out['e1ref_rel_diff'] < 1e-5 and out['e6_losses_finite'] and out['e6_config_block']
                     and len(set(out['learning_rate_step1'])) == 1)
for name in ('e1ref', 'e6'):
    ck = root / 'runs' / name / 'checkpoints'
    if ck.exists():
        assert str(ck.resolve()).startswith(str(E6 / 'scratch') + '/')
        shutil.rmtree(ck)
out['scratch_checkpoints_removed'] = not any((root / 'runs' / n / 'checkpoints').exists() for n in ('e1ref', 'e6'))
(E6 / f'preflight_{root.name}.json').write_text(json.dumps(out, indent=1))
print('E6_PREFLIGHT', json.dumps(out), flush=True)
sys.exit(0 if out['passed'] else 1)
