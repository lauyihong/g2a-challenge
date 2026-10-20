"""Freeze train_rand_v1: copy the candidates that passed the Isaac settle check into scenes_train_rand_v1/ with a
MANIFEST (sha256 per scene, generator/settle provenance), then make the directory read-only.

usage (AutoDL): python3 -I freeze_train_rand.py --candidates scenes_train_rand_v1_candidates --settle runs/settle_v1/run.json
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument('--candidates', required=True)
ap.add_argument('--settle', required=True)
ap.add_argument('--out', default='scenes_train_rand_v1')
args = ap.parse_args()
cand, out = Path(args.candidates), Path(args.out)
run = json.loads(Path(args.settle).read_text())
settle = run['settle']
gen = json.loads((cand / 'generation_log.json').read_text())
listed = dict(line.split()[::-1] for line in (cand / 'CANDIDATES.sha256').read_text().splitlines())
out.mkdir(exist_ok=False)
scenes, rejected = {}, {}
for p in sorted(cand.glob('tr_*.json')):
    h = sha(p)
    assert listed[p.name] == h, p
    s = settle[p.stem]
    assert s['sha256'] == h, p
    if not s['passed']:
        rejected[p.stem] = s
        continue
    shutil.copy2(p, out / p.name)
    meta = json.loads(p.read_text())['gen']
    scenes[p.stem] = dict(sha256=h, case=meta['case'], base_scene=meta['base_scene'], seed=meta['seed'],
                          settle_max_disp_mm=s['max_disp_mm'])
counts = {}
for v in scenes.values():
    counts[v['case']] = counts.get(v['case'], 0) + 1
manifest = dict(name='train_rand_v1', split='train_rand', not_for_evaluation=True, frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                approval='user 2026-10-20: route B, D1 code; AGENTS exception 1 (official parameter family, train bases only)',
                generator_sha256=gen['generator_sha256'], gen_dev_scenes_sha256=gen['gen_dev_scenes_sha256'], inputs=gen['inputs'],
                settle=dict(run=str(Path(args.settle).resolve()), run_sha256=sha(args.settle), threshold_mm=1.0, seconds=2.0,
                            v007_sha256=run['v007_sha256'], own_sha256=run['own_sha256'], render_profile=run['render_profile']),
                counts=counts, rejected_by_settle=rejected, scenes=scenes)
(out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1))
(out / 'MANIFEST.json.sha256').write_text(sha(out / 'MANIFEST.json') + '  MANIFEST.json\n')
for p in out.iterdir():
    os.chmod(p, 0o444)
os.chmod(out, 0o555)
print('FROZEN', len(scenes), counts, 'rejected', len(rejected), 'manifest', sha(out / 'MANIFEST.json'))
