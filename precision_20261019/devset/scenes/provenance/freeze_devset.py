"""Freeze the pose-only dev set: copy the settle-passed candidate scenes byte-for-byte into scenes/, write MANIFEST.json
(generator sha256 + version + seed range, per-scene sha256 + sampled values + settle result, base-scene / data-split /
v007-code / docs hashes) and MANIFEST.json.sha256 next to it, then make everything read-only (files 0444, dirs 0555).

Refuses unless: all 21 candidates passed the Isaac settle check of the given report (scene hashes match), the generator
file is the one that wrote the candidates, and a fresh re-run of the generator (same --reject) is byte-identical.

usage: python -I freeze_devset.py --candidates candidates/roundN --settle settle/roundN.json [--reject rejects.json]
       [--prior-settle settle/round1.json ...]
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_dev_scenes as G  # noqa: E402

V007_FILES = ['closed_loop_v007.py', 'v007_env.py', 'v007_metrics.py', 'configs/v007_frozen.json', 'boot.py', 'official_config_v007.json']


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', required=True)
    ap.add_argument('--settle', required=True)
    ap.add_argument('--reject', default=None)
    ap.add_argument('--prior-settle', nargs='*', default=[])
    ap.add_argument('--docs', default=str(HERE / 'docs'))
    ap.add_argument('--out', default=str(HERE / 'scenes'))
    args = ap.parse_args()
    cand, out = pathlib.Path(args.candidates), pathlib.Path(args.out)
    assert not out.exists(), f'{out} exists (already frozen?)'
    log = json.loads((cand / 'generation_log.json').read_text())
    gen_file = HERE / 'gen_dev_scenes.py'
    assert log['generator_sha256'] == sha(gen_file), 'generator changed since the candidates were written'
    assert log['generator_version'] == G.GENERATOR_VERSION
    settle = json.loads(pathlib.Path(args.settle).read_text())
    files = sorted(cand.glob('dev_*.json'))
    assert len(files) == len(G.BASES) * len(G.CASES) == 21
    for f in files:
        r = settle['scenes'][f.stem]
        assert r['pass'] and r['scene_sha256'] == sha(f), f.name
    # reproducibility: regenerate into a scratch dir inside this component and compare byte-for-byte
    scratch = HERE / 'scratch' / f'freeze_repro_{os.getpid()}'
    cmd = [sys.executable, '-I', str(gen_file), '--geometry', str(HERE / 'probe/block_geometry.json'), '--out', str(scratch)]
    if args.reject:
        cmd += ['--reject', args.reject]
    subprocess.run(cmd, check=True, capture_output=True)
    for f in files + [cand / 'generation_log.json', cand / 'CANDIDATES.sha256']:
        assert (scratch / f.name).read_bytes() == f.read_bytes(), f'not reproducible: {f.name}'
    shutil.rmtree(scratch)

    out.mkdir(parents=True)
    prov = out / 'provenance'
    prov.mkdir()
    scenes = {}
    for f in files:
        shutil.copyfile(f, out / f.name)
        s = json.loads(f.read_text())
        r = settle['scenes'][f.stem]
        scenes[f.stem] = {'sha256': sha(out / f.name), 'base_episode': s['dev']['base_episode'], 'case': s['dev']['case'],
                          'seed': s['dev']['seed'], 'attempt': s['dev']['attempt'], 'sampled': s['dev']['sampled'],
                          'settle_max_disp_mm': r['movable_max_disp_mm'], 'settle_pass': r['pass']}
    copies = {'generation_log.json': cand / 'generation_log.json', 'settle_final.json': pathlib.Path(args.settle),
              'block_geometry.json': HERE / 'probe/block_geometry.json'}
    for i, p in enumerate(args.prior_settle):
        copies[f'settle_prior_{i + 1}.json'] = pathlib.Path(p)
    if args.reject:
        copies['rejects.json'] = pathlib.Path(args.reject)
    for name, p in copies.items():
        shutil.copyfile(p, prov / name)
    for name in ('gen_dev_scenes.py', 'settle_check.py', 'probe_block_geometry.py', 'freeze_devset.py', 'test_devset.py'):
        shutil.copyfile(HERE / name, prov / name)
    docs = {p.name: sha(p) for p in sorted(pathlib.Path(args.docs).glob('*.md'))}
    for p in sorted(pathlib.Path(args.docs).glob('*.md')):
        shutil.copyfile(p, prov / p.name)
    v007 = G.V007_DIR
    nominal = settle['summary']
    manifest = {
        'name': 'v007 pose-only dev evaluation set (Task3-2)',
        'version': G.GENERATOR_VERSION,
        'frozen_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'approval': 'AGENTS.md 2026-10-17 exception item 1 + 2026-10-19 supplement item 4 (pose cases only, full official ranges)',
        'not_for_training': 'Dev evaluation only: never used for training, normalisers, statistics or model selection by training code.',
        'official_score': False,
        'cases': G.CASES,
        'not_applied': 'Combined mass / friction / lighting parts; Lightweight, Heavy, Uneven, Slippery, High friction, Lighting cases.',
        'interpretation': {'assembly': 'non-fixed blocks moved rigidly: yaw about the XY centroid of the movable blocks, then (dx, dy)',
                           'irregular': 'each supported movable layer gets an independent (dx, dy, yaw) about its own centre, relative to its nominal pose',
                           'heights': 'z follows the supports top-plane height at the new XY; orientation = Rz(yaw) * frame-0 orientation',
                           'fixed': 'foundation blocks, destination bases, goals (target_mapping) and robot qpos0/cmd0 unchanged'},
        'sampling': {'distribution': 'uniform within [-range, +range] per quantity', 'rng': 'numpy.random.default_rng(seed) (PCG64)',
                     'seed_rule': 'seed = 910000 + 100*slot + attempt; slot = 3*base_index + case_index; attempt 0..99',
                     'seed_range': log['seed_range'], 'base_order': G.BASES, 'case_order': list(G.CASES),
                     'numpy': log['numpy'], 'python': log['python']},
        'generator': {'file': 'gen_dev_scenes.py', 'sha256': log['generator_sha256'], 'version': log['generator_version']},
        'geometric_checks': log['thresholds'],
        'settle_check': {'criterion': f'robot command held at qpos0, {settle["args"]["seconds"]} s v007 physics, every movable '
                                      f'block centre moves < {settle["args"]["threshold_mm"]} mm (30 Hz samples)',
                         'script_sha256': sha(HERE / 'settle_check.py'), 'summary': nominal},
        'bases': {e: {'sha256': log['bases'][e]['sha256'], 'split': 'validation'} for e in G.BASES},
        'inputs': log['inputs'],
        'v007_code_sha256': {n: sha(v007 / n) for n in V007_FILES},
        'docs_sha256': docs,
        'rejected_attempts': [a for a in log['attempts'] if a['status'] != 'accepted'],
        'provenance_sha256': {p.name: sha(p) for p in sorted(prov.iterdir())},
        'scenes': scenes,
    }
    text = json.dumps(manifest, indent=1)
    (out / 'MANIFEST.json').write_text(text)
    msha = hashlib.sha256(text.encode()).hexdigest()
    (out / 'MANIFEST.json.sha256').write_text(f'{msha}  MANIFEST.json\n')
    (out / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in sorted(out.rglob('*'))
                                            if p.is_file() and p.name != 'SHA256SUMS'))
    for p in sorted(out.rglob('*'), reverse=True):
        os.chmod(p, 0o555 if p.is_dir() else 0o444)
    os.chmod(out, 0o555)
    print('FROZEN', out, 'MANIFEST sha256', msha, 'scenes', len(scenes))


if __name__ == '__main__':
    main()
