"""Read-only post-run checks of ONE dev smoke run made through run_dev_v007_v2.py (CPU; no Isaac; writes nothing).

Checks the run record (status, guard_wrapper identity, pinned closed-loop code, v007/manifest unchanged, result hashes)
and the npz: frame 0 must equal the DEV scene poses (not the nominal base), block motion over the run is reported.
Not a score: the smoke uses a hold-only dummy endpoint, every metric is 0 by construction.

usage: <isaac python> -I smoke_check_v2.py TAG       (exit 0 = all checks pass)
"""
import hashlib
import json
import pathlib
import sys

import numpy as np

DEV = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/devset')
V007_SCENES = pathlib.Path('/root/autodl-tmp/tower_sim/v007/scenes')


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def qangle_deg(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


tag = sys.argv[1]
rec = json.loads((DEV / 'runs' / f'{tag}.json').read_text())
res = DEV / 'results' / tag
ok = []


def check(cond, name, info=''):
    ok.append(bool(cond))
    print('PASS' if cond else 'FAIL', name, info, flush=True)


check(rec.get('status') == 'finished', 'run record status finished', rec.get('status'))
g = rec.get('guard_wrapper', {})
check(g.get('version') == 'run_dev_v007_v2' and g.get('sha256') == sha(DEV / 'run_dev_v007_v2.py'),
      'guard_wrapper present and equals the live run_dev_v007_v2.py hash', g.get('sha256', '')[:8])
check(g.get('v1_sha256') == rec.get('wrapper_sha256') == sha(DEV / 'run_dev_v007.py'), 'v1 hash in record == live v1', rec.get('wrapper_sha256', '')[:8])
check(rec.get('closed_loop_code_matches_pinned') is True, 'closed loop code_sha256 matches the pins')
check(rec.get('v007_unchanged_after_run') is True and rec.get('dev_manifest_unchanged_after_run') is True, 'v007 and dev manifest unchanged after run')
files = {p.name: sha(p) for p in sorted(res.glob('*')) if p.is_file()}
check(files == rec.get('result_files_sha256'), 'result files on disk == hashes in the run record', f'{len(files)} files')
check(len(rec.get('scenes', [])) == 1, 'exactly one dev scene', rec.get('scenes'))
sid = rec['scenes'][0]
scene = json.loads((DEV / 'scenes' / f'{sid}.json').read_text())
base = json.loads((V007_SCENES / f"{scene['dev']['base_episode']}.json").read_text())
check(sha(V007_SCENES / f"{scene['dev']['base_episode']}.json") == scene['dev']['base_scene_sha256'], 'nominal base scene hash == dev provenance')
z = np.load(res / f'{sid}.npz', allow_pickle=False)
blocks, t = z['blocks'].astype(np.float64), z['t']
dev0, base0 = np.asarray(scene['block_poses0'], np.float64), np.asarray(base['block_poses0'], np.float64)
movable = [i for i in range(len(dev0)) if not np.array_equal(dev0[i], base0[i])]
fixed = [i for i in range(len(dev0)) if i not in movable]
pos0 = 1000 * np.abs(blocks[0, :, :3] - dev0[:, :3]).max()
ang0 = qangle_deg(blocks[0, :, 3:], dev0[:, 3:]).max()
check(pos0 < 0.01 and ang0 < 0.001, 'npz frame 0 == dev scene poses', f'max pos {pos0:.2e} mm, max rot {ang0:.2e} deg')
dxy = 1000 * np.linalg.norm(blocks[0, movable, :2] - base0[movable, :2], axis=-1)
check(len(movable) >= 1 and dxy.max() > 1.0, 'frame 0 differs from the nominal base (perturbed scene loaded)',
      f'movable {movable}, xy offset vs nominal {np.round(dxy, 3).tolist()} mm')
mv = 1000 * np.linalg.norm(blocks[:, :, :3] - blocks[0:1, :, :3], axis=-1).max(0)
check(abs(t[-1] - t[0] - 10.0) < 0.15, 'about 10 s of sim recorded', f'{len(t)} frames, t {t[0]:.2f}..{t[-1]:.2f} s')
print('INFO block motion over run (mm): movable', np.round(mv[movable], 3).tolist(), 'fixed max', round(float(mv[fixed].max()), 4),
      '| actions', z['actions'].shape, '| aggregate', json.dumps(rec.get('aggregate', {})), flush=True)
print('ALL_PASS' if all(ok) else 'SOME_FAIL', f'{sum(ok)}/{len(ok)}')
sys.exit(0 if all(ok) else 1)
