"""CPU tests for run_dev_v007.py guards (no Isaac; works on scratch COPIES, never touches v007 or the frozen dev set).

usage: python -I test_runner.py
"""
import json
import os
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_dev_v007 as R  # noqa: E402

N = 0


def check(cond, name):
    global N
    if not cond:
        raise AssertionError(name)
    N += 1
    print('PASS', name)


def refuses(fn, *a):
    try:
        fn(*a)
    except R.Refuse as e:
        return str(e)
    return None


scratch = HERE / 'scratch' / f'test_runner_{os.getpid()}'
scratch.mkdir(parents=True)
try:
    # 1. real frozen inputs pass
    check(R.check_v007() == R.PINNED_V007_SHA256, 'pinned v007 hashes match the live files')
    man, msha = R.check_manifest()
    check(msha == R.PINNED_MANIFEST_SHA256 and len(man['scenes']) == 21, 'frozen dev manifest verifies (21 scenes)')
    # 2. a changed v007 file (scratch copy) is refused
    v = scratch / 'v007'
    (v / 'configs').mkdir(parents=True)
    for n in R.PINNED_V007_SHA256:
        shutil.copyfile(R.V007_DIR / n, v / n)
    check(refuses(R.check_v007, v) is None, 'unmodified scratch copy of v007 passes')
    with open(v / 'v007_env.py', 'a') as f:
        f.write('\n# tampered\n')
    msg = refuses(R.check_v007, v)
    check(msg is not None and 'v007_env.py' in msg, 'changed v007_env.py is refused')
    # 3. a changed / writable dev scene or manifest is refused
    s = scratch / 'scenes'
    shutil.copytree(R.SCENES, s)
    for p in [s] + list(s.rglob('*')):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    check('writable' in (refuses(R.check_manifest, s) or ''), 'writable copy is refused')
    for p in s.glob('dev_*.json'):
        os.chmod(p, 0o444)
    os.chmod(s, 0o555)
    check(refuses(R.check_manifest, s) is None, 'read-only byte copy passes')
    os.chmod(s, 0o755)
    victim = sorted(s.glob('dev_*.json'))[0]
    os.chmod(victim, 0o644)
    d = json.loads(victim.read_text())
    d['block_poses0'][6][0] += 0.001
    victim.write_text(json.dumps(d, indent=1))
    os.chmod(victim, 0o444)
    os.chmod(s, 0o555)
    check('sha256 mismatch' in (refuses(R.check_manifest, s) or ''), 'edited scene is refused')
    os.chmod(s, 0o755)
    os.chmod(s / 'MANIFEST.json', 0o644)
    with open(s / 'MANIFEST.json', 'a') as f:
        f.write(' ')
    check('pinned' in (refuses(R.check_manifest, s) or ''), 'edited manifest is refused')
    # 4. scene selection
    check(len(R.select(man, 'case:shifted')) == 7 and len(R.select(man, 'all')) == 21, 'scene selection by case / all')
    check(refuses(R.select, man, 'dev_000021_shifted,000021') is not None, 'nominal / unknown ids are refused')
finally:
    for p in sorted(scratch.rglob('*'), reverse=True):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    os.chmod(scratch, 0o755)
    shutil.rmtree(scratch)
print(f'ALL {N} CHECKS PASSED')
