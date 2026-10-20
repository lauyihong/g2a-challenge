"""CPU tests for run_dev_v007_v2.py (no Isaac; no run is started; never writes to runs/, results/, scenes/ or v007/).

usage: <isaac python> -I test_runner_v2.py      (prints 'ALL <n> CHECKS PASSED', exit 0; any failure -> traceback, exit 1)
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_dev_v007_v2 as G  # noqa: E402

N = 0


def check(cond, name):
    global N
    if not cond:
        raise AssertionError(name)
    N += 1
    print('PASS', name, flush=True)


def refusal(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == 'Refuse':
            return str(e)
        raise
    return None


def listing():
    out = {}
    for d in ('runs', 'results', 'scenes', 'shadow_v007'):
        p = G.DEV / d
        out[d] = sorted(str(x.relative_to(p)) + ('@' + os.readlink(x) if x.is_symlink() else '') for x in p.rglob('*'))
    return out


def run_v2(args, env_extra=None, isolated=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env.update(env_extra or {})
    cmd = [sys.executable] + (['-I'] if isolated else []) + [str(HERE / 'run_dev_v007_v2.py')] + args
    p = subprocess.run(cmd, cwd=str(G.DEV), env=env, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout + p.stderr


BASE = ['--tag', 'dev_v2probe_never_run', '--scenes', 'dev_000046_combined', '--port', '18991',
        '--expected-policy-id', 'probe-id']

before = listing()
scratch = G.DEV / 'scratch' / f'test_runner_v2_{os.getpid()}'
scratch.mkdir(parents=True)
try:
    # 1. v1 is pinned and loads; v007 pins hold
    R = G.load_v1()
    check(G.sha(G.V1_PATH) == G.PINNED_V1_SHA256 == 'f8d1eb83142aa92fe058381c7a9efaddac5b778a8742624cddcfab75e2cb896e',
          'v1 run_dev_v007.py hash equals the pin and v1 loads')
    check(R.check_v007() == R.PINNED_V007_SHA256, 'six pinned v007 hashes match the live files')
    # 2. pass-through table == the live, pinned closed loop's argparse table (read with ast)
    live = G.check_closed_loop_table(R.V007_DIR)
    check(live == G.CLOSED_LOOP_OPTIONS and len(live) == 12, 'closed-loop option table (ast, 12 options) equals the v2 mirror')
    tampered = (R.V007_DIR / 'closed_loop_v007.py').read_text().replace("'--episodes', required=True", "'--episodes', required=False")
    check(G.closed_loop_table(tampered) != G.CLOSED_LOOP_OPTIONS, 'a changed closed-loop option table is detected')

    # 3. the v1 gap, demonstrated WITHOUT running v1: v1's exact-name filter lets '--epi' through, and a parser with
    #    the closed loop's table and argparse defaults (allow_abbrev=True) expands it and overrides --episodes
    v1_filter_blocks = lambda rest: any(a.split('=')[0] in ('--episodes', '--tag') for a in rest)  # noqa: E731 (v1 line 152)
    check(not v1_filter_blocks(['--epi', 'B']) and not v1_filter_blocks(['--episode=B']), 'v1 filter lets --epi / --episode= through')
    cl = argparse.ArgumentParser()
    for name, spec in G.CLOSED_LOOP_OPTIONS.items():
        kw = {k: v for k, v in spec.items() if k != 'type'}
        if 'type' in spec:
            kw['type'] = {'int': int, 'float': float}[spec['type']]
        cl.add_argument(name, **kw)
    ns = cl.parse_args(['--episodes', 'dev_000021_shifted', '--tag', 'dev_x', '--port', '1', '--expected-policy-id', 'x', '--epi', 'B'])
    check(ns.episodes == 'B', 'closed-loop argparse expands --epi to --episodes and the later value wins (the gap)')

    # 4. v2 refuses every abbreviation / unknown / duplicate / malformed form (nothing is run)
    bad = {
        'pass-through --epi': ['--epi', 'dev_000021_shifted'],
        'pass-through --episode': ['--episode', 'dev_000021_shifted'],
        'pass-through --ep=': ['--ep=dev_000021_shifted'],
        'pass-through --episodes': ['--episodes', 'dev_000021_shifted'],
        'pass-through --episodes=': ['--episodes=dev_000021_shifted'],
        'abbrev of own --tag': ['--ta', 'dev_other'],
        'abbrev of own --scenes': ['--sc', 'all'],
        'abbrev --se': ['--se', '0'],
        'abbrev of --seed': ['--see', '1'],
        'abbrev of --seconds': ['--sec', '10'],
        'abbrev of --video': ['--vid'],
        'abbrev of --observer-eye': ['--observer', '1', '2', '3'],
        'unknown option': ['--bogus', '1'],
        'stray positional': ['stray'],
        'repeated --seed': ['--seed', '0', '--seed', '1'],
        'repeated --gpu (= form)': ['--gpu', '0', '--gpu=1'],
        'repeated own --tag': ['--tag', 'dev_v2probe_other'],
        'bad choice': ['--image-orientation', 'bogus'],
        'bad int': ['--seed', 'x'],
        'short nargs': ['--observer-eye', '1', '2'],
    }
    for label, extra in bad.items():
        check(refusal(G.parse_strict, BASE + extra) is not None, f'v2 refuses {label}')
    check(refusal(G.parse_strict, ['--tag', 'bad_tag', '--port', '1', '--expected-policy-id', 'x']) is not None, 'v2 refuses a tag without dev_ prefix')
    check(refusal(G.parse_strict, ['--tag', 'dev_x', '--expected-policy-id', 'x']) is not None, 'v2 refuses a run without --port')
    check(refusal(G.parse_strict, ['--tag', 'dev_x', '--port', '1']) is not None, 'v2 refuses a run without --expected-policy-id')

    # 5. a full valid command is accepted, and forwarding it unchanged cannot override the wrapper's --episodes/--tag
    good = BASE + ['--seed', '0', '--envs', '1', '--seconds', '10', '--image-orientation=official', '--video',
                   '--observer-eye', '900', '-60', '850', '--observer-target', '300', '-400', '40', '--gpu', '1']
    a = G.parse_strict(good)
    check(a.tag == 'dev_v2probe_never_run' and a.observer_eye == [900.0, -60.0, 850.0] and a.video, 'v2 accepts a full valid command (negative values, = form, flags)')
    check(G.parse_strict(['--verify-only']).verify_only, 'v2 accepts --verify-only alone')
    v1p = argparse.ArgumentParser()  # v1's own parser, verbatim options
    v1p.add_argument('--tag')
    v1p.add_argument('--scenes', default='all')
    v1p.add_argument('--verify-only', action='store_true')
    v1a, rest = v1p.parse_known_args(good)
    ns = cl.parse_args(['--episodes', 'dev_000046_combined', '--tag', v1a.tag] + rest)
    check(v1a.scenes == 'dev_000046_combined' and ns.episodes == 'dev_000046_combined' and ns.tag == 'dev_v2probe_never_run'
          and ns.observer_eye == [900.0, -60.0, 850.0] and ns.seconds == 10.0 and ns.gpu == 1,
          'accepted argv: v1 split + closed-loop parse keep the wrapper episodes/tag and all values')

    # 6. environment guard
    check(refusal(G.check_python_env, {'PYTHONPATH': '/x'}, False, '/nouser', []) is not None, 'PYTHONPATH set is refused')
    check(refusal(G.check_python_env, {'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': ''}, False, '/nouser', []) is None, 'PYTHONDONTWRITEBYTECODE and empty PYTHONPATH are allowed')
    us = scratch / 'usersite'
    us.mkdir()
    (us / 'evil.py').write_text('')
    check(refusal(G.check_python_env, {}, True, str(us), [str(us)]) is not None, 'an enabled non-empty user site on sys.path is refused')

    # 7. record hook adds guard_wrapper through v1's write_record (scratch path only)
    orig = G.install_record_hook(R, {'version': 'test'})
    try:
        rec = {'tag': 't'}
        R.write_record(scratch / 'rec.json', rec)
        check(json.loads((scratch / 'rec.json').read_text()).get('guard_wrapper') == {'version': 'test'}, 'record hook adds guard_wrapper via v1 write_record')
    finally:
        R.write_record = orig

    # 8. end-to-end CLI probes in subprocesses (nothing may be created)
    rc, out = run_v2(['--verify-only'])
    check(rc == 0 and 'VERIFY_OK' in out, 'CLI --verify-only (python -I): rc 0 VERIFY_OK')
    rc, out = run_v2(['--verify-only'], isolated=False)
    check(rc == 0 and 'VERIFY_OK' in out, 'CLI --verify-only (no -I, as isaac_run.sh starts it): rc 0 VERIFY_OK')
    rc, out = run_v2(['--dry-run'] + BASE + ['--seed', '0', '--envs', '1', '--seconds', '10'])
    dr = json.loads(out.split('DRYRUN_OK', 1)[1].strip().splitlines()[0]) if 'DRYRUN_OK' in out else {}
    check(rc == 0 and dr.get('scenes') == ['dev_000046_combined'] and dr.get('manifest_sha256') == R.PINNED_MANIFEST_SHA256,
          'CLI --dry-run: rc 0, DRYRUN_OK for dev_000046_combined with the pinned manifest')
    rc, out = run_v2(['--dry-run', '--tag', 'dev_v2probe_never_run', '--scenes', 'case:shifted', '--port', '1', '--expected-policy-id', 'x'])
    check(rc == 0 and len(json.loads(out.split('DRYRUN_OK', 1)[1].strip().splitlines()[0])['scenes']) == 7, 'CLI --dry-run case:shifted selects 7 scenes')
    # every probe below carries --dry-run, so even a broken guard could only print DRYRUN_OK (test fails), never launch Isaac
    for label, args in {'--epi': BASE + ['--epi', 'dev_000021_shifted'], '--episodes': BASE + ['--episodes', 'dev_000021_shifted'],
                        'nominal id': ['--tag', 'dev_v2probe_never_run', '--scenes', '000021', '--port', '1', '--expected-policy-id', 'x'],
                        'existing tag': ['--tag', 'dev_smoke_dummyhold_s0_attempt2', '--scenes', 'dev_000046_combined', '--port', '1', '--expected-policy-id', 'x'],
                        'bad tag': ['--tag', 'smoke', '--port', '1', '--expected-policy-id', 'x']}.items():
        rc, out = run_v2(['--dry-run'] + args)
        check(rc == 3 and 'REFUSE' in out, f'CLI refuses {label} with rc 3')
    rc, out = run_v2(['--dry-run'] + BASE + ['--epi', 'dev_000021_shifted'], isolated=False)
    check(rc == 3 and 'REFUSE' in out, 'CLI refuses --epi with rc 3 also without -I')
    rc, out = run_v2(['--verify-only'], env_extra={'PYTHONPATH': str(scratch)}, isolated=False)
    check(rc == 3 and 'import-path environment' in out, 'CLI refuses when PYTHONPATH is set (no -I)')
finally:
    shutil.rmtree(scratch)

check(listing() == before, 'runs/, results/, scenes/ and shadow_v007/ unchanged by all probes')
print(f'ALL {N} CHECKS PASSED')
