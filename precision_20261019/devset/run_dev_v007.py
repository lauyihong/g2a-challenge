"""Run the UNMODIFIED v007 closed loop (closed_loop_v007.py) on the frozen pose-only dev set (local replica, NOT an
official score).

How: closed_loop_v007.py reads scenes from V.V/'scenes' and writes to V.V/'results' (V = v007_env). This wrapper
imports v007_env from the frozen v007 directory, points V.V at a shadow directory whose code/config entries are
symlinks to the frozen v007 files (so the closed loop's own code_sha256 record is unchanged) and whose scenes/ and
results/ entries point at this component's frozen dev scenes and results directory, then executes closed_loop_v007.py
with runpy. No v007 file is modified.

Refuses (exit 3) unless: the six v007 files hash to the pinned values (closed_loop_v007.py, v007_env.py,
v007_metrics.py, configs/v007_frozen.json, boot.py, official_config_v007.json); scenes/MANIFEST.json hashes to the
pinned value and to MANIFEST.json.sha256; every dev scene file matches its manifest sha256 and is read-only; the tag
starts with dev_ and does not exist yet. A run record runs/<tag>.json is written before the run and completed after it
(result hashes, closed-loop code_sha256 cross-check).

usage (Isaac python; GPU via isaac_run.sh, which appends --gpu N):
  run_dev_v007.py --tag dev_E1_zero1_s0 --scenes all --port 18805 --expected-policy-id ID [--seed 0] [--video] ...
  run_dev_v007.py --verify-only            # hash checks only, no Isaac
All closed-loop options except --episodes/--tag are passed through unchanged (--seed, --envs, --seconds,
--image-orientation, --gpu, --video, --observer-eye, --observer-target).
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import runpy
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the frozen v007 directory

DEV = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/devset')
V007_DIR = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
SCENES = DEV / 'scenes'
SHADOW = DEV / 'shadow_v007'
RESULTS = DEV / 'results'
RUNS = DEV / 'runs'

PINNED_MANIFEST_SHA256 = 'e96fb204b4392bd184bb95cdc0a83139366251d9f66c437a6d7a7a4c4c2f1a07'
PINNED_V007_SHA256 = {
    'closed_loop_v007.py': '603a4c0fbd1c74cc7bed04ac8e9c7782c654f06ad70e7cf018fe78bb6a843f78',
    'v007_env.py': 'b059f1083c0f8ed09adcd1dc1d6b60db9eec08bf312a0aa155aedd07c6ff0c63',
    'v007_metrics.py': '0d79e6bd84143ba4734bd3b873c77270d22671692a8492f5b5220f0aa46b1261',
    'configs/v007_frozen.json': '380c55ac32939156957beb0c4cdcf1606bf516953bb9f57ea72b18a841a7b485',
    'boot.py': 'd132a5379cd7fcb98f4eabfab98745c77f3b6f719e38da891a7440bc75a61853',
    'official_config_v007.json': '12ee49e5345ecb010551026fec8895e783ff29ea31ef86ed224db0a4d9191270',
}
CLOSED_LOOP_HASHED = ['v007_env.py', 'closed_loop_v007.py', 'v007_metrics.py', 'configs/v007_frozen.json']


class Refuse(Exception):
    pass


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def check_v007(v007_dir=V007_DIR, pinned=PINNED_V007_SHA256):
    got = {n: sha(pathlib.Path(v007_dir) / n) for n in pinned}
    bad = {n: got[n] for n in pinned if got[n] != pinned[n]}
    if bad:
        raise Refuse(f'v007 files changed since the dev set was frozen: {bad}')
    return got


def check_manifest(scenes_dir=SCENES, pinned=PINNED_MANIFEST_SHA256):
    scenes_dir = pathlib.Path(scenes_dir)
    raw = (scenes_dir / 'MANIFEST.json').read_bytes()
    msha = hashlib.sha256(raw).hexdigest()
    if msha != pinned:
        raise Refuse(f'dev MANIFEST.json sha256 {msha} != pinned {pinned}')
    side = (scenes_dir / 'MANIFEST.json.sha256').read_text().split()[0]
    if side != msha:
        raise Refuse('MANIFEST.json.sha256 does not match MANIFEST.json')
    man = json.loads(raw)
    on_disk = sorted(p.stem for p in scenes_dir.glob('dev_*.json'))
    if on_disk != sorted(man['scenes']):
        raise Refuse(f'scene files on disk differ from the manifest: {on_disk}')
    for sid, rec in man['scenes'].items():
        p = scenes_dir / f'{sid}.json'
        if sha(p) != rec['sha256']:
            raise Refuse(f'{sid}: sha256 mismatch')
        if os.stat(p).st_mode & 0o222:
            raise Refuse(f'{sid}: scene file is writable (dev set must stay frozen)')
        s = json.loads(p.read_text())
        if s['split'] != 'dev' or s['episode'] != sid:
            raise Refuse(f'{sid}: unexpected split/episode')
    if os.stat(scenes_dir).st_mode & 0o222:
        raise Refuse('scenes directory is writable (dev set must stay frozen)')
    return man, msha


def prepare_shadow():
    links = {n: V007_DIR / n for n in ['closed_loop_v007.py', 'v007_env.py', 'v007_metrics.py', 'boot.py', 'official_config_v007.json', 'configs']}
    links.update({'scenes': SCENES, 'results': RESULTS})
    SHADOW.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    for name, target in links.items():
        p = SHADOW / name
        if p.is_symlink():
            if os.readlink(p) != str(target):
                raise Refuse(f'shadow link {p} -> {os.readlink(p)} (expected {target})')
        elif p.exists():
            raise Refuse(f'shadow entry {p} is not a symlink')
        else:
            os.symlink(str(target), str(p))
    extra = sorted(set(x.name for x in SHADOW.iterdir()) - set(links))
    if extra:
        raise Refuse(f'unexpected shadow entries: {extra}')
    for n in PINNED_V007_SHA256:  # through the shadow the closed loop must hash exactly the frozen bytes
        if sha(SHADOW / n) != PINNED_V007_SHA256[n]:
            raise Refuse(f'shadow {n} hash mismatch')


def select(man, spec):
    ids = sorted(man['scenes'])
    if spec == 'all':
        return ids
    if spec.startswith('case:'):
        sel = [i for i in ids if man['scenes'][i]['case'] == spec[5:]]
    else:
        sel = spec.split(',')
    unknown = [i for i in sel if i not in man['scenes']]
    if unknown or not sel:
        raise Refuse(f'unknown dev scene ids: {unknown or spec}')
    return sel


def write_record(path, rec):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--tag')
    ap.add_argument('--scenes', default='all', help="'all', 'case:shifted|irregular|combined', or comma-separated dev ids")
    ap.add_argument('--verify-only', action='store_true')
    args, rest = ap.parse_known_args()
    try:
        v007 = check_v007()
        man, msha = check_manifest()
        if args.verify_only:
            print('VERIFY_OK', json.dumps({'manifest_sha256': msha, 'scenes': len(man['scenes']), 'v007_sha256': v007}))
            return 0
        if not args.tag or not re.fullmatch(r'dev_[A-Za-z0-9_.-]+', args.tag):
            raise Refuse('--tag must match dev_[A-Za-z0-9_.-]+')
        if any(a.split('=')[0] in ('--episodes', '--tag') for a in rest):
            raise Refuse('--episodes/--tag are set by the wrapper')
        ids = select(man, args.scenes)
        prepare_shadow()
        if (RESULTS / args.tag).exists():
            raise Refuse(f'results/{args.tag} exists')
        RUNS.mkdir(exist_ok=True)
        record_path = RUNS / f'{args.tag}.json'
        if record_path.exists():
            raise Refuse(f'runs/{args.tag}.json exists')
    except Refuse as e:
        print('REFUSE', e, flush=True)
        return 3

    record = {'tag': args.tag, 'status': 'started', 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'official_score': False, 'dev_manifest_sha256': msha, 'scenes': ids, 'closed_loop_args': rest,
              'v007_sha256': v007, 'wrapper_sha256': sha(__file__), 'results_dir': str(RESULTS / args.tag)}
    write_record(record_path, record)

    def finish(status, err=None):
        record['status'] = status
        record['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if err:
            record['error'] = err
        out = RESULTS / args.tag
        agg = out / 'aggregate.json'
        if agg.exists():
            a = json.loads(agg.read_text())
            record['closed_loop_code_sha256'] = a['code_sha256']
            record['closed_loop_code_matches_pinned'] = all(a['code_sha256'].get(n) == PINNED_V007_SHA256[n] for n in CLOSED_LOOP_HASHED)
            record['aggregate'] = a['aggregate']
        record['result_files_sha256'] = {p.name: sha(p) for p in sorted(out.glob('*')) if p.is_file()} if out.exists() else {}
        try:
            record['v007_unchanged_after_run'] = check_v007() == v007
            record['dev_manifest_unchanged_after_run'] = check_manifest()[1] == msha
        except Refuse as e:
            record['post_check_error'] = str(e)
        write_record(record_path, record)
        print('DEV_RUN_RECORD', record_path, record['status'], flush=True)

    # import the frozen v007 modules, then redirect only their directory constant to the shadow directory
    sys.path.insert(0, str(V007_DIR))
    import boot
    import v007_env as V
    assert pathlib.Path(V.V) == V007_DIR and pathlib.Path(V.W) == V007_DIR.parent
    V.V = SHADOW
    orig_app = boot.SimulationApp

    def app_with_record(config=None):  # closed_loop_v007.py ends with app.close(); record before Kit shuts down
        app = orig_app(config)
        orig_close = app.close

        def close(*a, **k):
            try:
                finish('finished')
            finally:
                return orig_close(*a, **k)
        app.close = close
        return app
    boot.SimulationApp = app_with_record
    sys.argv = [str(V007_DIR / 'closed_loop_v007.py'), '--episodes', ','.join(ids), '--tag', args.tag] + rest
    try:
        runpy.run_path(str(V007_DIR / 'closed_loop_v007.py'), run_name='__main__')
    except BaseException as e:  # noqa: BLE001
        if record['status'] == 'started':
            finish('failed', f'{type(e).__name__}: {e}')
        raise
    if record['status'] == 'started':
        finish('finished')
    return 0


if __name__ == '__main__':
    sys.exit(main())
