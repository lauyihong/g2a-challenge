"""run_dev_v007_v2.py -- strict-argument front end for run_dev_v007.py (dev set devset_pose_v1, v007 local replica,
NOT an official score).

Why v2 exists (review of 2026-10-19, wf_ddc56b5f review:devset, non-blocking item 2): run_dev_v007.py (v1) refuses
--episodes/--tag in the pass-through arguments only by EXACT name, while closed_loop_v007.py parses with the argparse
default allow_abbrev=True. A pass-through such as `--epi X` or `--episode X` therefore reaches the closed loop, which
expands it to --episodes and lets it override the episode list the wrapper built (later occurrence wins), while the
run record still lists the wrapper's scenes. v1 is frozen (chmod 0444) and is not edited; v2 closes the gap in front.

What v2 does, in order, before anything is run:
  1. sha256 of run_dev_v007.py must equal the pinned v1 hash; then v1 is loaded from that exact file.
  2. The six v007 hashes are checked through v1 (check_v007). Then the closed loop's option table is read from the
     pinned closed_loop_v007.py source with `ast` and must equal CLOSED_LOOP_OPTIONS below (names, type, nargs,
     choices, action, required, default). A changed table refuses.
  3. The WHOLE command line is parsed with allow_abbrev=False against: v2/v1 own options (--tag, --scenes,
     --verify-only, v2-only --dry-run) + the closed-loop pass-through options under their exact full names.
     --episodes in any spelling, any abbreviation, any unknown option, stray tokens, a repeated option, wrong
     types/choices/nargs -> REFUSE (exit 3). A run (not --verify-only) needs --tag, --port and --expected-policy-id.
  4. Import-path environment variables that `python -I` would ignore (PYTHONPATH, PYTHONHOME, PYTHONSTARTUP,
     PYTHONUSERBASE, PYTHONPLATLIBDIR, PYTHONINSPECT) must be unset/empty, and an enabled, non-empty user
     site-packages on sys.path refuses. (v007's own launcher and isaac_run.sh start the Isaac python without -I.)
  5. --dry-run: v1's hash / manifest / scene checks + tag and scene selection + "tag not used yet"; prints DRYRUN_OK;
     writes nothing. Otherwise the UNCHANGED argv is handed to v1's main(), which does its own checks again, runs the
     unmodified closed_loop_v007.py and writes runs/<tag>.json; v2 adds a 'guard_wrapper' block (v2 file + sha256,
     v1 sha256, argv, PYTHON* env names) to that record through v1's write_record.

usage (Isaac python; through isaac_run.sh, which appends --gpu N -- so do not pass --gpu yourself there):
  run_dev_v007_v2.py --verify-only
  run_dev_v007_v2.py --dry-run --tag dev_E1_zero1_s0 --scenes all --port 18805 --expected-policy-id ID --seed 0
  isaac_run.sh logs/dev_E1_zero1_s0.log 14400 run_dev_v007_v2.py --tag dev_E1_zero1_s0 --scenes all \\
      --port 18805 --expected-policy-id ID --seed 0 [--video]
Exit codes: 0 ok / 3 refused (nothing written). Judge a real run by runs/<tag>.json 'status', not the exit code.
"""
import argparse
import ast
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import site
import sys

sys.dont_write_bytecode = True  # never write __pycache__ next to frozen files

THIS = pathlib.Path(__file__).resolve()
DEV = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/devset')
V1_PATH = DEV / 'run_dev_v007.py'
PINNED_V1_SHA256 = 'f8d1eb83142aa92fe058381c7a9efaddac5b778a8742624cddcfab75e2cb896e'
# The pass-through table below was written for exactly this closed_loop_v007.py (v1 pins the same hash).
CLOSED_LOOP_SHA256_FOR_TABLE = '603a4c0fbd1c74cc7bed04ac8e9c7782c654f06ad70e7cf018fe78bb6a843f78'
CLOSED_LOOP_OPTIONS = {  # mirror of closed_loop_v007.py lines 20-31, help strings dropped
    '--port': {'type': 'int', 'required': True},
    '--expected-policy-id': {'required': True},
    '--episodes': {'required': True},
    '--tag': {'required': True},
    '--seed': {'type': 'int', 'default': 0},
    '--envs': {'type': 'int', 'default': 4},
    '--seconds': {'type': 'float', 'default': 210.0},
    '--image-orientation': {'choices': ['official', 'dataset'], 'default': 'official'},
    '--gpu': {'type': 'int', 'default': 0},
    '--video': {'action': 'store_true'},
    '--observer-eye': {'type': 'float', 'nargs': 3, 'default': [900.0, -60.0, 850.0]},
    '--observer-target': {'type': 'float', 'nargs': 3, 'default': [300.0, -400.0, 40.0]},
}
WRAPPER_OWNED = ('--episodes', '--tag')  # set by v1 from --scenes / --tag; never passed through
OWN_OPTIONS = ('--tag', '--scenes', '--verify-only', '--dry-run')
BLOCKED_ENV = ('PYTHONPATH', 'PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'PYTHONPLATLIBDIR', 'PYTHONINSPECT')
TAG_RE = r'dev_[A-Za-z0-9_.-]+'  # same pattern as v1


class Refuse(Exception):
    pass


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def load_v1(path=V1_PATH, pinned=PINNED_V1_SHA256):
    got = sha(path)
    if got != pinned:
        raise Refuse(f'run_dev_v007.py sha256 {got} != pinned {pinned}')
    spec = importlib.util.spec_from_file_location('run_dev_v007', str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.PINNED_V007_SHA256.get('closed_loop_v007.py') != CLOSED_LOOP_SHA256_FOR_TABLE:
        raise Refuse('v1 pins a different closed_loop_v007.py than the one this pass-through table was written for')
    return mod


def closed_loop_table(source_text):
    """Option table of every ap.add_argument(...) call in closed_loop_v007.py, as {name: {key: value}} (help dropped)."""
    table = {}
    for node in ast.walk(ast.parse(source_text)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'):
            continue
        names = [ast.literal_eval(a) for a in node.args]
        if len(names) != 1:
            raise Refuse(f'unexpected add_argument signature in closed_loop_v007.py: {names}')
        spec = {}
        for kw in node.keywords:
            if kw.arg == 'help':
                continue
            if kw.arg == 'type':
                if not isinstance(kw.value, ast.Name):
                    raise Refuse(f'{names[0]}: non-builtin type in closed_loop_v007.py')
                spec['type'] = kw.value.id
            else:
                spec[kw.arg] = ast.literal_eval(kw.value)
        table[names[0]] = spec
    return table


def check_closed_loop_table(v007_dir):
    p = pathlib.Path(v007_dir) / 'closed_loop_v007.py'
    if sha(p) != CLOSED_LOOP_SHA256_FOR_TABLE:
        raise Refuse('closed_loop_v007.py hash differs from the one the pass-through table was written for')
    live = closed_loop_table(p.read_text())
    if live != CLOSED_LOOP_OPTIONS:
        raise Refuse(f'closed-loop option table differs from the v2 mirror: {live}')
    return live


class _StrictParser(argparse.ArgumentParser):
    def error(self, message):  # argparse would exit 2; v2 refuses with exit 3 and writes nothing
        raise Refuse(f'argument error: {message}')


_TYPES = {'int': int, 'float': float}


def build_parser():
    ap = _StrictParser(prog='run_dev_v007_v2.py', allow_abbrev=False, add_help=True)
    ap.add_argument('--tag')
    ap.add_argument('--scenes', default='all', help="'all', 'case:shifted|irregular|combined', or comma-separated dev ids")
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='v2 only: run every pre-run check, print DRYRUN_OK, write nothing')
    for name, spec in CLOSED_LOOP_OPTIONS.items():
        if name in WRAPPER_OWNED:
            continue
        kw = {}  # no defaults and no required: argv is forwarded unchanged, the closed loop applies its own defaults
        if 'type' in spec:
            kw['type'] = _TYPES[spec['type']]
        for k in ('nargs', 'choices', 'action'):
            if k in spec:
                kw[k] = spec[k]
        ap.add_argument(name, **kw)
    return ap


def parse_strict(argv):
    argv = list(argv)
    args = build_parser().parse_args(argv)
    known = set(OWN_OPTIONS) | (set(CLOSED_LOOP_OPTIONS) - set(WRAPPER_OWNED))
    seen = {}
    for tok in argv:  # a value can only look like an option in '--opt=value' form, which is one token
        name = tok.split('=', 1)[0]
        if name in known:
            seen[name] = seen.get(name, 0) + 1
    dup = sorted(n for n, c in seen.items() if c > 1)
    if dup:
        raise Refuse(f'repeated option(s) {dup}: give each option once so the run record is unambiguous')
    if not args.verify_only:
        if args.tag is None or not re.fullmatch(TAG_RE, args.tag):
            raise Refuse(f'--tag must match {TAG_RE}')
        missing = [n for n, a in (('--port', args.port), ('--expected-policy-id', args.expected_policy_id)) if a is None]
        if missing:
            raise Refuse(f'missing {missing} (the closed loop requires them)')
    return args


def check_python_env(environ, enable_user_site, user_site, path):
    bad = [k for k in BLOCKED_ENV if environ.get(k)]
    if bad:
        raise Refuse(f'import-path environment variables set: {bad} (unset them; v007 runs use a clean environment)')
    if enable_user_site and user_site in path and os.path.isdir(user_site) and os.listdir(user_site):
        raise Refuse(f'user site-packages {user_site} is enabled and not empty')
    return {'python_env_names': sorted(k for k in environ if k.startswith('PYTHON')), 'enable_user_site': bool(enable_user_site)}


def install_record_hook(R, guard):
    orig = R.write_record

    def write_record(path, rec):
        rec.setdefault('guard_wrapper', guard)
        return orig(path, rec)
    R.write_record = write_record  # v1 resolves write_record from its module globals at call time
    return orig


def dry_run(R, args):
    v007 = R.check_v007()
    man, msha = R.check_manifest()
    ids = R.select(man, args.scenes)
    if (R.RESULTS / args.tag).exists():
        raise Refuse(f'results/{args.tag} exists')
    if (R.RUNS / f'{args.tag}.json').exists():
        raise Refuse(f'runs/{args.tag}.json exists')
    shadow_ok = R.SHADOW.is_dir() and all((R.SHADOW / n).is_symlink() for n in ['closed_loop_v007.py', 'v007_env.py', 'scenes', 'results'])
    print('DRYRUN_OK', json.dumps({'tag': args.tag, 'scenes': ids, 'manifest_sha256': msha, 'v007_sha256': v007,
                                   'shadow_present': shadow_ok}), flush=True)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        R = load_v1()
        R.check_v007()  # six pinned v007 hashes (also re-checked by v1.main)
        check_closed_loop_table(R.V007_DIR)
        args = parse_strict(argv)
        env_rec = check_python_env(os.environ, site.ENABLE_USER_SITE, site.getusersitepackages(), sys.path)
        if args.dry_run:
            if args.verify_only:
                raise Refuse('--dry-run and --verify-only are exclusive')
            return dry_run(R, args)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != 'Refuse':  # v2's Refuse or v1's Refuse
            raise
        print('REFUSE', e, flush=True)
        return 3
    guard = {'version': 'run_dev_v007_v2', 'file': str(THIS), 'sha256': sha(THIS), 'v1_sha256': PINNED_V1_SHA256,
             'argv': argv, 'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), **env_rec}
    install_record_hook(R, guard)
    sys.argv = [str(V1_PATH)] + argv  # unchanged argv; v1 re-parses it and builds --episodes/--tag itself
    return R.main()


if __name__ == '__main__':
    sys.exit(main())
