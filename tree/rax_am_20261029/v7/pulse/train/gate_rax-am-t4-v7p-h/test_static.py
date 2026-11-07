"""[v4] CPU: static checks of a new bundle against its source (adapted copy of v2h/tests/test_bundle_static.py; the original is not changed).
 1. Files: every file of the source is byte-identical in the new bundle except the expected ones; no new or removed file. Weights unchanged by sha256.
 2. Every added or changed line of the changed files is listed for review.
 3. No demonstration commands in the bundle: no npz array / json list looking like a joint trajectory (>= 32 rows of 7, 14 or 16 values), no npz key cmd / rows / template / qpos, no Python literal with more than 64 numbers in the changed files,
    no h5py / hdf5 / leader / qpos in them.
 4. sha256 list matches the files. Limits unchanged: the numeric constants of the old filter appear with the same values.
usage: test_bundle_static_v4.py NEW_BUNDLE OLD_BUNDLE OUT_JSON CHANGED_FILE [CHANGED_FILE ...]
"""
import ast
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

new, old, outp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
expected = sorted(sys.argv[4:])


def tree(root):
    return {str(p.relative_to(root)).replace('\\', '/'): p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


tn, to = tree(new), tree(old)
res = dict(new_files=sorted(set(tn) - set(to)), removed_files=sorted(set(to) - set(tn)), changed=[], same=0)
for f in sorted(set(tn) & set(to)):
    if sha(tn[f]) == sha(to[f]):
        res['same'] += 1
    else:
        res['changed'].append(f)
assert res['new_files'] == [] and res['removed_files'] == [], res
assert res['changed'] == expected, res['changed']
expected = [f for f in expected if f.endswith('.py')]
res['weights'] = {f: sha(tn[f])[:16] for f in sorted(tn) if f.endswith('.npz')}
res['diff'] = {f: [x for x in difflib.unified_diff(to[f].read_text().splitlines(), tn[f].read_text().splitlines(), lineterm='', n=0) if not x.startswith(('---', '+++', '@@'))] for f in expected}
removed = {f: [x for x in d if x.startswith('-')] for f, d in res['diff'].items()}
res['removed_lines'] = removed


def traj_like(a):
    a = np.asarray(a)
    return a.ndim == 2 and a.shape[0] >= 32 and a.shape[1] in (7, 14, 16)


hits = []
for f, p in sorted(tn.items()):
    if p.suffix == '.npz':
        z = np.load(p, allow_pickle=False)
        for k in z.files:
            # models/perc_ref_*.npz:template is the perception's image template (shape listed in perc_ref_arrays below), byte-identical to the source bundle
            if k in ('cmd', 'rows', 'qpos', 'actions') or (k == 'template' and 'perc_ref' not in f):
                hits.append(f'{f}:{k}')
            if 'perc_ref' in f:
                res.setdefault('perc_ref_arrays', {}).setdefault(f, {})[k] = [str(z[k].dtype)] + list(z[k].shape)
            if traj_like(z[k]) and not any(x in k for x in ('weight', 'bias', 'in_mu', 'in_sd', 'out_mu', 'out_sd', 'dur_med', 'W', 'b', 'q_mean', 'q_std', 'y_scale')):
                hits.append(f'{f}:{k}{z[k].shape}')
    elif p.suffix == '.json':
        def walk(o, path):
            if isinstance(o, list):
                try:
                    a = np.array(o, float)
                    if traj_like(a):
                        hits.append(f'{f}:{path}{a.shape}')
                    return
                except (ValueError, TypeError):
                    pass
                for i, x in enumerate(o):
                    walk(x, f'{path}[{i}]')
            elif isinstance(o, dict):
                for k, x in o.items():
                    walk(x, f'{path}.{k}')
        walk(json.loads(p.read_text()), '')
for f in expected:
    t = ast.parse(tn[f].read_text())
    for node in ast.walk(t):
        if isinstance(node, (ast.List, ast.Tuple)):
            nums = sum(isinstance(x, ast.Constant) and isinstance(x.value, (int, float)) for x in ast.walk(node))
            if nums > 64:
                hits.append(f'{f}: literal with {nums} numbers at line {node.lineno}')
    added = '\n'.join(x for x in res['diff'][f] if x.startswith('+'))
    for bad in ('h5py', 'hdf5', 'leader', 'qpos'):
        if bad in added:
            hits.append(f'{f}: added code mentions {bad}')
res['demo_like_hits'] = hits
assert not hits, hits
# sha list next to the bundle
listing = new.parent / (new.name + '.sha256')
if listing.exists():
    lines = [x.split('  ') for x in listing.read_text().splitlines()]
    bad = [p for s, p in lines if sha(new / p[2:]) != s]
    assert not bad and len(lines) == len(tn), (bad, len(lines), len(tn))
    res['sha_list_ok'] = True
    res['sha_list'] = hashlib.sha256(listing.read_bytes()).hexdigest()
# limit constants: same numeric definitions
pat = {'policy_t4am.py': [r'^STEP_FACTOR, STEP_ADD = .*$', r'^ROW0_FACTOR = .*$', r'^LIMIT_MARGIN = .*$', r'^TOOL_Z_MARGIN = .*$', r'^HOLD_REANCHOR = .*$'],
       'am_safety.py': [r'^JUMP_FACTOR = .*$', r'^JUMP_MARGIN = .*$', r'^BOX_MARGIN = .*$', r'^FIRST_ROW_TOL = .*$'], 'controller_t5.py': [r'^MAX_CONSEC_HOLDS = .*$']}
res['limits_same'] = {}
for f in expected:
    for r_ in pat.get(f, []):
        a_ = re.search(r_, to[f].read_text(), re.M).group(0)
        b_ = re.search(r_, tn[f].read_text(), re.M).group(0)
        assert a_ == b_, (a_, b_)
        res['limits_same'][a_.split('=')[0].strip()] = a_.split('#')[0].split('=')[1].strip()
# the old filter's body is unchanged
fn = {'policy_t4am.py': 'safety', 'am_safety.py': 'filter'}
for f in expected:
    if f in fn:
        def body(src):
            t = ast.parse(src)
            for node in ast.walk(t):
                if isinstance(node, ast.FunctionDef) and node.name == fn[f]:
                    return ast.dump(node)
            raise KeyError(fn[f])
        assert body(to[f].read_text()) == body(tn[f].read_text()), 'filter body changed'
        res['filter_body_unchanged'] = fn[f]
Path(outp).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k not in ('weights', 'diff')}, indent=0)[:2000])
print('TEST_BUNDLE_STATIC PASS', new.name)
