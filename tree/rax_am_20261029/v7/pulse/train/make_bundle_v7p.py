"""[v7t4 pulse] Assembles a trained T4 bundle: tree of rax-am-t4-v2, only executor.npz, selector.npz, train_info.json, fixed_schedule.json (ablation data) replaced, percept.json byte-checked against v2, VERSION line of policy_t4am.py changed. No rule, no new input, no new file, the filter unchanged. Writes OUT_DIR and OUT_DIR.sha256 (same format as rax-am-t4-v2.sha256).
usage: make_bundle_v7p.py MODEL_ROOT DATA_ROOT OUT_DIR VERSION NOTE"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'code'))
model_root, data_root, out, version, note = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
R = Path('/nvme4/tower-challenge-training/rax_am_20261029')
if not R.exists():
    R = Path('/root/autodl-tmp/tower_sim/rax_am_20261029')
V2 = R / 'v4/bundles/rax-am-t4-v2'
VARIANTS = ('task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixed_schedule(train_npz):  # as t4/code/make_bundle.py
    z = np.load(train_npz)
    m = z['aug'] == 0
    sk, kk, pr, tr = z['skill'][m], z['k'][m], z['progress'][m], z['traj'][m]
    dur, nxt = {}, {}
    for t in np.unique(tr):
        i = np.nonzero(tr == t)[0]
        lab = kk[i] * 10 + sk[i]
        ch = list(np.nonzero(np.diff(lab) != 0)[0]) + [len(i) - 1]
        for e in ch:
            key = f'{int(kk[i[e]])},{int(sk[i[e]])}'
            dur.setdefault(key, []).append(int(pr[i[e]]) + 1)
            nxt[key] = int(sk[i[e + 1]]) if e + 1 < len(i) else 5
    return dict(durations={k: float(np.mean(v)) for k, v in dur.items()}, next=nxt,
                note='ABLATION ONLY: mean train-demo duration per (push k, skill); used when RAXAM_SELECTOR=fixed')


if out.exists():
    for f in out.rglob('*'):
        if f.is_file():
            f.chmod(0o644)
    shutil.rmtree(out)
shutil.copytree(V2, out)
for f in out.rglob('*'):
    if f.is_file():
        f.chmod(0o644)
for f in list(out.rglob('__pycache__')):
    shutil.rmtree(f)
for v in VARIANTS:
    d = out / 'models' / v
    for f in ('executor.npz', 'selector.npz', 'train_info.json'):
        shutil.copy2(model_root / v / f, d / f)
    for f in ('executor.npz', 'selector.npz'):
        keys = np.load(d / f).files
        assert not any(k in ('cmd', 'rows', 'template') for k in keys), keys
    assert (data_root / v / 'percept.json').read_bytes() == (V2 / 'models' / v / 'percept.json').read_bytes(), 'percept differs from v2'
    (d / 'fixed_schedule.json').write_text(json.dumps(fixed_schedule(data_root / v / 'train.npz'), indent=1))
p = out / 'policy_t4am.py'
s = p.read_text()
a = "VERSION = 'rax-am-t4-v2'  # v2:"
assert s.count(a) == 1
s = s.replace(a, f"VERSION = '{version}'  # {note}; v2:")
p.write_text(s)
lst = subprocess.run("find . -type f ! -path '*__pycache__*' | sort | xargs sha256sum", shell=True, cwd=out, capture_output=True, text=True).stdout
Path(str(out) + '.sha256').write_text(lst)
print('BUNDLE', out, 'list sha', hashlib.sha256(lst.encode()).hexdigest())
print('files', len(lst.splitlines()))
for v in VARIANTS:
    print(v[:7], 'executor', sha(out / 'models' / v / 'executor.npz')[:16], 'selector', sha(out / 'models' / v / 'selector.npz')[:16])
