"""Assemble the served RAX-AM Task4 bundle (Aliyun): code + copied RAX perception/kinematics + trained models.
No demo command rows go into the bundle (asserted: no npz key named cmd / rows / template).
usage: python make_bundle.py MODEL_ROOT DATA_ROOT BUNDLE_DIR
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VARIANTS = ('task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3')


def fixed_schedule(train_npz):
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


def main(model_root, data_root, bundle):
    model_root, data_root, bundle = Path(model_root), Path(data_root), Path(bundle)
    assert not bundle.exists(), 'bundle exists (immutable)'
    (bundle / 'rax_lib').mkdir(parents=True)
    for f in ('policy_t4am.py', 't4am_feat.py'):
        shutil.copy2(HERE / f, bundle / f)
    shutil.copy2(HERE / 'rax_lib' / 'runtime.py', bundle / 'runtime.py')
    for f in ('camera.py', 'cameras_t4.json', 'geom.py', 'kin2.py', 'nero_left_chain.json', 'nero_back_chain.json',
              'perception.py', 'SOURCES.sha256'):
        shutil.copy2(HERE / 'rax_lib' / f, bundle / 'rax_lib' / f)
    for v in VARIANTS:
        d = bundle / 'models' / v
        d.mkdir(parents=True)
        for f in ('executor.npz', 'selector.npz', 'train_info.json'):
            shutil.copy2(model_root / v / f, d / f)
        for f in ('executor.npz', 'selector.npz'):
            keys = np.load(d / f).files
            assert not any(k in ('cmd', 'rows', 'template') for k in keys), keys
        shutil.copy2(data_root / v / 'percept.json', d / 'percept.json')
        (d / 'fixed_schedule.json').write_text(json.dumps(fixed_schedule(data_root / v / 'train.npz'), indent=1))
    files = sorted(p for p in bundle.rglob('*') if p.is_file())
    man = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (bundle.parent / (bundle.name + '.BUNDLE.json')).write_text(json.dumps(man, indent=1))
    print('BUNDLE', bundle, len(man), 'files')
    for k, v in man.items():
        print(v[:16], k)


if __name__ == '__main__':
    main(*sys.argv[1:])
