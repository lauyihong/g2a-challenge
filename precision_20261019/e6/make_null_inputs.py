"""E6 paired replay: build inputs_null/ for the null-pair noise-floor control (DIAGNOSTIC, post hoc).

Same 10 train demos and files as inputs/, but delta_q30 is all zeros, so replay_pair_v6.py (unmodified) runs the
recorded leader/qpos in BOTH slots of each pair. The resulting (relab - orig) shifts are the paired-replay noise floor.
The 'precheck.json' that replay_pair_v6.py writes for this tag is meaningless (dp is not applied) and must not be read
as a verdict; use analyze_pair_v6.py --tag <null tag>.
Writes inputs_null/<episode>/{delta_q30.npy (zeros), w30.npy, info.json} + MANIFEST.sha256; refuses to overwrite.
"""
import hashlib
import pathlib
import shutil

import numpy as np

HERE = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/e6_replay')
SRC, DST = HERE / 'inputs', HERE / 'inputs_null'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


manifest = dict(line.split('  ', 1)[::-1] for line in (SRC / 'MANIFEST.sha256').read_text().splitlines())
for rel, digest in manifest.items():
    assert sha(SRC / rel) == digest, f'input changed: {rel}'
DST.mkdir(exist_ok=False)
lines = []
for ep in sorted({rel.split('/')[0] for rel in manifest}):
    (DST / ep).mkdir()
    dq = np.load(SRC / ep / 'delta_q30.npy')
    np.save(DST / ep / 'delta_q30.npy', np.zeros_like(dq))
    for name in ('w30.npy', 'info.json'):
        shutil.copyfile(SRC / ep / name, DST / ep / name)
    for name in ('delta_q30.npy', 'info.json', 'w30.npy'):
        lines.append(f'{sha(DST / ep / name)}  {ep}/{name}')
(DST / 'MANIFEST.sha256').write_text('\n'.join(lines) + '\n')
print('NULL_INPUTS', DST, len(lines), 'files; manifest sha256', sha(DST / 'MANIFEST.sha256'))
