"""[v7t4 pulse] Aliyun, CPU. Sanity of an edited teacher, no data written. For a few train demos and each edited push: step ratio against the unchanged filter limits, commanded tool height at marks of the label s (edited minus nominal, and absolute), rows added.
usage: check2.py RULES_JSON"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'code'))
sys.path.insert(0, str(HERE / 'code' / 'rax_lib'))
import pulse_teacher as PT  # noqa: E402
from build_data import LOW, PROG, load_demo  # noqa: E402

rules = json.loads(Path(sys.argv[1]).read_text())
plan = json.loads((PROG / 'plan_t4.json').read_text())
R = Path('/nvme4/tower-challenge-training/rax_am_20261029/v4/bundles/rax-am-t4-v2/models')
for v in rules:
    pc = json.loads((R / v / 'percept.json').read_text())
    lim = 2.0 * np.array(pc['demo_step_max']) + 0.01
    j = np.r_[0:7, 8:15]
    files = sorted((LOW / 'train' / v).glob('*.npz'))[:4]
    for f in files[:2]:
        d = load_demo(f)
        e = PT.edit(d, plan[v]['layers'], rules[v])
        st = np.abs(np.diff(e['cmd'], axis=0))[:, j] / lim[j]
        print(v[:7], f.stem[:14], 'rows', len(d['cmd']), '->', len(e['cmd']), 'step ratio', round(float(st.max()), 3))
        for x in e['pulse_info']:
            sg = d['segs'][x['k']]
            arm = PT.ARMS[sg['arm']]
            dv = np.array(sg['direction'], float)
            dv[2] = 0
            dv /= np.linalg.norm(dv)
            c0 = d['blocks'][sg['row0'], sg['block_index'], :2]
            tau = e['tau']
            line = []
            rows = np.arange(x['first_new'] - 5, x['first_new'] + 400)
            rows = rows[rows < len(tau)]
            s = np.array([(arm.fk(d['cmd'][tau[t], arm.cols])[0][:2] - c0) @ dv[:2] for t in rows]) - PT.A_CMD[sg['arm']]
            zn = np.array([arm.fk(d['cmd'][tau[t], arm.cols])[0][2] for t in rows])
            ze = np.array([arm.fk(e['cmd'][t, arm.cols])[0][2] for t in rows])
            for mk in (-30, -8, 0, 25, 50, 75, 90, 105, 130, 150):
                i = np.argmax(s >= mk / 1000)
                if s[i] >= mk / 1000 - 0.002:
                    line.append(f'{mk}:{ze[i] * 1000:.1f}({(ze[i] - zn[i]) * 1000:+.1f})')
            print('   k', x['k'], 'arm', sg['arm'], 'added', x['n_added'], 'max-step', round(float(st[x['first_new']:x['first_new'] + 300].max()), 3), ' '.join(line))
