"""[v7t4 pulse] Aliyun, CPU. Sanity of an edited teacher, no data written: per L2 push, over the demos of one split: progress at the pause, step ratio of the edited rows against the unchanged filter limit (2*demo_step_max+0.01, the rows inside a chunk), and the tool height / s profile of one demo.
usage: check_teacher.py RULES_JSON"""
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
    files = sorted((LOW / 'train' / v).glob('*.npz'))[:8]
    rat, pr = {}, {}
    for f in files:
        d = load_demo(f)
        e = PT.edit(d, plan[v]['layers'], rules[v])
        st = np.abs(np.diff(e['cmd'], axis=0))[:, j] / lim[j]
        for x in e['pulse_info']:
            a, b = x['first_new'], x['first_new'] + 400
            rat.setdefault(x['k'], []).append(float(st[a:b].max()))
            pr.setdefault(x['k'], []).append(None if x['catch_new'] is None else x['catch_new'] - x['push_new'])
    print(v[:7], 'base step ratio', float((np.abs(np.diff(load_demo(files[0])['cmd'], axis=0))[:, j] / lim[j]).max()))
    for k in rat:
        print('  k', k, 'max step ratio', round(max(rat[k]), 3), 'catch progress', pr[k][:4])
