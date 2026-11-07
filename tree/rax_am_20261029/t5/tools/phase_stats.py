"""Phase structure of the T5 train demos (rax-am t5; train split only)."""
import json
from pathlib import Path

import numpy as np

L = Path('/nvme2/tower-challenge-data/t45/lowdim_isaaclab_20261024')
KEEP = ('phase', 'grasp_contact_latched', 'released', 'grasp_verified', 'outside_alignment', 'horizontal_entry',
        'insertion_feedforward_started')
for v in ['task5-2_tower_insertion_2', 'task5-3_tower_insertion_3']:
    seqs, kinds = [], set()
    for f in sorted((L / v).glob('*.npz')):
        A = json.loads(f.with_suffix('.json').read_text())
        if A['split'] != 'train':
            continue
        S = A['sim_attrs']
        ev = S['events_json']
        ev = json.loads(ev) if isinstance(ev, str) else ev
        z = np.load(f, allow_pickle=True)
        n = len(z['leader__qpos'])
        s = []
        for e in ev:
            kinds.add(e.get('event'))
            if e.get('event') in KEEP:
                s.append((e['block_id'][7:9], e.get('phase', e['event'])[:13], int(round(e['time'] * 30))))
        seqs.append((A['stem'][:14], n, s))
    print(v, 'event kinds', sorted(kinds))
    print('n events per demo', sorted({len(x[2]) for x in seqs}))
    names = [(a, b) for a, b, _ in seqs[0][2]]
    same = all([(a, b) for a, b, _ in x[2]] == names for x in seqs)
    print('same sequence across demos', same)
    if not same:
        for x in seqs[:3]:
            print(x[0], [(a, b) for a, b, _ in x[2]])
        continue
    F = np.array([[t for _, _, t in x[2]] for x in seqs])
    N = np.array([x[1] for x in seqs])
    for i, (a, b) in enumerate(names):
        col = F[:, i]
        d = (F[:, i + 1] if i < F.shape[1] - 1 else N) - col
        print(f'{i:2d} {a} {b:13s} frame {col.min():5d}-{col.max():5d}  dur {d.min():4d}-{d.max():4d} med {int(np.median(d))}')
    print('lengths', N.min(), N.max())
