"""Read-only: per variant, hysteresis gripper events on the commanded widths (dims 7 and 15) of every prepared episode."""
import json
from pathlib import Path
import numpy as np

MT = Path('/nvme4/tower-challenge-training/comparison_mt')
P = json.loads((MT / 'data_protocol_mt.json').read_text())


def events(g, close=0.05, open_=0.07, init=0.06):
    closed = g[0] < init
    out = []  # (index, 'close'|'open')
    for i in range(1, len(g)):
        if not closed and g[i] < close:
            closed = True; out.append((i, 'close'))
        elif closed and g[i] > open_:
            closed = False; out.append((i, 'open'))
    return out


res = {}
for t in sorted(P['tasks']):
    rows = []
    for e in P['tasks'][t]['episodes']:
        a = np.load(MT / 'prepared' / t / e / 'actions.npy')
        r = {'n': len(a)}
        evs = []
        for arm, d in (('L', 7), ('B', 15)):
            g = a[:, d].astype(np.float64)
            ev = events(g)
            r[arm + '_rel'] = sum(1 for _, k in ev if k == 'open')
            r[arm + '_close'] = sum(1 for _, k in ev if k == 'close')
            r[arm + '_init'] = float(g[0])
            r[arm + '_min'] = float(g.min()); r[arm + '_max'] = float(g.max())
            # values inside the hysteresis band (ambiguous)
            r[arm + '_band_frac'] = float(np.mean((g >= 0.05) & (g <= 0.07)))
            evs += [i for i, _ in ev]
        evs = sorted(evs)
        gaps = np.diff([0] + evs + [len(a)])
        r['max_gap'] = int(gaps.max())
        r['last_event_to_end'] = int(len(a) - (evs[-1] if evs else 0))
        rows.append(r)
    agg = {}
    for k in ('L_rel', 'B_rel', 'L_close', 'B_close'):
        agg[k] = sorted({r[k] for r in rows})
    agg['n_eps'] = len(rows)
    agg['len_range'] = [min(r['n'] for r in rows), max(r['n'] for r in rows)]
    agg['max_gap'] = max(r['max_gap'] for r in rows)
    agg['last_event_to_end'] = [min(r['last_event_to_end'] for r in rows), max(r['last_event_to_end'] for r in rows)]
    for arm in 'LB':
        agg[arm + '_init'] = [min(r[arm + '_init'] for r in rows), max(r[arm + '_init'] for r in rows)]
        agg[arm + '_minmax'] = [min(r[arm + '_min'] for r in rows), max(r[arm + '_max'] for r in rows)]
        agg[arm + '_band_frac_max'] = max(r[arm + '_band_frac'] for r in rows)
    res[t] = agg
print(json.dumps(res, indent=1))
