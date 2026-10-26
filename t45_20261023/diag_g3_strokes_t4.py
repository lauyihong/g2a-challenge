"""POST-HOC diagnostic (not part of the frozen gate; PREREG_T4S.md G3 failed as written): with the stroke thresholds
halved (0.06 m) and raised 1.5x (0.18 m), does every completed stroke still belong to the same push (event k <-> push k,
same arm, inside that push's segment, after the block left), i.e. is the assignment threshold-robust even though the
completion command index necessarily moves with RETURN_M? Also reports how far each completion index moves.
Same inputs as gate_strokes_t4.py (prepared30_t4 train + validation; RAX low-dim export as ground truth). CPU, read only.
usage: python -I diag_g3_strokes_t4.py OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_strokes_t4 as G  # noqa: E402
S = G.S


def assignment_ok(ev, P, n):
    if len(ev) != len(P):
        return False
    for k, ((c, a), p) in enumerate(zip(ev, P)):
        nxt = P[k + 1]['start'] if k + 1 < len(P) else n
        if not (a == p['arm'] and p['start'] <= c < p['end'] and c + 1 <= nxt and p['depart'] is not None and c + 1 > p['depart']):
            return False
    return True


def main(outp):
    proto = json.loads(G.PROTO.read_text())
    root = Path(proto['prepared_root'])
    rows = []
    for v in sorted(proto['tasks']):
        for split in ('train', 'validation'):
            for e in proto['tasks'][v]['split'][split]:
                acts = np.load(root / v / e / 'actions.npy')
                z = np.load(G.LOWDIM / split / v / f'{e}.npz', allow_pickle=True)
                P = G.pushes(z, S.axis_positions(z['cmd']))
                base = G.events_with(acts, 0.12, 0.12)
                r = dict(variant=v, split=split, episode=e)
                for th in (0.06, 0.18):
                    ev = G.events_with(acts, th, th)
                    r[f'assign_{th}'] = assignment_ok(ev, P, len(acts))
                    r[f'events_{th}'] = len(ev)
                    r[f'shift_frames_{th}'] = [int(c - c0) for (c, _), (c0, _) in zip(ev, base)] if len(ev) == len(base) else None
                rows.append(r)
                print(v[:7], split[:5], e[:14], {k: r[k] for k in r if k.startswith(('assign', 'events'))},
                      'shift', r['shift_frames_0.06'], r['shift_frames_0.18'], flush=True)
    summ = {th: dict(assignment_ok=sum(r[f'assign_{th}'] for r in rows), demos=len(rows),
                     shift_frames_range=[min(min(r[f'shift_frames_{th}']) for r in rows if r[f'shift_frames_{th}']),
                                         max(max(r[f'shift_frames_{th}']) for r in rows if r[f'shift_frames_{th}'])])
            for th in (0.06, 0.18)}
    Path(outp).write_text(json.dumps(dict(post_hoc=True, summary=summ, rows=rows), indent=1))
    print('DIAG_G3', json.dumps(summ))


if __name__ == '__main__':
    main(sys.argv[1])
