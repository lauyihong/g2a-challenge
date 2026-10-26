"""Offline gate of the push-stroke counter mt_phase-t4s1 on every Task4 train and validation demonstration (CPU, read only).

Pre-registered in t45_20261023/PREREG_T4S.md (frozen before this script ran on the full set). Inputs:
  * the training commands: prepared30_t4 actions.npy of every train / validation episode (the exact model input stream);
  * ground truth for the gate only (never a model input): the RAX low-dim export of the same demos
    (rax_policy_20261024/out/lowdim/<split>/<variant>/<stem>.npz: cmd = leader/qpos, sim/active_block, sim/block_poses).
Checks (all must hold on 100/100 demos):
  G0 alignment: prepared actions[:, :16] == lowdim cmd[:n] exactly; lifter commands 0.
  G1 counts: final strokes per arm == the demo's pushes per arm (push = a sim/active_block segment; its arm = the arm
     whose commanded tool point moves).
  G2 timing: one completed stroke per push, in push order, by that push's arm; completion command index c with
     segment start <= c < segment end, and c + 1 > the frame the pushed block's centre first moved > 20 mm in the
     horizontal plane from its frame-0 position (the block has left before the count goes up).
  G3 margins: with ADVANCE/RETURN both 0.06 m and both 0.18 m the event sequence (index, arm) is identical, i.e. no other
     commanded motion comes within a factor 2 of the thresholds and no push within a factor 1.5.
  G4 streaming: EpisodeHistory fed in chunks of random length 1..16 (rng 20261026) gives episode_features' row at every
     sync, 0 anomalies; features_after(prefix) == row for 5 rows per demo; all features in [-1, 1].
  G5 kinematics: Chain.tool == rax kin2.Arm.fk (gripper centre) within 1e-12 m on 200 commands per demo and arm.
usage: python -I gate_strokes_t4.py OUT_JSON
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mt_phase_t4 as S  # noqa: E402

sys.path.insert(0, '/nvme4/tower-challenge-training/rax_policy_20261024/program')
import kin2  # noqa: E402  (reference FK, test only)

PROTO = Path('/nvme2/tower-challenge-data/t45/prepared30_t4/data_protocol_n30_t4.json')
PROTO_SHA = '010b19e9a4d7dc85d85397c74d95755d0bb7b6b75f1165daa9d5b30091798643'
LOWDIM = Path('/nvme4/tower-challenge-training/rax_policy_20261024/out/lowdim')
DEPART_M = 0.020


def events_with(actions, adv, ret):
    old = S.ADVANCE_M, S.RETURN_M
    S.ADVANCE_M, S.RETURN_M = adv, ret
    try:
        ev = []
        S.episode_features(actions, events=ev)
        return ev
    finally:
        S.ADVANCE_M, S.RETURN_M = old


def pushes(z, u):
    act = z['active']
    starts = np.flatnonzero((act[1:] >= 0) & (act[:-1] < 0)) + 1
    ends = np.flatnonzero((act[1:] < 0) & (act[:-1] >= 0)) + 1
    assert len(starts) == len(ends) and all(s < e for s, e in zip(starts, ends))
    blocks = z['blocks']
    out = []
    for s, e in zip(starts, ends):
        mv = {a: float(np.abs(u[a][s:e] - u[a][s]).max()) for a in S.ARMS}
        arm = max(mv, key=mv.get)
        b = int(act[s])
        d = np.linalg.norm(blocks[:, b, :2] - blocks[0, b, :2], axis=1)
        dep = int(np.flatnonzero(d > DEPART_M)[0]) if (d > DEPART_M).any() else None
        out.append(dict(start=int(s), end=int(e), arm=arm, block=b, depart=dep, stroke_m=float((u[arm][s:e] - u[arm][s]).max()),
                        other_move_m=min(mv.values())))
    return out


def main(outp):
    assert hashlib.sha256(PROTO.read_bytes()).hexdigest() == PROTO_SHA
    proto = json.loads(PROTO.read_text())
    root = Path(proto['prepared_root'])
    rng = np.random.default_rng(20261026)
    res, fails = [], []
    for v in sorted(proto['tasks']):
        for split in ('train', 'validation'):
            for e in proto['tasks'][v]['split'][split]:
                acts = np.load(root / v / e / 'actions.npy')
                z = np.load(LOWDIM / split / v / f'{e}.npz', allow_pickle=True)
                n = len(acts)
                r = dict(variant=v, split=split, episode=e, frames=n)
                r['G0'] = bool(np.array_equal(z['cmd'][:n].astype(np.float32), acts[:, :16]) and not acts[:, 16:].any())
                u = S.axis_positions(acts)
                P = pushes(z, {a: S.axis_positions(z['cmd'])[a] for a in S.ARMS})
                ev = []
                feats = S.episode_features(acts, events=ev)
                final = {a: sum(1 for _, b in ev if b == a) for a in S.ARMS}
                want = {a: sum(1 for p in P if p['arm'] == a) for a in S.ARMS}
                r['pushes'] = [(p['arm'], p['block']) for p in P]
                r['G1'] = final == want
                g2 = len(ev) == len(P)
                for k, ((c, a), p) in enumerate(zip(ev, P)):
                    nxt = P[k + 1]['start'] if k + 1 < len(P) else n
                    ok = a == p['arm'] and p['start'] <= c < p['end'] and c + 1 <= nxt and p['depart'] is not None and c + 1 > p['depart']
                    g2 &= ok
                r['G2'] = bool(g2)
                r['events'] = [(int(c), a) for c, a in ev]
                r['depart_to_count_s'] = [round((c + 1 - p['depart']) / 30, 2) for (c, _), p in zip(ev, P) if p['depart'] is not None]
                r['G3'] = events_with(acts, 0.06, 0.06) == ev and events_with(acts, 0.18, 0.18) == ev
                r['stroke_m_min'] = min(p['stroke_m'] for p in P)
                r['other_arm_move_m_max'] = max(p['other_move_m'] for p in P)
                # G4 streaming
                h, i, ok4 = S.EpisodeHistory(), 0, True
                h.sync(0)
                ok4 &= np.array_equal(h.features(), feats[0])
                while i < n:
                    k = int(rng.integers(1, 17))
                    chunk = acts[i:i + 16]
                    h.returned(chunk)
                    k = min(k, len(chunk))
                    i += k
                    h.sync(i)
                    ok4 &= np.array_equal(h.features(), feats[i])
                rows = sorted({1, n // 4, n // 2, (3 * n) // 4, n})
                ok4 &= all(np.array_equal(S.features_after(acts[:t]), feats[t]) for t in rows) and h.anomalies == 0
                ok4 &= bool(np.all(np.abs(feats) <= 1)) and bool(np.all(feats[0] == -1))
                r['G4'] = bool(ok4)
                # G5 kinematics
                idx = rng.choice(n, size=min(200, n), replace=False)
                g5 = 0.0
                for a in S.ARMS:
                    A = kin2.Arm(a)
                    mine = S.chains()[a].tool(acts[idx][:, S.JOINT_COLS[a]].astype(np.float64))
                    ref = np.array([A.fk(q[A.cols].astype(np.float64))[0] for q in acts[idx]])
                    g5 = max(g5, float(np.abs(mine - ref).max()))
                r['G5_max_abs_m'] = g5
                r['G5'] = g5 <= 1e-12
                r['since_max_before_last_event'] = int(max(np.diff([-1] + [c for c, _ in ev])) - 1) if ev else None
                r['final_features'] = feats[-1].tolist()
                r['ok'] = all(r[g] for g in ('G0', 'G1', 'G2', 'G3', 'G4', 'G5'))
                if not r['ok']:
                    fails.append(e)
                res.append(r)
                print(v[:7], split[:5], e[:14], 'ok' if r['ok'] else 'FAIL', {g: r[g] for g in ('G0', 'G1', 'G2', 'G3', 'G4', 'G5')},
                      'events', len(ev), 'depart->count s', r['depart_to_count_s'], flush=True)
    summary = dict(module=S.VERSION, constants=S.constants(), module_sha256=hashlib.sha256((HERE / 'mt_phase_t4.py').read_bytes()).hexdigest(),
                   protocol_sha256=PROTO_SHA, demos=len(res), passed=len(res) - len(fails), failed=fails,
                   per_gate={g: sum(r[g] for r in res) for g in ('G0', 'G1', 'G2', 'G3', 'G4', 'G5')},
                   stroke_m_min=min(r['stroke_m_min'] for r in res), other_arm_move_m_max=max(r['other_arm_move_m_max'] for r in res),
                   depart_to_count_s_range=[min(min(r['depart_to_count_s']) for r in res), max(max(r['depart_to_count_s']) for r in res)],
                   since_max_before_last_event=max(r['since_max_before_last_event'] for r in res), G5_max_abs_m=max(r['G5_max_abs_m'] for r in res),
                   GATE='PASS' if not fails else 'FAIL', episodes=res)
    Path(outp).write_text(json.dumps(summary, indent=1))
    print('GATE', summary['GATE'], json.dumps({k: summary[k] for k in ('demos', 'passed', 'per_gate', 'stroke_m_min', 'other_arm_move_m_max',
                                                                      'depart_to_count_s_range', 'since_max_before_last_event', 'G5_max_abs_m')}))


if __name__ == '__main__':
    main(sys.argv[1])
