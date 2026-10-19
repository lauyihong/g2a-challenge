"""Round-3 gate (CPU, read-only, 2026-10-14). Run with the training root on sys.path.

1. Label ambiguity with the command-history counters of pi05_v3_phase (the inputs the T variant would get),
   next to the state-based still count of the 2026-10-14 step-2 audit. Gate: in dwell frames the counters must
   bring ambiguity close to the step-2 value (16%), otherwise T is not trained.
2. Counter sanity on the demonstrations: releases at the end of each demonstration, still-count distribution.
3. Release-while-moving threshold from the 40 TRAINING demonstrations only (window 10 steps = 1 s), with the
   validation demonstrations and run A's local closed-loop chunks shown for comparison (not used to set it).
4. Official obslog of model A: step_index increments between requests (the server-side history assumes the
   whole returned chunk runs). Read only; nothing from the official logs sets any threshold.
"""
import sys
import json
import glob
import pathlib
import collections
import numpy as np
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import episode_features, release_motion, OPEN, STILL_CAP, EVENT_CAP

C, P = B / 'comparison', B / 'evaluation/pi05_v2_20261013'
OUT = B / 'evaluation/pi05_v3_20261014'
split = json.loads((C / 'data_protocol.json').read_text())['split']
q = dict(np.load(C / 'runs/pi05v2_A_long_s42_20261013/pi_normalization.npz'))
f = lambda x, n=4: np.round(np.asarray(x, dtype=float), n).tolist()
result = {}


def load(ep):
    s, a = np.load(C / 'prepared' / ep / 'state.npy'), np.load(C / 'prepared' / ep / 'actions.npy')
    n = min(len(s), len(a))
    return s[:n], a[:n]


# ---------- 1 + 2 ----------
TOK = 128.0
data, sanity = [], dict(final_releases=collections.Counter(), still_values=[], event_final_releases=collections.Counter(),
                        event_intervals=[], events_per_demo=collections.Counter())
for ep in split['train']:
    s, a = load(ep)
    n = len(a) - 16
    z = (s[:, 8:16] - q['state_center'][8:16]) / q['state_scale'][8:16] * TOK
    vel = np.vstack([np.zeros((1, 8)), np.diff(z, axis=0)])
    moving = np.abs(vel).max(1) >= 0.5
    sstill = np.zeros(len(s))
    for i in range(1, len(s)):
        sstill[i] = 0 if moving[i] else min(sstill[i - 1] + 1, 40)
    ph = episode_features(a, q['action_scale'])[:len(a)]
    cstill = (ph[:, 0] + 1) / 2 * STILL_CAP
    rel = ph[:, 1] + 1
    ev = episode_features(a, q['action_scale'], 'events')[:len(a)]
    since = (ev[:, 0] + 1) / 2 * EVENT_CAP
    erel = ev[:, 1] + 1
    sanity['final_releases'][int(round(rel[-1]))] += 1
    sanity['event_final_releases'][int(round(erel[-1]))] += 1
    sanity['still_values'] += cstill[:n].tolist()
    jumps = np.flatnonzero(np.diff(since) < 0) + 1          # rows where an event was just executed
    sanity['event_intervals'] += np.diff(np.r_[0, jumps]).tolist()
    sanity['events_per_demo'][len(jumps)] += 1
    feats = {'S': z, 'S+state_still(step2)': np.hstack([z, sstill[:, None]]), 'S+cmd_still': np.hstack([z, cstill[:, None]]),
             'S+cmd_releases': np.hstack([z, rel[:, None] * 40]), 'S+cmd_still+cmd_releases': np.hstack([z, cstill[:, None], rel[:, None] * 40]),
             'S+event_since': np.hstack([z, since[:, None]]), 'S+event_since+event_releases': np.hstack([z, since[:, None], erel[:, None] * 40])}
    target = np.stack([a[t:t + 16, 8:15].ravel() for t in range(n)])
    data.append(dict(feats={k: v[:n] for k, v in feats.items()}, dwell=sstill[:n] >= 5, boundary=(np.arange(n) % 16) == 0, target=target))
ep_id = np.concatenate([np.full(len(d['target']), i) for i, d in enumerate(data)])
T = np.concatenate([d['target'] for d in data])
dwell = np.concatenate([d['dwell'] for d in data])
boundary = np.concatenate([d['boundary'] for d in data])
qidx = np.arange(0, len(T), 3)
qidx = np.union1d(qidx, np.flatnonzero(boundary))
amb = {}
for name in data[0]['feats']:
    X = np.concatenate([d['feats'][name] for d in data]).astype(np.float32)
    sq = (X ** 2).sum(1)
    disp = np.empty(len(qidx))
    for b in range(0, len(qidx), 512):
        qi = qidx[b:b + 512]
        d2 = sq[qi, None] + sq[None, :] - 2 * X[qi] @ X.T
        d2[ep_id[qi, None] == ep_id[None, :]] = np.inf
        nn = np.argpartition(d2, 8, axis=1)[:, :8]
        disp[b:b + 512] = np.sqrt(((T[nn] - T[qi, None]) ** 2).reshape(len(qi), 8, 16, 7).mean((2, 3))).mean(1)
    dw, bd = dwell[qidx], boundary[qidx]
    amb[name] = dict(all_rad=float(disp.mean()), ambiguous_fraction=float((disp > .02).mean()),
                     dwell_rad=float(disp[dw].mean()), ambiguous_fraction_in_dwell=float((disp[dw] > .02).mean()),
                     boundary_rad=float(disp[bd].mean()), ambiguous_fraction_at_16_step_boundaries=float((disp[bd] > .02).mean()),
                     boundary_dwell_frames=int((bd & dw).sum()),
                     ambiguous_fraction_boundary_and_dwell=float((disp[bd & dw] > .02).mean()) if (bd & dw).any() else None)
    print('AMB', name, json.dumps(amb[name]), flush=True)
sv = np.array(sanity['still_values'])
result['label_ambiguity'] = dict(scope='40 training demonstrations; same method as analysis_20261014/step2_cpu.py (8 nearest frames of other '
                                       'demonstrations, RMS difference of their next 16 back-arm commands, ambiguous > 0.02 rad); dwell = state-based still >= 5; '
                                       'boundary = frames 0, 16, 32, ... of each demonstration', by_input=amb)
ei = np.array(sanity['event_intervals'])
result['counter_sanity'] = dict(final_release_count_per_demo=dict(sanity['final_releases']),
                                cmd_still_fraction_zero=float((sv == 0).mean()), cmd_still_fraction_ge5=float((sv >= 5).mean()),
                                cmd_still_fraction_at_cap=float((sv >= STILL_CAP).mean()), cmd_still_p50_p90_p99=f(np.percentile(sv, [50, 90, 99]), 1),
                                event_final_release_count_per_demo=dict(sanity['event_final_releases']),
                                events_per_demo=dict(sanity['events_per_demo']), event_interval_steps_min_p50_max=f([ei.min(), np.median(ei), ei.max()], 1),
                                event_cap=EVENT_CAP, event_cap_exceeds_every_interval=bool(ei.max() < EVENT_CAP))
gate = amb['S+cmd_still+cmd_releases']['ambiguous_fraction_in_dwell']
result['gate'] = dict(rule='train T only if the counters bring dwell ambiguity to <= 0.20 (step-2 state-based value 0.16)',
                      value=gate, passed=bool(gate <= .20),
                      note='superseded: the command still count cannot accumulate on model commands at inference (see closed_loop_counter_check)')
egate = amb['S+event_since+event_releases']['ambiguous_fraction_in_dwell']
result['gate_events'] = dict(rule='train the events variant only if it brings dwell ambiguity to <= 0.20 and its features computed on model A '
                                  "closed-loop commands stay inside the demonstrations' range", value=egate, passed_ambiguity=bool(egate <= .20))
print('GATE', json.dumps(result['gate']), json.dumps(result['gate_events']), flush=True)


# ---------- 3 ----------
def demo_release_motion(eps):
    vals = []
    for ep in eps:
        _, a = load(ep)
        for i in range(1, len(a)):
            if a[i - 1, 15] < OPEN <= a[i, 15]:
                k, m = release_motion(a[max(0, i - 10):i, :16], a[i:i + 16, :16])
                assert k == 0
                vals.append(m)
    return np.array(vals)


tr, va = demo_release_motion(split['train']), demo_release_motion(split['validation'])
closed, still_at_requests, ev_rows, ev_intervals = [], [], [], []
for path in sorted(glob.glob(str(P / 'closed_loop/pi05v2_A_long_s42_20261013__final/calibrated/*/requests.json'))) + \
        sorted(glob.glob(str(P / 'closed_loop_seeds/pi05v2_A_long_s42_20261013__final/c16/s*/*/requests.json'))):
    req = json.load(open(path))
    hist = np.zeros((0, 16))
    for r in req:
        ch = np.asarray(r['action_chunk'], dtype=np.float64)
        k, m = release_motion(hist, ch)
        if k is not None:
            closed.append(m)
        hist = np.concatenate([hist, ch])[-10:]
    cmds = np.concatenate([np.asarray(r['action_chunk'], dtype=np.float64)[:, :16] for r in req])
    still_at_requests += ((episode_features(cmds, q['action_scale'])[16::16, 0] + 1) / 2 * STILL_CAP).tolist()
    e = episode_features(cmds, q['action_scale'], 'events')
    ev_rows.append(e[::16])
    since = (e[:, 0] + 1) / 2 * EVENT_CAP
    ev_intervals += np.diff(np.r_[0, np.flatnonzero(np.diff(since) < 0) + 1]).tolist()
closed = np.array(closed)
sr, er, ivl = np.array(still_at_requests), np.concatenate(ev_rows), np.array(ev_intervals)
result['closed_loop_counter_check'] = dict(
    scope="counters computed on run A final's own executed commands, local calibrated closed loop (35 rollouts), at every request boundary",
    cmd_still_fraction_zero=float((sr == 0).mean()), cmd_still_max=float(sr.max()),
    event_since_p50_p90_max=f(np.percentile((er[:, 0] + 1) / 2 * EVENT_CAP, [50, 90, 100]), 1),
    event_releases_distribution={str(k): int(v) for k, v in zip(*np.unique(np.round(er[:, 1] + 1).astype(int), return_counts=True))},
    event_interval_steps_min_p50=f([ivl.min(), np.median(ivl)], 1) if len(ivl) else None,
    event_intervals_shorter_than_10_steps=int((ivl < 10).sum()))
print('CLOSED_LOOP_COUNTERS', json.dumps(result['closed_loop_counter_check']), flush=True)
thr = float(tr.max() * 1.5)
result['release_motion_rad_per_step'] = dict(
    scope='largest per-step change of any back-arm joint command over the 1 s up to and including the first opening command',
    training_demos=dict(n=len(tr), p50=float(np.median(tr)), p95=float(np.percentile(tr, 95)), max=float(tr.max())),
    validation_demos=dict(n=len(va), p50=float(np.median(va)), p95=float(np.percentile(va, 95)), max=float(va.max())),
    run_A_final_local_closed_loop=dict(n=len(closed), p50=float(np.median(closed)) if len(closed) else None,
                                       fraction_above_threshold=float((closed > thr).mean()) if len(closed) else None),
    threshold=thr, threshold_rule='1.5 x the largest value over the 40 training demonstrations (validation and closed-loop values not used); '
                                  'motion leaves out the step into the first command of the evaluated chunk (2026-10-14 revision)')
print('MOTION', json.dumps(result['release_motion_rad_per_step']), flush=True)

# ---------- 4 ----------
inc = collections.Counter()
obs = B / 'deployment/task32_v2_20261014/obslog/pi05-a15k.jsonl'
last = {}
for line in obs.read_text().splitlines():
    r = json.loads(line)
    if r['type'] == 'infer':
        if r['conn'] in last:
            inc[r['step_index'] - last[r['conn']]] += 1
        else:
            inc['first=%d' % r['step_index']] += 1
        last[r['conn']] = r['step_index']
result['official_step_increments_model_A'] = {str(k): v for k, v in inc.items()}
print('INCREMENTS', dict(inc), flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'phase_audit.json').write_text(json.dumps(result, indent=2))
print('PHASE_AUDIT_DONE', flush=True)
