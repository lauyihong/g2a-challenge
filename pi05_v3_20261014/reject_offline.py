"""Offline check of the release-while-moving rejection on recorded validation data (round 3, 2026-10-14).

Model: one run checkpoint (default A final), official track prompt, adapter key mapping.
Windows: around every recorded release of the 7 validation demonstrations (chunk starts 15, 12, 9, 6, 3 steps
before it) x 16 base seeds; plus every 16-step boundary x 4 seeds to see how often the check fires elsewhere.
History before each window = the recorded commands (as if the policy had followed the demonstration).
Compares the plain sample (sample 0) with the sample the rejection would return (N samples, threshold from
phase_audit.json, i.e. from the training demonstrations only). Offline; not a closed-loop result.
"""
import sys
import json
import argparse
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(B))
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
import numpy as np
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_phase import release_motion, episode_features, OPEN
from tower_protocol import sample_seed

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='pi05v2_A_long_s42_20261013')
ap.add_argument('--checkpoint', default='final')
ap.add_argument('--samples', type=int, default=8)
args = ap.parse_args()
p = V3Predictor(args.run, args.checkpoint)
TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
LO, HI = (np.asarray(TRACK[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
OFFICIAL = TRACK['variants'][0]['instruction']
THR = json.loads((P / 'phase_audit.json').read_text())['release_motion_rad_per_step']['threshold']
split = p.protocol['split']['validation']
J = slice(8, 15)


def sample(rgb, state16, seed, n, phase):
    key = jax.random.fold_in(jax.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
    state = np.concatenate([state16, np.zeros(2)]).astype('<f4')
    first = p.predict(rgb[None], state[None], key, [OFFICIAL], phase)[0]
    more = p.predict(np.repeat(rgb[None], n - 1, 0), np.repeat(state[None], n - 1, 0), jax.random.fold_in(key, 1),
                     [OFFICIAL] * (n - 1), None if phase is None else np.repeat(phase, n - 1, 0))
    return [np.clip(c[:, :16], LO, HI) for c in [first, *more]]


def choose(hist, chunks):
    for c in chunks:
        k, m = release_motion(hist, c)
        if k is None or m <= THR:
            return c
    return chunks[0]


rows, boundary = [], []
for e in split:
    im = np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r')
    s = np.load(R / 'prepared' / e / 'state.npy')[:, :16]
    a = np.load(R / 'prepared' / e / 'actions.npy')[:, :16]
    feats = episode_features(a, p.q['action_scale'])
    ph = lambda t: feats[t][None] if p.phase_input == 'counters' else None
    releases = [i for i in range(1, len(a)) if a[i - 1, 15] < OPEN <= a[i, 15]]
    for r in releases:
        for back in (15, 12, 9, 6, 3):
            t = r - back
            if t < 10 or t + 16 > len(a):
                continue
            hist, rec = a[t - 10:t], a[t:t + 16]
            for j in range(16):
                chunks = sample(np.asarray(im[t]), s[t], sample_seed(7000 + j, len(rows)), args.samples, ph(t))
                out = {}
                for name, c in (('plain', chunks[0]), ('rejection', choose(hist, chunks))):
                    k, m = release_motion(hist, c)
                    out[name] = dict(release=k is not None, step_error=None if k is None else k - back, motion=m,
                                     moving_release=k is not None and m > THR,
                                     arm_rmse=float(np.sqrt(((c[:, J] - rec[:, J]) ** 2).mean())))
                rows.append(out)
    for i, t in enumerate(range(16, len(a) - 16, 16)):
        hist = a[t - 10:t]
        if any(t <= r < t + 16 for r in releases):
            continue
        for j in range(4):
            chunks = sample(np.asarray(im[t]), s[t], sample_seed(9000 + j, i), args.samples, ph(t))
            k, m = release_motion(hist, chunks[0])
            boundary.append(dict(release=k is not None, moving_release=k is not None and m > THR))
    print('EPISODE', e[8:14], len(rows), flush=True)


def agg(name):
    r = [x[name] for x in rows]
    rel = [x for x in r if x['release']]
    return dict(windows=len(r), release_fraction=float(np.mean([x['release'] for x in r])),
                moving_release_fraction=float(np.mean([x['moving_release'] for x in r])),
                mean_abs_release_step_error=float(np.mean([abs(x['step_error']) for x in rel])) if rel else None,
                mean_release_step_error=float(np.mean([x['step_error'] for x in rel])) if rel else None,
                arm_rmse_rad=float(np.mean([x['arm_rmse'] for x in r])))


changed = [x for x in rows if x['plain']['moving_release']]
summary = dict(run=args.run, checkpoint=args.checkpoint, samples=args.samples, threshold=THR,
               scope='recorded validation inputs and recorded command history; release windows x 16 seeds; offline only',
               plain=agg('plain'), rejection=agg('rejection'),
               plain_moving_release_windows=len(changed),
               of_those_rejection_still_moving=float(np.mean([x['rejection']['moving_release'] for x in changed])) if changed else None,
               of_those_rejection_defers_release=float(np.mean([not x['rejection']['release'] for x in changed])) if changed else None,
               away_from_releases=dict(chunks=len(boundary), release_fraction=float(np.mean([b['release'] for b in boundary])),
                                       moving_release_fraction=float(np.mean([b['moving_release'] for b in boundary]))))
(P / 'offline').mkdir(exist_ok=True)
(P / 'offline' / f'reject_{args.run}__{args.checkpoint}_n{args.samples}.json').write_text(json.dumps(summary, indent=2))
print('REJECT_OFFLINE', json.dumps(summary, indent=1), flush=True)
