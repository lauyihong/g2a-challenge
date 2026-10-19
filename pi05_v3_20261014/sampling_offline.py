"""Offline sampling study on recorded validation data (round 3, 2026-10-14). One GPU; dumps chunks only.

Question: is model A's placement error at a release mostly sampling noise (which picking among several samples
can reduce) or a bias of the model (which it cannot)? The official run used the same sample seed for every
episode, so a noise-driven error repeats across episodes.

Windows (7 validation demonstrations, recorded images, state and command history):
  release windows  chunk starts 15, 12, 9, 6, 3 steps before every recorded release, x 16 base seeds;
  boundary windows every 16-step boundary that has no release in its chunk, x 4 base seeds.
Per window and seed: 8 samples exactly as V3Candidate draws them (sample 0 with the adapter key of the official
sample seed, samples 1..7 as one batch with fold_in(key, 1)), clipped to the published bounds.
sampling_fk.py (CPU, simulation environment) turns the dump into metrics. Offline only; not a closed-loop result.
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
from pi05_v3_phase import episode_features, OPEN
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
split = p.protocol['split']['validation']
N = args.samples


def draw(rgb, state16, seed, phase):
    key = jax.random.fold_in(jax.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
    state = np.concatenate([state16, np.zeros(2)]).astype('<f4')
    first = p.predict(rgb[None], state[None], key, [OFFICIAL], phase)[0]
    more = p.predict(np.repeat(rgb[None], N - 1, 0), np.repeat(state[None], N - 1, 0), jax.random.fold_in(key, 1),
                     [OFFICIAL] * (N - 1), None if phase is None else np.repeat(phase, N - 1, 0))
    return np.clip(np.concatenate([first[None], more])[:, :, :16], LO, HI).astype(np.float32)


rel, bnd = dict(chunks=[], rec=[], hist=[], meta=[]), dict(chunks=[], rec=[], hist=[], meta=[])
for ei, e in enumerate(split):
    im = np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r')
    s = np.load(R / 'prepared' / e / 'state.npy')[:, :16]
    a = np.load(R / 'prepared' / e / 'actions.npy')[:, :16]
    feats = episode_features(a, p.q['action_scale'], p.phase_input) if p.phase_input != 'none' else None
    ph = lambda t: feats[t][None] if feats is not None else None
    releases = [i for i in range(1, len(a)) if a[i - 1, 15] < OPEN <= a[i, 15]]
    for b, r in enumerate(releases[:2]):
        for back in (15, 12, 9, 6, 3):
            t = r - back
            if t < 10 or t + 16 > len(a):
                continue
            rel['chunks'].append(np.stack([draw(np.asarray(im[t]), s[t], sample_seed(7000 + j, len(rel['meta'])), ph(t)) for j in range(16)]))
            rel['rec'].append(a[t:t + 16]); rel['hist'].append(a[t - 10:t]); rel['meta'].append((ei, b + 1, back, t))
    for t in range(16, len(a) - 16, 16):
        if any(t <= r < t + 16 for r in releases):
            continue
        bnd['chunks'].append(np.stack([draw(np.asarray(im[t]), s[t], sample_seed(9000 + j, len(bnd['meta'])), ph(t)) for j in range(4)]))
        bnd['rec'].append(a[t:t + 16]); bnd['hist'].append(a[t - 10:t]); bnd['meta'].append((ei, 0, 0, t))
    print('EPISODE', e[8:14], len(rel['meta']), len(bnd['meta']), flush=True)
out = P / 'offline' / f'sampling_{args.run}__{args.checkpoint}_n{N}.npz'
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, **{f'{k}_{n}': np.asarray(v[n]) for k, v in (('rel', rel), ('bnd', bnd)) for n in v},
                    episodes=np.array(split), run=args.run, checkpoint=args.checkpoint)
print('SAMPLING_DUMPED', out, flush=True)
