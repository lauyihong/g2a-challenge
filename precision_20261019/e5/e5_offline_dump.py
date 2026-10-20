"""E5 offline gate, stage 1 (GPU): dump predicted chunks of every inference mode at release and grasp-close windows
of the 7 validation demonstrations (2026-10-19). Extends evaluation/pi05_v3_20261014/sampling_offline.py; that file
is not modified. Offline, teacher-forced; not a closed-loop result.

Windows (recorded images, state, event counters and commands of the prepared validation episodes; split['validation']
only, the test split is never opened): for each of the first two back-gripper CLOSE events (grasp of block 1/2) and
OPEN events (release of block 1/2), as EventCounter sees them on the recorded commands (close: < 50 mm after open;
open: > 70 mm after closed), chunk starts 15, 12, 9, 6, 3 steps before the event (the event is at chunk index `back`).
Per window, exactly as serve_v6 would sample (e5_sampling / V3Predictor.predict, raw [16,16], unclipped here):
  s8      16 base seeds (sample_seed(7000+j, window)): sample 0 with the adapter key (B=1) and samples 1..7 with
          fold_in(key, 1) (B=7)  -> plain sample10 = s8[:, 0], mean8 = s8.mean(1)
  steps1  16 seeds, the same keys as s8 sample 0 (one Euler step, same seeded noise)
  zero1   one call (the key is irrelevant; checked bit-identical with a second key on every window)
  m128    128 independent sample10 draws: 8 batches of 16 with keys sample_seed(5000+b, window)
Also stored: recorded commands of the chunk, the 10 preceding recorded commands and the EventCounter state at the
chunk start. e5_offline_fk.py (CPU, simulation venv) turns the dump into metrics.
"""
import sys
sys.dont_write_bytecode = True
import json
import time
import hashlib
import argparse
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path('/nvme4/tower-challenge-training')
for p_ in (str(HERE), str(B), str(B / 'closed_loop_20261012/official')):
    sys.path.insert(0, p_)
import numpy as np
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_phase import episode_features, EventCounter
from tower_protocol import sample_seed
import e5_sampling as E
import e5_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='pi05v3_G_events_s42_cont7500_lr5e6_20261015')
ap.add_argument('--checkpoint', default='final')
ap.add_argument('--seeds', type=int, default=16)
ap.add_argument('--mean-draws', type=int, default=128)
ap.add_argument('--mean-batch', type=int, default=16)
ap.add_argument('--backs', default='15,12,9,6,3')
ap.add_argument('--episodes', type=int, default=7, help='first N validation episodes (smoke runs use fewer)')
ap.add_argument('--out', default=None)
args = ap.parse_args()
assert args.mean_draws % args.mean_batch == 0
E.redirect_jax_cache(jax, HERE / 'jax-cache')
SPLIT = C.split()
VAL, TEST = SPLIT['validation'][:args.episodes], set(SPLIT['test'])
p = V3Predictor(args.run, args.checkpoint)
assert p.phase_input == 'events' and p.state_mode == 'recorded'
p_zero, p_one = E.predictor_for(p, 'zero1'), E.predictor_for(p, 'steps1')
TRACK = json.loads(C.TRACK_PATH.read_text())
OFFICIAL = TRACK['variants'][0]['instruction']
BACKS = [int(x) for x in args.backs.split(',')]


def prepared(e):
    assert e in SPLIT['validation'] and e not in TEST, f'refusing non-validation episode {e}'
    d = R / 'prepared' / e
    return np.load(d / 'images.npy', mmap_mode='r'), np.load(d / 'state.npy')[:, :16], np.load(d / 'actions.npy')[:, :16]


def key_of(seed):
    return jax.random.fold_in(jax.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)


def recorded_events(a):
    c, ev = EventCounter(), []
    for i, x in enumerate(a):
        before = c.closed
        c.push(x)
        if before is not None and c.closed != before:
            ev.append((i, 'close' if c.closed else 'open'))
    return ev


def counter_state(a, t):
    c = EventCounter()
    for x in a[:t]:
        c.push(x)
    return [-1 if c.closed is None else int(c.closed), c.since, c.releases]


def rep(x, n):
    return np.repeat(x, n, 0)


D = dict(meta=[], s8=[], steps1=[], zero1=[], m128=[], rec=[], hist=[], counter0=[])
zero1_det, t_start, n_calls = [], time.time(), 0
for ei, e in enumerate(VAL):
    im, s, a = prepared(e)
    feats = episode_features(a, p.q['action_scale'], 'events')
    ev = recorded_events(a)
    events = [('grasp', [i for i, k in ev if k == 'close'][:2]), ('release', [i for i, k in ev if k == 'open'][:2])]
    for kind, idx in events:
        assert len(idx) == 2, (e, kind, ev)
        for b, r in enumerate(idx):
            for back in BACKS:
                t = r - back
                assert t >= 10 and t + 16 <= len(a)
                w = len(D['meta'])
                rgb = np.asarray(im[t])[None]
                st = np.concatenate([s[t], np.zeros(2)]).astype('<f4')[None]
                ph = feats[t][None]
                s8, st1 = [], []
                for j in range(args.seeds):
                    key = key_of(sample_seed(7000 + j, w))
                    first = p.predict(rgb, st, key, [OFFICIAL], ph)[0]
                    more = p.predict(rep(rgb, 7), rep(st, 7), jax.random.fold_in(key, 1), [OFFICIAL] * 7, rep(ph, 7))
                    s8.append(np.concatenate([first[None], more])[:, :, :16])
                    st1.append(p_one.predict(rgb, st, key, [OFFICIAL], ph)[0][:, :16])
                    n_calls += 3
                z = p_zero.predict(rgb, st, key_of(sample_seed(7000, w)), [OFFICIAL], ph)[0][:, :16]
                z2 = p_zero.predict(rgb, st, key_of(sample_seed(31337, w)), [OFFICIAL], ph)[0][:, :16]
                zero1_det.append(bool(z.tobytes() == z2.tobytes()))
                m128 = []
                for bb in range(args.mean_draws // args.mean_batch):
                    nb = args.mean_batch
                    m128.append(p.predict(rep(rgb, nb), rep(st, nb), key_of(sample_seed(5000 + bb, w)), [OFFICIAL] * nb, rep(ph, nb))[:, :, :16])
                    n_calls += 1
                n_calls += 2
                D['meta'].append([ei, 0 if kind == 'grasp' else 1, b + 1, back, t, r])
                D['s8'].append(np.stack(s8))
                D['steps1'].append(np.stack(st1))
                D['zero1'].append(z)
                D['m128'].append(np.concatenate(m128))
                D['rec'].append(a[t:t + 16])
                D['hist'].append(a[t - 10:t])
                D['counter0'].append(counter_state(a, t))
    print('EPISODE', e[8:14], 'windows', len(D['meta']), 'elapsed_s', round(time.time() - t_start, 1), 'zero1_det_all', all(zero1_det), flush=True)

out = pathlib.Path(args.out) if args.out else HERE / 'offline' / f'e5_dump_{args.run}__{args.checkpoint}.npz'
out.parent.mkdir(parents=True, exist_ok=True)
arrays = {k: np.asarray(v, dtype=np.int64 if k in ('meta', 'counter0') else np.float32) for k, v in D.items()}
np.savez_compressed(out, **arrays, zero1_det=np.array(zero1_det), episodes=np.array(VAL), run=args.run, checkpoint=args.checkpoint,
                    step=p.step, backs=np.array(BACKS), seeds=args.seeds, mean_draws=args.mean_draws)
def digest(f):
    with open(f, 'rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


manifest = dict(file=out.name, sha256=digest(out), bytes=out.stat().st_size, run=args.run, checkpoint=args.checkpoint, step=p.step,
                episodes=VAL, split='validation', test_split_opened=False, windows=len(D['meta']),
                elapsed_s=round(time.time() - t_start, 1), model_calls=n_calls, zero1_deterministic_all=all(zero1_det),
                inputs={str(f.relative_to(B)): digest(f) for f in [R / 'data_protocol.json', p.run / 'pi_normalization.npz', p.run / 'config.json']
                        + [R / 'prepared' / e / n for e in VAL for n in ('images.npy', 'state.npy', 'actions.npy')]},
                code={f.name: digest(f) for f in [HERE / 'e5_offline_dump.py', HERE / 'e5_sampling.py', HERE / 'e5_common.py',
                                                  B / 'pi05_v3_policy.py', B / 'pi05_v2_policy.py', B / 'pi05_v3_phase.py']})
out.with_suffix('.sha256.json').write_text(json.dumps(manifest, indent=2))
print('E5_DUMPED', out, json.dumps({k: manifest[k] for k in ('sha256', 'windows', 'elapsed_s', 'model_calls', 'zero1_deterministic_all')}), flush=True)
