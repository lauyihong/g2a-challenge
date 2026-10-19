"""Offline evaluation of one pi0.5 checkpoint on recorded validation data (round 3, 2026-10-14).
Same as pi05_v2_20261013/eval_offline.py, through V3Predictor: runs trained with the phase counters get the
counters computed from the recorded commands before each frame (teacher-forced, as in training).
One GPU, no simulator, no test split.

A. dense448: 7 validation episodes x 64 windows, training prompt, batch 8, key 100+offset.
B. deployment-style single requests (official track prompt, adapter seed stream), one chunk every 16 frames:
   recorded inputs vs a proxy-like state (arm already at the commanded pose), adjacent-chunk consistency.
C. image reliance: keep the state, swap in another validation episode's images at the same frame.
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
from pi05_v3_phase import episode_features
from comparison_metrics import metrics
from tower_protocol import sample_seed

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--checkpoint', default='best')
args = ap.parse_args()
p = V3Predictor(args.run, args.checkpoint)
COUNTERS = p.phase_input != 'none'
TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
LO, HI = (np.asarray(TRACK[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
OFFICIAL = TRACK['variants'][0]['instruction']
J = slice(8, 15)
split = p.protocol['split']['validation']
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions']} for e in split}
phase = {e: episode_features(np.asarray(items[e]['actions']), p.q['action_scale'], p.phase_input) for e in split} if COUNTERS else {}
ph = lambda pairs: np.stack([phase[e][i] for e, i in pairs]) if COUNTERS else None
f = lambda x: np.asarray(x, dtype=float).round(6).tolist()

# ---- A. dense448
ids = [(e, int(i)) for e in split for i in np.linspace(0, len(items[e]['state']) - 16, 64, dtype=int)]
pred, target, states = [], [], []
for offset in range(0, len(ids), 8):
    sub = ids[offset:offset + 8]
    state = np.stack([items[e]['state'][i] for e, i in sub])
    pred.append(p.predict(np.stack([items[e]['images'][i] for e, i in sub]), state, jax.random.key(100 + offset), None, ph(sub)))
    target += [items[e]['actions'][i:i + 16] for e, i in sub]
    states += list(state)
pred, target = np.concatenate(pred), np.asarray(target)
dense = metrics(pred, target, np.asarray(states), p.norm)
tr = np.ptp(target[:, :, 15], axis=1) >= .020
grip = np.abs(pred[:, :, 15] - target[:, :, 15])
dense.update(windows=len(ids), transition_windows=int(tr.sum()), transition_gripper_mae_mm=float(grip[tr].mean() * 1000),
             other_gripper_mae_mm=float(grip[~tr].mean() * 1000), gripper_mae_mm=float(grip.mean() * 1000),
             active_joint_rmse_deg=float(np.rad2deg(dense['active_joint_rmse_rad'])))
print('DENSE448', json.dumps(dense), flush=True)


# ---- B and C: single requests exactly as the adapter issues them
def infer(rgb, state16, seed, e, t):
    key = jax.random.fold_in(jax.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
    state = np.concatenate([state16, np.zeros(2)]).astype('<f4')
    return np.clip(p.predict(np.asarray(rgb)[None], state[None], key, [OFFICIAL], ph([(e, t)]))[0][:, :16], LO, HI)


def pair(prev, new):
    d = prev[-1, J] - prev[0, J]
    jump = new[0, J] - prev[-1, J]
    return -float(jump @ d) / max(float(d @ d), 1e-12), float(d @ jump) / max(float(np.linalg.norm(d) * np.linalg.norm(jump)), 1e-12)


def proxy_like(s, a, t):  # the arm sits exactly where it was last commanded
    return np.r_[a[t, :8], a[max(t - 1, 0), 8:16]] if t else np.r_[a[t, :8], s[8:16]]


out = {v: dict(rows=[], off=[], err=[], chunks=[]) for v in ('recorded', 'proxy_like_state')}
swap_num = swap_den = 0.0
swap_change = []
for k, e in enumerate(split):
    im, s, a = items[e]['images'], np.asarray(items[e]['state'])[:, :16], np.asarray(items[e]['actions'])[:, :16]
    other = items[split[(k + 1) % len(split)]]
    prev = {v: None for v in out}
    for i, t in enumerate(range(0, len(s) - 16, 16)):
        seed = sample_seed(42, i)
        for v in out:
            ch = infer(im[t], s[t] if v == 'recorded' else proxy_like(s[t], a, t), seed, e, t)
            out[v]['chunks'].append(ch)
            out[v]['off'].append(ch[0, J] - s[t, J])
            out[v]['err'].append(ch[:, J] - a[t:t + 16, J])
            if prev[v] is not None:
                out[v]['rows'].append(pair(prev[v], ch))
            prev[v] = ch
        if t + 16 <= len(other['actions']):
            swapped = infer(other['images'][t], s[t], seed, e, t)
            own = out['recorded']['chunks'][-1]
            want = np.asarray(other['actions'])[t:t + 16, 8:15] - a[t:t + 16, J]
            got = swapped[:, J] - own[:, J]
            swap_num += float((got * want).sum())
            swap_den += float((want * want).sum())
            swap_change.append(float(np.sqrt((got ** 2).mean())))
result = {}
for v, d in out.items():
    u, c, off = np.array([r[0] for r in d['rows']]), np.array([r[1] for r in d['rows']]), np.array(d['off'])
    result[v] = dict(chunks=len(d['chunks']), boundaries=len(u), opposing_fraction=float((c < 0).mean()), median_progress_undone=float(np.median(u)),
                     mean_cosine=float(c.mean()), joint_rmse_vs_recorded_command_rad=float(np.sqrt(np.mean(np.square(d['err'])))),
                     first_target_minus_recorded_state_mean=f(off.mean(0)))
rec, prox = np.array(out['recorded']['chunks']), np.array(out['proxy_like_state']['chunks'])
sensitivity = dict(
    scope='output change when the state is replaced by "already at the commanded pose"; recorded images unchanged',
    first_target_change_rms_rad=float(np.sqrt(np.mean((prox[:, 0, J] - rec[:, 0, J]) ** 2))),
    whole_chunk_change_rms_rad=float(np.sqrt(np.mean((prox[:, :, J] - rec[:, :, J]) ** 2))),
    back_j4_first_target_shift_mean_rad=float((prox[:, 0, 11] - rec[:, 0, 11]).mean()),
    joint_rmse_increase_rad=result['proxy_like_state']['joint_rmse_vs_recorded_command_rad'] - result['recorded']['joint_rmse_vs_recorded_command_rad'])
image_reliance = dict(
    scope='state kept, images taken from the next validation episode at the same frame; 0 = output ignores the images, 1 = output moves fully to the other episode\'s recorded commands',
    samples=len(swap_change), projection_coefficient=swap_num / max(swap_den, 1e-12), output_change_rms_rad=float(np.mean(swap_change)),
    recorded_command_difference_rms_rad=float(np.sqrt(swap_den / max(len(swap_change) * 16 * 7, 1))))
(P / 'offline').mkdir(exist_ok=True)
summary = dict(run=args.run, checkpoint=args.checkpoint, step=p.step, state_mode=p.state_mode, phase_input=p.phase_input,
               scope='recorded validation data only; offline; not a closed-loop result', dense448=dense,
               deployment_style=result, state_sensitivity=sensitivity, image_reliance=image_reliance)
(P / 'offline' / f'{args.run}__{args.checkpoint}.json').write_text(json.dumps(summary, indent=2))
print('OFFLINE_COMPLETE', json.dumps({k: summary[k] for k in ('run', 'checkpoint', 'step')}), flush=True)
