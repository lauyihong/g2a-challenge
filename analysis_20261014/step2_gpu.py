"""Step-2 analyses with the model, offline on recorded validation data (one GPU, no training, no simulator). 2026-10-14.

A. Does run A use the left-arm "clock"? Same images and back-arm state, different left-arm state:
   recorded | frozen at the values seen in the local simulator | training centre (in range, no clock) |
   clock only (left joint 1 moving, other left joints fixed at t=0) | whole left arm shifted +5 s | shifted -5 s.
   Same sampling key for every condition of a window, so differences come from the input only.
B. Sampling spread: 16 sampling seeds on the same recorded input, around releases and hovers.
Diagnostic only: the left-arm substitutions are analysis conditions, not a policy change.
"""
import sys
import json
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
import numpy as np
from pi05_v2_policy import V2Predictor, R, jax

OUT = B / 'evaluation/analysis_20261014'
TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
PROMPT = TRACK['variants'][0]['instruction']
p = V2Predictor('pi05v2_A_long_s42_20261013', 'final')
split = p.protocol['split']['validation']
local = np.load(B / 'evaluation/pi05_v2_20261013/closed_loop/pi05v2_A_long_s42_20261013__final/calibrated/000046/trajectory.npz')['state'][100, :8]
centre = p.q['state_center'][:8]
OPEN = .06


def predict(rgb, state, key):
    return p.predict(np.asarray(rgb)[None], np.asarray(state, dtype=np.float32)[None], jax.random.key(key), [PROMPT])[0]


def crossing(g, closing):
    """First step where the gripper command crosses 60 mm (closing: from above to below)."""
    hit = g < OPEN if closing else g > OPEN
    idx = np.flatnonzero(hit)
    return int(idx[0]) if len(idx) else None


def still_steps(chunk):
    d = np.abs(np.diff(chunk[:, 8:15], axis=0)).max(1)
    return int(np.argmax(d > .002)) if (d > .002).any() else 15


conditions = ['recorded', 'local_frozen', 'training_centre', 'clock_only', 'shift_plus_5s', 'shift_minus_5s']
stats = {c: dict(err=[], release=[], close=[], hover_still=[]) for c in conditions}
spread_release, spread_end = [], []
for e in split:
    im = np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r')
    s = np.load(R / 'prepared' / e / 'state.npy')
    a = np.load(R / 'prepared' / e / 'actions.npy')
    n = min(len(s), len(a)) - 16
    for t in range(60, n - 50, 4):
        gt = a[t:t + 16]
        gt_open = s[t, 15] < OPEN and (gt[:, 15] > OPEN).any()            # release inside this chunk
        gt_close = s[t, 15] > OPEN and (gt[:, 15] < OPEN).any()           # close inside this chunk
        gt_hover = s[t, 15] < OPEN and still_steps(gt) >= 8               # arm holds still while carrying, for >=8 steps
        left = dict(recorded=s[t, :8], local_frozen=local, training_centre=centre,
                    clock_only=np.r_[s[t, 0], s[0, 1:8]], shift_plus_5s=s[t + 50, :8], shift_minus_5s=s[t - 50, :8])
        for c in conditions:
            st = s[t].copy()
            st[:8] = left[c]
            pr = predict(im[t], st, 1000 + t)
            stats[c]['err'].append(float(np.sqrt(((pr[:, 8:15] - gt[:, 8:15]) ** 2).mean())))
            if gt_open:
                k = crossing(pr[:, 15], False)
                stats[c]['release'].append((k if k is not None else 16) - crossing(gt[:, 15], False))
            if gt_close:
                k = crossing(pr[:, 15], True)
                stats[c]['close'].append((k if k is not None else 16) - crossing(gt[:, 15], True))
            if gt_hover:
                stats[c]['hover_still'].append(still_steps(pr))
        if gt_open or gt_hover:
            outs = np.stack([predict(im[t], s[t], 5000 + j) for j in range(16)])
            if gt_open:
                ks = [crossing(o[:, 15], False) for o in outs]
                spread_release.append(float(np.std([k if k is not None else 16 for k in ks])))
            spread_end.append(float(np.sqrt((outs[:, -1, 8:15].std(0) ** 2).sum())))
    print('EPISODE', e[8:14], flush=True)
summary = {c: dict(joint_rmse_rad=round(float(np.mean(v['err'])), 5),
                   release_step_error_mean=round(float(np.mean(v['release'])), 2) if v['release'] else None,
                   release_windows=len(v['release']),
                   close_step_error_mean=round(float(np.mean(v['close'])), 2) if v['close'] else None,
                   close_windows=len(v['close']),
                   hover_still_steps_mean=round(float(np.mean(v['hover_still'])), 2) if v['hover_still'] else None,
                   hover_windows=len(v['hover_still'])) for c, v in stats.items()}
out = dict(scope='run A final (15000 steps), 7 validation demonstrations, windows every 4 frames from 6 s to the end minus 5 s, official prompt; '
                 'step errors are predicted minus recorded command steps (negative = earlier than the demonstration, 16 = never within the chunk); '
                 'hover_still_steps = how many of the first 15 predicted steps keep the back arm still (recorded demonstration >= 8 in these windows)',
           left_arm_conditions=summary,
           sampling_spread=dict(release_step_std_over_16_seeds=round(float(np.mean(spread_release)), 2) if spread_release else None,
                                release_windows=len(spread_release),
                                chunk_end_joint_spread_rad=round(float(np.mean(spread_end)), 4), windows=len(spread_end)))
OUT.mkdir(exist_ok=True)
(OUT / 'step2_gpu.json').write_text(json.dumps(out, indent=2))
print('STEP2_GPU', json.dumps(out, indent=1), flush=True)
