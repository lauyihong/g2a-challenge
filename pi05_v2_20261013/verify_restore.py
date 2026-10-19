"""Check that a run's saved parameters reproduce the validation numbers computed inside training.

Same 112 windows, batches of 8 and sampling keys as comparison_pi05_v2.evaluate().
"""
import sys
import json
import numpy as np
from pi05_v2_policy import V2Predictor, R, jax
from comparison_metrics import metrics

run, which = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'best')
p = V2Predictor(run, which)
recorded = json.loads((p.run / f'{which}_metrics.json').read_text())
split = p.protocol['split']['validation']
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions']} for e in split}
ids = [(e, int(i)) for e in split for i in np.linspace(0, len(items[e]['state']) - 16, 16, dtype=int)]
pred, target, states = [], [], []
for offset in range(0, len(ids), 8):
    sub = ids[offset:offset + 8]
    images = np.stack([items[e]['images'][i] for e, i in sub])
    state = np.stack([items[e]['state'][i] for e, i in sub])
    pred.append(p.predict(images, state, jax.random.key(100 + offset)))
    target += [items[e]['actions'][i:i + 16] for e, i in sub]
    states += list(state)
result = metrics(np.concatenate(pred), np.asarray(target), np.asarray(states), p.norm)
keys = ['active_joint_rmse_rad', 'gripper_mae', 'normalized_active_mse']
diff = {k: abs(result[k] - recorded[k]) for k in keys}
out = dict(run=run, checkpoint=which, step=p.step, recomputed={k: result[k] for k in keys},
           in_training={k: recorded[k] for k in keys}, abs_diff=diff, passed=bool(max(diff.values()) < 1e-6))
print('RESTORE_CHECK', json.dumps(out), flush=True)
sys.exit(0 if out['passed'] else 1)
