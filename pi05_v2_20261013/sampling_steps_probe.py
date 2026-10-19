"""Does the number of flow-sampling steps change run A's predictions? Offline, one GPU, recorded validation data.

Same 448 windows, training prompt and keys as eval_offline.py part A; only num_steps differs (10 is what
training-time validation, the adapter and every closed-loop run use). Inference-only question; no training.
"""
import sys
import json
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(B))
import numpy as np
from pi05_v2_policy import V2Predictor, R, jax, nnx
from comparison_metrics import metrics

p = V2Predictor(sys.argv[1], sys.argv[2])
graph = p.graph


def sampler(steps):
    @jax.jit
    def sample(params, rng, observation):
        model = nnx.merge(graph, params)
        model.eval()
        return model.sample_actions(rng, observation, num_steps=steps)
    return sample


split = p.protocol['split']['validation']
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions']} for e in split}
ids = [(e, int(i)) for e in split for i in np.linspace(0, len(items[e]['state']) - 16, 64, dtype=int)]
target = np.asarray([items[e]['actions'][i:i + 16] for e, i in ids])
states = np.asarray([items[e]['state'][i] for e, i in ids])
closed = target[:, 0, 15] < .06  # windows that start with the gripper commanded closed (holding or about to hold)
pred, out = {}, {}
for steps in (10, 20, 50):
    fn, chunks = sampler(steps), []
    for offset in range(0, len(ids), 8):
        sub = ids[offset:offset + 8]
        ob = p.observation(np.stack([items[e]['images'][i] for e, i in sub]), np.stack([items[e]['state'][i] for e, i in sub]))
        raw = np.asarray(fn(p.params, jax.random.key(100 + offset), jax.device_put(ob)))[:, :, :18] * p.q['action_scale'] + p.q['action_center']
        raw[:, :, ~p.norm['active']] = p.norm['action_mean'][~p.norm['active']]
        chunks.append(raw)
    pred[steps] = np.concatenate(chunks)
    m = metrics(pred[steps], target, states, p.norm)
    err = pred[steps][:, :, 8:15] - target[:, :, 8:15]
    out[str(steps)] = dict(normalized_active_mse=m['normalized_active_mse'], joint_rmse_deg=float(np.rad2deg(m['active_joint_rmse_rad'])),
                           gripper_mae_mm=m['gripper_mae'] * 1000, mean_signed_joint_error_rad=np.round(err.mean((0, 1)), 5).tolist(),
                           closed_gripper_windows_joint_rmse_deg=float(np.rad2deg(np.sqrt((err[closed] ** 2).mean()))),
                           closed_gripper_windows_mean_signed_error_rad=np.round(err[closed].mean((0, 1)), 5).tolist())
for steps in (20, 50):
    d = pred[steps][:, :, 8:15] - pred[10][:, :, 8:15]
    out[f'{steps}_minus_10'] = dict(rms_rad=float(np.sqrt((d ** 2).mean())), max_abs_rad=float(np.abs(d).max()), mean_signed_rad=np.round(d.mean((0, 1)), 6).tolist())
result = dict(run=sys.argv[1], checkpoint=sys.argv[2], windows=len(ids), closed_gripper_windows=int(closed.sum()), results=out)
(P / f'sampling_steps_{sys.argv[1]}__{sys.argv[2]}.json').write_text(json.dumps(result, indent=2))
print('SAMPLING_STEPS', json.dumps(result))
