"""Where do placed blocks end up relative to the target centre? Demonstrations vs expert replay vs policy rollouts.

CPU only, offline analysis. Target centre = mean XY of the three fixed destination blocks (the definition
used by Env.status). Signed errors are world-frame XY in mm. Not a policy evaluation by itself.
"""
import json
import pathlib
import multiprocessing
import numpy as np
import h5py
import envs

B, P = envs.B, pathlib.Path(__file__).resolve().parent
C = B / 'comparison'
split = json.loads((C / 'data_protocol.json').read_text())['split']
f = lambda x: np.asarray(x, dtype=float).round(1).tolist()


def stats(vectors):
    v = np.asarray(vectors, dtype=float).reshape(-1, 2)
    n = np.linalg.norm(v, axis=1)
    return dict(n=len(v), mean_signed_xy_mm=f(v.mean(0)), std_xy_mm=f(v.std(0)), norm_median_mm=float(np.median(n)), norm_p90_mm=float(np.percentile(n, 90)),
                norm_max_mm=float(n.max()), within_15mm_fraction=float((n < 15).mean()), mean_vector_norm_mm=float(np.linalg.norm(v.mean(0))))


def demo_final(ep):
    with h5py.File(next((B / 'data/data/task3-2_vertical_stacking_2').glob(ep + '.hdf5'))) as h:
        b = h['sim/block_poses'][:]
    target = b[0, 3:6, :2].mean(0)
    return ((b[-1, 6:, :2] - target) * 1000).tolist()  # [block6, block7]


def expert_final(ep):
    a = np.load(C / 'prepared' / ep / 'actions.npy')[:, :16].astype(float)
    with h5py.File(next((B / 'data/data/task3-2_vertical_stacking_2').glob(ep + '.hdf5'))) as h:
        q0, blocks = h['observations/qpos'][0], h['sim/block_poses'][0]
    e = envs.make('calibrated', render=False)
    e.reset(q0, blocks)
    commands = a[:len(a) - 1]
    for x in np.concatenate([commands, np.repeat(commands[-1:], 30, axis=0)]):
        e.step(x, .1)
    out = ((e.blocks()[6:, :2] - np.asarray(blocks)[3:6, :2].mean(0)) * 1000).tolist()
    e.close()
    return out


if __name__ == '__main__':
    demos = [demo_final(ep) for ep in split['train'] + split['validation']]
    with multiprocessing.Pool(7) as pool:
        expert = pool.map(expert_final, split['validation'])
    out = dict(scope='final XY position of the two moved blocks relative to the target centre; world frame, mm',
               demonstrations_recorded=dict(episodes=len(demos), both_blocks=stats(demos), block6_moved_second=stats([d[0] for d in demos]), block7_moved_first=stats([d[1] for d in demos])),
               expert_replay_calibrated=dict(episodes=len(expert), both_blocks=stats(expert), block6_moved_second=stats([d[0] for d in expert]), block7_moved_first=stats([d[1] for d in expert])))
    study = json.loads((P / 'seed_study.json').read_text())['groups']
    for name in ('final_chunk16', 'best_chunk16'):
        on, first, second, other = [], [], [], []
        for r in study[name]['rows']:
            ck = name.split('_')[0]
            folder = (P / 'closed_loop' / f'pi05v2_A_long_s42_20261013__{ck}' / 'calibrated' / r['scene']) if r['seed'] == 42 else \
                     (P / 'closed_loop_seeds' / f'pi05v2_A_long_s42_20261013__{ck}' / 'c16' / f"s{r['seed']}" / r['scene'])
            b = np.load(folder / 'trajectory.npz')['block_poses']
            err = (b[-1, 6:, :2] - b[0, 3:6, :2].mean(0)) * 1000
            for k, bucket in ((1, first), (0, second)):
                if np.linalg.norm(err[k]) < 30:
                    bucket.append(err[k]); on.append(err[k])
                else:
                    other.append(dict(seed=r['seed'], scene=r['scene'], block=6 + k, xy_error_mm=f(err[k]), dz_mm=round(float((b[-1, 6 + k, 2] - b[0, 6 + k, 2]) * 1000), 1)))
        out[f'policy_A_{name}'] = dict(rollouts=len(study[name]['rows']), blocks_on_stack=stats(on), block7_moved_first=stats(first) if first else None,
                                       block6_moved_second=stats(second) if second else None, blocks_not_on_stack=len(other), examples_not_on_stack=other[:12])
    (P / 'placement_analysis.json').write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        if k != 'scope':
            print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != 'examples_not_on_stack'}))
    print('not_on_stack_examples', json.dumps(out['policy_A_final_chunk16']['examples_not_on_stack']))
