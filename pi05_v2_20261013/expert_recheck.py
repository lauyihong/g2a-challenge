"""Expert positive control in both environments: replay the recorded 10 Hz commands of the validation demonstrations.

CPU only. NOT a policy evaluation: it reads whole demonstrations by design to answer one question,
whether an environment can reproduce the demonstrated task at all. No environment parameter is changed.
"""
import json
import pathlib
import multiprocessing
import numpy as np
import h5py
import envs

B, P = envs.B, pathlib.Path(__file__).resolve().parent
C = B / 'comparison'


def replay(job):
    kind, ep = job
    s = np.load(C / 'prepared' / ep / 'state.npy')[:, :16].astype(float)
    a = np.load(C / 'prepared' / ep / 'actions.npy')[:, :16].astype(float)
    with h5py.File(next((B / 'data/data/task3-2_vertical_stacking_2').glob(ep + '.hdf5'))) as h:
        q0, blocks = h['observations/qpos'][0], h['sim/block_poses'][0]
    e = envs.make(kind, render=False)
    e.reset(q0, blocks)
    b0 = e.blocks().copy()
    held, held_max, stable, success, first_grasp, placed_max, maxlift, err = np.zeros(2, int), np.zeros(2, int), 0, False, None, 0, np.zeros(2), []
    commands = a[:len(a) - 1]
    for i, x in enumerate(np.concatenate([commands, np.repeat(commands[-1:], 30, axis=0)])):  # hold 3 s at the end
        q = e.step(x, .1)
        st = e.status()
        lift = e.blocks()[6:, 2] - b0[6:, 2]
        maxlift = np.maximum(maxlift, lift)
        if i < len(commands) - 1:
            err.append(q[8:15] - s[i + 1, 8:15])
        bilateral = np.array([{'back_gripper_link1', 'back_gripper_link2'} <= set(c) for c in st['finger_contacts']])
        held = np.where(bilateral & (lift > .02), held + 1, 0)
        held_max = np.maximum(held_max, held)
        if (held >= 5).any() and first_grasp is None:
            first_grasp = (i + 1) / 10
        placed_max = max(placed_max, st['placed_near_target'])
        stable = stable + 1 if st['success_candidate'] and not any(st['finger_contacts']) else 0
        success = success or stable >= 10
    final = e.status()
    e.close()
    err = np.array(err)
    return dict(environment=kind, episode=ep, task_success=bool(success), grasp_pass=bool((held_max >= 5).any()),
                first_valid_grasp_s=first_grasp, max_held_lift_s=(held_max / 10).tolist(), max_lift_mm=(maxlift * 1000).round(1).tolist(),
                placed_near_target_final=final['placed_near_target'], placed_near_target_max=placed_max, fallen=final['fallen'],
                back_state_minus_recorded_rmse_rad=float(np.sqrt((err ** 2).mean())), back_j4_state_minus_recorded_mean_rad=float(err[:, 3].mean()))


if __name__ == '__main__':
    episodes = json.loads((C / 'data_protocol.json').read_text())['split']['validation']
    with multiprocessing.Pool(7) as pool:
        rows = pool.map(replay, [(k, ep) for k in ('frozen', 'calibrated') for ep in episodes])
    envs.check_sources('calibrated')
    summary = {k: dict(episodes=len(episodes), task_success=sum(r['task_success'] for r in rows if r['environment'] == k),
                       grasp_pass=sum(r['grasp_pass'] for r in rows if r['environment'] == k),
                       mean_back_state_rmse_rad=float(np.mean([r['back_state_minus_recorded_rmse_rad'] for r in rows if r['environment'] == k])))
               for k in ('frozen', 'calibrated')}
    summary['calibrated']['qualified'] = summary['calibrated']['task_success'] >= 6  # gate fixed in the approved plan
    (P / 'expert_recheck.json').write_text(json.dumps(dict(
        scope='expert command replay, 7 validation demonstrations, 10 Hz, 3 s final hold; positive control, not a policy result',
        gate='calibrated environment counts as qualified if at least 6 of 7 replays complete the stack; no parameter is tuned either way',
        environment_files=dict(frozen=envs.FROZEN_FILES, calibrated=envs.CALIBRATED_FILES), summary=summary, episodes=rows), indent=2))
    print('EXPERT_RECHECK', json.dumps(summary), flush=True)
