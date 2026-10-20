"""Build the AUX-src approach-window labels (2026-10-19). CPU only, read-only on every input.

usage (training root, openpi venv):
  PYTHONDONTWRITEBYTECODE=1 comparison/vendor/openpi/.venv/bin/python -B evaluation/precision_20261019/aux/build_aux_labels.py

Reads data_protocol.json, then ONLY the 40 train + 7 validation episodes (HDF5 sim/* attributes and arrays, prepared
source_indices/times/state/actions); the test-split guard refuses any test path. Writes
  labels/aux_src_labels_v2.npz   arrays (one row per labelled frame; split = 'train' | 'validation')
  labels/aux_src_labels_v2.json  definition, nominal poses, normaliser, statistics, input sha256, output sha256
  labels/SHA256SUMS_v2           sha256 of both outputs
(v1 = same rows with the raw-SD normaliser; superseded, unused.)
Refuses to overwrite existing outputs. See aux_common.py for the label definition.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aux_common as AC  # noqa: E402

GUARD = AC.TestSplitGuard.install()
sys.path.insert(0, str(AC.B))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from pi05_v3_phase import episode_features, constants  # noqa: E402

E1_RUN = AC.R / 'runs' / 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'


def main():
    out_dir = AC.LABELS.parent
    out_dir.mkdir(exist_ok=True)
    assert not AC.LABELS.exists() and not AC.LABELS_META.exists(), 'labels already built; refusing to overwrite'
    p = AC.protocol()
    train, val, test = p['split']['train'], p['split']['validation'], set(p['split']['test'])
    episodes = train + val
    assert not test & set(episodes)
    items = {e: {k: np.load(AC.R / 'prepared' / e / f'{k}.npy') for k in ('state', 'actions', 'source_indices', 'times')}
             for e in episodes}
    q = AC.train_quantiles(items, train)
    e1q = dict(np.load(E1_RUN / 'pi_normalization.npz'))
    q_equal_e1 = all(np.array_equal(q[k], e1q[k]) for k in q) and set(q) == set(e1q)
    assert q_equal_e1, 'train-split quantiles differ from E1 pi_normalization.npz'

    rows = {k: [] for k in ('split', 'episode', 'frame', 'order', 'block_index', 't_rel', 'pose', 'state20', 'hdf5_row')}
    per_episode, inputs = {}, {}
    for e in episodes:
        split = 'train' if e in train else 'validation'
        path = AC.RAW / f'{e}.hdf5'
        inputs[f'hdf5/{e}.hdf5'] = AC.sha256(path)
        for k in ('state', 'actions', 'source_indices', 'times'):
            inputs[f'prepared/{e}/{k}.npy'] = AC.sha256(AC.R / 'prepared' / e / f'{k}.npy')
        it = items[e]
        si, tm = np.asarray(it['source_indices']), np.asarray(it['times'])
        n = len(it['state'])
        assert len(si) == n == len(tm) == len(it['actions'])
        feats = episode_features(np.asarray(it['actions']), q['action_scale'], 'events')
        st = np.clip((np.asarray(it['state']) - q['state_center']) / q['state_scale'], -1, 1).astype(np.float32)
        with h5py.File(path, 'r') as f:
            wins = AC.episode_windows(e, f, si, tm)
            poses = f['sim/block_poses'][:]
        per_episode[e] = {'split': split, 'frames': n,
                          'blocks': [{k: (w[k].tolist() if isinstance(w[k], np.ndarray) else w[k]) for k in
                                      ('order', 'block_index', 'block_id', 't_grasp', 'phases')} | {
                                      'first_frame': int(w['frames'][0]), 'last_frame': int(w['frames'][-1]),
                                      'n_frames': int(len(w['frames']))} for w in wins]}
        for w in wins:
            for i, r in zip(w['frames'], w['rows']):
                assert i < n - 15, 'labelled frame must be a training window start'
                pz = poses[r, w['block_index']]
                rows['split'].append(split)
                rows['episode'].append(e)
                rows['frame'].append(int(i))
                rows['order'].append(w['order'])
                rows['block_index'].append(w['block_index'])
                rows['t_rel'].append(float(tm[i] - w['t_grasp']))
                rows['pose'].append([pz[0], pz[1], pz[2], AC.yaw_deg(pz[3:7])])
                rows['state20'].append(np.concatenate([st[i], feats[i]]))
                rows['hdf5_row'].append(int(r))

    split = np.array(rows['split'])
    order = np.array(rows['order'], np.int64)
    pose = np.array(rows['pose'], np.float64)
    is_tr = split == 'train'
    nominal = {}
    label = np.zeros((len(split), 3))
    for o in (0, 1):
        m = is_tr & (order == o)
        ref = pose[m][0, 3]
        nyaw = float(ref + AC.wrap_deg(pose[m, 3] - ref).mean())
        nominal[o] = {'block_id': AC.BLOCK_ORDER[o], 'x_m': float(pose[m, 0].mean()), 'y_m': float(pose[m, 1].mean()),
                      'z_m': float(pose[m, 2].mean()), 'yaw_deg': nyaw, 'train_frames': int(m.sum())}
        a = order == o
        label[a, 0] = (pose[a, 0] - nominal[o]['x_m']) * 1000
        label[a, 1] = (pose[a, 1] - nominal[o]['y_m']) * 1000
        label[a, 2] = AC.wrap_deg(pose[a, 3] - nyaw)
    mean, raw_std = label[is_tr].mean(0), label[is_tr].std(0)
    std = np.maximum(raw_std, np.asarray(AC.NORM_STD_FLOOR))
    assert (std > 1e-6).all(), std
    label_norm = (label - mean) / std

    def stats(m):
        lab = label[m]
        # per (episode, block) the label is nearly constant over the approach window: report both frame and block-instance SDs
        keys = sorted(set(zip(np.array(rows['episode'])[m], order[m])))
        inst = np.array([lab[(np.array(rows['episode'])[m] == e) & (order[m] == o)].mean(0) for e, o in keys])
        within = np.array([lab[(np.array(rows['episode'])[m] == e) & (order[m] == o)].std(0) for e, o in keys])
        return {'frames': int(m.sum()), 'instances': len(keys), 'mean': lab.mean(0).tolist(), 'sd_frames': lab.std(0).tolist(),
                'sd_instances': inst.std(0).tolist(), 'mean_within_instance_sd': within.mean(0).tolist(),
                'min': lab.min(0).tolist(), 'max': lab.max(0).tolist()}
    statistics = {f'{s}_block{o}': stats((split == s) & (order == o)) for s in ('train', 'validation') for o in (0, 1)}
    statistics.update({f'{s}_pooled': stats(split == s) for s in ('train', 'validation')})

    arrays = dict(split=split, episode=np.array(rows['episode']), frame=np.array(rows['frame'], np.int64), order=order,
                  block_index=np.array(rows['block_index'], np.int64), t_rel=np.array(rows['t_rel']),
                  pose_world=pose, label_raw=label, label_norm=label_norm.astype(np.float32),
                  state20=np.array(rows['state20'], np.float32), hdf5_row=np.array(rows['hdf5_row'], np.int64),
                  norm_mean=mean, norm_std=std)
    np.savez(AC.LABELS, **arrays)
    meta = {
        'what': 'AUX-src approach-window source-block labels (training-time teacher labels; head not shipped)',
        'definition': AC.__doc__.split('Labels')[1].strip() if 'Labels' in AC.__doc__ else '',
        'window_s_relative_to_t_grasp': AC.WINDOW_S, 't_grasp': "sim events_json phase 'close' of the block "
                                                                  '(== first row with task_phase close and active_block == block)',
        'label_names': AC.LABEL_NAMES, 'frame': 'world (environment_world_meters), fixed axes; yaw about world z',
        'block_order': AC.BLOCK_ORDER, 'nominal_from': 'mean of the train-split labelled frames per block order',
        'nominal': nominal, 'normaliser': {'mean': mean.tolist(), 'std': std.tolist(), 'raw_train_std': raw_std.tolist(), 'std_floor': AC.NORM_STD_FLOOR,
                       'from': 'train split labelled frames; std = max(raw std, floor)'},
        'state20': '18 clipped normalized state values (train-split q) + 2 events features (pi05_v3_phase, mode events) = model state input',
        'phase_constants': constants(), 'q_equal_e1_pi_normalization': q_equal_e1,
        'splits_used': {'train': train, 'validation': val}, 'test_split_opened': False,
        'test_guard_checks': GUARD.checked, 'statistics': statistics, 'episodes': per_episode,
        'protocol_sha256': AC.sha256(AC.R / 'data_protocol.json'), 'inputs_sha256': inputs,
        'code_sha256': {n: AC.sha256(HERE / n) for n in ('build_aux_labels.py', 'aux_common.py')},
        'outputs': {AC.LABELS.name: AC.sha256(AC.LABELS)},
    }
    AC.LABELS_META.write_text(json.dumps(meta, indent=1, default=AC.json_default))
    AC.write_manifest(out_dir, [AC.LABELS.name, AC.LABELS_META.name], AC.LABELS_MANIFEST)
    print('AUX_LABELS_BUILT', json.dumps({'rows': len(split), 'train': int(is_tr.sum()), 'validation': int((~is_tr).sum()),
                                          'norm_mean': mean.tolist(), 'norm_std': std.tolist(), 'guard_checks': GUARD.checked}), flush=True)
    for k, v in statistics.items():
        print('STATS', k, json.dumps({kk: (np.round(vv, 3).tolist() if isinstance(vv, list) else vv) for kk, vv in v.items()}), flush=True)


if __name__ == '__main__':
    main()
