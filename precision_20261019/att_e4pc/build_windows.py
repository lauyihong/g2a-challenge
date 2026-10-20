"""Freeze the frame windows used by ATT-census (validation copy) and E4-PC (train split). CPU only, read-only on data.

Writes, next to this file:
  e4pc_windows_train.json (+ .sha256)  per train-split episode: event anchors and the approach/transport/place windows;
                                       E4-PC weights the pre-convergence windows (approach_k, transport_k).
  census_frames_val.json  (+ .sha256)  per validation episode: the same windows (diagnostics only) and a timeline
                                       of every 5th frame.
Only split['train'] / split['validation'] episodes are opened; the test guard is installed first.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pc_windows as W

W.install_test_guard()
TIMELINE_STRIDE = 5


def build(split_name, episodes):
    per, offsets = {}, {'grasp_minus_cmd_close': [], 'release_minus_cmd_open': []}
    for e in episodes:
        win, ev = W.episode_windows(e, episodes)
        per[e] = {'events': ev, 'windows': win}
        for k, blk in enumerate(ev['blocks']):
            if len(ev['cmd_close_frames']) > k and len(ev['cmd_open_frames']) > k:
                offsets['grasp_minus_cmd_close'].append(blk['f_grasp'] - ev['cmd_close_frames'][k])
                offsets['release_minus_cmd_open'].append(blk['f_release'] - ev['cmd_open_frames'][k])
    counts = {}
    for cls in W.WINDOWS:
        for k in (1, 2):
            n = [len(per[e]['windows'][f'{cls}_{k}']) for e in episodes]
            counts[f'{cls}_{k}'] = {'min': int(min(n)), 'max': int(max(n)), 'total': int(sum(n))}
    n_frames = sum(per[e]['events']['n_frames'] for e in episodes)
    pc = sum(len(per[e]['windows'][f'{c}_{k}']) for e in episodes for c in W.PRE_CONVERGENCE for k in (1, 2))
    summary = {
        'split': split_name, 'episodes': len(episodes), 'frames': int(n_frames),
        'window_frame_counts': counts,
        'pre_convergence_frames': int(pc), 'pre_convergence_frame_fraction': pc / n_frames,
        'block_order': sorted({tuple(b['block_id'] for b in per[e]['events']['blocks']) for e in episodes}),
        'offset_frames_sim_event_minus_command_event': {
            k: {'min': int(min(v)), 'median': float(np.median(v)), 'max': int(max(v))} for k, v in offsets.items()},
    }
    return per, summary


def main():
    common = {
        'definition': {cls: {'anchor': a, 'from_s': lo, 'to_s': hi} for cls, (a, lo, hi) in W.WINDOWS.items()},
        'anchors': "last 'grasp_center_verified' / 'released' event of the block in HDF5 sim.attrs events_json; "
                   'block k = k-th released block; frames = prepared 10 Hz frames with times.npy in the closed interval',
        'pre_convergence': list(W.PRE_CONVERGENCE), 'post_convergence': list(W.POST_CONVERGENCE),
        'protocol_sha256': W.sha256_file(W.R / 'data_protocol.json'),
        'code_sha256': {p: W.sha256_file(HERE / p) for p in ('pc_windows.py', 'build_windows.py')},
    }
    train, train_summary = build('train', W.TRAIN)
    sha_train = W.write_with_sha(HERE / 'e4pc_windows_train.json',
                                 {**common, 'summary': train_summary, 'episodes': train})
    val, val_summary = build('validation', W.VALIDATION)
    for e in W.VALIDATION:
        val[e]['timeline'] = list(range(0, val[e]['events']['n_frames'], TIMELINE_STRIDE))
    sha_val = W.write_with_sha(HERE / 'census_frames_val.json',
                               {**common, 'summary': val_summary, 'timeline_stride': TIMELINE_STRIDE,
                                'use': 'diagnostics only (attention census); never training', 'episodes': val})
    print('TRAIN', json.dumps(train_summary))
    print('VALIDATION', json.dumps(val_summary))
    print('SHA256', json.dumps({'e4pc_windows_train.json': sha_train, 'census_frames_val.json': sha_val}))
    print('GUARD', json.dumps(W.guard_status()))


if __name__ == '__main__':
    main()
