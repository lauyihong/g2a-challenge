"""Freeze v007 scene files from official frame 0 of each demo (after the official reset settle).

A scene holds only the initial state and the task goals; rollouts never read later demo frames.
usage: python -I make_scenes.py DATA_DIR OUT_DIR
"""
import glob
import hashlib
import json
import os
import sys

import h5py

TRAIN = '01 02 03 08 41 09 38 51 12 11 20 18 28 47 53 30 25 07 49 43 35 19 37 17 48 42 06 13 52'.split()
VALIDATION = '21 23 32 33 40 44 46'.split()
TEST = '05 26 15 31 14 39 27 45'.split()


def split_of(eid):
    short = eid[-2:]
    return 'validation' if short in VALIDATION else 'test' if short in TEST else 'train'


def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    for f in sorted(glob.glob(os.path.join(data_dir, 'episode_*.hdf5'))):
        eid = os.path.basename(f)[8:14]
        if split_of(eid) == 'test':
            continue  # test split stays unread
        with h5py.File(f, 'r') as h:
            a = h['sim'].attrs
            scene = {'episode': eid, 'split': split_of(eid), 'source_file': os.path.basename(f),
                     'qpos0': h['observations/qpos'][0].tolist(), 'cmd0': h['leader/qpos'][0].tolist(),
                     'block_poses0': h['sim/block_poses'][0].tolist(),
                     'block_ids': json.loads(a['block_ids']) if isinstance(a['block_ids'], str) else list(a['block_ids']),
                     'target_mapping': json.loads(a['target_mapping']) if isinstance(a['target_mapping'], str) else a['target_mapping'],
                     'frames': int(h['sim/time'].shape[0])}
        text = json.dumps(scene, indent=1)
        with open(os.path.join(out_dir, eid + '.json'), 'w') as g:
            g.write(text)
        manifest[eid] = {'split': scene['split'], 'sha256': hashlib.sha256(text.encode()).hexdigest()}
    with open(os.path.join(out_dir, 'MANIFEST.json'), 'w') as g:
        json.dump(manifest, g, indent=1)
    print(len(manifest), 'scenes;', {s: sum(v['split'] == s for v in manifest.values()) for s in ('train', 'validation')})


if __name__ == '__main__':
    main(*sys.argv[1:])
