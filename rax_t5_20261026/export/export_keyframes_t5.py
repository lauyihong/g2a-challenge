"""Export key-frame JPEGs (+ the low-dim truth at those frames) of the T5 TRAIN demos (rax-t5-20261026, Aliyun CPU,
read only, development only).

Split guard: only stems in data_protocol_n30_t5.json (sha 6981e802) split['train'] are opened (validation and test are
never opened here; T5 has no test). Per episode: keyframes/<variant>/<stem>.npz with
  key_frames [K], jpeg_<cam> [K] object (the dataset JPEG bytes as stored = official T4/T5 observation orientation),
  qpos [K,16] observations/qpos, blocks [K,n,7] sim/block_poses (truth, used only to measure perception error),
  attrs_json (block ids, target mapping, events).
Key frames: 0, the last frame, and for every target the first frame of its phases approach / close / lift / transport /
place / release / push / settle / park, the 'released' event frame, and +15 frames after close / release.
usage: python export_keyframes_t5.py OUT_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

PROTO = Path('/nvme2/tower-challenge-data/t45/prepared30_t5/data_protocol_n30_t5.json')
PROTO_SHA = '6981e802d0cf446d46ac4a82fca320ab40624e1e666ec82167cf20050ec8e8ee'
ROOT = Path('/nvme2/tower-challenge-data/data/data')
CAMS = ('left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera')
VARIANTS = ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3')
PHASES = ('approach', 'close', 'lift', 'transport', 'place', 'release', 'push', 'settle', 'park')


def dec(v):
    if hasattr(v, 'tolist'):
        v = v.tolist()
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def main(out):
    out = Path(out)
    raw = PROTO.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PROTO_SHA
    proto = json.loads(raw)
    manifest = {}
    for v in VARIANTS:
        train = proto['tasks'][v]['split']['train']
        assert len(train) == 44 and len(proto['tasks'][v]['split']['test']) == 0
        d = out / 'keyframes' / v
        d.mkdir(parents=True, exist_ok=True)
        for e in train:
            assert e in train  # split guard: only train stems are ever opened
            with h5py.File(ROOT / v / f'{e}.hdf5', 'r') as f:
                attrs = {k: dec(f['sim'].attrs[k]) for k in ('block_ids', 'target_mapping', 'events_json', 'block_fixed_on_table')}
                T = f['observations/qpos'].shape[0]
                key = {0, T - 1}
                for t in attrs['target_mapping']:
                    seen = set()
                    for x in attrs['events_json']:
                        if x.get('block_id') != t['block_id']:
                            continue
                        if x.get('event') == 'phase' and x['phase'] in PHASES and x['phase'] not in seen:
                            seen.add(x['phase'])
                            fr = int(round(x['time'] * 30))
                            key.add(min(fr, T - 1))
                            if x['phase'] in ('close', 'release'):
                                key.add(min(fr + 15, T - 1))
                        if x.get('event') == 'released' and 'released' not in seen:
                            seen.add('released')
                            key.add(min(int(round(x['time'] * 30)), T - 1))
                key = np.array(sorted(key))
                arrs = dict(key_frames=key, qpos=f['observations/qpos'][:][key], blocks=f['sim/block_poses'][:][key],
                            attrs_json=np.array(json.dumps(attrs, default=str)))
                for c in CAMS:
                    ds = f[f'observations/images/{c}']
                    arrs[f'jpeg_{c}'] = np.array([bytes(ds[i]) for i in key], dtype=object)
            p = d / f'{e}.npz'
            np.savez(p, **arrs)
            manifest[f'{v}/{e}'] = hashlib.sha256(p.read_bytes()).hexdigest()
            print('OK', v, e, T, len(key), flush=True)
    (out / 'keyframes' / 'MANIFEST.json').write_text(json.dumps(dict(protocol_sha256=PROTO_SHA, split='train', files=manifest), indent=1))
    print('DONE', len(manifest))


if __name__ == '__main__':
    main(sys.argv[1])
