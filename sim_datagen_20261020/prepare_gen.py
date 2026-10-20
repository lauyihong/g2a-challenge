"""D1 generated episodes (v007_gen.py HDF5, AutoDL) -> prepared arrays for training on Aliyun.

Per episode folder <out>/<scene>/ (same names/dtypes as comparison/prepared, plus image_frames.npy):
  state.npy    float32 [T,18]  measured q10 (16) + lifter 0,0          (demo: observations/qpos + lifter position)
  actions.npy  float32 [T,18]  teacher label10 (16) + lifter 0,0       (demo: leader/qpos + lifter action)
  images.npy   uint8 [K,3,224,224,3] only the imaged frames (5 Hz), cameras in prepare_mt.CAMERAS order, decoded and
               resized exactly like prepare_mt.write_arrays (PIL RGB, 224x224 BILINEAR)
  image_frames.npy int32 [K]   10 Hz frame index of each image row (training windows may start only here)
  phase.npy    int16 [T] template phase of the frame (gate frames take the frozen frame's phase; tail = 13); diagnostics
  times.npy    float64 [T]  0.1*t ;  source_indices.npy int64 [T] arange
Checks: label/executed equal when DART is off; gripper channel bimodal (0.1 / closed ~0.0437); state clip rate against
E1's pi_normalization.npz (reported, the trainer clips to [-1,1]); every image row decodes to 640x480.

usage (Aliyun, any venv with h5py+PIL+numpy):  python -I prepare_gen.py --src DIR_OF_HDF5 --out comparison/prepared_d1_v1
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']
E1_NORM = Path('/nvme4/tower-challenge-training/comparison/runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015/pi_normalization.npz')
E1_NORM_SHA256 = 'b7af3aff33a157b47d04c9de7ec959e8a1b7b8ce4ec31a2670ee8c0c3a3dd3a3'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    assert sha(E1_NORM) == E1_NORM_SHA256
    q = dict(np.load(E1_NORM))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for p in sorted(Path(args.src).glob('tr_*.hdf5')):  # D1 teacher episodes or DAgger-labelled student rollouts
        with h5py.File(p, 'r') as f:
            q10 = f['q10'][:].astype(np.float64)
            exe = f['exec10'][:].astype(np.float64)
            prov = json.loads(f.attrs['provenance_json'])
            scene = json.loads(f.attrs['scene_json'])
            T = len(q10)
            dagger = 'chunks' in f
            if dagger:   # student rollout + teacher label chunks (dagger_label.py): actions.npy = EXECUTED student commands
                lab = exe  # (the event counters are computed from what was executed); chunk labels go to chunks.npy
                frames = f['chunk_frames10'][:]
                chunks = f['chunks'][:].astype(np.float64)
                phase10 = np.full(T, -1, np.int16)
                assert len(chunks) == len(frames) and chunks.shape[1:] == (16, 16)
                g = chunks[..., 15]
            else:
                lab = f['label10'][:].astype(np.float64)
                frames = f['image_frames10'][:]
                phase10 = f['phase10'][:]
                if prov.get('dart_sigma', 0) == 0:
                    assert np.array_equal(lab, exe), p.name
                g = lab[:, 15]
                assert np.array_equal(lab[:, :8], np.repeat(lab[:1, :8], T, 0)), 'left arm must be constant'
            # v007_gen replay captured once more at the step where the replay ran out (frame == T): drop such rows
            rows_img = np.flatnonzero(frames < T)
            assert len(rows_img) >= len(frames) - 1, (p.name, frames[-3:], T)
            frames = frames[rows_img]
            if dagger:
                chunks = chunks[rows_img]
            assert len(lab) == T == len(exe) and frames.max() < T and np.all(np.diff(frames) > 0)
            assert np.all((np.abs(g - 0.1) < 1e-6) | (g < 0.1)) and g.min() > 0.0430, 'gripper label out of demo range'
            d = out / p.stem
            d.mkdir()
            images = np.lib.format.open_memmap(d / 'images.npy', mode='w+', dtype='uint8', shape=(len(frames), 3, 224, 224, 3))
            for c, cam in enumerate(CAMERAS):
                ds = f[f'images/{cam}']
                for j, src_j in enumerate(rows_img):
                    with Image.open(io.BytesIO(ds[src_j].tobytes())) as im:
                        assert im.size == (640, 480), im.size
                        images[j, c] = np.asarray(im.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR))
            images.flush()
            del images
        state = np.concatenate([q10, np.zeros((T, 2))], 1).astype(np.float32)
        actions = np.concatenate([lab, np.zeros((T, 2))], 1).astype(np.float32)
        np.save(d / 'state.npy', state)
        np.save(d / 'actions.npy', actions)
        np.save(d / 'image_frames.npy', frames.astype(np.int32))
        if dagger:
            np.save(d / 'chunks.npy', np.concatenate([chunks, np.zeros(chunks.shape[:2] + (2,))], 2).astype(np.float32))
        np.save(d / 'times.npy', np.arange(T) * 0.1)
        np.save(d / 'source_indices.npy', np.arange(T, dtype=np.int64))
        np.save(d / 'phase.npy', phase10.astype(np.int16))  # diagnostics only
        z = (state - q['state_center']) / q['state_scale']
        rows[p.stem] = dict(T=T, images=int(len(frames)), case=scene['gen']['case'], dagger=dagger,
                            state_clip_frac=float((np.abs(z[:, 8:16]) > 1).any(1).mean()),
                            state_clip_max_abs=float(np.abs(z[:, 8:16]).max()),
                            action_clip_frac=float((np.abs((actions - q['action_center']) / q['action_scale'])[:, 8:16] > 1).any(1).mean()),
                            hdf5_sha256=sha(p))
        print('PREPARED', p.stem, rows[p.stem]['T'], rows[p.stem]['images'], round(rows[p.stem]['state_clip_frac'], 4), flush=True)
    summary = dict(episodes=len(rows), frames=sum(r['T'] for r in rows.values()), images=sum(r['images'] for r in rows.values()),
                   state_clip_frac_mean=float(np.mean([r['state_clip_frac'] for r in rows.values()])) if rows else None,
                   e1_norm_sha256=E1_NORM_SHA256, rows=rows)
    (out / 'prepare_summary.json').write_text(json.dumps(summary, indent=1))
    lines = [f'{sha(x)}  {x.relative_to(out).as_posix()}' for x in sorted(out.rglob('*.npy'))]
    (out / 'MANIFEST.sha256').write_text('\n'.join(lines) + '\n')
    print('PREPARE_DONE', json.dumps({k: v for k, v in summary.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
