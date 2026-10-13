"""Verify release files and prepare a small, episode-separated training batch."""
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/nvme4/tower-challenge-training')
CAMERAS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']

def main():
    meta = json.loads((ROOT / 'first_batch.json').read_text())
    manifest = {r['path']: r for r in map(json.loads, (ROOT / 'data/MANIFEST.jsonl').read_text().splitlines())}
    out = ROOT / 'prepared'
    out.mkdir(exist_ok=True)
    report = {'revision': meta['revision'], 'camera_order': CAMERAS, 'image_size': 128,
              'state_layout': 'observations/qpos + observations/lifter/position_mm',
              'action_layout': 'leader/qpos + lifter/action_mm', 'episodes': []}
    for number, rel in enumerate(meta['episodes']):
        path = ROOT / 'data' / rel
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        assert h.hexdigest() == manifest[rel]['sha256'], f'Checksum mismatch: {rel}'
        with h5py.File(path) as f:
            times = f['sim/time'][:]
            dt = np.diff(times)
            assert np.all(dt > 0), 'Non-monotonic time'
            state = np.concatenate([f['observations/qpos'][:], f['observations/lifter/position_mm'][:]], axis=1)
            action = np.concatenate([f['leader/qpos'][:], f['lifter/action_mm'][:]], axis=1)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            assert f['observations/lifter/valid'][:].all(), 'Invalid lifter observation'
            valid = f['sim/action_valid'][:]
            assert not valid[-1]
            grid = np.arange(times[0], times[np.where(valid)[0][-1]] + 1e-8, .1)
            right = np.minimum(np.searchsorted(times, grid), len(times)-1)
            left = np.maximum(right-1, 0)
            ids = np.where(abs(times[right]-grid) < abs(times[left]-grid), right, left)
            ids = ids[valid[ids]]
            assert len(np.unique(ids)) == len(ids)
            assert np.max(abs(np.diff(times[ids]) - .1)) < .04
            images = []
            original_sizes = {}
            previews = {}
            picked = {0, len(times)//2, len(times)-1}
            selected = set(ids.tolist())
            decoded = {}
            for camera in CAMERAS:
                cached = {}
                for index, blob in enumerate(f['observations/images/'+camera]):
                    raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()  # Decode every frame, not only training frames.
                        rgb = im.convert('RGB')
                        original_sizes[camera] = list(rgb.size)
                        if index in selected:
                            cached[index] = np.asarray(rgb.resize((128,128), Image.Resampling.BILINEAR))
                        if index in picked:
                            previews[index, camera] = rgb.resize((320,240))
                decoded[camera] = cached
            for index in ids:
                images.append(np.stack([decoded[c][int(index)] for c in CAMERAS]))
            sheet = Image.new('RGB', (1280, 3*270), 'white')
            draw = ImageDraw.Draw(sheet)
            for row, index in enumerate(sorted(picked)):
                for col, camera in enumerate(CAMERAS):
                    sheet.paste(previews[index,camera], (col*320,row*270+30))
                    draw.text((col*320+5,row*270+5), f'{camera} frame {index}', fill='black')
            sheet.save(out / f'episode_{number+1}_preview.jpg')
            split = 'train' if number < 2 else 'validation'
            np.savez_compressed(out/f'episode_{number+1}.npz', images=np.stack(images),
                                state=state[ids].astype('float32'), actions=action[ids].astype('float32'),
                                times=times[ids], source_indices=ids)
            entry = {'file': rel, 'sha256_verified': True, 'frames': len(times), 'frames_10hz': len(ids),
                     'duration_seconds': float(times[-1]-times[0]), 'median_dt': float(np.median(dt)),
                     'split': split, 'original_image_sizes': original_sizes,
                     'all_jpegs_decoded': True, 'action_min': action.min(0).tolist(),
                     'action_max': action.max(0).tolist(), 'terminal_success': bool(f['sim/success'][-1])}
            report['episodes'].append(entry)
            print(json.dumps(entry), flush=True)
    (out/'audit.json').write_text(json.dumps(report, indent=2))
    print('AUDIT_AND_PREPARATION_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
