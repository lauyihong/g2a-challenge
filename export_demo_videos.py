"""Export two original public demonstrations as phone-compatible, real-time MP4s.

CPU only. Downloads the first Task3-3 demonstration, checks the pinned manifest,
and preserves the complete recorded timeline. Does not export model rollouts.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download

ROOT = Path('/nvme4/tower-challenge-training')
OUT = ROOT / 'demo_videos'
FPS = 15
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']
FONT_PATH = '/usr/share/fonts/dejavu/DejaVuSans.ttf'


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def encoder(path, width, height):
    return subprocess.Popen([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
        '-r', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
        '-preset', 'fast', '-crf', '23', '-threads', '2',
        '-pix_fmt', 'yuv420p', '-profile:v', 'main', '-movflags', '+faststart',
        '-n', str(path),
    ], stdin=subprocess.PIPE)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export(record, revision):
    task = record['task'].split('_')[0]
    source = Path(hf_hub_download(
        'tower-benchmark/TOWER-SimData', record['path'], repo_type='dataset',
        revision=revision, local_dir=ROOT / 'data'))
    assert digest(source) == record['sha256'], 'Source manifest mismatch'
    episode = source.stem
    main_path = OUT / f'{task}_demo_main.mp4'
    quad_path = OUT / f'{task}_demo_four_views.mp4'
    print('SOURCE_READY', task, source.stat().st_size, flush=True)
    with h5py.File(source, 'r') as data:
        times = data['sim/time'][:].astype(float)
        relative = times - times[0]
        assert np.all(np.diff(relative) > 0)
        duration = float(relative[-1])
        # Nearest-time resampling at 15fps; wall-clock playback remains 1x.
        timeline = np.arange(int(np.ceil(duration * FPS)) + 1) / FPS
        upper = np.searchsorted(relative, timeline).clip(0, len(relative) - 1)
        lower = np.maximum(upper - 1, 0)
        indices = np.where(abs(relative[upper] - timeline) < abs(relative[lower] - timeline), upper, lower)
        indices[-1] = len(times) - 1
        main = encoder(main_path, 640, 528)
        quad = encoder(quad_path, 1280, 1008)
        for number, source_index in enumerate(indices):
            views = []
            for camera in CAMS:
                blob = data['observations/images/' + camera][source_index]
                view = Image.open(io.BytesIO(blob.tobytes())).convert('RGB')
                assert view.size == (640, 480)
                views.append(view)
            main_frame = Image.new('RGB', (640, 528), '#111827')
            main_frame.paste(views[0], (0, 0))
            draw = ImageDraw.Draw(main_frame)
            draw.text((12, 484), f'{task.upper()} | Recorded demonstration | 1x', fill='white', font=font(16))
            draw.text((12, 507), f'External camera | {relative[source_index]:05.1f} / {duration:.1f} s', fill='#cbd5e1', font=font(14))
            quad_frame = Image.new('RGB', (1280, 1008), '#111827')
            draw_quad = ImageDraw.Draw(quad_frame)
            for camera_index, (camera, view) in enumerate(zip(CAMS, views)):
                x, y = (camera_index % 2) * 640, (camera_index // 2) * 480
                quad_frame.paste(view, (x, y))
                draw_quad.rectangle((x, y, x + 310, y + 26), fill='#111827')
                draw_quad.text((x + 8, y + 3), camera, fill='white', font=font(18))
            draw_quad.text((14, 967), f'{task.upper()} | Recorded demonstration | {relative[source_index]:05.1f} / {duration:.1f} s | 1x', fill='white', font=font(22))
            main.stdin.write(main_frame.tobytes())
            quad.stdin.write(quad_frame.tobytes())
            if number in [0, len(indices) // 2, len(indices) - 1]:
                quad_frame.save(OUT / f'{task}_check_{number:04d}.jpg', quality=90)
            if number % 300 == 0:
                print('ENCODING', task, number, len(indices), flush=True)
        for process in [main, quad]:
            process.stdin.close()
            assert process.wait() == 0, 'ffmpeg failed'
        instruction = data.attrs.get('instruction', '')
        if isinstance(instruction, bytes):
            instruction = instruction.decode('utf-8')
        result = {'task': record['task'], 'episode': episode, 'source_path': record['path'],
                  'source_sha256': record['sha256'], 'dataset_revision': revision,
                  'instruction': str(instruction), 'recorded_success': bool(data['sim/success'][-1]),
                  'source_frames': len(times), 'source_duration_seconds': duration,
                  'video_fps': FPS, 'video_frames': len(indices), 'speed': 1,
                  'cameras': CAMS, 'main_camera': CAMS[0], 'kind': 'dataset demonstration, not policy rollout',
                  'videos': []}
        for path in [main_path, quad_path]:
            probe = json.loads(subprocess.check_output([
                'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=codec_name,profile,width,height,pix_fmt,avg_frame_rate,nb_frames:format=duration,size',
                '-of', 'json', str(path)], text=True))
            assert probe['streams'][0]['codec_name'] == 'h264'
            assert abs(float(probe['format']['duration']) - duration) < 0.15
            assert int(probe['streams'][0]['nb_frames']) == len(indices)
            # Full decode pass detects corrupted frames/truncated output.
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                            '-threads', '2', '-i', str(path), '-f', 'null', '-'], check=True)
            result['videos'].append({'file': path.name, 'bytes': path.stat().st_size,
                                     'sha256': digest(path), 'probe': probe})
    (OUT / f'{task}_metadata.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE', json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    revision = json.loads((ROOT / 'first_batch.json').read_text())['revision']
    records = [json.loads(line) for line in (ROOT / 'data/MANIFEST.jsonl').read_text().splitlines()]
    reports = []
    for task_name in ['task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']:
        selected = sorted([r for r in records if r['task'] == task_name], key=lambda r: r['path'])[0]
        reports.append(export(selected, revision))
    (OUT / 'video_manifest.json').write_text(json.dumps(reports, indent=2))
