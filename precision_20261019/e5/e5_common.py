"""Shared helpers for the E5 checks: split guard and static test observations (2026-10-19).

Test observations: frames of ONE validation demonstration (split['validation'] of comparison/data_protocol.json),
read from its HDF5 exactly as deployment/task32_v4_20261016/test_camfix_equivalence.py does, then turned into
what the official evaluation delivers (static cameras rotated by 180 degrees). The 8 test-split HDF5s are never
opened: every path goes through val_hdf5(), which asserts the episode is in split['validation'] and not in
split['test']. Static inputs for equivalence checks only; nothing is fed back to any training run.
"""
import io
import json
import pathlib
import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
DATA = B / 'data/data/task3-2_vertical_stacking_2'
PROTOCOL = B / 'comparison/data_protocol.json'
TRACK_PATH = B / 'closed_loop_20261012/task3-2_track_10hz.json'
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']
ROT = {'left_back_camera', 'right_front_camera'}   # serve_v4.CAMERA_TRANSFORMS rotate_180 cameras


def split():
    s = json.loads(PROTOCOL.read_text())['split']
    assert not set(s['test']) & (set(s['train']) | set(s['validation'])), 'split overlap'
    return s


def val_hdf5(episode):
    s = split()
    assert episode in s['validation'] and episode not in s['test'], f'refusing non-validation episode {episode}'
    return DATA / f'{episode}.hdf5'


def load_val_observations(episode, steps):
    """[dict(step, joints[2,7] <f4, grip[2] <f4, images{cam: HxWx3 uint8 in dataset orientation})] at 10 Hz steps."""
    import h5py
    from PIL import Image
    with h5py.File(val_hdf5(episode), 'r') as f:
        qpos = f['observations/qpos'][:]
        obs = []
        for s in steps:
            i = min(int(round(s * 3)), len(qpos) - 1)   # 30 Hz recording, 10 Hz steps
            imgs = {}
            for c in CAMS:
                blob = f['observations/images/' + c][i]
                raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
                with Image.open(io.BytesIO(raw)) as im:
                    imgs[c] = np.asarray(im.convert('RGB'))
            q = qpos[i].astype('<f4')
            assert q.shape == (16,), q.shape
            obs.append(dict(step=s, joints=np.stack([q[0:7], q[8:15]]).astype('<f4'), grip=np.array([q[7], q[15]], '<f4'), images=imgs))
    return obs


def official(images):
    """Dataset orientation -> what the official evaluation delivers (inverse of serve_v4.oriented)."""
    return {c: (np.ascontiguousarray(v[::-1, ::-1]) if c in ROT else v) for c, v in images.items()}


def tower_obs(track, o):
    return dict(schema=track['observation_schema'], step_index=o['step'], sim_time_s=o['step'] / 10, task_variant=track['variants'][0]['id'],
                instruction=track['variants'][0]['instruction'], joint_positions=o['joints'], gripper_widths_m=o['grip'],
                images=official(o['images']))
