"""CPU-only helpers shared by test_mt_parity.py and test_mt_protocol.py (no JAX, no GPU).

official_observation(): a demonstration frame in the format the official evaluation delivers, built from the raw HDF5
at the frame the trainer used (prepared/<task>/<episode>/source_indices.npy): every camera JPEG decoded to RGB
480x640 (dataset orientation), then the static cameras rotated 180 deg back to the delivered orientation (the inverse
of the recorded camera_transforms; rotate_180 is its own inverse); joint_positions = qpos[0:7], qpos[8:15];
gripper_widths_m = qpos[7], qpos[15] (float32); instruction = the given text. Demonstration observations are used as
static test inputs only; nothing is fed back into any policy.
"""
import io
import json
import pathlib
import numpy as np
import h5py
from PIL import Image

B = pathlib.Path('/nvme4/tower-challenge-training')
MT = B / 'comparison_mt'
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']
ROT = {'left_back_camera', 'right_front_camera'}
SIBLING = {'task1-2_tower_transfer_2': 'task1-3_tower_transfer_3', 'task1-3_tower_transfer_3': 'task1-2_tower_transfer_2',
           'task2-2_cross_tower_transfer_2': 'task2-3_cross_tower_transfer_3',
           'task2-3_cross_tower_transfer_3': 'task2-2_cross_tower_transfer_2',
           'task3-2_vertical_stacking_2': 'task3-3_vertical_stacking_3', 'task3-3_vertical_stacking_3': 'task3-2_vertical_stacking_2'}


def source_index(task, episode, frame):
    return int(np.load(MT / 'prepared' / task / episode / 'source_indices.npy')[frame])


def dataset_frame(task, episode, frame):
    """(images in dataset orientation {cam: uint8 [480,640,3]}, joints [2,7] <f4, grippers [2] <f4, raw index)."""
    idx = source_index(task, episode, frame)
    with h5py.File(B / 'data/data' / task / f'{episode}.hdf5', 'r') as f:
        q = f['observations/qpos'][idx]
        images = {}
        for c in CAMS:
            blob = f['observations/images/' + c][idx]
            raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
            with Image.open(io.BytesIO(raw)) as im:
                images[c] = np.asarray(im.convert('RGB'))
    assert q.shape == (16,), q.shape
    joints = np.stack([q[0:7], q[8:15]]).astype('<f4')
    grip = np.array([q[7], q[15]]).astype('<f4')
    return images, joints, grip, idx


def delivered(images):
    """Dataset orientation -> the orientation the official evaluation delivers (static cameras rotated 180 deg)."""
    return {c: (np.ascontiguousarray(v[::-1, ::-1]) if c in ROT else v) for c, v in images.items()}


def official_observation(track, task, episode, frame, instruction, orientation='official', task_variant=None):
    images, joints, grip, idx = dataset_frame(task, episode, frame)
    obs = dict(schema=track['observation_schema'], step_index=int(frame), sim_time_s=round(frame * .1, 6),
               task_variant=task_variant or task, instruction=instruction, joint_positions=joints, gripper_widths_m=grip,
               images=delivered(images) if orientation == 'official' else images)
    return obs, idx


def synthetic_observation(track, variant):
    """What the official endpoint check sends: all-zero images, in-bound joints."""
    return dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=variant['id'],
                instruction=variant['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                gripper_widths_m=np.full(2, .05, dtype='<f4'),
                images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})


def load_track(path):
    return json.loads(pathlib.Path(path).read_text())
