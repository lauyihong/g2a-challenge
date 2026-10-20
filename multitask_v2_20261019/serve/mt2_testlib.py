"""CPU-only helpers for the serve_mt2.py tests (no JAX, no GPU). Copy-and-extend of deployment/task_mt_20261017/
mt_testlib.py (that file is not edited).

Only TRAIN and VALIDATION episodes of comparison_mt/data_protocol_mt.json are ever opened: every accessor checks the
episode against the protocol's test split first and refuses (the test split is never read).

official_observation(): a demonstration frame in the format the official evaluation delivers, built from the raw HDF5
at the frame the trainer used (prepared/<task>/<episode>/source_indices.npy): every camera JPEG decoded to RGB
480x640 (dataset orientation), then the static cameras rotated 180 deg back to the delivered orientation (the inverse
of the recorded camera_transforms; rotate_180 is its own inverse); joint_positions = qpos[0:7], qpos[8:15];
gripper_widths_m = qpos[7], qpos[15] (float32). state_observation(): all-zero images with joints/grippers taken from a
prepared state row (the adapter maps them back to that row exactly when both lifters are 0). Demonstration data are
static test inputs only; nothing is fed back into any policy.
"""
import io
import json
import pathlib
import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
MT = B / 'comparison_mt'
PROTOCOL = MT / 'data_protocol_mt.json'
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']
ROT = {'left_back_camera', 'right_front_camera'}
SIBLING = {'task1-2_tower_transfer_2': 'task1-3_tower_transfer_3', 'task1-3_tower_transfer_3': 'task1-2_tower_transfer_2',
           'task2-2_cross_tower_transfer_2': 'task2-3_cross_tower_transfer_3',
           'task2-3_cross_tower_transfer_3': 'task2-2_cross_tower_transfer_2',
           'task3-2_vertical_stacking_2': 'task3-3_vertical_stacking_3', 'task3-3_vertical_stacking_3': 'task3-2_vertical_stacking_2'}
_PROTO = None


def protocol():
    global _PROTO
    if _PROTO is None:
        _PROTO = json.loads(PROTOCOL.read_text())
    return _PROTO


def allowed(task, episode):
    """Raise unless the episode is in the train or validation split of its task (the test split is never opened)."""
    split = protocol()['tasks'][task]['split']
    if episode in split['test'] or episode not in split['train'] + split['validation']:
        raise PermissionError(f'{task}/{episode}: not a train/validation episode; refusing to open it')
    return 'train' if episode in split['train'] else 'validation'


def episodes(task, splits=('train', 'validation')):
    assert 'test' not in splits
    split = protocol()['tasks'][task]['split']
    return [e for s in splits for e in split[s]]


def prepared(task, episode, name):
    allowed(task, episode)
    assert name in ('state', 'actions', 'source_indices', 'images'), name
    return np.load(MT / 'prepared' / task / episode / f'{name}.npy', mmap_mode='r' if name == 'images' else None)


def dataset_frame(task, episode, frame):
    """(images in dataset orientation {cam: uint8 [480,640,3]}, joints [2,7] <f4, grippers [2] <f4, raw index)."""
    import h5py
    from PIL import Image
    allowed(task, episode)
    idx = int(prepared(task, episode, 'source_indices')[frame])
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


def official_observation(track, task, episode, frame, instruction, orientation='official', task_variant=None, step_index=None):
    images, joints, grip, idx = dataset_frame(task, episode, frame)
    step = int(frame if step_index is None else step_index)
    obs = dict(schema=track['observation_schema'], step_index=step, sim_time_s=round(step * .1, 6),
               task_variant=task_variant or task, instruction=instruction, joint_positions=joints, gripper_widths_m=grip,
               images=delivered(images) if orientation == 'official' else images)
    return obs, idx


def state_observation(track, task, state_row, step_index, instruction, images=None):
    """All-zero images (unless given); joints/grippers from a prepared state row [18] (lifters must be 0)."""
    s = np.asarray(state_row, dtype='<f4')
    assert s.shape == (18,) and s[16] == 0 and s[17] == 0, s
    return dict(schema=track['observation_schema'], step_index=int(step_index), sim_time_s=round(step_index * .1, 6),
                task_variant=task, instruction=instruction,
                joint_positions=np.stack([s[0:7], s[8:15]]).astype('<f4'), gripper_widths_m=np.array([s[7], s[15]], '<f4'),
                images=images if images is not None else {k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})


def synthetic_observation(track, variant):
    """What the official endpoint check sends: all-zero images, in-bound joints."""
    return dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=variant['id'],
                instruction=variant['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                gripper_widths_m=np.full(2, .05, dtype='<f4'),
                images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})


def load_track(path):
    return json.loads(pathlib.Path(path).read_text())
