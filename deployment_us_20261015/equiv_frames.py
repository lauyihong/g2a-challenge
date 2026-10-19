"""Extract real Task3-2 observations (four 480x640 RGB cameras + arm state) from validation demonstrations, read-only.

Run on Aliyun with the project venv:  python equiv_frames.py OUT.npz
For each episode and each 10 Hz step k in STEPS (step_index = 16*j, i.e. the request steps of an episode) it decodes the
recorded JPEG of every camera at the raw 30 Hz index used by comparison/prepared (source_indices.npy) and takes the
observed qpos there. Output arrays: images[e, j, cam] uint8 (480, 640, 3), joints[e, j] (2, 7), grippers[e, j] (2).
"""
import io
import sys
import numpy as np
import h5py
from PIL import Image

B = '/nvme4/tower-challenge-training'
EPISODES = ['episode_000046_20260910T083509Z_16b9d0ad', 'episode_000021_20260910T051253Z_aa1f332e']
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']
STEPS = [0, 16, 32, 48]
images = np.zeros((len(EPISODES), len(STEPS), len(CAMS), 480, 640, 3), np.uint8)
joints = np.zeros((len(EPISODES), len(STEPS), 2, 7), np.float32)
grippers = np.zeros((len(EPISODES), len(STEPS), 2), np.float32)
for e, ep in enumerate(EPISODES):
    src = np.load(f'{B}/comparison/prepared/{ep}/source_indices.npy')
    with h5py.File(f'{B}/data/data/task3-2_vertical_stacking_2/{ep}.hdf5', 'r') as f:
        qpos = f['observations/qpos']
        for j, k in enumerate(STEPS):
            i = int(src[k])
            q = np.asarray(qpos[i], np.float32)
            joints[e, j] = [q[0:7], q[8:15]]
            grippers[e, j] = [q[7], q[15]]
            for c, cam in enumerate(CAMS):
                blob = f['observations/images/' + cam][i]
                raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
                with Image.open(io.BytesIO(raw)) as im:
                    a = np.asarray(im.convert('RGB'))
                assert a.shape == (480, 640, 3), (cam, a.shape)
                images[e, j, c] = a
np.savez(sys.argv[1], images=images, joints=joints, grippers=grippers, episodes=np.array(EPISODES), cams=np.array(CAMS),
         steps=np.array(STEPS))
print('FRAMES', images.shape, joints.shape)
