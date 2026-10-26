"""CPU end-to-end test of the Task5 program on official TRAIN demo frames (rax-t5-20261026, Aliyun, development).

A fake ctx replays a train demo: observe() returns the official-format observation at the number of rows executed so
far (images decoded from the demo HDF5 at that frame, joints / gripper widths from observations/qpos); step() only
counts rows. The program runs through ProgramRunner exactly as in the shim. Checks: no exception; grasps verified; rows
inside the official T5 track bounds; the program's commanded tool point at its close row and at the end of its push,
compared with the demo's own commanded tool point at the demo's close / push-end frames (the program should land where
the generator, which knew the true poses, put the tool: block frame at the grasp, world at the insertion end).
usage: python test_program_cpu_t5.py PROGRAM_DIR TRACK_JSON VARIANT EPISODE
"""
import io
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

prog = Path(sys.argv[1])
sys.path.insert(0, str(prog))
import controller_t5 as C  # noqa: E402
import runtime  # noqa: E402
from kin2 import quat_xyzw_to_mat  # noqa: E402

PROTO = Path('/nvme2/tower-challenge-data/t45/prepared30_t5/data_protocol_n30_t5.json')
ROOT = Path('/nvme2/tower-challenge-data/data/data')
track_p, variant, episode = sys.argv[2], sys.argv[3], sys.argv[4]
proto = json.loads(PROTO.read_text())
assert episode in proto['tasks'][variant]['split']['train'], 'train demos only'
h = h5py.File(ROOT / variant / f'{episode}.hdf5', 'r')
Q = h['observations/qpos'][:].astype(np.float32)
CMD = h['leader/qpos'][:].astype(np.float64)
BLK = h['sim/block_poses'][:].astype(np.float64)
ev = json.loads(h['sim'].attrs['events_json'])
tm = json.loads(h['sim'].attrs['target_mapping'])
T = len(Q)
CAMS = ('left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera')
track = json.loads(Path(track_p).read_text())
tv = next(t for t in track['variants'] if t['id'] == variant)
lo, hi = np.array(track['action_lower']), np.array(track['action_upper'])


def obs_at(i):
    i = min(i, T - 1)
    ims = {c: np.asarray(Image.open(io.BytesIO(bytes(h[f'observations/images/{c}'][i]))).convert('RGB')) for c in CAMS}
    return dict(schema='tower-challenge-observation-v1', step_index=i, sim_time_s=i / 30, task_variant=variant,
                instruction=tv['instruction'], joint_positions=np.stack([Q[i, :7], Q[i, 8:15]]), gripper_widths_m=Q[i, [7, 15]],
                images=ims)


r = runtime.ProgramRunner(C.main)
rows_all, executed = [], 0
t0 = time.time()
while executed < 6300:
    chunk, info = r.request(lambda flag=None, e=executed: obs_at(e), np.r_[Q[0, :8], Q[0, 8:16]])
    if info['kind'] != 'program':
        break
    assert chunk.shape[1] == 16 and len(chunk) <= 16
    assert (chunk >= lo - 1e-6).all() and (chunk <= hi + 1e-6).all()
    rows_all.append(chunk)
    executed += len(chunk)
rows = np.concatenate(rows_all)
plan = C.Plan(variant)
cmp = []
for k, seg in enumerate(plan.segs):
    arm = C.ARMS[seg['arm']]
    bi = seg['block_index']
    ph = {}
    for x in ev:
        if x.get('block_id') == seg['block_id'] and x.get('event') == 'phase' and x['phase'] not in ph:
            ph[x['phase']] = int(round(x['time'] * 30))
    # program rows of this segment start where the program's own log says (no re-grasp expected on demo frames)
    off = seg['row0']
    pc_prog, _ = arm.fk(rows[off + seg['frames']['close'] - seg['row0'], arm.cols])
    pc_demo, _ = arm.fk(CMD[ph['close'], arm.cols])
    Rb = quat_xyzw_to_mat(BLK[ph['close'], bi, 3:])
    blk = lambda p: Rb.T @ (p - BLK[ph['close'], bi, :3])  # noqa: E731
    pe_prog, _ = arm.fk(rows[off + seg['frames']['settle'] - seg['row0'] - 1, arm.cols])
    pe_demo, _ = arm.fk(CMD[ph['settle'] - 1, arm.cols])
    pr_prog, _ = arm.fk(rows[off + seg['frames']['release'] - seg['row0'], arm.cols])
    pr_demo, _ = arm.fk(CMD[ph['release'], arm.cols])
    cmp.append(dict(k=k, close_tool_blockframe_err_mm=((blk(pc_prog) - blk(pc_demo)) * 1000).round(3).tolist(),
                    release_tool_world_err_mm=((pr_prog - pr_demo) * 1000).round(3).tolist(),
                    push_end_tool_world_err_mm=((pe_prog - pe_demo) * 1000).round(3).tolist(),
                    truth_src_shift_mm=((BLK[ph['approach'], bi, :2] - np.array(seg['ref_pose'][:2])) * 1000).round(2).tolist()))
out = dict(variant=variant, episode=episode, error=r.error, result=r.result, rows=len(rows), program_s=len(rows) / 30,
           demo_rows=T, wall_s=time.time() - t0, observations_read=r.observations_read, compare=cmp,
           log=[{k: v for k, v in x.items() if k not in ('measured',)} | ({'measured': {kk: vv for kk, vv in x['measured'].items()
                if kk in ('dx', 'dy', 'dyaw', 'score', 'width')}} if 'measured' in x else {}) for x in r.records])
print(json.dumps(out, indent=1, default=float))
assert r.error is None, r.error
assert r.result and r.result['ok'], r.result
print('TEST_PROGRAM_CPU_T5 PASS')
