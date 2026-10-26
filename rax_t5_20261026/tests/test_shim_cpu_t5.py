"""CPU protocol test of the shim (rax-t5-20261026, Aliyun; derived from rax-policy-20261024 tests/test_shim_cpu.py): a fake official worker drives a running
serve_program_t5.py over the real tower-infer-v1 websocket with one train demo's official frames (observation at the
number of rows executed so far), checks every reply (identity echo, sample index / seed, dt_s, shape, dtype, bounds),
runs until the program holds, and compares the returned rows with an in-process ProgramRunner run on the same frames
(must be identical: same program, same inputs, deterministic). Also: a second episode on the same connection after a
new reset must start from scratch (rows identical to the first episode).
usage: python test_shim_cpu.py PORT POLICY_ID BUNDLE TRACK VARIANT EPISODE OUT_JSON
"""
import io
import json
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

port, policy_id, bundle, track_path, variant, episode, outp = sys.argv[1:8]
sys.path.insert(0, '/nvme4/tower-challenge-training/closed_loop_20261012/official')
from tower_protocol import MAX_BYTES, pack, sample_seed, unpack  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

sys.path.insert(0, str(Path(bundle).resolve()))
import controller_t5 as controller  # noqa: E402
import runtime  # noqa: E402

PROTO = Path('/nvme2/tower-challenge-data/t45/prepared30_t5/data_protocol_n30_t5.json')
ROOT = Path('/nvme2/tower-challenge-data/data/data')
import h5py  # noqa: E402

proto = json.loads(PROTO.read_text())
assert episode in proto['tasks'][variant]['split']['train']

h = h5py.File(ROOT / variant / f'{episode}.hdf5', 'r')  # train stems only (asserted above)
Q = h['observations/qpos'][:].astype(np.float32)
T = len(Q)
CAMS = ('left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera')
track = json.loads(Path(track_path).read_text())
tv = next(v for v in track['variants'] if v['id'] == variant)
lo, hi = np.array(track['action_lower'], np.float32), np.array(track['action_upper'], np.float32)
cache = {}


def obs_at(i):
    i = min(i, T - 1)
    if i not in cache:
        cache.clear()
        cache[i] = {c: np.asarray(Image.open(io.BytesIO(bytes(h[f'observations/images/{c}'][i]))).convert('RGB')) for c in CAMS}
    return dict(schema=track['observation_schema'], step_index=int(i), sim_time_s=float(i * track['action_dt_s']),
                task_variant=variant, instruction=tv['instruction'], joint_positions=np.stack([Q[i, :7], Q[i, 8:15]]).astype('<f4'),
                gripper_widths_m=Q[i, [7, 15]].astype('<f4'), images=dict(cache[i]))


def episode_over_ws(ws, session, trial, seed=42):
    rid = [0]

    def req(kind, **kw):
        rid[0] += 1
        return dict(protocol='tower-infer-v1', session_id=session, trial_id=trial, request_id=f'{trial}-{rid[0]}',
                    policy_id=policy_id, type=kind, **kw)
    ws.send(pack(req('reset', seed=seed)))
    ack = unpack(ws.recv(timeout=60))
    assert ack['type'] == 'reset_ack', ack
    rows, n, idx, kinds = [], 0, 0, {}
    while n < 6400:
        r = req('infer', observation=obs_at(n))
        ws.send(pack(r))
        rep = unpack(ws.recv(timeout=180))
        assert rep['type'] == 'infer_result', rep
        for k in ('protocol', 'session_id', 'trial_id', 'request_id', 'policy_id'):
            assert rep[k] == r[k], k
        assert rep['sample_index'] == idx and rep['sample_seed'] == sample_seed(seed, idx) and rep['dt_s'] == track['action_dt_s']
        a = np.asarray(rep['actions'])
        assert a.dtype == np.dtype('<f4') and a.ndim == 2 and a.shape[1] == 16 and 1 <= len(a) <= 16 and np.isfinite(a).all()
        assert (a >= lo).all() and (a <= hi).all()
        k = rep['action_metadata']['chunk_kind']
        kinds[k] = kinds.get(k, 0) + 1
        idx += 1
        if k != 'program':
            break
        rows.append(a)
        n += len(a)
    return np.concatenate(rows), kinds, idx


ws = connect(f'ws://127.0.0.1:{port}', compression=None, max_size=MAX_BYTES, open_timeout=60)
md = unpack(ws.recv(timeout=60))
assert md['type'] == 'metadata' and md['policy_id'] == policy_id and md['protocol'] == 'tower-infer-v1'
session = str(uuid.uuid4())
rows1, kinds1, n1 = episode_over_ws(ws, session, 'shimtest-ep1')
rows2, kinds2, n2 = episode_over_ws(ws, session, 'shimtest-ep2')
ws.close()
r = runtime.ProgramRunner(controller.main)
ref, n = [], 0
while n < 6400:
    chunk, info = r.request(lambda flag=None, e=n: obs_at(e), np.r_[Q[0, :8], Q[0, 8:16]])
    if info['kind'] != 'program':
        break
    ref.append(np.clip(chunk, lo, hi).astype('<f4'))
    n += len(chunk)
ref = np.concatenate(ref)
out = dict(metadata={k: md[k] for k in ('policy_id', 'artifact_identity', 'plugin', 'plugin_version', 'seed_mode', 'seed_scheme')},
           action_spec=md.get('action_spec'), rows_ep1=len(rows1), rows_ep2=len(rows2), rows_inprocess=len(ref), requests_ep1=n1,
           kinds_ep1=kinds1, identical_ep1_inprocess=bool(len(rows1) == len(ref) and np.array_equal(rows1, ref)),
           identical_ep1_ep2=bool(len(rows1) == len(rows2) and np.array_equal(rows1, rows2)), program_result_inprocess=r.result)
Path(outp).write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
assert out['identical_ep1_inprocess'] and out['identical_ep1_ep2'], 'shim rows differ'
print('TEST_SHIM_CPU PASS')
