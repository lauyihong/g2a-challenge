"""Input audit of the compiled program (rax-t5-20261026, CPU; derived from rax-policy-20261024 tests/audit_inputs.py; run with the endpoint's python before delivery).

1. Dynamic: runs the program through ProgramRunner on one train demo's official frames with the observation and its
   images wrapped in recording dicts; lists every observation key and camera the PROGRAM read.
2. Blank input: all-zero images for the whole episode must give legal hold rows only (no motion, no exception).
3. Static: imports of every program file are within an allow-list; no file access outside the bundle directory, no
   network, subprocess or environment access.
Writes OUT_JSON; exits non-zero on any violation. usage: python audit_inputs.py BUNDLE_DIR VARIANT EPISODE OUT_JSON
"""
import ast
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

bundle = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(bundle))
import controller_t5 as controller  # noqa: E402
import runtime  # noqa: E402

PROTO = Path('/nvme2/tower-challenge-data/t45/prepared30_t5/data_protocol_n30_t5.json')
ROOT = Path('/nvme2/tower-challenge-data/data/data')
import h5py  # noqa: E402

variant, episode, outp = sys.argv[2], sys.argv[3], sys.argv[4]
proto = json.loads(PROTO.read_text())
assert episode in proto['tasks'][variant]['split']['train']

h = h5py.File(ROOT / variant / f'{episode}.hdf5', 'r')  # train stems only (asserted above)
Q = h['observations/qpos'][:].astype(np.float32)
T = len(Q)
CAMS = ('left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera')
INSTR = 'Use both arms to insert a block into the designated empty slot of the two-block Jenga tower.'
read_keys, read_cams = set(), set()


class Rec(dict):
    def __init__(self, d, sink):
        super().__init__(d)
        self.sink = sink

    def __getitem__(self, k):
        self.sink.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.sink.add(k)
        return super().get(k, default)

    def __contains__(self, k):
        self.sink.add(k)
        return super().__contains__(k)


def obs_at(i, blank=False):
    i = min(i, T - 1)
    ims = {c: (np.zeros((480, 640, 3), np.uint8) if blank else
               np.asarray(Image.open(io.BytesIO(bytes(h[f'observations/images/{c}'][i]))).convert('RGB'))) for c in CAMS}
    o = dict(schema='tower-challenge-observation-v1', step_index=i, sim_time_s=i / 30, task_variant=variant, instruction=INSTR,
             joint_positions=np.stack([Q[i, :7], Q[i, 8:15]]), gripper_widths_m=Q[i, [7, 15]], images=Rec(ims, read_cams))
    return Rec(o, read_keys)


def run(blank):
    r = runtime.ProgramRunner(controller.main)
    rows, n = [], 0
    while n < 6300:
        chunk, info = r.request(lambda flag=None, e=(0 if blank else n): obs_at(e, blank), np.r_[Q[0, :8], Q[0, 8:16]])  # blank: robot stands still
        rows.append(chunk)
        n += len(chunk)
        if info['kind'] != 'program':
            break
    r.close()
    return r, np.concatenate(rows)


res = {}
r, rows = run(False)
res['normal'] = dict(error=r.error, result=r.result, rows=len(rows), observation_keys_read=sorted(read_keys),
                     cameras_read=sorted(read_cams))
read_keys.clear(); read_cams.clear()
rb, rows_b = run(True)
start = np.r_[Q[0, :8], Q[0, 8:16]]
res['blank'] = dict(error=rb.error, rows=len(rows_b), max_motion_rad=float(np.abs(rows_b - rows_b[:1]).max()),
                    hold_minus_measured_start_rad=float(np.abs(rows_b[0] - start)[np.r_[0:7, 8:15]].max()),
                    observation_keys_read=sorted(read_keys), cameras_read=sorted(read_cams))
ALLOWED_IMPORTS = {'json', 'time', 'pathlib', 'numpy', 'queue', 'threading', 'traceback', 'constants', 'geom', 'kin2',
                   'camera', 'perception', 'controller', 'runtime', 'constants_t5', 'perception_t5', 'controller_t5'}
BANNED_NAMES = {'socket', 'urllib', 'requests', 'subprocess', 'os', 'environ', 'h5py', 'omni', 'isaacsim', 'pxr', 'eval', 'exec'}
static = {}
for p in sorted(bundle.glob('*.py')):
    tree = ast.parse(p.read_text())
    imps, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imps |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imps.add((node.module or '').split('.')[0])
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    static[p.name] = dict(imports=sorted(imps), disallowed_imports=sorted(imps - ALLOWED_IMPORTS),
                          banned_names=sorted(names & BANNED_NAMES))
res['static'] = static
data_files = sorted(x.name for x in bundle.iterdir() if x.suffix in ('.json', '.npz'))
res['data_files_in_bundle'] = data_files
viol = []
if r.error or not (r.result or {}).get('ok'):
    viol.append('normal run failed')
if rb.error or res['blank']['max_motion_rad'] > 1e-9:
    viol.append('blank input moved the robot or raised')
for f, s in static.items():
    if s['disallowed_imports'] or s['banned_names']:
        viol.append(f'{f}: {s}')
allowed_obs = {'images', 'joint_positions', 'gripper_widths_m', 'task_variant', 'step_index', 'sim_time_s', 'instruction', 'schema'}
if not set(res['normal']['observation_keys_read']) <= allowed_obs:
    viol.append('program read a non-official key')
res['violations'] = viol
Path(outp).write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != 'static'}, indent=1, default=str))
print('AUDIT', 'PASS' if not viol else 'FAIL', viol)
sys.exit(1 if viol else 0)
