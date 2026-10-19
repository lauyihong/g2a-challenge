"""Diagnostic-only pi05 endpoints with a versioned policy-side state preprocessing. Localhost, one GPU.

NOT a submission candidate: the back-arm offset compensates this proxy's controller response and
would be wrong in an environment that responds like the demonstrations. Weights, sampling, image
path, action post-processing and the public frozen service are untouched; only the state fed to
the model changes. Constants come from the train split only (step 2) and are fixed for the run.
"""
import os
os.environ.setdefault('OPENPI_DATA_HOME','/nvme4/tower-challenge-training/comparison/openpi-cache')
import sys,json,asyncio,copy,threading,pathlib
import numpy as np
B=pathlib.Path('/nvme4/tower-challenge-training');H=B/'closed_loop_20261012';P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import tower_current_adapter as A
VERSION='statefix-diag-v1'
MANIFEST=json.loads((A.C/'current_interface/20261012T175303_422795814/pi05/candidate_manifest.json').read_text());TRACK=json.loads((H/'task3-2_track_10hz.json').read_text())
for item in MANIFEST['artifacts']:assert A.sha(A.C/item['path'])==item['sha256'],item['path']
demo=json.loads((P/'step2_boundary_stats.json').read_text())['demonstrations_train']['command_minus_state_mean']
OFFSET=np.array([demo[f'back_j{i}'] for i in range(1,8)],dtype='<f4')  # train-split mean (command - state), rad
base=A.Candidate('pi05',TRACK,MANIFEST);CENTER=base.predictor.q['state_center'].astype('<f4');LOCK=threading.Lock()
def none(s):return s
def left_center(s):s[:8]=CENTER[:8];return s
def back_offset(s):s[8:15]-=OFFSET;return s
def both(s):return back_offset(left_center(s))
VARIANTS=dict(none=(9120,none),left_center=(9121,left_center),back_offset=(9122,back_offset),both=(9123,both))
class Variant(A.Candidate):
 def prepare(self,obs):return self.fix(super().prepare(obs).copy())
 def infer(self,obs,seed):
  with LOCK:return super().infer(obs,seed)
async def main():
 from websockets.asyncio.server import serve
 servers=[]
 for name,(port,fix) in VARIANTS.items():
  v=copy.copy(base);v.__class__=Variant;v.fix=fix;v.manifest=dict(MANIFEST,policy_id=f'task32-pi05-s42-v1-{VERSION}-{name}')
  servers.append(await serve(A.handler_factory(v),'127.0.0.1',port,compression=None,max_size=A.MAX_BYTES,ping_timeout=None))
 (P/'closed_loop').mkdir(exist_ok=True);(P/'closed_loop/state_preprocessing.json').write_text(json.dumps(dict(version=VERSION,scope='diagnostic only; not a submission candidate',back_arm_state_offset_subtracted_rad=OFFSET.tolist(),left_state_replacement=CENTER[:8].tolist(),offset_source='train split mean(command-state), step2_boundary_stats.json',variants={k:v[0] for k,v in VARIANTS.items()}),indent=2))
 print('READY_LOCALHOST',json.dumps({k:v[0] for k,v in VARIANTS.items()}),flush=True);await asyncio.Future()
if __name__=='__main__':asyncio.run(main())
