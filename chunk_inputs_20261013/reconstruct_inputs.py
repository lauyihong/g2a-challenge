"""Step 1: rebuild the exact inputs of every pi05 closed-loop request by deterministic replay.

Offline diagnostic only. The frozen proxy environment is imported unmodified; saved actions are
replayed and the four cameras re-rendered at each request step. Gate: every image SHA must equal
the SHA logged at rollout time, and every state must equal the logged input_state.
"""
import os
os.environ.setdefault('MUJOCO_GL','osmesa');os.environ.setdefault('LP_NUM_THREADS','8');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,hashlib,pathlib
import numpy as np
B=pathlib.Path('/nvme4/tower-challenge-training');E=B/'evaluation';S=E/'simulation';P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(S));from env import Env,CAMS
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
ENV_FILES=json.loads((E/'policy_only_20261012/PROTOCOL.json').read_text())['environment_files']
RUNS=dict(
 official_prompt=dict(path=S/'runs/pi05_osmesa_v1',initial=lambda p:json.loads((p/'initial_state.json').read_text())),
 train_prompt=dict(path=E/'pi05_train_prompt_20261013/runs/train_prompt',initial=lambda p:json.loads((p/'config.json').read_text())['scene_state']))
def check_env():
 for f in ENV_FILES:assert sha(f['path'])==f['sha256'],f['path']
def rebuild(tag,spec):
 p=spec['path'];init=spec['initial'](p);req=json.loads((p/'requests.json').read_text());tr=np.load(p/'trajectory.npz');actions=tr['actions']
 by_step={r['step']:r for r in req};e=Env();e.reset(np.array(init['qpos']),np.array(init['block_poses']))
 images=[];states=[];blocks=[];state_err=0.0;mismatch=[]
 for step in range(len(actions)+1):
  if step in by_step:
   r=by_step[step];q=e.state();state_err=max(state_err,float(np.abs(q-np.array(r['input_state'],dtype=np.float32)).max()))
   ims=np.stack([e.image(c) for c in CAMS])
   for c,im in zip(CAMS,ims):
    if hashlib.sha256(im.tobytes()).hexdigest()!=r['image_sha256'][c]:mismatch.append((step,c))
   images.append(ims);states.append(q.copy());blocks.append(e.blocks().copy())
  if step<len(actions):e.step(actions[step],.1)
 traj_err=float(np.abs(e.state()-tr['state'][-1]).max());e.close()
 result=dict(run=tag,source=str(p),requests=len(req),rebuilt=len(images),image_sha_mismatches=len(mismatch),first_mismatches=mismatch[:8],max_input_state_abs_diff=state_err,final_state_abs_diff=traj_err,passed=len(images)==len(req) and not mismatch and state_err==0.0)
 if result['passed']:
  out=P/'inputs'/f'{tag}.npz'
  np.savez_compressed(out,images=np.stack(images),state=np.stack(states),block_poses=np.stack(blocks),chunks=np.array([r['action_chunk'] for r in req],dtype=np.float32),step=np.array([r['step'] for r in req]),sample_seed=np.array([r['sample_seed'] for r in req],dtype=np.uint64),sample_index=np.array([r['sample_index'] for r in req]),cameras=np.array(CAMS))
  result.update(archive=str(out),archive_sha256=sha(out),archive_bytes=out.stat().st_size)
 print('REBUILD',json.dumps(result),flush=True);return result
if __name__=='__main__':
 check_env();(P/'inputs').mkdir(exist_ok=True)
 results=[rebuild(t,s) for t,s in RUNS.items()];check_env()
 (P/'step1_reconstruction.json').write_text(json.dumps(dict(scope='offline diagnostic; frozen environment replay; not a policy evaluation',environment_files_unchanged=True,runs=results),indent=2))
 print('STEP1_'+('PASS' if all(r['passed'] for r in results) else 'FAIL'),flush=True)
