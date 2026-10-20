"""Compare actual frozen-v007 inputs with the original JAX FP32 model.

Captured inputs are official observations from a train-scene engineering run.
No poses, reward, future actions or demonstration labels are inputs.
"""
from common import *
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model as M,pi0_config
from tower_adapter import IMAGE_KEYS,TowerAdapter
run=json.loads((HERE/'reports/v3/smoke_verification.json').read_text());assert run['status']=='passed'
files=sorted((HERE/'fixtures/v3').glob('live_case*.npz'));assert len(files)==7
limits=json.loads((HERE/'acceptance.json').read_text())['fp32']
cfg=pi0_config.Pi0Config(dtype='float32',pi05=True,action_horizon=16,action_dim=32,max_token_len=128,discrete_state_input=True)
m=cfg.load(M.restore_params(CHECKPOINT/'params'),remove_extra_params=False);m.eval();graph,params=nnx.split(m);del m
@jax.jit
def sample(p,obs,noise):return nnx.merge(graph,p).sample_actions(jax.random.key(0),obs,num_steps=10,noise=noise)
adapter=TowerAdapter(HERE/'models/mt30000',HERE/'cache/openpi/big_vision/paligemma_tokenizer.model')
def diff(a,b):
    d=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
    return {'max_abs':float(abs(d).max()),'rmse':float(np.sqrt((d*d).mean()))}
report={'started_utc':now(),'source':'actual 10-second frozen v007 train000001 seed42 engineering run',
    'dtype':'float32','backend':'cpu','limits':limits,'cases':[],'bf16_equivalence_claim':False}
for i,path in enumerate(files):
    f=dict(np.load(path))
    obs=M.Observation(images={k:jnp.array(f['images'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
        image_masks={k:jnp.array(f['image_masks'][:,j]) for j,k in enumerate(IMAGE_KEYS)},state=jnp.array(f['state']),
        tokenized_prompt=jnp.array(f['tokens']),tokenized_prompt_mask=jnp.array(f['token_masks']))
    ref=np.asarray(sample(params,obs,jnp.array(f['noise'])),dtype=np.float32);actual=f['step10']
    metrics=diff(actual,ref)
    a=adapter.decode(actual,[str(f['task'])]);b=adapter.decode(ref,[str(f['task'])])
    arm=list(range(7))+list(range(8,15))
    metrics['joint_max_abs_rad']=diff(a[:,:,arm],b[:,:,arm])['max_abs']
    metrics['gripper_max_abs_m']=diff(a[:,:,[7,15]],b[:,:,[7,15]])['max_abs']
    passed=metrics['max_abs']<=limits['normalized_actions_max_abs'] and metrics['rmse']<=limits['normalized_actions_rmse'] and metrics['joint_max_abs_rad']<=limits['raw_joint_max_abs_rad'] and metrics['gripper_max_abs_m']<=limits['raw_gripper_max_abs_m']
    np.savez(HERE/f'fixtures/v3/live_jax_case{i}.npz',step10=ref)
    case={'case':i,'fixture_sha256':sha(path),'metrics':metrics,'passed':passed};report['cases'].append(case)
    write_report('v3/live_fp32_equivalence.json',report);print(json.dumps(case),flush=True)
report.update(passed=all(c['passed'] for c in report['cases']),completed_utc=now())
write_report('v3/live_fp32_equivalence.json',report)
