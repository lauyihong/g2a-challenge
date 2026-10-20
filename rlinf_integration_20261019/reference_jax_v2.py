"""Run the original frozen JAX model on explicit, hashed train-only fixtures."""
from common import *
import argparse
import time
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model as M, pi0_config
from tower_adapter import IMAGE_KEYS

ap = argparse.ArgumentParser()
ap.add_argument('--dtype',choices=['float32','bfloat16'],required=True)
ap.add_argument('--cases',type=int,default=4)
args = ap.parse_args()
assert all(d.platform=='cpu' for d in jax.devices())
mc = pi0_config.Pi0Config(dtype=args.dtype,pi05=True,action_horizon=16,action_dim=32,
    max_token_len=128,discrete_state_input=True,paligemma_variant='gemma_2b',action_expert_variant='gemma_300m')
print('LOAD_REFERENCE',args.dtype,flush=True)
model = mc.load(M.restore_params(CHECKPOINT/'params'),remove_extra_params=False)
model.eval()
graph,params = nnx.split(model)
del model
@jax.jit
def prefix(params,obs):
    m = nnx.merge(graph,params)
    return m.embed_prefix(obs)[0]
def sampler(steps):
    @jax.jit
    def sample(params,obs,noise):
        m = nnx.merge(graph,params)
        m.eval()
        return m.sample_actions(jax.random.key(0),obs,num_steps=steps,noise=noise)
    return sample
sample1,sample10 = sampler(1),sampler(10)
report = {'started_utc':now(),'dtype':args.dtype,'backend':'cpu', 'cases':[]}
for i in range(args.cases):
    path = HERE/f'fixtures/case{i}.npz'
    f = dict(np.load(path,allow_pickle=False))
    obs = M.Observation(images={k:jnp.array(f['images'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
        image_masks={k:jnp.array(f['image_masks'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
        state=jnp.array(f['state']),tokenized_prompt=jnp.array(f['tokens']),
        tokenized_prompt_mask=jnp.array(f['token_masks']))
    start = time.monotonic()
    out = {}
    if i==0:
        out['prefix'] = np.asarray(prefix(params,obs),dtype=np.float32)
    out['step1'] = np.asarray(sample1(params,obs,jnp.array(f['noise'])),dtype=np.float32)
    print('REFERENCE_STEP1',i,time.monotonic()-start,flush=True)
    out['step10'] = np.asarray(sample10(params,obs,jnp.array(f['noise'])),dtype=np.float32)
    assert all(np.isfinite(x).all() for x in out.values())
    dest = HERE/f'fixtures/v2/jax_{args.dtype}_case{i}.npz'
    np.savez(dest,**out)
    report['cases'].append({'case':i,'seconds':time.monotonic()-start,
        'fixture_sha256':sha(path),'outputs_sha256':sha(dest)})
    write_report(f'v2/jax_{args.dtype}.json',report)
    print('REFERENCE_DONE',i,time.monotonic()-start,flush=True)
report['completed_utc'] = now()
write_report(f'v2/jax_{args.dtype}.json',report)

