"""Compare native RLinf or a named compatibility variant to original JAX."""
from common import *
import argparse
import time
import numpy as np
import torch
from safetensors.torch import load_file
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.modules import model as M, utils, siglip
from tower_adapter import IMAGE_KEYS,TowerAdapter

ap = argparse.ArgumentParser()
ap.add_argument('--dtype',choices=['float32','bfloat16'],required=True)
ap.add_argument('--variant',choices=['upstream','gelu_tanh','jax_bf16_norms_v1'],default='upstream')
ap.add_argument('--cases',type=int,default=4)
args = ap.parse_args()
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
utils.set_torch_compile(False)
if args.variant in ['gelu_tanh','jax_bf16_norms_v1']:
    # Match flax.linen.gelu's default approximation in both vision and Gemma.
    # Changes are process-local; pinned source and source checkpoint stay intact.
    utils._gelu_glu_eager = lambda g,v: torch.nn.functional.gelu(g,approximate='tanh')*v
    def mlp(self,x):
        x = self.fc1(x)
        x = torch.nn.functional.gelu(x,approximate='tanh')
        return self.fc2(self.dropout(x))
    siglip.MlpBlock.forward = mlp
config = json.loads((HERE/'models/mt30000/config.json').read_text())
config['dtype'] = args.dtype
with torch.device('meta'):
    model = Pi0(Pi0Config(**config),action_env_dim=18,action_chunk=16)
model.load_state_dict(load_file(str(HERE/'models/mt30000/model.safetensors')),strict=True,assign=True)
if args.dtype=='bfloat16':
    model.to_bfloat16_for_selected_params('bfloat16')
if args.variant=='jax_bf16_norms_v1':
    assert args.dtype=='bfloat16'
    from bf16_diagnostic_compat import apply
    apply(model,HERE/'models/mt30000/model.safetensors')
model.eval()
adapter = TowerAdapter(HERE/'models/mt30000',HERE/'cache/openpi/big_vision/paligemma_tokenizer.model')
limits = json.loads((HERE/'acceptance.json').read_text())['fp32' if args.dtype=='float32' else 'bf16']
report = {'started_utc':now(),'dtype':args.dtype,'variant':args.variant,'backend':'cpu',
    'limits':limits,'model_sha256':sha(HERE/'models/mt30000/model.safetensors'),'cases':[]}
def diff(x,y):
    delta = np.asarray(x,dtype=np.float64)-np.asarray(y,dtype=np.float64)
    return {'max_abs':float(np.max(np.abs(delta))),'rmse':float(np.sqrt(np.mean(delta**2)))}
with torch.inference_mode():
    for i in range(args.cases):
        f = dict(np.load(HERE/f'fixtures/case{i}.npz',allow_pickle=False))
        ref = dict(np.load(HERE/f'fixtures/jax_{args.dtype}_case{i}.npz',allow_pickle=False))
        obs = M.Observation(images={k:torch.from_numpy(f['images'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
            image_masks={k:torch.from_numpy(f['image_masks'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
            state=torch.from_numpy(f['state']),tokenized_prompt=torch.from_numpy(f['tokens']).long(),
            tokenized_prompt_mask=torch.from_numpy(f['token_masks']))
        started = time.monotonic()
        out = {}
        if i==0:
            out['prefix'] = model.embed_prefix(obs)[0].float().numpy()
        for steps in [1,10]:
            out[f'step{steps}'] = model.sample_actions(obs,num_steps=steps,noise=torch.from_numpy(f['noise']).clone()).float().numpy()
            print('TORCH_STEP',i,steps,time.monotonic()-started,flush=True)
        assert all(np.isfinite(x).all() for x in out.values())
        case = {'case':i,'seconds':time.monotonic()-started,'metrics':{k:diff(out[k],ref[k]) for k in out}}
        gates=[]
        for k in ['step1','step10']:
            raw = adapter.decode(out[k],[str(f['task'])])
            raw_ref = adapter.decode(ref[k],[str(f['task'])])
            arm = list(range(7))+list(range(8,15))
            metrics = case['metrics'][k]
            metrics['joint_max_abs_rad'] = diff(raw[:,:,arm],raw_ref[:,:,arm])['max_abs']
            metrics['gripper_max_abs_m'] = diff(raw[:,:,[7,15]],raw_ref[:,:,[7,15]])['max_abs']
            passed = metrics['max_abs']<=limits['normalized_actions_max_abs'] and metrics['rmse']<=limits['normalized_actions_rmse'] and metrics['joint_max_abs_rad']<=limits['raw_joint_max_abs_rad'] and metrics['gripper_max_abs_m']<=limits['raw_gripper_max_abs_m']
            metrics['passed'] = passed
            gates.append(passed)
        case['passed'] = all(gates)
        report['cases'].append(case)
        np.savez(HERE/f'fixtures/torch_{args.dtype}_{args.variant}_case{i}.npz',**out)
        write_report(f'torch_{args.dtype}_{args.variant}.json',report)
        print(json.dumps(case),flush=True)
report['passed'] = all(c['passed'] for c in report['cases'])
report['completed_utc'] = now()
write_report(f'torch_{args.dtype}_{args.variant}.json',report)
