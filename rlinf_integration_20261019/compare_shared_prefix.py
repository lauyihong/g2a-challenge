from common import *
import argparse
import time
import numpy as np
import torch
from safetensors.torch import load_file
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.modules.model import Observation
from tower_adapter import IMAGE_KEYS,TowerAdapter
from diagnostic_shared_prefix import apply,VERSION

ap=argparse.ArgumentParser();ap.add_argument('--cases',type=int,default=1);args=ap.parse_args()
torch.set_num_threads(4);torch.set_num_interop_threads(1)
config=json.loads((HERE/'models/mt30000/config.json').read_text());config['dtype']='bfloat16'
with torch.device('meta'):
    model=Pi0(Pi0Config(**config),action_env_dim=16,action_chunk=16)
weights_path=HERE/'models/mt30000/model.safetensors'
model.load_state_dict(load_file(str(weights_path)),strict=True,assign=True)
model.to_bfloat16_for_selected_params('bfloat16')
apply(model,weights_path);model.eval()
adapter=TowerAdapter(HERE/'models/mt30000',HERE/'cache/openpi/big_vision/paligemma_tokenizer.model')
limits=json.loads((HERE/'acceptance.json').read_text())['bf16']
report={'utc':now(),'variant':VERSION,'backend':'cpu','limits':limits,'cases':[]}
def diff(a,b):
    d=np.asarray(a,np.float64)-np.asarray(b,np.float64)
    return dict(max_abs=float(abs(d).max()),rmse=float(np.sqrt((d*d).mean())))
with torch.inference_mode():
    for i in range(args.cases):
        f=dict(np.load(HERE/f'fixtures/case{i}.npz'))
        rp=HERE/f'fixtures/v2/jax_bfloat16_case{i}.npz'
        if not rp.exists():rp=HERE/f'fixtures/jax_bfloat16_case{i}.npz'
        ref=dict(np.load(rp))
        obs=Observation(images={k:torch.from_numpy(f['images'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
            image_masks={k:torch.from_numpy(f['image_masks'][:,j]) for j,k in enumerate(IMAGE_KEYS)},
            state=torch.from_numpy(f['state']),tokenized_prompt=torch.from_numpy(f['tokens']).long(),
            tokenized_prompt_mask=torch.from_numpy(f['token_masks']))
        outputs={};metrics={};start=time.monotonic()
        if i==0:metrics['prefix']=diff(model.embed_prefix(obs)[0].float().numpy(),ref['prefix'])
        for steps in [1,10]:
            k=f'step{steps}'
            out=model.sample_actions(obs,num_steps=steps,noise=torch.from_numpy(f['noise']).clone()).float().numpy()
            outputs[k]=out;metrics[k]=diff(out,ref[k])
            raw=adapter.decode(out,[str(f['task'])]);old=adapter.decode(ref[k],[str(f['task'])])
            arm=list(range(7))+list(range(8,15))
            m=metrics[k]
            m['joint_max_abs_rad']=diff(raw[:,:,arm],old[:,:,arm])['max_abs']
            m['gripper_max_abs_m']=diff(raw[:,:,[7,15]],old[:,:,[7,15]])['max_abs']
            m['passed']=m['max_abs']<=limits['normalized_actions_max_abs'] and m['rmse']<=limits['normalized_actions_rmse'] and m['joint_max_abs_rad']<=limits['raw_joint_max_abs_rad'] and m['gripper_max_abs_m']<=limits['raw_gripper_max_abs_m']
        (HERE/'fixtures/v2').mkdir(exist_ok=True)
        np.savez(HERE/f'fixtures/v2/diagnostic_shared_prefix_case{i}.npz',**outputs)
        case={'case':i,'metrics':metrics,'seconds':time.monotonic()-start,'passed':all(metrics[k]['passed'] for k in ['step1','step10'])}
        report['cases'].append(case);write_report('v2/diagnostic_shared_prefix.json',report)
        print(json.dumps(case),flush=True)
report['passed']=all(c['passed'] for c in report['cases']);report['completed_utc']=now()
write_report('v2/diagnostic_shared_prefix.json',report)

