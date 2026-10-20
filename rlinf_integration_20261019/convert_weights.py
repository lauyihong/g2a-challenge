"""Exact tensor conversion and strict model load; no inference or RL claim."""
from common import *
import shutil
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from rlinf.utils.ckpt_convertor.openpi import jax_to_openpi as cv

torch.set_num_threads(4)
out = HERE/'models/mt30000'
out.mkdir(parents=True, exist_ok=False)
report = {'started_utc':now(), 'pin':PIN, 'source':str(CHECKPOINT),
          'gpu_used':False, 'inference_equivalence':'not_run', 'rl_training':False}
print('HASH_SOURCE', flush=True)
report['source_hashes'] = {str(p.relative_to(CHECKPOINT)):sha(p)
    for p in sorted(CHECKPOINT.rglob('*')) if p.is_file()}
print('LOAD_JAX_CPU', flush=True)
params = cv._load_jax_params(CHECKPOINT)
def leaves(tree, prefix=''):
    for k,v in tree.items():
        p = f'{prefix}/{k}'.strip('/')
        if isinstance(v,dict):
            yield from leaves(v,p)
        else:
            yield p,np.asarray(v)
source = dict(leaves(params))
report['source_tensors'] = {k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in source.items()}
print('CONVERT', len(source), flush=True)
weights = {}
for part in [cv.convert_siglip(params), cv.convert_llm(params, True), cv.convert_projections(params,True)]:
    assert not (weights.keys() & part.keys()), 'Duplicate converted key'
    weights.update({k:v.contiguous() for k,v in part.items()})
assert all(torch.isfinite(v).all().item() for v in weights.values())
report['source_elements'] = sum(v.size for v in source.values())
report['converted_elements'] = sum(v.numel() for v in weights.values())
assert report['source_elements'] == report['converted_elements'], 'Parameter element count changed'
save_file(weights, str(out/'model.safetensors'))
config = dict(pi05=True, action_horizon=16, action_dim=32, max_token_len=128,
    discrete_state_input=True, paligemma_variant='gemma_2b', action_expert_variant='gemma_300m', dtype='float32')
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
for name in ['pi_normalization.npz','norms_mt.npz']:
    shutil.copyfile(RUN/name, out/name)
shutil.copyfile(RUN/'config.json',out/'source_run_config.json')
print('VERIFY_SERIALIZATION', flush=True)
loaded = load_file(str(out/'model.safetensors'))
assert weights.keys() == loaded.keys()
assert all(torch.equal(v,loaded[k]) for k,v in weights.items())
report['serialization_exact'] = True
del weights, params, source
print('STRICT_MODEL_LOAD', flush=True)
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
set_torch_compile(False)
with torch.device('meta'):
    model = Pi0(Pi0Config(**config), action_env_dim=18, action_chunk=16)
result = model.load_state_dict(loaded, strict=True, assign=True)
assert not result.missing_keys and not result.unexpected_keys
report.update(strict_model_load=True, converted_tensors=len(loaded),
    model_sha256=sha(out/'model.safetensors'), completed_utc=now(),
    source_unchanged=all(sha(CHECKPOINT/p)==h for p,h in report['source_hashes'].items()),
    output_assets={p.name:sha(p) for p in out.iterdir() if p.is_file()})
assert report['source_unchanged']
write_report('conversion.json',report)
print(json.dumps({k:v for k,v in report.items() if k not in ['source_hashes','source_tensors','output_assets']}),flush=True)
