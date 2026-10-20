from common import *
import ast
import shutil
import types
import numpy as np
from tower_adapter import TowerAdapter, IMAGE_KEYS, OBSERVATION_KEYS_READ
from openpi.models import tokenizer, model as M

token_src = ROOT/'comparison_mt/openpi-cache/big_vision/paligemma_tokenizer.model'
token_dst = HERE/'cache/openpi/big_vision/paligemma_tokenizer.model'
token_dst.parent.mkdir(parents=True,exist_ok=True)
shutil.copyfile(token_src,token_dst)
assert sha(token_dst) == '8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'
adapter = TowerAdapter(HERE/'models/mt30000', token_dst)
proto = json.loads((ROOT/'comparison_mt/data_protocol_mt.json').read_text())
cfg = json.loads((RUN/'config.json').read_text())
# Execute ONLY the original pure observation method. Importing the server would
# trigger service-specific setup and cache paths, which are intentionally avoided.
service = ROOT/'deployment/task_mt_20261017/serve_mt.py'
tree = ast.parse(service.read_text())
cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MTPredictor')
method = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='observation')
env = {'np':np,'M':M,'DIMS':18,'PAD':14,'MAX_TOKENS':128}
exec(compile(ast.Module(body=[method],type_ignores=[]),str(service),'exec'),env)
reference = types.SimpleNamespace(q=adapter.norm,tok=tokenizer.PaligemmaTokenizer(128))
report = {'utc':now(),'source_service_sha256':sha(service),'tokenizer_sha256':sha(token_dst),
    'input_keys':OBSERVATION_KEYS_READ,'data_access':'only train images.npy and state.npy; no actions/poses/HDF5/test',
    'cases':[]}
specs = [('task3-2_vertical_stacking_2',f) for f in ['first','middle','last']]
specs += [('task1-2_tower_transfer_2','first')]
rng = np.random.default_rng(20261019)
for case,(task,position) in enumerate(specs):
    split = proto['tasks'][task]['split']
    ep = split['train'][0]
    assert ep not in split['validation'] and ep not in split['test']
    d = ROOT/'comparison_mt/prepared'/task/ep
    state = np.load(d/'state.npy',mmap_mode='r')
    images = np.load(d/'images.npy',mmap_mode='r')
    i = {'first':0,'middle':len(state)//2,'last':len(state)-1}[position]
    x,s = np.array(images[i:i+1]),np.array(state[i:i+1])
    prompt = cfg['prompts'][task]
    a = adapter.encode(x,s,[prompt])
    ref = env['observation'](reference,x,s,[prompt])
    checks = {'images':np.array_equal(a['images'],np.stack([ref.images[k] for k in IMAGE_KEYS],axis=1)),
        'state':np.array_equal(a['state'],ref.state),
        'tokens':np.array_equal(a['tokens'],ref.tokenized_prompt),
        'token_masks':np.array_equal(a['token_masks'],ref.tokenized_prompt_mask),
        'image_masks':np.array_equal(a['image_masks'],np.stack([ref.image_masks[k] for k in IMAGE_KEYS],axis=1))}
    assert all(checks.values()), checks
    a['noise'] = rng.standard_normal((1,16,32)).astype(np.float32)
    a['task'] = np.array(task)
    path = HERE/f'fixtures/case{case}.npz'
    np.savez(path,**a)
    report['cases'].append({'case':case,'task':task,'episode':ep,'frame':i,'split':'train',
        'checks':checks,'fixture_sha256':sha(path)})
report['passed'] = True
write_report('input_equivalence.json', report)
print(json.dumps(report,indent=2))
