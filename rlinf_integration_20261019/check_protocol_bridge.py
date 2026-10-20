"""CPU synthetic protocol checks against original pure service methods.

No simulator, sockets, demonstrations, model inference or environment writes.
"""
from common import *
import ast
import types
import importlib.util
import numpy as np
from PIL import Image
from tower_adapter import TowerAdapter, CAMERAS, to_v007_actions

service=ROOT/'deployment/task_mt_20261017/serve_mt.py'
base=ROOT/'closed_loop_20261012/tower_current_adapter.py'
track_path=ROOT/'closed_loop_20261012/task3-2_track_10hz.json'
track=json.loads(track_path.read_text())
spec=importlib.util.spec_from_file_location('tower_frozen_mt_prompt', ROOT/'comparison_mt/mt_prompt.py')
mt_prompt=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt_prompt)
env={'np':np,'Image':Image,'A':types.SimpleNamespace(CAMERAS=CAMERAS),'mt_prompt':mt_prompt,
     'CAMERA_TRANSFORMS':{'left_back_camera':'rotate_180','right_front_camera':'rotate_180',
                          'left_wrist_camera':'identity','back_wrist_camera':'identity'}}
def extract(path,cls_name,method_name):
    nodes=ast.parse(path.read_text()).body
    if cls_name:
        nodes=next(n for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls_name).body
    method=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==method_name)
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),env)
    return env[method_name]
prepare=extract(base,'Candidate','prepare')
bounded=extract(base,'Candidate','bounded')
extract(service,None,'oriented')
model_inputs=extract(service,'MTCandidate','model_inputs')
adapter=TowerAdapter(HERE/'models/mt30000',HERE/'cache/openpi/big_vision/paligemma_tokenizer.model')
task=track['variants'][0]['id']
dummy=types.SimpleNamespace(track=track,predictor=types.SimpleNamespace(active={task:True}),
    lo=np.asarray(track['action_lower'],dtype='<f4'),hi=np.asarray(track['action_upper'],dtype='<f4'))
dummy.prepare=lambda obs:prepare(dummy,obs)
rng=np.random.default_rng(991)
obs=dict(schema=track['observation_schema'],task_variant=task,instruction=track['variants'][0]['instruction'],
    step_index=0,sim_time_s=0.0,joint_positions=rng.uniform(-0.5,0.5,(2,7)).astype('<f4'),
    gripper_widths_m=np.array([.05,.09],dtype='<f4'),
    images={c:rng.integers(0,256,(*hw,3),dtype=np.uint8) for c,hw in track['cameras'].items()})
rgb,state,tasks,prompts=model_inputs(dummy,obs)
reference=adapter.encode(rgb,state,prompts)
actual=adapter.from_official_observation(obs)
checks={k:np.array_equal(v,reference[k]) for k,v in actual.items()}
assert all(checks.values())
poisoned=dict(obs,block_poses=object(),target_mapping=object(),future_actions=object(),phase=object())
assert all(np.array_equal(v,adapter.from_official_observation(poisoned)[k]) for k,v in actual.items())
raw=rng.uniform(-4,4,(16,18)).astype(np.float32)
wire=to_v007_actions(raw,track)
old,_=bounded(dummy,raw)
assert np.array_equal(wire,old)
output=rng.standard_normal((1,16,32)).astype(np.float32)
decoded=adapter.decode(output,[task])
expected=output[:,:,:18]*adapter.norm['action_scale']+adapter.norm['action_center']
inactive=~adapter.norm['active_'+task].astype(bool)
expected[0][:,inactive]=adapter.norm['action_mean_'+task][inactive]
assert np.array_equal(decoded,expected)
write_report('protocol_bridge.json',dict(utc=now(),passed=True,input_checks=checks,
    ignored_extra_privileged_keys=True,wire_actions_bit_exact=True,denormalization_bit_exact=True,
    input_resolution=[480,640],model_cameras=3,model_horizon=16,model_width=32,
    dataset_width=18,wire_width=16,dt_s=.1,
    source_sha256={str(p):sha(p) for p in [service,base,track_path]},
    scope='Synthetic static protocol bridge only; no live v007 / websocket / RL runtime verification'))
print('PROTOCOL_BRIDGE_PASS',flush=True)
