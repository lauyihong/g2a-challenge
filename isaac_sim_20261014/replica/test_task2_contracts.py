"""Small meaningful checks of metrics, perturbation defaults/bounds, and frozen integrator."""
import ast,json,pathlib,argparse
import numpy as np
from episode_metrics import EpisodeMetrics
from perturbations import transform_scene
from runtime_options import add_options,validate,perturbations,frozen_config
root=pathlib.Path(__file__).resolve().parent
a=ast.parse((root/'replica_env.py').read_text());b=ast.parse((root/'replica_fast_env.py').read_text())
def methods(tree):return {m.name:ast.dump(m,include_attributes=False) for node in tree.body if isinstance(node,ast.ClassDef) for m in node.body if isinstance(m,ast.FunctionDef)}
ma,mb=methods(a),methods(b)
unchanged=['vector','command','step','state','blocks','contact_forces','eef','status']
assert all(ma[x]==mb[x] for x in unchanged)
parser=argparse.ArgumentParser();add_options(parser);args=parser.parse_args([]);validate(args);frozen_config()
scene=json.loads((root.parent/'reference/closed_loop/scenes/000046.json').read_text())
new,report=transform_scene(scene,perturbations(args));assert new==scene
args.layout_shift_mm=[15,-15];args.layout_yaw_deg=10;args.layer_shift_mm=8;args.layer_yaw_deg=5;validate(args)
x,r=transform_scene(scene,perturbations(args));y,_=transform_scene(scene,perturbations(args));assert x==y and x!=scene
assert x['qpos']==scene['qpos']
for layer in r['layers']:
 assert max(map(abs,layer['shift_m']))<=.008 and abs(layer['yaw_deg'])<=5
for key,value in [('layout_shift_mm',[15.01,0]),('layout_yaw_deg',10.01),('layer_shift_mm',8.01),('layer_yaw_deg',5.01),('mass_scale',0),('friction_scale',-1)]:
 old=getattr(args,key);setattr(args,key,value)
 try:validate(args)
 except AssertionError:pass
 else:raise AssertionError('Bad bound accepted: '+key)
 setattr(args,key,old)
initial=np.array(scene['block_poses']);q=np.array(scene['qpos']);q[[7,15]]=.08;m=EpisodeMetrics(initial,q)
blocks=initial.copy();blocks[6:,2]+=.03
cf=np.zeros((2,2,2,3));cf[1,:,:,2]=.1
# Four steps are insufficient; the fifth is a 0.5s confirmed bilateral lift.
for i in range(4):m.update(i+1,q,blocks,cf)
assert not m.summary(blocks)['both_blocks_grasped'];m.update(5,q,blocks,cf);assert m.summary(blocks)['both_blocks_grasped']
for i,w in enumerate([.04,.08,.04,.08,.04]):
 q[15]=w;m.update(6+i,q,blocks,cf)
assert m.summary(blocks)['gripper_closes_after_second_release']==1
blocks[2,0]+=.011;m.update(20,q,blocks,cf)
assert m.summary(blocks)['non_target_blocks_moved_over_10mm']==[2]
print(json.dumps(dict(frozen_integrator_methods_identical=unchanged,defaults_bitwise_scene_equal=True,perturbation_bounds='pass',metrics_sequence='pass')))
