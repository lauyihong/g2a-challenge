from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False})
from replica_env import Replica,W
import json,numpy as np,omni.physx
e=Replica(app);scene=json.loads((W/'reference/closed_loop/scenes/000046.json').read_text());e.reset(scene)
print('PHYSX_UPDATE_DOC',omni.physx.get_physx_interface().update_transformations.__doc__,flush=True)
print('ARTVIEW', [x for x in dir(e.arms[0]._physics_view) if any(k in x for k in ['transform','kinematic','link'])],flush=True)
from isaacsim.core.simulation_manager import SimulationManager
sv=SimulationManager.get_physics_sim_view()
print('SIMVIEW',[x for x in dir(sv) if any(k in x for k in ['kinematic','flush'])],flush=True)
def report(tag):
 print(tag,'eef',e.eef(),'linktf',e.arms[0]._physics_view.get_link_transforms(),flush=True)
report('before')
sv.flush();sv.update_articulations_kinematic()
omni.physx.get_physx_interface().update_transformations(False,True,True,False)
report('flushed')
e.step(scene['qpos']);e.sim.render();report('stepped')
from PIL import Image
for name,im in e.images().items():Image.fromarray(im).save(W/'replica/results'/('probe_'+name+'.png'))
app.close()
