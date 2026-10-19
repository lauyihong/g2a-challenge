"""Where do rendered poses come from? Compare a moving block's pose in physics tensors, USD and Fabric (debug only)."""
import json
from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config()); kw.update({'active_gpu': 0, 'physics_gpu': 0, 'multi_gpu': False})
app = SimulationApp(kw)
import carb, h5py, numpy as np, omni.physx, omni.usd
from pxr import UsdGeom
scene = json.loads((V.V / 'scenes' / '000046.json').read_text())
cmd = h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scene['source_file'], 'r')['leader/qpos'][:]
env = V.V007(app, num_envs=1); env.reset([scene])
st = carb.settings.get_settings()
print('SETTINGS', {k: st.get(k) for k in ['/physics/updateToUsd', '/physics/suppressReadback', '/physics/fabricEnabled', '/physics/updateVelocitiesToUsd', '/app/useFabricSceneDelegate']}, flush=True)
def report(tag):
    import usdrt
    phys = env.blocks()[0, 6, :3] * 1000
    usd = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(env.stage.GetPrimAtPath('/World/envs/env_0/Blocks/block6')).ExtractTranslation())
    fs = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
    fp = fs.GetPrimAtPath('/World/envs/env_0/Blocks/block6')
    names = [str(a.GetName()) for a in fp.GetAttributes()] if fp else []
    fw = fp.GetAttribute('omni:fabric:worldMatrix').Get() if fp and fp.HasAttribute('omni:fabric:worldMatrix') else None
    link = '/World/envs/env_0/Station/' + V.ROBOT['back'] + '/link4'
    lu = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(env.stage.GetPrimAtPath(link)).ExtractTranslation())
    print('POSE', tag, 'phys', phys.round(2).tolist(), 'usd', usd.round(2).tolist(), 'fabric', None if fw is None else [round(fw[3][i], 2) for i in range(3)], 'fabric attrs', [n for n in names if 'fabric' in n or 'xform' in n][:8], 'link4 usd', lu.round(1).tolist(), flush=True)
report('reset')
for i in range(450):
    env.step(cmd[i][None])
report('f450 before sync (no app.update)')
omni.physx.get_physx_interface().update_transformations(True, True, True, False)
report('f450 after sync')
app.update()
report('f450 after app.update')
app.close()
