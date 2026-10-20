"""Temporary rendering-only material/normal ablations; no physics or policy."""
import argparse, hashlib, json, pathlib, sys, time
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument('--gpu', type=int, required=True); args = ap.parse_args()
R = pathlib.Path('/root/autodl-tmp/tower_sim')
OUT = R/'scene_inspection_20261019/alignment/side_shading_train000001_v2'
sys.path.insert(0, str(R/'precision_20261019/devset'))
import run_dev_v007 as guard
guard.check_v007()
scene_path = R/'v007/scenes/000001.json'
scene = json.loads(scene_path.read_text()); assert scene['split'] == 'train'
scene_hash = hashlib.sha256(scene_path.read_bytes()).hexdigest()
OUT.mkdir(exist_ok=False)
def deny(event, params):
    if event == 'open' and params and isinstance(params[0], (str, bytes)):
        p = str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p: raise PermissionError('no_demonstration_access')
sys.addaudithook(deny)
sys.path.insert(0, str(R/'v007'))
from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config()); kw.update(active_gpu=args.gpu, physics_gpu=args.gpu, multi_gpu=False)
app = SimulationApp(kw)
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt
import numpy as np, carb
from PIL import Image
env = V.V007(app, num_envs=1); env.reset([scene])
q0 = env.qpos().copy(); b0 = env.blocks().copy()
stage = env.stage; original_target = stage.GetEditTarget()
st = carb.settings.get_settings(); ao = st.get('/rtx/ambientOcclusion/enabled')
st.set('/rtx/ambientOcclusion/enabled', False)
prims = list(Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/Blocks')))
meshes = [UsdGeom.Mesh(p) for p in prims if p.IsA(UsdGeom.Mesh)]
assert len(meshes) == 8
original_materials = [(p, UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]) for p in prims
                      if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset)]
original_normals = [(m, m.GetNormalsAttr().Get(), m.GetNormalsInterpolation()) for m in meshes]
report = dict(status='running', scene_sha256=scene_hash, physics_steps=0, policy_called=False,
              evaluation_approved=False, v007_pins=guard.PINNED_V007_SHA256, variants={}, mesh_diagnostics=[])
geometry_normals = {}
for m in meshes:
    points = np.asarray(m.GetPointsAttr().Get(), dtype=float)
    indices = list(m.GetFaceVertexIndicesAttr().Get()); counts = list(m.GetFaceVertexCountsAttr().Get())
    authored = np.asarray(m.GetNormalsAttr().Get(), dtype=float)
    normals = []; faces = []; start = 0
    for count in counts:
        ids = indices[start:start+count]; pts = points[ids]
        n = np.cross(pts[1]-pts[0], pts[2]-pts[0]); n /= np.linalg.norm(n)
        if m.GetOrientationAttr().Get() == 'leftHanded': n = -n
        normals.extend([n.tolist()]*count)
        faces.append(dict(indices=ids, geometric_normal=n.tolist(), authored=authored[start:start+count].tolist()))
        start += count
    geometry_normals[str(m.GetPath())] = normals
    report['mesh_diagnostics'].append(dict(path=str(m.GetPath()), points=points.tolist(), faces=faces,
        normals_interpolation=m.GetNormalsInterpolation(),
        primvars_normals=str(m.GetPrim().GetAttribute('primvars:normals').Get()) if m.GetPrim().HasAttribute('primvars:normals') else None,
        max_authored_geometric_l2=float(np.max(np.linalg.norm(np.array(normals)-authored, axis=1)))))
def capture(name, description):
    t = time.time(); images = env.images(updates=64)
    assert np.array_equal(q0, env.qpos()) and np.array_equal(b0, env.blocks())
    folder = OUT/name; folder.mkdir()
    for cam in V.CAMERAS:
        Image.fromarray(V.V007.dataset_view(cam, images[(0,cam)])).save(folder/f'{cam}.png')
    report['variants'][name] = dict(description=description, ao=st.get('/rtx/ambientOcclusion/enabled'), wall_s=time.time()-t)
    (OUT/'report.json').write_text(json.dumps(report, indent=2)); print('CAPTURED', name, flush=True)
def gray_layer():
    layer = Sdf.Layer.CreateAnonymous('side_shading_diagnostic')
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    stage.SetEditTarget(layer)
    mat = UsdShade.Material.Define(stage, '/World/SideShadingDiagnosticGray')
    sh = UsdShade.Shader.Define(stage, '/World/SideShadingDiagnosticGray/Shader')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.5,.5,.5))
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.)
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    sh.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    sh.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0,0,0))
    sh.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
    for p in prims:
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    for p in prims:
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset):
            bound, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            assert bound.GetPath() == mat.GetPath(), str(p.GetPath())
    return layer
capture('original_ao_off', 'Original wood materials and authored mesh normals; AO off')
layer = gray_layer()
capture('gray_authored_normals', 'Uniform gray diffuse material, roughness=1, specular=0; original geometry and normals')
for m in meshes:
    if m.GetPrim().HasAttribute('primvars:normals'):
        m.GetPrim().GetAttribute('primvars:normals').Block()
    ns = geometry_normals[str(m.GetPath())]
    m.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*n) for n in ns]))
    m.SetNormalsInterpolation('faceVarying')
capture('gray_geometric_normals', 'Gray material; normals computed per triangle from unchanged vertices')
for m in meshes:
    ns = np.array(geometry_normals[str(m.GetPath())]); snapped = np.zeros_like(ns)
    axes = np.argmax(np.abs(ns), axis=1); snapped[np.arange(len(ns)), axes] = np.sign(ns[np.arange(len(ns)), axes])
    m.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*n) for n in snapped]))
capture('gray_axis_normals', 'Diagnostic only: gray with nearest local-axis shading normals; vertices unchanged')
for p, mat in original_materials:
    if mat: UsdShade.MaterialBindingAPI(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    else: UsdShade.MaterialBindingAPI(p).UnbindDirectBinding()
for m, ns, interp in original_normals:
    m.GetNormalsAttr().Set(ns); m.SetNormalsInterpolation(interp)
capture('original_restored_ao_off', 'Original effective material bindings and authored normals restored in anonymous layer; AO off')
wood_shaders = [UsdShade.Shader(p) for p in prims if p.IsA(UsdShade.Shader) and p.GetAttribute('info:id').Get() == 'UsdPreviewSurface']
assert len(wood_shaders) == 48, len(wood_shaders)
saved_inputs = []
for sh in wood_shaders:
    inp = sh.GetInput('diffuseColor'); attr = inp.GetAttr()
    saved_inputs.append((attr, attr.Get(), list(attr.GetConnections())))
    attr.SetConnections([]); attr.Set(Gf.Vec3f(.5,.5,.5))
capture('flat_basecolor_original_reflection', 'Only wood diffuseColor replaced by constant gray; original roughness, normal maps and reflection remain')
for attr, value, connections in saved_inputs:
    if value is None: attr.Clear()
    else: attr.Set(value)
    attr.SetConnections(connections)
saved_matte_inputs = []
for sh in wood_shaders:
    for name, typ, value in [('roughness',Sdf.ValueTypeNames.Float,1.),('useSpecularWorkflow',Sdf.ValueTypeNames.Int,1),
                             ('specularColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(0,0,0)),
                             ('metallic',Sdf.ValueTypeNames.Float,0.),('normal',Sdf.ValueTypeNames.Normal3f,Gf.Vec3f(0,0,1))]:
        inp = sh.GetInput(name)
        old = inp.GetAttr().Get() if inp else None
        connections = list(inp.GetAttr().GetConnections()) if inp else []
        inp = sh.CreateInput(name, typ); attr = inp.GetAttr()
        saved_matte_inputs.append((attr, old, connections))
        attr.SetConnections([]); attr.Set(value)
capture('original_basecolor_matte', 'Original wood diffuseColor; roughness=1, specular=0, metallic=0, tangent normal=(0,0,1)')
for attr, value, connections in saved_matte_inputs:
    if value is None: attr.Clear()
    else: attr.Set(value)
    attr.SetConnections(connections)
for m, diag in zip(meshes, report['mesh_diagnostics']):
    assert np.array_equal(np.asarray(m.GetPointsAttr().Get(),dtype=float), np.array(diag['points']))
stage.SetEditTarget(original_target)
st.set('/rtx/ambientOcclusion/enabled', ao)
guard.check_v007(); assert hashlib.sha256(scene_path.read_bytes()).hexdigest() == scene_hash
report.update(status='complete', state_unchanged=True, frozen_files_unchanged=True, vertices_unchanged=True,
              diagnostic_layer_process_only=True, original_materials_normals_restored=True)
report['files'] = {str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*.png')}
(OUT/'report.json').write_text(json.dumps(report, indent=2)); print('SIDE_SHADING_DONE', flush=True)
app.close()
