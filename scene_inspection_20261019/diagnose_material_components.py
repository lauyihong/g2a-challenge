"""Fresh shader graphs to isolate wood color, roughness and normal maps."""
from pathlib import Path
source = Path(__file__).with_name('diagnose_side_shading.py').read_text()
prefix = source.split("capture('original_ao_off',")[0]
prefix = prefix.replace('side_shading_train000001_v2', 'material_components_train000001_v2')
exec(compile(prefix, str(Path(__file__)), 'exec'))
import zipfile
wood = [UsdShade.Shader(p) for p in prims if p.IsA(UsdShade.Shader) and p.GetAttribute('info:id').Get() == 'UsdPreviewSurface']
assert len(wood) == 48
layer = Sdf.Layer.CreateAnonymous('fresh_material_components')
stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier); stage.SetEditTarget(layer)
def variant(name, mode):
    replacements = {}
    for i, old in enumerate(wood):
        material_path = old.GetPath().GetParentPath()
        mat = UsdShade.Material.Define(stage, f'/World/MaterialComponentDiagnostic/{name}/M{i}')
        # Material networks must be self-contained; remap the full texture/UV graph.
        for src in list(Usd.PrimRange(stage.GetPrimAtPath(material_path))):
            if src.GetPath() == material_path: continue
            dst = stage.DefinePrim(src.GetPath().ReplacePrefix(material_path,mat.GetPath()),src.GetTypeName())
            for attr in src.GetAttributes():
                target = dst.CreateAttribute(attr.GetName(),attr.GetTypeName(),attr.IsCustom())
                value = attr.Get()
                if isinstance(value,Sdf.AssetPath):
                    assert value.resolvedPath, str(attr.GetPath())
                    value = Sdf.AssetPath(value.resolvedPath)
                if value is not None: target.Set(value)
                target.SetConnections([c.ReplacePrefix(material_path,mat.GetPath()) for c in attr.GetConnections()])
        sh = UsdShade.Shader(stage.GetPrimAtPath(old.GetPath().ReplacePrefix(material_path,mat.GetPath())))
        def constant(key, typ, val):
            inp = sh.CreateInput(key, typ); inp.GetAttr().SetConnections([]); inp.Set(val)
        if mode != 'all':
            if mode != 'color': constant('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(.5,.5,.5))
            if mode != 'roughness':
                constant('roughness',Sdf.ValueTypeNames.Float,1.)
                constant('useSpecularWorkflow',Sdf.ValueTypeNames.Int,1)
                constant('specularColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(0,0,0))
                constant('metallic',Sdf.ValueTypeNames.Float,0.)
            if mode != 'normal': sh.GetPrim().RemoveProperty('inputs:normal')
        sh.CreateOutput('surface',Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        replacements[str(material_path)] = mat
    for p, oldmat in original_materials:
        if oldmat:
            mat = replacements[str(oldmat.GetPath())]
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat,UsdShade.Tokens.strongerThanDescendants)
            actual,_ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            assert actual.GetPath() == mat.GetPath()
    capture(name, 'Fresh shader graph component mode='+mode+'; all AO off, unchanged geometry/normals/lights')
capture('original', 'Original wood materials, AO off')
variant('fresh_all_maps', 'all')
variant('color_only_matte', 'color')
variant('gray_roughness_only', 'roughness')
variant('gray_normal_only_matte', 'normal')
variant('gray_no_maps_matte', 'none')
texdir = OUT/'textures'; texdir.mkdir()
manifest = {}
with zipfile.ZipFile(R/'assets/station/aliyun-rtx-training.usdz') as z:
    for p in prims:
        if '/block0/' not in str(p.GetPath()): continue
        attr = p.GetAttribute('inputs:file')
        if not attr: continue
        file = attr.Get(); name = str(p.GetPath()).split('/Looks/')[-1].replace('/','_')+'.png'
        raw = z.read(file.path); (texdir/name).write_bytes(raw)
        manifest[name] = dict(asset=file.path, sha256=hashlib.sha256(raw).hexdigest())
report['textures'] = manifest
guard.check_v007(); assert hashlib.sha256(scene_path.read_bytes()).hexdigest() == scene_hash
assert np.array_equal(q0,env.qpos()) and np.array_equal(b0,env.blocks())
report.update(status='complete',state_unchanged=True,frozen_files_unchanged=True,diagnostic_layer_process_only=True)
report['files'] = {str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*.png')}
(OUT/'report.json').write_text(json.dumps(report,indent=2)); print('MATERIAL_COMPONENTS_DONE',flush=True)
app.close()
