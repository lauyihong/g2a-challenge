"""Process-local reconstruction of the approved fresh_all_maps material preview."""
import hashlib

def rebuild(env):
    from pxr import Usd, UsdGeom, UsdShade, Sdf
    stage = env.stage
    old_target = stage.GetEditTarget()
    layer = Sdf.Layer.CreateAnonymous('rebuilt_wood_preview_v1')
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    stage.SetEditTarget(layer)
    records = []
    for e in range(env.n):
        prims = list(Usd.PrimRange(stage.GetPrimAtPath(f'/World/envs/env_{e}/Blocks')))
        wood = [UsdShade.Shader(p) for p in prims if p.IsA(UsdShade.Shader) and p.GetAttribute('info:id').Get() == 'UsdPreviewSurface']
        assert len(wood) == 48, (e, len(wood))
        bindings = [(p, UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]) for p in prims
                    if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset)]
        geometry = {str(p.GetPath()): {a.GetName():str(a.Get()) for a in p.GetAttributes()} for p in prims if p.IsA(UsdGeom.Mesh)}
        replacements = {}; textures = {}; attributes = 0
        for i, old in enumerate(wood):
            source_path = old.GetPath().GetParentPath()
            mat = UsdShade.Material.Define(stage, f'/World/RebuiltWoodPreview/env_{e}/M{i}')
            for src in list(Usd.PrimRange(stage.GetPrimAtPath(source_path))):
                if src.GetPath() == source_path: continue
                dst = stage.DefinePrim(src.GetPath().ReplacePrefix(source_path,mat.GetPath()),src.GetTypeName())
                for attr in src.GetAttributes():
                    target = dst.CreateAttribute(attr.GetName(),attr.GetTypeName(),attr.IsCustom())
                    value = attr.Get()
                    if isinstance(value,Sdf.AssetPath):
                        assert value.resolvedPath, str(attr.GetPath())
                        textures[str(attr.GetPath())] = value.resolvedPath
                        value = Sdf.AssetPath(value.resolvedPath)
                    if value is not None:
                        target.Set(value)
                        if isinstance(value,Sdf.AssetPath):
                            assert target.Get().path == value.path
                        else:
                            assert target.Get() == value, str(attr.GetPath())
                    connections = [c.ReplacePrefix(source_path,mat.GetPath()) for c in attr.GetConnections()]
                    target.SetConnections(connections)
                    assert list(target.GetConnections()) == connections
                    attributes += 1
            sh = UsdShade.Shader(stage.GetPrimAtPath(old.GetPath().ReplacePrefix(source_path,mat.GetPath())))
            sh.CreateOutput('surface',Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
            replacements[str(source_path)] = mat
        bound_records = []
        for p, oldmat in bindings:
            if oldmat:
                mat = replacements[str(oldmat.GetPath())]
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat,UsdShade.Tokens.strongerThanDescendants)
                actual,_ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                assert actual.GetPath() == mat.GetPath()
                bound_records.append(dict(prim=str(p.GetPath()), original=str(oldmat.GetPath()), preview=str(mat.GetPath())))
        after = {str(p.GetPath()): {a.GetName():str(a.Get()) for a in p.GetAttributes()} for p in prims if p.IsA(UsdGeom.Mesh)}
        assert geometry == after, 'geometry/normals/UV attributes changed'
        records.append(dict(env=e, material_count=len(replacements), copied_attributes=attributes,
                            bindings=bound_records, resolved_textures=textures, geometry_normals_uv_unchanged=True))
    stage.SetEditTarget(old_target)
    # Keep the anonymous layer alive until process exit; never save or unload a live physics stage.
    env._rebuilt_preview_layer = layer
    return dict(profile='rebuilt_wood_ao_off_preview_v1', process_only=True, evaluation_approved=False,
                algorithm='fresh_all_maps full graph copy, resolved asset paths, remapped connections, explicit bindings',
                script_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest(), environments=records)
