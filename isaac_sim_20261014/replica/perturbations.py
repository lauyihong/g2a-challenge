"""Explicit opt-in robustness interventions; deterministic, independent of demonstrations/policy."""
import copy
import numpy as np

def transform_scene(scene, options):
    from scipy.spatial.transform import Rotation
    result=copy.deepcopy(scene)
    p=np.array(result['block_poses'],dtype=float)
    original=p.copy(); center=p[:6,:2].mean(0)
    yaw=options.get('layout_yaw_deg',0.)
    shift=np.array(options.get('layout_shift_mm',[0.,0.]))/1000
    layer_shift=options.get('layer_shift_mm',0.)/1000
    layer_yaw=options.get('layer_yaw_deg',0.)
    rng=np.random.default_rng(options.get('perturb_seed',0))
    records=[]
    # Equal initial height defines a layer, including all blocks at that height.
    if layer_shift or layer_yaw:
        for z in np.unique(np.round(p[:,2],5)):
            ids=np.flatnonzero(np.isclose(p[:,2],z,atol=1e-5))
            delta=rng.uniform(-layer_shift,layer_shift,2)
            angle=float(rng.uniform(-layer_yaw,layer_yaw))
            r=Rotation.from_euler('z',angle,degrees=True)
            # Rotate each block about its own center: no large lever-arm displacement.
            p[ids,:2]+=delta
            p[ids,3:]=(r*Rotation.from_quat(p[ids,3:])).as_quat()
            records.append(dict(height_m=float(z),blocks=ids.tolist(),shift_m=delta.tolist(),yaw_deg=angle))
    if yaw or np.any(shift):
        r=Rotation.from_euler('z',yaw,degrees=True)
        p[:,:2]=(p[:,:2]-center)@r.as_matrix()[:2,:2].T+center+shift
        p[:,3:]=(r*Rotation.from_quat(p[:,3:])).as_quat()
    result['block_poses']=p.tolist()
    return result,dict(options=options,layers=records,original_block_poses=original.tolist(),applied_block_poses=p.tolist())

def apply_stage(stage, blockpaths, options):
    from pxr import Usd,UsdPhysics,UsdShade,Gf
    report={'mass':[],'friction':[],'lighting':[]}
    ms=options.get('mass_scale',1.); fs=options.get('friction_scale',1.)
    # Resolve the actual bound physics material, then override only in the anonymous session stage.
    materials={}
    for path in blockpaths:
        prim=stage.GetPrimAtPath(path)
        if ms != 1:
            a=UsdPhysics.MassAPI(prim).GetMassAttr();old=a.Get()
            if old is None or old<=0: raise ValueError('Explicit positive block mass required: '+path)
            a.Set(float(old*ms));report['mass'].append(dict(path=path,before=old,after=a.Get()))
            inertia=UsdPhysics.MassAPI(prim).GetDiagonalInertiaAttr();value=inertia.Get()
            if value is not None and min(value)>0:inertia.Set(Gf.Vec3f(*(np.array(value)*ms)))
        if fs != 1:
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    mat,_=UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial('physics')
                    if mat:
                        key=str(mat.GetPath())
                        if key not in materials:
                            # A private referenced material prevents altering robot/table friction.
                            private=UsdShade.Material.Define(stage,f'/Robustness/Material{len(materials)}')
                            private.GetPrim().GetReferences().AddInternalReference(mat.GetPath())
                            materials[key]=private
                            api=UsdPhysics.MaterialAPI(private.GetPrim())
                            for a in [api.GetStaticFrictionAttr(),api.GetDynamicFrictionAttr()]:
                                old=a.Get()
                                if old is None:raise ValueError('Missing authored friction: '+key)
                                a.Set(float(old*fs));report['friction'].append(dict(path=str(a.GetPath()),source=key,before=old,after=a.Get()))
                        UsdShade.MaterialBindingAPI.Apply(child).Bind(materials[key],bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
    if fs != 1 and not report['friction']:raise ValueError('No bound block physics materials found')
    ls=options.get('light_scale',1.);color=options.get('light_color',[1.,1.,1.])
    if ls != 1 or color != [1.,1.,1.]:
        for path in ['/Station/StationModel/StationLighting/TopWhitePlaneLight','/ReplicaFill']:
            prim=stage.GetPrimAtPath(path);a=prim.GetAttribute('inputs:intensity');old=a.Get();a.Set(float(old*ls))
            prim.GetAttribute('inputs:color').Set(Gf.Vec3f(*color))
            report['lighting'].append(dict(path=path,before=old,after=a.Get(),color=color))
    return report
