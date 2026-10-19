"""PhysX replica. Inputs are read-only; all edits are in an anonymous session stage.
SI world coordinates. No demonstration files are read by this environment.
"""
import json,pathlib
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf,Sdf,UsdLux
import omni.usd
W=pathlib.Path('/root/autodl-tmp/tower_sim')
ROOT='/Station'

class Replica:
 def __init__(self,app,config=None,options=None):
  self.options=options or {};self.app=app;self.cfg=config or {};self.hz=self.cfg.get('physics_hz',120)
  self.mapping=json.loads((W/'reference/simulation/mapping.json').read_text())
  self.profile=json.loads((W/'reference/simulation/asset_jenga_replay_profile_v1.json').read_text())
  ctx=omni.usd.get_context();ctx.new_stage();self.stage=s=ctx.get_stage()
  UsdGeom.SetStageMetersPerUnit(s,1);UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
  p=UsdGeom.Xform.Define(s,ROOT);p.GetPrim().GetReferences().AddReference(str(W/'assets/station/station.usdz'))
  p.AddScaleOp().Set(Gf.Vec3f(.001))
  self.path=lambda x:x.replace('/PNP_DUALD1200_STATION',ROOT)
  for prim in list(s.Traverse()):
   if prim.IsA(UsdGeom.Xformable) and UsdGeom.Xformable(prim).GetResetXformStack():
    x=UsdGeom.Xformable(prim);m=x.GetLocalTransformation();m=m*Gf.Matrix4d().SetScale(.001)
    x.ClearXformOpOrder();x.AddTransformOp(opSuffix='si_normalization').Set(m);x.SetResetXformStack(True)
  self.aroots=[self.path(self.mapping['bodies'][arm+'_base_link']).rsplit('/',1)[0] for arm in ['left','back']]
  for p in list(s.Traverse()):
   if p.IsA(UsdPhysics.Joint):
    if p.GetName().startswith('joint'):
     p.GetAttribute('physics:lowerLimit').Set(-360.);p.GetAttribute('physics:upperLimit').Set(360.)
     drv=UsdPhysics.DriveAPI(p,'angular');cfg=self.profile['arm_parameters'][p.GetName()]
     if self.cfg.get('gain_mode')=='authored_runtime':
      drv.GetStiffnessAttr().Set(drv.GetStiffnessAttr().Get()/np.rad2deg(1));drv.GetDampingAttr().Set(drv.GetDampingAttr().Get()/np.rad2deg(1))
     else:
      drv.GetStiffnessAttr().Set(cfg['kp_authored_usd_per_degree']);drv.GetDampingAttr().Set(cfg['kv_authored_usd_per_degree'])
     drv.GetMaxForceAttr().Set(100.)
    if p.IsA(UsdPhysics.PrismaticJoint):
     for name in ['physics:lowerLimit','physics:upperLimit','drive:linear:physics:targetPosition','state:linear:physics:position']:
      a=p.GetAttribute(name)
      if a and a.Get() is not None:a.Set(a.Get()*.001)
     if p.GetName()!='gripper':
      drv=UsdPhysics.DriveAPI(p,'linear');drv.GetStiffnessAttr().Set(800.);drv.GetDampingAttr().Set(20.);drv.GetMaxForceAttr().Set(22.)
    for typ in ['angular','linear']:
     a=p.GetAttribute('state:'+typ+':physics:velocity')
     if a:a.Set(0.)
   if p.HasAPI(UsdPhysics.ArticulationRootAPI):
    a=PhysxSchema.PhysxArticulationAPI.Apply(p);a.CreateEnabledSelfCollisionsAttr(False);a.CreateSolverPositionIterationCountAttr(32);a.CreateSolverVelocityIterationCountAttr(4)
  # Six authored foundations exist, but there are no two moving blocks in station.
  s.GetPrimAtPath(ROOT+'/ReplayTaskBlocks').SetActive(False)
  self.blockpaths=[]
  source='/PNP_DUALD1200_STATION/ReplayTaskBlocks/Foundation01'
  for i in range(8):
   path=f'/Blocks/block{i}';p=UsdGeom.Xform.Define(s,path).GetPrim();p.GetReferences().AddReference(str(W/'assets/station/station.usdz'),source)
   x=UsdGeom.Xformable(p);x.ClearXformOpOrder();x.AddTransformOp(opSuffix='reset').Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(0,0,1+i*.1)))
   rb=UsdPhysics.RigidBodyAPI.Apply(p);rb.CreateKinematicEnabledAttr(i<6)
   self.blockpaths.append(path)
  for name,d in self.mapping['cameras'].items():
   cam=UsdGeom.Camera.Define(s,'/Observation/'+name);src=UsdGeom.Camera(s.GetPrimAtPath(self.path(d['usd'])))
   for attr in src.GetPrim().GetAttributes():
    if attr.GetName().startswith(('xform','visibility')):continue
    if attr.HasAuthoredValue():cam.GetPrim().CreateAttribute(attr.GetName(),attr.GetTypeName()).Set(attr.Get())
   for schema in src.GetPrim().GetAppliedSchemas():cam.GetPrim().AddAppliedSchema(schema)
   cam.GetClippingRangeAttr().Set(Gf.Vec2f(.01 if 'wrist' in name else .001,10.))
   cam.AddTransformOp()
  render_cfg=self.cfg.get('render',{})
  light=s.GetPrimAtPath(ROOT+'/StationModel/StationLighting/TopWhitePlaneLight')
  light.GetAttribute('inputs:enableColorTemperature').Set(render_cfg.get('temperature',False))
  light.GetAttribute('inputs:intensity').Set(float(render_cfg.get('key_intensity',3000)))
  dome=UsdLux.DomeLight.Define(s,'/ReplicaFill');dome.CreateColorAttr(Gf.Vec3f(1));dome.CreateIntensityAttr(float(render_cfg.get('dome_intensity',400)))
  from perturbations import apply_stage
  self.perturb_stage_report=apply_stage(s,self.blockpaths,self.options)
  from isaacsim.core.api import SimulationContext
  from isaacsim.core.prims import Articulation,RigidPrim
  self.sim=SimulationContext(physics_dt=1/self.hz,rendering_dt=1/30,stage_units_in_meters=1,backend='numpy')
  self.sim.initialize_physics()
  self.arms=[]
  for root in self.aroots:
   a=Articulation(root+'/root_joint',reset_xform_properties=False);a.initialize();self.arms.append(a)
  self.bview=RigidPrim('/Blocks/block[0-7]',reset_xform_properties=False);self.bview.initialize()
  self.contact_views=[]
  if self.cfg.get('contact_reporting',False):
   for root in self.aroots:
    cv=RigidPrim(root+'/gripper_link[1-2]',reset_xform_properties=False,disable_stablization=False,contact_filter_prim_paths_expr=['/Blocks/block6','/Blocks/block7'],max_contact_count=256)
    cv.initialize();self.contact_views.append(cv)
  print('DOFS',self.arms[0].dof_names,flush=True)
  self.ids=[{name:i for i,name in enumerate(a.dof_names)} for a in self.arms]
  self.ann={};self.t=0
  c=UsdGeom.XformCache()
  print('TRANSFORMS',[(p,np.array(c.GetLocalToWorldTransform(s.GetPrimAtPath(p))).tolist()) for p in [ROOT,self.aroots[0],self.aroots[0]+'/base_link','/Blocks/block0']],flush=True)
  print('GAINS',self.arms[0].get_gains(),flush=True)
  if 'kp' in self.cfg:
   for ai,a in enumerate(self.arms):
    kp,kd=a.get_gains()
    for j in range(7):kp[0,self.ids[ai][f'joint{j+1}']]=self.cfg['kp'][ai][j];kd[0,self.ids[ai][f'joint{j+1}']]=self.cfg['kd'][ai][j]
    a.set_gains(kp,kd)
 def vector(self,q,arm):
  v=np.zeros((1,self.arms[arm].num_dof),np.float32);ids=self.ids[arm]
  for j in range(7):v[0,ids[f'joint{j+1}']]=q[arm*8+j]
  v[0,ids['gripper_joint1']]=q[arm*8+7]/2;v[0,ids['gripper_joint2']]=-q[arm*8+7]/2
  if 'gripper' in ids:v[0,ids['gripper']]=q[arm*8+7]
  return v
 def reset(self,scene):
  from perturbations import transform_scene
  scene,self.perturb_scene_report=transform_scene(scene,self.options)
  self.initial=np.asarray(scene['block_poses']);q=np.asarray(scene['qpos'])
  self.filtered=q.copy()
  for i,a in enumerate(self.arms):
   v=self.vector(q,i);a.set_joint_positions(v);a.set_joint_velocities(v*0);a.set_joint_position_targets(v)
  for i,p in enumerate(self.blockpaths[:6]):
   from scipy.spatial.transform import Rotation
   m=np.eye(4);m[:3,:3]=Rotation.from_quat(self.initial[i,3:]).as_matrix();m[:3,3]=self.initial[i,:3]
   self.stage.GetPrimAtPath(p).GetAttribute('xformOp:transform:reset').Set(Gf.Matrix4d(m.T.tolist()))
  self.bview.set_world_poses(self.initial[:,:3],self.initial[:,[6,3,4,5]])
  self.bview.set_velocities(np.zeros((2,6),np.float32),indices=np.array([6,7]));self.t=0
  from isaacsim.core.simulation_manager import SimulationManager
  import omni.physx
  SimulationManager.get_physics_sim_view().update_articulations_kinematic()
  omni.physx.get_physx_interface().update_transformations(False,True,True,False)
  self.sim.render()
  return self.state()
 def command(self,q):
  for i,a in enumerate(self.arms):a.set_joint_position_targets(self.vector(q,i))
 def step(self,q,dt=1/30):
  tau=self.cfg.get('arm_filter_tau_s')
  if tau is None:
   self.command(q)
   for _ in range(round(dt*self.hz)):self.sim.step(render=False)
  else:
   tt=np.r_[tau[0],0,tau[1],0];alpha=np.where(tt>0,1-np.exp(-1/self.hz/np.maximum(tt,1e-12)),1)
   for _ in range(round(dt*self.hz)):
    self.filtered+=(np.asarray(q)-self.filtered)*alpha;self.command(self.filtered);self.sim.step(render=False)
  self.t+=dt
  return self.state()
 def state(self):
  q=[]
  for a,ids in zip(self.arms,self.ids):
   v=a.get_joint_positions()[0];q.extend(v[[ids[f'joint{j+1}'] for j in range(7)]]);q.append(v[ids['gripper_joint1']]-v[ids['gripper_joint2']])
  return np.asarray(q)
 def blocks(self):
  p,q=self.bview.get_world_poses();return np.c_[p,q[:,[1,2,3,0]]]
 def contact_forces(self):
  return np.array([a.get_contact_force_matrix(dt=1/self.hz) for a in self.contact_views])
 def eef(self):
  import omni.physx
  omni.physx.get_physx_interface().update_transformations(False,True,True,False)
  c=UsdGeom.XformCache();out=[]
  for root in self.aroots:
   w=np.array(c.GetLocalToWorldTransform(self.stage.GetPrimAtPath(root+'/link7'))).T
   base=np.array(c.GetLocalToWorldTransform(self.stage.GetPrimAtPath(root+'/base_link'))).T
   w[:3,:3]/=np.linalg.norm(w[:3,:3],axis=0);base[:3,:3]/=np.linalg.norm(base[:3,:3],axis=0)
   from scipy.spatial.transform import Rotation
   rel=np.linalg.inv(base)@w;out.extend(np.r_[rel[:3,3],Rotation.from_matrix(rel[:3,:3]).as_quat()])
  return np.asarray(out)
 def images(self,render_frames=48):
  import omni.replicator.core as rep
  import omni.physx
  omni.physx.get_physx_interface().update_transformations(False,True,True,False)
  if self.options.get('legacy_images',False):self.sim.render()
  c=UsdGeom.XformCache()
  for name,d in self.mapping['cameras'].items():
   m=np.array(c.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.path(d['usd']))))
   m[:3,:3]/=np.linalg.norm(m[:3,:3],axis=1)[:,None]
   self.stage.GetPrimAtPath('/Observation/'+name).GetAttribute('xformOp:transform').Set(Gf.Matrix4d(m.tolist()))
   if name not in self.ann:
    rp=rep.create.render_product('/Observation/'+name,(640,480));a=rep.AnnotatorRegistry.get_annotator('rgb');a.attach([rp]);self.ann[name]=a
  if self.options.get('capture_mode','manual')=='sync':
   import carb
   settings=carb.settings.get_settings();old=settings.get('/app/player/playSimulations')
   q_before=self.state();b_before=self.blocks();dt_before=self.sim.get_physics_dt();time_before=self.sim.current_time
   settings.set('/app/player/playSimulations',False)
   try:rep.orchestrator.step(rt_subframes=render_frames,delta_time=0.0,pause_timeline=False,wait_for_render=True)
   finally:settings.set('/app/player/playSimulations',old)
   assert np.max(abs(self.state()-q_before))<1e-7 and np.max(abs(self.blocks()-b_before))<1e-7,'capture_advanced_physics'
   assert self.sim.get_physics_dt()==dt_before==1/120,'capture_changed_physics_dt'
   assert self.sim.current_time==time_before,'capture_advanced_simulation_clock'
  else:
   for _ in range(render_frames):self.sim.render()
  out={}
  for name,a in self.ann.items():
   im=np.asarray(a.get_data())[...,:3].copy()
   if self.mapping['cameras'][name]['rotate_180']:im=im[::-1,::-1].copy()
   out[name]=im
  return out
 def status(self):
  b=self.blocks()[6:];target=self.initial[3:6,:2].mean(0);xy=np.linalg.norm(b[:,:2]-target,axis=1);ze=np.abs(np.sort(b[:,2])-[.045,.075])
  up=1-2*(b[:,3]**2+b[:,4]**2);speed=np.linalg.norm(self.bview.get_velocities()[6:,:3],axis=1)
  return {'time_s':self.t,'xy_error_mm':(1000*xy).tolist(),'z_error_mm_sorted':(1000*ze).tolist(),'upright':up.tolist(),'speed_m_s':speed.tolist(),'success_by_xy_mm':{str(mm):bool((xy<mm/1000).all() and (ze<.01).all() and (up>.94).all() and (speed<.03).all()) for mm in [5,10,15]}}
