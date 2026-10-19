"""Passive, identical analysis for all versions/models; never feeds control."""
import argparse,json,pathlib,numpy as np
R=pathlib.Path(__file__).resolve().parent;ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
batch=R/'results'/args.tag
def analyze(folder):
 s=json.loads((folder/'summary.json').read_text());cfg=json.loads((folder/'config.json').read_text());z=np.load(folder/'trajectory.npz')
 assert s['full_210s_evaluation'];a=z['actions'];q=z['state'];b=z['block_poses'];t=z['time'];cf=z['contacts']
 u=a[:,15];prev=np.r_[q[0,15],u[:-1]]
 releases=np.flatnonzero((prev<=.060)&(u>.060));closes=np.flatnonzero((prev>=.060)&(u<.060))
 later=closes[closes>releases[1]] if len(releases)>=2 else np.array([],dtype=int)
 close_rows=[]
 for idx in later:
  ends=releases[releases>idx];end=int(ends[0]) if len(ends) else len(u)
  lo=idx+6;hi=min(idx+21,end+1);width=q[lo:hi,15]*1000
  width_med=float(np.median(width)) if len(width) else None
  # Observed width is sampled after 0.5 s settling and during the next 1.5 s.
  bilateral=(np.linalg.norm(cf[idx:min(end,idx+20),1],axis=-1)>.01).all(axis=1)
  contact=bool(bilateral.any())
  label='empty' if width_med is not None and width_med<47 and not contact else ('holding_like' if width_med is not None and 49<=width_med<=56 and contact else 'ambiguous')
  close_rows.append(dict(time_s=round(idx*.1,1),observed_width_median_mm=width_med,observed_width_min_mm=float(width.min()) if len(width) else None,observed_width_max_mm=float(width.max()) if len(width) else None,bilateral_contact_first_2s=contact,classification=label))
 scene=json.loads(pathlib.Path(cfg['args']['scene']).read_text());target=np.array(scene['block_poses'])[3:6,:2].mean(0)
 xy=np.linalg.norm(b[:,6:,:2]-target,axis=-1)*1000;ze=abs(np.sort(b[:,6:,2],axis=1)-[.045,.075]);up=1-2*(b[:,6:,3]**2+b[:,6:,4]**2)
 speed=np.r_[np.zeros((1,2)),np.linalg.norm(np.diff(b[:,6:,:3],axis=0),axis=-1)/.1]
 basic=(ze<.01).all(1)&(up>.94).all(1)&(speed<.03).all(1)
 disturbed={};ever={};first={}
 for mm in [5,10,15]:
  ok=basic&(xy<mm).all(1);streak=0;seen=False;lost=0;dist=False;first_t=None
  for i,v in enumerate(ok):
   streak=streak+1 if v else 0
   if streak>=10:
    if not seen:first_t=float(t[i-9])
    seen=True
   lost=lost+1 if seen and not v else 0
   if lost>=10:dist=True
  ever[str(mm)]=seen;disturbed[str(mm)]=dist;first[str(mm)]=first_t
 # Auxiliary command-cycle metric: close below 50 mm, release above 60 mm.
 # Raw crossings above stay unchanged; this removes chatter near 60 mm.
 closed=q[0,15]<.05;cycle_releases=[];cycle_closes=[]
 for i,width in enumerate(u):
  if not closed and width<.05:
   closed=True
   if len(cycle_releases)>=2:cycle_closes.append(round(i*.1,1))
  elif closed and width>.06:closed=False;cycle_releases.append(round(i*.1,1))
 cycle=dict(release_times_s=cycle_releases,closes_after_second_release_s=cycle_closes,count=len(cycle_closes))
 return dict(folder=str(folder),scene=pathlib.Path(cfg['args']['scene']).stem,seed=cfg['args']['seed'],policy_id=cfg['policy_id'],config_sha256=cfg['frozen_config_sha256'],release_1_s=round(float(releases[0])*.1,1) if len(releases) else None,release_2_s=round(float(releases[1])*.1,1) if len(releases)>1 else None,all_releases_s=(releases*.1).round(1).tolist(),closes_after_release_2=len(later),cycle_50_60=cycle,legacy_50_70_closes_after_second_release=s['metrics']['gripper_closes_after_second_release'],first_close_after_release_2_s=close_rows[0]['time_s'] if close_rows else None,closes=close_rows,empty_closes=sum(r['classification']=='empty' for r in close_rows),final_xy_world_m=b[-1,6:,:2].tolist(),final_xy_error_mm=s['final_status']['xy_error_mm'],final_status=s['final_status'],both_blocks_grasped=s['metrics']['both_blocks_grasped'],ever_stacked_sustained_1s=ever,first_stack_time_s=first,stack_later_disturbed_sustained_1s=disturbed,left_j1_slope_rad_s=float(np.polyfit(t,q[:,0],1)[0]),total_wall_s=s['total_wall_s'])
aggregate=json.loads((batch/'aggregate.json').read_text());rows=[]
for r in aggregate['episodes']:
 folder=pathlib.Path(r['folder'])
 if r.get('summary',{}).get('full_210s_evaluation'):rows.append(analyze(folder))
def stats(x):
 x=[v for v in x if v is not None];return dict(n=len(x),mean=float(np.mean(x)) if x else None,median=float(np.median(x)) if x else None,min=float(min(x)) if x else None,max=float(max(x)) if x else None)
models={}
for pid in sorted(set(r['policy_id'] for r in rows)):
 rr=[r for r in rows if r['policy_id']==pid];models[pid]=dict(n=len(rr),success_at_210s={str(mm):sum(r['final_status']['success_by_xy_mm'][str(mm)] for r in rr) for mm in [5,10,15]},both_blocks_grasped=sum(r['both_blocks_grasped'] for r in rr),release_1_s=stats([r['release_1_s'] for r in rr]),release_2_s=stats([r['release_2_s'] for r in rr]),first_close_s=stats([r['first_close_after_release_2_s'] for r in rr]),closes_after_release_2=stats([r['closes_after_release_2'] for r in rr]),empty_closes=sum(r['empty_closes'] for r in rr),closes_all_empty_episodes=sum(bool(r['closes']) and all(c['classification']=='empty' for c in r['closes']) for r in rr),final_xy_error_mean_mm=np.mean([r['final_xy_error_mm'] for r in rr],axis=0).tolist(),ever_stack={str(mm):sum(r['ever_stacked_sustained_1s'][str(mm)] for r in rr) for mm in [5,10,15]},later_disturbed={str(mm):sum(r['stack_later_disturbed_sustained_1s'][str(mm)] for r in rr) for mm in [5,10,15]})
for pid,m in models.items():
 rr=[r for r in rows if r['policy_id']==pid]
 m['final_xy_world_mean_m']=np.mean([r['final_xy_world_m'] for r in rr],axis=0).tolist()
 m['legacy_50_70_closes_mean']=float(np.mean([r['legacy_50_70_closes_after_second_release'] for r in rr]))
 m['cycle_50_60_closes_mean']=float(np.mean([r['cycle_50_60']['count'] for r in rr]))
result=dict(models=models,episodes=rows,notes='60 mm command crossings; command start time. Empty: median observed width <47 mm after 0.5 s settling up to 2 s, and no bilateral contact in first 2 s. Intermediate success/loss requires 1 s; speed estimated from consecutive 10 Hz block poses; final score uses actual PhysX velocity.')
(batch/'task3_analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(models,indent=2))
