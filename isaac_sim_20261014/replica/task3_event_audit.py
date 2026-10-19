import pathlib,json,numpy as np
R=pathlib.Path(__file__).resolve().parent/'results';result={}
for tag in ['task2_A_210_fast','replica_A_final_s0_000046','task3_A_v005_s0__0006_000046_s0__attempt001']:
 p=R/tag/'trajectory.npz'
 if not p.exists():continue
 z=np.load(p);print(tag,z.files)
 if 'actions' not in z:continue
 a=z['actions'][:,15];q=z['state'];rows={}
 for mm in [50,60,70]:
  prev=np.r_[q[0,15],a[:-1]];rel=np.flatnonzero((prev<=mm/1000)&(a>mm/1000));close=np.flatnonzero((prev>=mm/1000)&(a<mm/1000))
  rows[str(mm)]=dict(up_s=(rel*.1).round(1).tolist(),down_s=(close*.1).round(1).tolist(),closes_after_second=int((close>rel[1]).sum()) if len(rel)>1 else None)
  if mm==60:
   rows['up60_details']=[dict(t=round(i*.1,1),prev_mm=float(prev[i]*1000),command_mm=float(a[i]*1000),observed_mm=float(q[i+1,15]*1000),next_2s_command_max_mm=float(a[i:i+20].max()*1000),block_z_m=z['block_poses'][i,6:,2].tolist()) for i in rel]
 result[tag]=rows
(R/'task3_event_threshold_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
