"""Read-only recorded-state audit. No policy output is used for calibration."""
import json,pathlib,numpy as np,h5py
W=pathlib.Path('/root/autodl-tmp/tower_sim');R=W/'replica'
protocol=json.loads((W/'reference/protocol/data_protocol.json').read_text())
print('PROTOCOL',json.dumps(protocol)[:6000])
rows=[];holds=[];baseline=[]
for p in sorted((W/'data/task3-2_vertical_stacking_2').glob('*.hdf5')):
 eid=p.name.split('_')[1]
 with h5py.File(p,'r') as f:
  t=f['sim/time'][:];t=t-t[0];q=f['observations/qpos'][:];u=f['leader/qpos'][:]
  fit=np.polynomial.polynomial.polyfit(t,q[:,:7]-u[:,:7],1)
  rows.append(dict(scene=eid,duration=float(t[-1]),intercept=fit[0].tolist(),slope=fit[1].tolist(),max_linear_residual=np.max(abs(q[:,:7]-u[:,:7]-fit[0]-t[:,None]*fit[1]),axis=0).tolist(),command_range=np.ptp(u[:,:7],axis=0).tolist()))
  # Contiguous per-joint constant-command runs, excluding first 2 s of settling.
  for j in range(7):
   c=u[:,8+j];bounds=np.r_[0,np.flatnonzero(abs(np.diff(c))>1e-8)+1,len(t)]
   for a,b in zip(bounds[:-1],bounds[1:]):
    mask=np.arange(a,b);mask=mask[t[mask]>=t[a]+2]
    if len(mask)<60:continue
    v=q[mask,8+j]-c[mask];tt=t[mask]-t[mask[0]];coef=np.polynomial.polynomial.polyfit(tt,v,1)
    holds.append(dict(scene=eid,joint=j+1,start=float(t[mask[0]]),duration=float(tt[-1]),slope=float(coef[1]),intercept=float(coef[0]),residual_rmse=float(np.sqrt(np.mean((v-coef[0]-tt*coef[1])**2)))))
  bpath=R/'results/task2_accept_pt16'/f'{eid}.npz'
  if bpath.exists():
   v=np.load(bpath)['q'];err=v[:,:7]-q[:len(v),:7];bf=np.polynomial.polynomial.polyfit(t[:len(v)][t[:len(v)]>2],(q[:len(v),:7]-v[:,:7])[t[:len(v)]>2],1)
   baseline.append(dict(scene=eid,left_rmse=float(np.sqrt(np.mean(err**2))),per_joint_rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),correction_intercept=bf[0].tolist(),correction_slope=bf[1].tolist(),observed_minus_command_at_end=(v[-1,:7]-u[-1,:7]).tolist()))
out=dict(recorded_left=rows,back_holds=holds,v005_validation=baseline)
(R/'results/task3_recorded_audit.json').write_text(json.dumps(out,indent=2))
print('LEFT_MEAN',np.mean([r['intercept'] for r in rows],axis=0),np.mean([r['slope'] for r in rows],axis=0))
print('BASELINE',json.dumps(baseline))
for j in range(1,8):
 h=[r for r in holds if r['joint']==j];print('BACK',j,len(h),'slope_quantiles',np.quantile([r['slope'] for r in h],[0,.25,.5,.75,1]) if h else [])
