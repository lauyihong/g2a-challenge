"""Fit drive reference bias exclusively from the 40 training recordings and physical hold probe."""
import pathlib,json,numpy as np,h5py,argparse
from scipy.optimize import least_squares
R=pathlib.Path(__file__).resolve().parent;W=R.parent
ap=argparse.ArgumentParser();ap.add_argument('--baseline',default='task3_hold_v005');ap.add_argument('--output',default='v006_candidate001.json');args=ap.parse_args()
split=json.loads((W/'reference/protocol/data_protocol.json').read_text())['split'];grid=np.arange(0,56,1/30)
data=[];slopes=[];nearholds=[]
for name in split['train']:
 with h5py.File(W/'data/task3-2_vertical_stacking_2'/f'{name}.hdf5','r') as f:
  t=f['sim/time'][:];t-=t[0];q=f['observations/qpos'][:];u=f['leader/qpos'][:]
  data.append(np.stack([np.interp(grid,t,q[:,j]-u[:,j]) for j in range(7)],1))
  slopes.append(np.polynomial.polynomial.polyfit(t,q[:,:7]-u[:,:7],1)[1])
  for eps in [.001,.005,.02]:
   for j in range(7):
    speed=np.abs(np.gradient(u[:,8+j],t));mask=speed<eps
    bounds=np.r_[0,np.flatnonzero(mask[1:]!=mask[:-1])+1,len(t)]
    for a,b in zip(bounds[:-1],bounds[1:]):
     if not mask[a] or t[b-1]-t[a]<1.5:continue
     a+=15
     tt=t[a:b]-t[a];v=q[a:b,8+j]-u[a:b,8+j]
     fit=np.polynomial.polynomial.polyfit(tt,v,1)
     nearholds.append(dict(scene=name.split('_')[1],joint=j+1,speed_limit=eps,start=float(t[a]),duration=float(tt[-1]),slope=float(fit[1]),residual_rmse=float(np.sqrt(np.mean((v-fit[0]-tt*fit[1])**2)))))
ref=np.mean(data,axis=0);base=np.load(R/'results'/args.baseline/'hold.npz')
bq=np.stack([np.interp(grid,base['t'],base['q'][:,j]-base['u'][j]) for j in range(7)],1)
delta=ref-bq;coeff=[]
for j in range(7):
 # Tail-only fit avoids fitting the physical startup transient twice. Initial
 # target state is still exactly the existing frozen scene, never replaced.
 mask=grid>=.5;x=grid[mask];y=delta[mask,j]
 def residual(p):return (p[0]+p[1]*x+p[2]*np.exp(-x/p[3])-y)*1e5
 initial=[float(np.mean(y[-150:])),float(np.mean(slopes,axis=0)[j]),float(y[0]-y[-1]),1.]
 opt=least_squares(residual,initial,bounds=([-0.02,-.0001,-.02,.05],[.02,.0001,.02,10.]),x_scale=[.001,.00001,.001,1.],max_nfev=2000)
 coeff.append(opt.x)
coeff=np.array(coeff).T
# J1 is exactly linear and universal across training recordings; use recorded
# slope directly rather than numerical cancellation of the simulated hold noise.
for j in [0,6]:
 coeff[1,j]=np.mean(slopes,axis=0)[j];coeff[2,j]=0
 coeff[0,j]=np.mean(delta[:,j]-coeff[1,j]*grid)
cfg=json.loads((R/'configs/v005_response_filter.json').read_text());cfg['version']=args.output[:-5]
cfg['actuator_reference_bias']=dict(static_rad=[coeff[0].tolist(),[0]*7],velocity_rad_s=[coeff[1].tolist(),[0]*7],relaxation_rad=[coeff[2].tolist(),[0]*7],relaxation_tau_s=[coeff[3].tolist(),[1]*7])
cfg['provenance']='Task3: actuator reference integrator bias, static correction and first-order startup relaxation fitted only to 40 train observations minus v005 physical hold. Back controller unchanged: no long exact holds, near-hold residual slope is confounded by tracking. No learned policy output used.'
(R/'configs'/args.output).write_text(json.dumps(cfg,indent=2))
out=dict(training_episodes=split['train'],baseline=args.baseline,coefficients=cfg['actuator_reference_bias'],nearholds=nearholds,training_slopes_mean=np.mean(slopes,axis=0).tolist(),training_slopes_std=np.std(slopes,axis=0).tolist(),samples={str(sec):dict(recorded=ref[round(sec*30)].tolist(),v005=bq[round(sec*30)].tolist()) for sec in [0,.5,1,2,5,10,30,55]})
(R/'results/task3_fit_train.json').write_text(json.dumps(out,indent=2))
print('FIT',json.dumps({k:v for k,v in out.items() if k not in ['nearholds','training_episodes']}))
for eps in [.001,.005,.02]:
 for j in range(1,8):
  h=[r for r in nearholds if r['joint']==j and r['speed_limit']==eps];print('BACK',eps,j,len(h),np.quantile([r['slope'] for r in h],[0,.5,1]).tolist() if h else [])
