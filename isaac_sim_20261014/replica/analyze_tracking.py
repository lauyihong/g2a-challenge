import pathlib,numpy as np,json
W=pathlib.Path('/root/autodl-tmp/tower_sim/replica/results')
out=[]
for p in sorted((W/'m2_v003_validation').glob('*.npz')):
 d=np.load(p);q=d['q'][:,8:15];r=d['refq'][:,8:15];vel=np.gradient(r,1/30,axis=0);err=q-r
 row={'episode':p.stem,'mean_error':err.mean(0).tolist(),'error_equivalent_time_lead_s':(np.sum(err*vel,axis=0)/np.maximum(np.sum(vel*vel,axis=0),1e-12)).tolist(),'shift_rmse':{str(k):float(np.sqrt(np.mean((q[4+k:-4+k] if k!=0 else q[4:-4])-r[4:-4])**2)) for k in []}}
 row['shift_rmse']={str(k):float(np.sqrt(np.mean((q[np.arange(4,len(q)-4)+k]-r[4:-4])**2))) for k in range(-3,4)};out.append(row)
(W/'tracking_analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
