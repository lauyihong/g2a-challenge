"""Reproducible round-two metrics, seed dispersion and episode-cluster intervals."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/nvme4/tower-challenge-training/comparison');D=R/'overnight';O=D/'report';O.mkdir(exist_ok=True)
frozen=json.loads((D/'FROZEN_CANDIDATES.json').read_text())
assert (D/'evaluation_complete.json').exists()
rng=np.random.default_rng(20261012)
def interval(episode_rmse):
 x=np.asarray(episode_rmse,dtype='float64')**2
 boot=np.sqrt(rng.choice(x,(10000,len(x)),replace=True).mean(1))
 return np.quantile(boot,[.025,.975]).tolist()
def read_result(name,split):
 p=R/'runs'/name/('eval_'+split+'_zero0.json' if name.startswith('pi05') else 'final_'+split+'.json')
 return json.loads(p.read_text())
def prediction(name,split):
 p=R/'runs'/name/('predictions_'+split+'_zero0.npz' if name.startswith('pi05') else 'final_'+split+'_predictions.npz')
 return np.load(p)
rows=[];details={};verification=[]
for group,names in frozen['groups'].items():
 for name in names:
  p=R/'runs'/name;conf=json.loads((p/'config.json').read_text());complete=json.loads((p/'complete.json').read_text());best=json.loads((p/'best_metrics.json').read_text())
  assert hashlib.sha256((p/'config.json').read_bytes()).hexdigest()==frozen['records'][name]['config_sha256']
  row={'run':name,'route':group,'seed':conf['seed'],'selected_step':best['step'],'completed_step':complete['steps'],
   'training_seconds':complete['seconds'],'this_stage_seconds':complete.get('stage_seconds',complete['seconds']),
   'peak_allocated_mib':best.get('peak_gpu_mib',best.get('device_memory',{}).get('peak_bytes_in_use',0)/1024**2)}
  details[name]={'config':conf,'complete':complete,'best':best}
  for split in ['validation','test']:
   data=read_result(name,split);details[name][split]=data
   for key,value in data['aggregate'].items():row[split+'_'+key]=value
   row['inference_p50_ms']=data['latency']['p50_ms']
   episode=data['per_episode'];details[name][split]['episode_bootstrap_joint_rmse_95pct']=interval([v['active_joint_rmse_rad'] for v in episode.values()])
   z=prediction(name,split);reference=prediction('act_s43',split)
   assert np.array_equal(z['episode'],reference['episode']) and np.array_equal(z['frame'],reference['frame'])
   assert np.allclose(z['target'],reference['target'],atol=2e-6) and np.allclose(z['state'],reference['state'],atol=2e-6)
   assert z['pred'].shape==reference['pred'].shape and np.isfinite(z['pred']).all()
   verification.append({'run':name,'split':split,'windows':len(z['pred']),'identical_indices_and_targets':True,'finite':True})
  rows.append(row)
groups={}
for group,names in frozen['groups'].items():
 selected=[r for r in rows if r['route']==group]
 groups[group]={'seeds':len(names),'representative':frozen['representatives'][group]}
 for split in ['validation','test']:
  values=[r[split+'_active_joint_rmse_rad'] for r in selected]
  groups[group][split]={'joint_rmse_seed_mean':float(np.mean(values)),'joint_rmse_seed_std':float(np.std(values,ddof=1)),
   'joint_rmse_seed_min':min(values),'joint_rmse_seed_max':max(values),
   'gripper_mae_seed_mean':float(np.mean([r[split+'_gripper_mae'] for r in selected]))}
paired={}
for seed in [42,43]:
 a=details['act_s'+str(seed)];b=details['act_e2e_s'+str(seed)];paired[str(seed)]={}
 for split in ['validation','test']:
  episodes=sorted(a[split]['per_episode']);ea=np.array([a[split]['per_episode'][e]['active_joint_rmse_rad'] for e in episodes]);eb=np.array([b[split]['per_episode'][e]['active_joint_rmse_rad'] for e in episodes])
  ix=rng.integers(len(episodes),size=(10000,len(episodes)))
  change=np.sqrt((eb[ix]**2).mean(1))-np.sqrt((ea[ix]**2).mean(1))
  paired[str(seed)][split]={'e2e_minus_frozen_rmse_rad':b[split]['aggregate']['active_joint_rmse_rad']-a[split]['aggregate']['active_joint_rmse_rad'],
   'paired_episode_bootstrap_difference_95pct':np.quantile(change,[.025,.975]).tolist(),'episodes_improved':int((eb<ea).sum()),'total_episodes':len(ea)}
robust={};reference_inputs=None;reference_metadata=None
for group,name in frozen['representatives'].items():
 p=D/'robustness'/name;assert (p/'complete.json').exists();data=json.loads((p/'result.json').read_text());robust[group]=data
 inputs={k:(v['input_image_sha256'],v['input_state_sha256']) for k,v in data['conditions'].items()}
 metadata=[data['source_indices'],data['target_sha256'],data['noise_sha256'],data['evaluator_sha256']]
 if reference_metadata is None:reference_metadata=metadata
 assert metadata==reference_metadata,'All policies must use identical evaluation windows, labels and evaluator'
 if reference_inputs is None:reference_inputs=inputs
 assert inputs==reference_inputs,'Perturbations must be identical across policies'
 for k,v in data['conditions'].items():
  v['normalized_mse_ratio_to_clean']=v['aggregate']['normalized_active_mse']/data['conditions']['clean']['aggregate']['normalized_active_mse']
assert hashlib.sha256((R/'data_protocol.json').read_bytes()).hexdigest()==frozen['protocol_sha256']
new_time=sum(r['training_seconds'] for r in rows if r['run'] in frozen['new_runs'])
report={'rows':rows,'groups':groups,'paired_vision_comparison':paired,'robustness':robust,'details':details,
 'new_training_gpu_hours':new_time/3600,'cost_scope':'sum of new completed training stages, including in-loop validation/init; pi continuation counted cumulatively once; excludes preflight and separate evaluation',
 'limitations':['Only 55 demonstrations and narrow layouts','Original test reused as regression, not fresh independent blind test','Overlapping windows clustered by episode','Two pi/DP/e2e seeds and four frozen-ACT seeds are small samples','Input sensitivity is not closed-loop task success'],
 'bootstrap':{'seed':20261012,'draws':10000,'unit':'episode','statistic':'sqrt(mean per-episode squared joint RMSE), equal windows per episode'}}
(O/'results.json').write_text(json.dumps(report,indent=2))
with (O/'results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
input_check=json.loads((D/'robust_inputs_check.json').read_text())
assert input_check['status']=='passed' and input_check['evaluator_sha256']==reference_metadata[-1]
(O/'verification.json').write_text(json.dumps({'status':'passed','checks':verification,'identical_perturbation_inputs':True,'unchanged_protocol_and_configs':True,'pi_observation_parity_and_state_token_check':input_check},indent=2))
colors={'act_frozen':'#3168b5','act_visual':'#16a085','dp':'#e28c38','pi05':'#9a6bcb'}
fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
for ax,split in zip(axes,['validation','test']):
 for pos,(group,names) in enumerate(frozen['groups'].items()):
  ys=[next(r for r in rows if r['run']==n)[split+'_active_joint_rmse_rad'] for n in names]
  ax.scatter(pos+np.linspace(-.12,.12,len(ys)),ys,color=colors[group],s=55)
  ax.plot([pos-.2,pos+.2],[np.mean(ys)]*2,color=colors[group],lw=3)
 ax.set_xticks(range(4),['ACT frozen','ACT visual FT','DP repaired','pi0.5 LoRA'],rotation=15)
 ax.set_ylabel('Active-joint RMSE (rad)');ax.grid(axis='y',alpha=.2)
 ax.set_title('Validation: 7 episodes' if split=='validation' else 'Prior test regression: 8 episodes')
fig.suptitle('Task3-2 seed replication | dots = independent seeds, line = mean')
fig.savefig(O/'seed_comparison.png',dpi=160);plt.close(fig)
conditions=list(next(iter(robust.values()))['conditions'])
matrix=np.array([[robust[g]['conditions'][c]['normalized_mse_ratio_to_clean'] for c in conditions] for g in robust])
fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
im=ax.imshow(np.log2(matrix),cmap='YlOrRd',aspect='auto',vmin=0)
ax.set_yticks(range(4),list(robust));ax.set_xticks(range(len(conditions)),conditions,rotation=20,ha='right')
for i in range(4):
 for j in range(len(conditions)):ax.text(j,i,f'{matrix[i,j]:.2f}x',ha='center',va='center',color='black')
ax.set_title('Validation input sensitivity | normalized action MSE / clean MSE')
fig.colorbar(im,ax=ax,label='log2(error ratio)');fig.savefig(O/'input_sensitivity.png',dpi=160);plt.close(fig)
print(json.dumps({'groups':groups,'paired_vision':paired,'gpu_hours':new_time/3600},indent=2))
