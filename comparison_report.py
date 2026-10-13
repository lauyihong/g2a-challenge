"""Collect reproducible artifacts and scientific plots from completed evaluations."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/nvme4/tower-challenge-training/comparison');out=R/'report';out.mkdir(exist_ok=True)
LABELS={'state_s42':'State MLP 4k','state_long_s42':'State MLP 12k','act_s42':'ACT seed42','act_s43':'ACT seed43',
 'act_stateonly_s42':'ACT without images','dp_s42':'DP original','dp_minmax_s42':'DP repaired','pi05_lora_s42':'pi0.5 1k','pi05_lora_s42_extended':'pi0.5 2k'}
rows=[];details={}
for name,label in LABELS.items():
 p=R/'runs'/name
 if not (p/'config.json').exists():continue
 conf=json.loads((p/'config.json').read_text());complete=json.loads((p/'complete.json').read_text()) if (p/'complete.json').exists() else {}
 best=json.loads((p/'best_metrics.json').read_text()) if (p/'best_metrics.json').exists() else {}
 row={'run':name,'label':label,'completed_steps':complete.get('steps'),'selected_step':best.get('step'),
  'batch_size':conf.get('batch_size'),'sampled_training_windows':complete.get('steps',0)*conf.get('batch_size',0),
  'seconds_including_loop_validation':complete.get('seconds'),'trainable_params':conf.get('trainable',conf.get('params')),
  'this_stage_seconds':complete.get('stage_seconds',complete.get('seconds')),
  'peak_allocated_mib':best.get('peak_gpu_mib',best.get('device_memory',{}).get('peak_bytes_in_use',0)/1024**2)}
 details[name]={'config':conf,'complete':complete,'best':best}
 for split in ['validation','test']:
  path=p/f'final_{split}.json'
  if not path.exists():path=p/f'eval_{split}_zero0.json'
  if path.exists():
   result=json.loads(path.read_text());details[name][split]=result
   for k,v in result['aggregate'].items():row[f'{split}_{k}']=v
   if 'latency' in result:
    row['inference_p50_ms']=result['latency']['p50_ms'];row['inference_p95_ms']=result['latency']['p95_ms']
 rows.append(row)
keys=list(dict.fromkeys(k for r in rows for k in r))
with (out/'comparison.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(rows)
(out/'comparison.json').write_text(json.dumps({'rows':rows,'details':details},indent=2))
fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
for name in ['state_long_s42','act_s42','act_s43','act_stateonly_s42','dp_minmax_s42','pi05_lora_s42','pi05_lora_s42_extended']:
 p=R/'runs'/name/'metrics.jsonl'
 if not p.exists():continue
 values=[json.loads(x) for x in p.read_text().splitlines()]
 axes[0].plot([v['step'] for v in values],[v['active_joint_rmse_rad'] for v in values],marker='.',label=LABELS[name])
 axes[1].plot([v['elapsed_seconds'] for v in values],[v['active_joint_rmse_rad'] for v in values],marker='.',label=LABELS[name])
for ax in axes:
 ax.set_yscale('log');ax.set_ylabel('Validation active-joint RMSE (rad)');ax.grid(alpha=.2)
axes[0].set_xlabel('Optimizer steps (batch sizes differ)');axes[1].set_xlabel('Loop elapsed seconds, including validation')
axes[0].legend(fontsize=8);axes[1].set_xscale('log')
fig.suptitle('Task3-2 offline screening | train 40 / validation 7 / test 8 episodes')
fig.savefig(out/'validation_curves.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
for name in ['state_long_s42','act_s43','act_stateonly_s42','dp_minmax_s42','pi05_lora_s42','pi05_lora_s42_extended']:
 p=R/'runs'/name/'final_validation_predictions.npz'
 if not p.exists():p=R/'runs'/name/'predictions_validation_zero0.npz'
 if not p.exists():continue
 z=np.load(p);err=z['pred']-z['target'];h=np.arange(16)/10
 axes[0].plot(h,np.sqrt(np.mean(err[:,:,8:15]**2,axis=(0,2))),label=LABELS[name])
 axes[1].plot(h,np.mean(abs(err[:,:,15]),axis=0),label=LABELS[name])
axes[0].set_ylabel('Active-joint RMSE (rad)');axes[1].set_ylabel('Gripper MAE (native command units)')
for ax in axes:ax.set_xlabel('Prediction offset in seconds');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Validation error by action horizon | all 16 actions matter')
fig.savefig(out/'validation_horizon_error.png',dpi=160);plt.close(fig)
testrows=[r for r in rows if 'test_active_joint_rmse_rad' in r and r['run'] not in ['state_s42','dp_s42']]
if testrows:
 fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
 y=np.arange(len(testrows));labels=[r['label'] for r in testrows]
 for ax,key,label in zip(axes,['test_active_joint_rmse_rad','test_gripper_mae'],['Active-joint RMSE (rad), lower is better','Gripper MAE (native command units)']):
  ax.barh(y,[r[key] for r in testrows],color='#476ddd');ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel(label);ax.grid(axis='x',alpha=.2)
 fig.suptitle('Held-out 8 episodes | 64 windows per episode | not task success rate')
 fig.savefig(out/'test_comparison.png',dpi=160);plt.close(fig)
 # Plot an identical held-out observation and target for each selected route.
 fig,axes=plt.subplots(2,1,figsize=(10,6),constrained_layout=True)
 target=None
 for name in ['act_s43','dp_minmax_s42','pi05_lora_s42_extended']:
  p=R/'runs'/name/'final_test_predictions.npz'
  if not p.exists():p=R/'runs'/name/'predictions_test_zero0.npz'
  if not p.exists():continue
  z=np.load(p);index=16;target=z['target'][index]
  axes[0].plot(np.arange(16)/10,z['pred'][index,:,10],label=LABELS[name]);axes[1].plot(np.arange(16)/10,z['pred'][index,:,15],label=LABELS[name])
 if target is not None:
  axes[0].plot(np.arange(16)/10,target[:,10],'k--',label='Demonstration');axes[1].plot(np.arange(16)/10,target[:,15],'k--',label='Demonstration')
 for ax in axes:ax.grid(alpha=.2);ax.legend();ax.set_xlabel('Seconds in 16-action chunk')
 axes[0].set_ylabel('Back arm J3 (rad)');axes[1].set_ylabel('Back gripper command')
 fig.suptitle('One fixed test window (index 16); illustrative, not selected for favorable error')
 fig.savefig(out/'test_action_example.png',dpi=160);plt.close(fig)
print(json.dumps(rows,indent=2))
