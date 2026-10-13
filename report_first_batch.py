import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('/nvme4/tower-challenge-training')
run=root/'runs/first_batch_dp_v0'
rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
fig,axes=plt.subplots(1,2,figsize=(11,4))
for key,label in [('train_noise_mse','Train noise MSE'),('validation_noise_mse','Validation noise MSE')]:
 axes[0].plot([r['step'] for r in rows],[r[key] for r in rows],label=label)
axes[0].set_yscale('log');axes[0].legend();axes[0].set_xlabel('Optimizer step')
axes[1].plot([r['step'] for r in rows],[r['validation_sample_normalized_mse'] for r in rows])
axes[1].set_yscale('log');axes[1].set_xlabel('Optimizer step');axes[1].set_title('Held-out sampled action normalized MSE')
fig.tight_layout();fig.savefig(run/'training_curves.png',dpi=150);plt.close(fig)
with np.load(run/'validation_predictions.npz') as f: pred=f['predicted'];target=f['target']
fig,axes=plt.subplots(2,4,figsize=(13,6))
for offset,ax in enumerate(axes.flat):
 dim=offset+8
 ax.plot(np.arange(16)*.1,target[8,:,dim],label='Demonstration')
 ax.plot(np.arange(16)*.1,pred[8,:,dim],label='Predicted')
 ax.set_title('Back gripper' if dim==15 else f'Back J{dim-7} (rad)')
 ax.set_xlabel('Seconds');ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(run/'action_prediction_example.png',dpi=150);plt.close(fig)
summary={'last_metrics':rows[-1], 'completion':json.loads((run/'complete.json').read_text()) if (run/'complete.json').exists() else None,
 'validation_joint_rmse_rad':float(np.sqrt(np.mean((pred[:,:,[0,1,2,3,4,5,6,8,9,10,11,12,13,14]]-target[:,:,[0,1,2,3,4,5,6,8,9,10,11,12,13,14]])**2))),
 'validation_active_arm_joint_rmse_rad':float(np.sqrt(np.mean((pred[:,:,8:15]-target[:,:,8:15])**2))),
 'validation_gripper_rmse':float(np.sqrt(np.mean((pred[:,:,[7,15]]-target[:,:,[7,15]])**2))),
 'scope':'16 evenly spaced held-out windows, latest EMA, fixed random seed, offline only'}
(run/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)