"""Backend-independent raw-action metrics shared by every policy."""
import numpy as np

def metrics(pred,target,state,norm):
    active=norm['active']; joints=np.array([0,1,2,3,4,5,6,8,9,10,11,12,13,14]);joints=joints[active[joints]]
    grips=np.array([7,15]);grips=grips[active[grips]]
    err=pred-target
    return {
      'active_joint_rmse_rad':float(np.sqrt(np.mean(err[:,:,joints]**2))),
      'active_joint_mae_rad':float(np.mean(abs(err[:,:,joints]))),
      'first_action_joint_rmse_rad':float(np.sqrt(np.mean(err[:,0,joints]**2))),
      'gripper_mae':float(np.mean(abs(err[:,:,grips]))),
      'normalized_active_mse':float(np.mean((err/norm['action_std'])[:,:,active]**2)),
      'delta_error_rmse_rad':float(np.sqrt(np.mean((np.diff(pred[:,:,joints],axis=1)-np.diff(target[:,:,joints],axis=1))**2))),
      'prediction_delta_rms_rad':float(np.sqrt(np.mean(np.diff(pred[:,:,joints],axis=1)**2))),
      'target_delta_rms_rad':float(np.sqrt(np.mean(np.diff(target[:,:,joints],axis=1)**2))),
      'training_range_exceed_fraction':float(np.mean(((pred<norm['action_min']-1e-3)|(pred>norm['action_max']+1e-3))[:,:,active])),
      'static_action_rmse':float(np.sqrt(np.mean(err[:,:,~active]**2))) if (~active).any() else 0.0,
    }
