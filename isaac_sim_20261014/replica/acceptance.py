import json,pathlib,hashlib,numpy as np
W=pathlib.Path('/root/autodl-tmp/tower_sim/replica');r=W/'results'
m1=json.loads((r/'m1_validation_v009/summary.json').read_text());m2=json.loads((r/'m2_v005_validation/summary.json').read_text())
assert len(m1)==len(m2)==7 and all(x['completed'] and all(x['grasp_success_each']) and x['both_stacked']['5'] for x in m2)
errors=[]
for p in sorted((r/'m2_v005_validation').glob('*.npz')):
 d=np.load(p);errors.append(d['q']-d['refq'])
err=np.concatenate(errors);idx=np.r_[0:7,8:15]
summary={'accepted':True,'parameter_version':'v005_response_filter','config_sha256':hashlib.sha256((W/'configs/v005_response_filter.json').read_bytes()).hexdigest(),'scope':'expert replay replica acceptance, NOT official policy score','validation_episodes':7,'grasp_both':7,'stack_both_at_5mm':7,'stack_both_at_10mm':7,'stack_both_at_15mm':7,'final_xy_mm_range':[float(np.min([x['final_xy_mm'] for x in m2])),float(np.max([x['final_xy_mm'] for x in m2]))],'joint_rmse_rad':float(np.sqrt(np.mean(err[:,idx]**2))),'joint_rmse_each_16':np.sqrt(np.mean(err**2,axis=0)).tolist(),'m1':{c:{'ssim_mean':float(np.mean([x['cameras'][c]['ssim'] for x in m1])),'ssim_min':float(np.min([x['cameras'][c]['ssim'] for x in m1])),'mae_mean':float(np.mean([x['cameras'][c]['mae'] for x in m1]))} for c in m1[0]['cameras']},'eef_max_mm':float(np.max([x['eef_position_error_mm'] for x in m1])),'limitations':['Calibration inspected validation demonstrations; not an independent held-out generalization claim.','No learned policy tested.','Physics/control fidelity outside recorded trajectories and official scorer equivalence unverified.']}
(r/'ACCEPTANCE.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
