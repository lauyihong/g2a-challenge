import pathlib,json,numpy as np
R=pathlib.Path(__file__).resolve().parent/'results';old=R/'task2_A_210_fast';new=R/'task3_A_v005_s0__0006_000046_s0__attempt001'
oc=json.loads((old/'config.json').read_text());nc=json.loads((new/'config.json').read_text());a=json.loads((old/'requests.json').read_text());b=json.loads((new/'requests.json').read_text())
rows=[]
for i,(x,y) in enumerate(zip(a,b)):
 rows.append(dict(request=i,state_max_difference=float(abs(np.array(x['input_state'])-np.array(y['input_state'])).max()),action_max_difference=float(abs(np.array(x['action_chunk'])-np.array(y['action_chunk'])).max()),images_equal={k:x['image_sha256'][k]==y['image_sha256'][k] for k in x['image_sha256']},seed_equal=x['sample_seed']==y['sample_seed']))
out=dict(old=str(old),new=str(new),old_policy_id=oc['policy_id'],new_policy_id=nc['policy_id'],config_equal=oc['config']==nc['config'],scene_sha_equal=oc['scene_sha256']==nc['scene_sha256'],code_hashes_equal=oc['code_sha256']==nc['code_sha256'],old_args=oc['args'],new_args=nc['args'],first_requests=rows[:4],all_requests_equal=all(r['state_max_difference']==0 and r['action_max_difference']==0 and all(r['images_equal'].values()) for r in rows))
for key,folder in [('old',old),('new',new)]:
 z=np.load(folder/'trajectory.npz');u=z['actions'][:,15];prev=np.r_[z['state'][0,15],u[:-1]];rel=np.flatnonzero((prev<=.06)&(u>.06));cl=np.flatnonzero((prev>=.06)&(u<.06));s=json.loads((folder/'summary.json').read_text())
 out[key+'_behaviour']=dict(release_1_s=float(rel[0]*.1),release_2_s=float(rel[1]*.1),closes_after_second=int((cl>rel[1]).sum()),final_xy_error_mm=s['final_status']['xy_error_mm'])
(R/'task3_repeat_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
