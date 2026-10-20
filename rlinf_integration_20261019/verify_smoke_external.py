"""Verify artifacts after Isaac's app.close exits the interpreter.

Preserves the original incomplete wrapper record and failed orchestration record.
Does not import Isaac, execute a policy, or modify any frozen simulator file.
"""
import pathlib,json,hashlib,datetime,socket,subprocess
import numpy as np
ROOT=pathlib.Path('/root/autodl-tmp/tower_sim');HERE=ROOT/'rlinf_integration_20261019';V=ROOT/'v007'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((HERE/'smoke_record.json').read_text());pins=old['source_sha256']
assert old['status']=='running'
for name,h in pins['v007_sha256'].items():assert sha(V/name)==h,name
assert sha(V/'scenes/000001.json')==pins['scene_sha256']
assert sha(V/'scenes/MANIFEST.json')==pins['manifest_sha256']
assert json.loads((V/'scenes/000001.json').read_text())['split']=='train'
out=HERE/'results/rlinf_fp32_smoke_train000001_s42'
with np.load(out/'000001.npz') as z:
    assert z['actions'].shape==(100,16) and len(z['q'])==101
    assert np.isfinite(z['actions']).all() and np.isfinite(z['q']).all()
    assert len(z['t'])==101 and z['t'][-1]==10
s=json.loads((out/'summary.json').read_text())[0];a=json.loads((out/'aggregate.json').read_text())
assert s['policy_id']==old['policy_id'] and s['requests']==7 and s['sim_seconds']==10
assert s['seed']==42 and s['image_orientation']=='official' and not s['official_score']
assert all(h==pins['v007_sha256'][name] for name,h in a['code_sha256'].items())
log=(HERE/'isaac.log').read_text();assert 'AGGREGATE ' in log and 'rc=0' in log
with socket.socket() as sock:sock.bind(('127.0.0.1',19419))
report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed',
    'scope':'engineering connectivity only; not policy score acceptance',
    'original_wrapper_status':old['status'],'wrapper_record_sha256':sha(HERE/'smoke_record.json'),
    'verification_method':'separate process after Isaac app.close; original incomplete record retained',
    'actions':100,'observations':101,'requests':7,'sim_seconds':10,'policy_id':s['policy_id'],
    'mean_latency_s':s['mean_latency_s'],'batch_wall_s':s['batch_wall_s'],
    'frozen_inputs_unchanged':True,'tunnel_port_closed':True,'official_score':False,
    'gpu_process_inventory':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip(),
    'result_files':{str(p.relative_to(HERE)):sha(p) for p in out.iterdir() if p.is_file()},
    'verifier_sha256':sha(pathlib.Path(__file__)),'isaac_log_sha256':sha(HERE/'isaac.log')}
(HERE/'smoke_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
