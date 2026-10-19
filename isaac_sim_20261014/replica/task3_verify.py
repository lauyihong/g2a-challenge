"""Task3 evidence checks; no simulator or policy mutations."""
import pathlib,json,hashlib,ast,sys,numpy as np
R=pathlib.Path(__file__).resolve().parent;W=R.parent;out={}
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
manifest=json.loads((R/'results/input_manifest.json').read_text())
for n,h in manifest['sha256'].items():assert sha(W/n)==h,n
for n,st in manifest['demonstrations'].items():
 p=W/'data/task3-2_vertical_stacking_2'/n;s=p.stat();assert s.st_size==st['bytes'] and s.st_mtime_ns==st['mtime_ns']
out['read_only_inputs']=dict(hashed=len(manifest['sha256']),demo_size_mtime=len(manifest['demonstrations']))
old=json.loads((W/'TASK2_DELIVERY_MANIFEST.json').read_text()) if (W/'TASK2_DELIVERY_MANIFEST.json').exists() else None
out['task2_manifest_type']=type(old).__name__
for n in ['replica_fast_env.py','closed_loop_fast.py','runtime_options.py','episode_metrics.py','policy_slots.py','batch_runner.py']:
 assert sha(R/n)==old['replica/'+n]['sha256'],n
out['task2_entrypoints_unchanged']=True
for n,h in {'replica_env.py':'b5624c10f3e666bbfdc357a572e26add9a358631dcfc48fc588e43de2b671add','closed_loop.py':'83f7bb3dd8db2595466f8c5de67f59fa37d766f082a4275ce1a285667b511dbf','boot.py':'3c0b644943568a4fdb7011760f84c054f96a00479b3955fbb2fec723472b4b52','configs/v005_response_filter.json':'33a2c332c3e1c83a444459747e407db2fc13781a2db04c16d01bd63bb6adc6fa'}.items():assert sha(R/n)==h,n
out['protected_originals_unchanged']=True
for p in R.glob('*.py'):ast.parse(p.read_text())
out['syntax']='pass'
frozen=json.loads((R/'configs/task3_frozen.json').read_text())
for n,h in frozen.items():assert sha(R/'configs'/n)==h
out['frozen']=frozen
# Only step/reset are specialized. State is inherited and reads physical joints.
tree=ast.parse((R/'replica_v006_env.py').read_text());methods=[x.name for c in tree.body if isinstance(c,ast.ClassDef) for x in c.body if isinstance(x,ast.FunctionDef)]
assert methods==['reset','step'];assert 'set_joint_positions' not in (R/'replica_v006_env.py').read_text()
out['state_override_absent']=True
sys.path.insert(0,str(W/'reference/protocol'));from tower_protocol import sample_seed
out['episodes']={}
for p in sorted((R/'results').glob('task3*/trajectory.npz')):
 folder=p.parent;s=json.loads((folder/'summary.json').read_text());c=json.loads((folder/'config.json').read_text())
 if not s.get('full_210s_evaluation'):continue
 z=np.load(p);req=json.loads((folder/'requests.json').read_text());assert len(req)==132 and len(z['actions'])==2100 and len(z['state'])==2101
 assert s['completed'] and s['demonstration_access_guard_passed']
 assert np.isfinite(z['state']).all() and np.isfinite(z['block_poses']).all()
 for i,r in enumerate(req):
  assert r['step']==i*16 and r['sample_seed']==sample_seed(c['args']['seed'],i)
  assert np.array_equal(np.array(r['input_state'],np.float32),z['state'][r['step']])
  n=min(16,2100-r['step']);assert np.array_equal(np.array(r['action_chunk'][:n],np.float32),z['actions'][r['step']:r['step']+n])
 assert c['frozen_config_sha256'] in frozen.values()
 out['episodes'][folder.name]=dict(complete=True,alignment='pass',policy_id=c['policy_id'])
out['expert_block_trajectories_unchanged']=[]
for p in (R/'results/task3_expert_v006').glob('*.npz'):
 new=np.load(p);old=np.load(R/'results/task2_accept_pt16'/p.name)
 out['expert_block_trajectories_unchanged'].append(dict(scene=p.stem,bitwise_equal=bool(np.array_equal(new['blocks'],old['blocks'])),back_state_bitwise_equal=bool(np.array_equal(new['q'][:,8:],old['q'][:,8:]))))
out['matrix_concurrency']={}
for p in (R/'results').glob('task3*/scheduler_events.jsonl'):
 lines=[json.loads(x) for x in p.read_text().splitlines()];peak_total=max(sum(r['active'].values()) for r in lines);peak_port=max(max(r['active'].values()) for r in lines)
 assert peak_total<=4 and peak_port<=2;out['matrix_concurrency'][p.parent.name]=dict(peak_total=peak_total,peak_port=peak_port)
tele=[]
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
 try:a=p.read_bytes().split(b'\0')
 except OSError:continue
 if a and a[0].endswith(b'/omni.telemetry.transmitter'):tele.append(p.parent.name)
assert not tele;out['telemetry_processes']=tele
(R/'results/TASK3_VERIFICATION.json').write_text(json.dumps(out,indent=2));print('TASK3_VERIFY',len(out['episodes']),'complete episodes;',out['matrix_concurrency'])
