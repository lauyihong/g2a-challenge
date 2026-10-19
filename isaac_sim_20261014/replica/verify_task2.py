"""Read-only evidence verification; writes only Task 2's own verification JSON."""
import ast,hashlib,json,pathlib,sys,subprocess
import numpy as np
W=pathlib.Path('/root/autodl-tmp/tower_sim');R=W/'replica/results';report={}
inp=json.loads((R/'input_manifest.json').read_text())
for name,h in inp['sha256'].items():assert hashlib.sha256((W/name).read_bytes()).hexdigest()==h,name
for name,st in inp['demonstrations'].items():
 s=(W/'data/task3-2_vertical_stacking_2'/name).stat();assert s.st_size==st['bytes'] and s.st_mtime_ns==st['mtime_ns'],name
report['read_only_inputs_unchanged']={'sha256_files':len(inp['sha256']),'demonstration_size_mtime':len(inp['demonstrations'])}
from runtime_options import frozen_config,FROZEN_SHA
frozen_config();report['frozen_config_sha256']=FROZEN_SHA
for name,h in {'replica_env.py':'b5624c10f3e666bbfdc357a572e26add9a358631dcfc48fc588e43de2b671add','closed_loop.py':'83f7bb3dd8db2595466f8c5de67f59fa37d766f082a4275ce1a285667b511dbf','boot.py':'3c0b644943568a4fdb7011760f84c054f96a00479b3955fbb2fec723472b4b52'}.items():
 assert hashlib.sha256((W/'replica'/name).read_bytes()).hexdigest()==h
report['protected_original_source_unchanged']=True
for p in (W/'replica').glob('*.py'):ast.parse(p.read_text())
report['python_syntax']='pass';report['replays']={};report['episodes']={}
for variant in ['pt16','pt64','rt']:
 p=R/('task2_accept_pt64_separate' if variant=='pt64' else f'task2_accept_{variant}')
 if not (p/'summary.json').exists():continue
 rows=json.loads((p/'summary.json').read_text());comparisons=[]
 for row in rows:
  eid=row['scene'];new=np.load(p/f'{eid}.npz');old=np.load(R/'m2_v005_validation'/f'{eid}.npz')
  comparisons.append(dict(scene=eid,success_5mm=row['final_status']['success_by_xy_mm']['5'],
    full_q_bitwise_identical=bool(np.array_equal(new['q'],old['q'])),full_block_trajectory_bitwise_identical=bool(np.array_equal(new['blocks'],old['blocks'])),
    joint_q_max_difference_rad=float(abs(new['q'][:,np.r_[0:7,8:15]]-old['q'][:,np.r_[0:7,8:15]]).max()),
    final_block_position_difference_mm=(np.linalg.norm(new['blocks'][-1,6:,:3]-old['blocks'][-1,6:,:3],axis=1)*1000).tolist()))
 report['replays'][variant]=dict(completed=sum(x['completed_replay'] for x in rows),success_5mm=sum(x['final_status']['success_by_xy_mm']['5'] for x in rows),comparisons_to_task1=comparisons)
sys.path.insert(0,str(W/'reference/protocol'));from tower_protocol import sample_seed
for p in sorted(R.glob('task2*/summary.json')):
 s=json.loads(p.read_text())
 if not isinstance(s,dict) or not s.get('full_210s_evaluation'):continue
 folder=p.parent;cfg=json.loads((folder/'config.json').read_text());req=json.loads((folder/'requests.json').read_text());traj=np.load(folder/'trajectory.npz')
 assert s['completed'] and s['steps']==2100 and len(req)==132
 assert traj['state'].shape==(2101,16) and traj['block_poses'].shape==(2101,8,7) and traj['actions'].shape==(2100,16)
 assert np.isfinite(traj['state']).all() and np.isfinite(traj['block_poses']).all()
 for i,r in enumerate(req):
  assert r['step']==i*16 and r['sample_seed']==sample_seed(cfg['args']['seed'],i)
  assert np.array_equal(np.asarray(r['input_state'],np.float32),traj['state'][r['step']])
  n=min(16,2100-r['step']);assert np.array_equal(np.asarray(r['action_chunk'][:n],np.float32),traj['actions'][r['step']:r['step']+n])
  assert len(r['image_sha256'])==4
 report['episodes'][folder.name]=dict(request_action_alignment='pass',complete_210s=True,video_frames=s['video_frames'])
 if s['video_frames']:
  import imageio_ffmpeg
  cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(folder/'rollout.mp4'),'-f','null','-']
  res=subprocess.run(cmd,capture_output=True);assert res.returncode==0,res.stderr
  gen=imageio_ffmpeg.read_frames(str(folder/'rollout.mp4'));meta=next(gen);count=sum(1 for _ in gen)
  assert count==s['video_frames'] and abs(meta['duration']-210)<=1/meta['fps']+.01
  report['episodes'][folder.name]['video_decode']=dict(frames=count,duration_s=meta['duration'],fps=meta['fps'])
tele=[]
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
 try:cmd=p.read_bytes().split(b'\0')
 except OSError:continue
 if cmd and cmd[0].endswith(b'/omni.telemetry.transmitter'):tele.append(str(p.parent))
report['telemetry_processes']=tele
(R/'TASK2_VERIFICATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
