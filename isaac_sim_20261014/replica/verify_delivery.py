"""Artifact and protocol verification; no simulation changes."""
import pathlib,json,hashlib,py_compile,subprocess,sys
import numpy as np,imageio_ffmpeg
W=pathlib.Path('/root/autodl-tmp/tower_sim');R=W/'replica/results';out={}
for p in (W/'replica').glob('*.py'):py_compile.compile(str(p),doraise=True)
out['python_compile']='pass'
p=R/'m3_hold_210s';summary=json.loads((p/'summary.json').read_text());cfg=json.loads((p/'config.json').read_text());reqs=json.loads((p/'requests.json').read_text());traj=np.load(p/'trajectory.npz');events=json.loads((p/'events.json').read_text())
assert summary['completed'] and summary['sim_seconds']==210 and summary['steps']==2100 and summary['requests']==132
assert traj['state'].shape==(2101,16) and traj['block_poses'].shape==(2101,8,7) and traj['actions'].shape==(2100,16)
assert np.isfinite(traj['state']).all() and np.isfinite(traj['block_poses']).all()
assert len(events)==2100 and events[-1]['step']==2100
sys.path.insert(0,str(W/'reference/protocol'));from tower_protocol import sample_seed
for i,r in enumerate(reqs):
 assert r['step']==i*16 and r['sample_index']==i and r['sample_seed']==sample_seed(cfg['seed'],i)
 assert np.array_equal(np.asarray(r['input_state'],np.float32),traj['state'][r['step']])
 n=min(16,2100-r['step']);assert np.array_equal(np.array(r['action_chunk'][:n],np.float32),traj['actions'][r['step']:r['step']+n])
 assert len(r['image_sha256'])==4
out['protocol_trajectory_alignment']='pass';out['requests']=132;out['executed_actions']=2100
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();res=subprocess.run([ffmpeg,'-v','error','-i',str(p/'rollout.mp4'),'-f','null','-'],capture_output=True,text=True);assert res.returncode==0,res.stderr
out['video_full_decode']='pass'
gen=imageio_ffmpeg.read_frames(str(p/'rollout.mp4'),pix_fmt='rgb24');meta=next(gen);frames=0
for frame in gen:frames+=1
assert frames==210 and abs(meta['duration']-210)<.1 and meta['size']==(1280,992) and meta['fps']==1
from PIL import Image
(W/'report_images').mkdir(exist_ok=True)
Image.frombytes('RGB',meta['size'],frame).save(W/'report_images/hold_final.png')
out['video']={'frames':frames,'fps':meta['fps'],'size':meta['size'],'duration':meta['duration']}
inp=json.loads((R/'input_manifest.json').read_text())
for name,h in inp['sha256'].items():assert hashlib.sha256((W/name).read_bytes()).hexdigest()==h,name
for name,st in inp['demonstrations'].items():
 s=(W/'data/task3-2_vertical_stacking_2'/name).stat();assert s.st_size==st['bytes'] and s.st_mtime_ns==st['mtime_ns'],name
out['input_fingerprints_unchanged']='pass';out['hdf_count']=55
out['config_sha256']=hashlib.sha256((W/'replica/configs/v005_response_filter.json').read_bytes()).hexdigest();assert out['config_sha256']==json.loads((R/'ACCEPTANCE.json').read_text())['config_sha256']
tele=[]
for proc in pathlib.Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:cmd=(proc/'cmdline').read_bytes().split(b'\0')
 except (PermissionError,FileNotFoundError,ProcessLookupError):continue
 if cmd and cmd[0].endswith(b'/omni.telemetry.transmitter'):tele.append({'pid':int(proc.name),'anonymous_disabled':b'--/telemetry/enableAnonymousData=false' in cmd,'cloud_mode':b'--/telemetry/mode=cloud' in cmd})
out['telemetry_processes']=tele
(R/'DELIVERY_VERIFICATION.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
