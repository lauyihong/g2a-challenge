"""M1 frame-zero comparison and optional full expert replay, with request-cadence rendering."""
import argparse,json,pathlib,time,io,hashlib,faulthandler
faulthandler.enable();faulthandler.dump_traceback_later(120,repeat=True)
from runtime_options import add_options,app_config,frozen_config,perturbations
ap=argparse.ArgumentParser();add_options(ap)
ap.add_argument('--tag',required=True);ap.add_argument('--episodes',default='validation')
ap.add_argument('--replay',action='store_true');ap.add_argument('--replay-seconds',type=float,default=1e9)
args=ap.parse_args();total_start=time.perf_counter()
from boot import SimulationApp
app=SimulationApp(app_config(args))
from replica_fast_env import Replica,W
import numpy as np,h5py
from PIL import Image
from skimage.metrics import structural_similarity
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
options=perturbations(args);options['legacy_images']=args.legacy_images
e=Replica(app,frozen_config(),options);results=[]
ids=['000021','000023','000032','000033','000040','000044','000046'] if args.episodes=='validation' else args.episodes.split(',')
for eid in ids:
    scene=json.loads((W/'reference/closed_loop/scenes'/f'{eid}.json').read_text());e.reset(scene)
    rec={'scene':eid,'args':vars(args),'q_reset_max_error':float(abs(e.state()-scene['qpos']).max()),'cameras':{},'timing':{},'perturb_stage':e.perturb_stage_report,'perturb_scene':e.perturb_scene_report}
    rec['runtime_block_masses']=np.asarray(e.bview.get_masses()).tolist()
    rec['physics_scene_attributes']={str(p.GetPath()):{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.GetName().startswith(('physics:','physxScene:'))} for p in e.stage.Traverse() if p.GetTypeName()=='PhysicsScene'}
    with h5py.File(next((W/'data/task3-2_vertical_stacking_2').glob('episode_'+eid+'*')),'r') as f:
        t=time.perf_counter();before=e.state();images=e.images(args.warmup_frames);rec['timing']['first_render_s']=time.perf_counter()-t
        assert np.max(abs(e.state()-before))<1e-7
        for name,im in images.items():
            ref=np.asarray(Image.open(io.BytesIO(f['observations/images/'+name][0].tobytes())).convert('RGB'))
            rec['cameras'][name]={'ssim':float(structural_similarity(ref,im,channel_axis=-1,data_range=255)), 'mae':float(abs(ref.astype(float)-im).mean())}
            if eid=='000046':Image.fromarray(np.concatenate([ref,im],axis=1)).save(out/(name+'.png'))
        # Invalidate accumulated render history by moving through recorded commands.
        cmd=f['leader/qpos'][:];times=f['sim/time'][:];refq=f['observations/qpos'][:]
        n=min(len(times),int(args.replay_seconds*30)+1) if args.replay else 97
        qs=[e.state()];blocks=[e.blocks()];contacts=[];render_times=[];physics_s=0.;diagnostics_s=0.;image_changes=[]
        for i in range(n-1):
            t=time.perf_counter();e.step(cmd[i],float(times[i+1]-times[i]));physics_s+=time.perf_counter()-t
            t=time.perf_counter();qs.append(e.state());blocks.append(e.blocks());contacts.append(e.contact_forces());diagnostics_s+=time.perf_counter()-t
            if (i+1)%48==0:
                before=e.state();t=time.perf_counter();im=e.images(args.render_frames);render_times.append(time.perf_counter()-t)
                assert all(x.shape==(480,640,3) for x in im.values())
                assert np.max(abs(e.state()-before))<1e-7
                image_changes.append({c:float(abs(im[c].astype(float)-images[c]).mean()) for c in im})
                if (i+1) in [480,960,1440]:
                    for name,frame in im.items():Image.fromarray(frame).save(out/f'{eid}_{i+1}_{name}.png')
                progress=dict(scene=eid,sim_s=float(times[i+1]),render_s=render_times[-1])
                (out/'progress.json').write_text(json.dumps(progress));print('RENDER_PROGRESS',json.dumps(progress),flush=True)
                faulthandler.cancel_dump_traceback_later();faulthandler.dump_traceback_later(120,repeat=True)
        rec['timing'].update(physics_s=physics_s,diagnostics_s=diagnostics_s,request_render_s=render_times,sim_s=float(times[n-1]));rec['image_change_mae_from_initial']=image_changes
        q=np.array(qs);b=np.array(blocks);cf=np.array(contacts)
        bilateral=(np.linalg.norm(cf,axis=-1)>.01).all(axis=2).any(axis=1)
        held=bilateral & ((b[1:,6:,2]-e.initial[6:,2])>.02);streak=np.zeros(2,int);maximum=streak.copy()
        for h in held:streak=np.where(h,streak+1,0);maximum=np.maximum(maximum,streak)
        rec['grasp_success_each']=(maximum>=15).tolist();rec['final_status']=e.status();rec['completed_replay']=n==len(times)
        rec['joint_rmse_rad']=float(np.sqrt(np.mean((q[:,np.r_[0:7,8:15]]-refq[:n,np.r_[0:7,8:15]])**2)))
        if args.replay:np.savez_compressed(out/f'{eid}.npz',q=q,blocks=b,contacts=cf)
    results.append(rec);(out/'summary.json').write_text(json.dumps(results,indent=2));print('BENCHMARK_RESULT',json.dumps(rec),flush=True)
(out/'runtime.json').write_text(json.dumps({'total_wall_s':time.perf_counter()-total_start,'args':vars(args)},indent=2))
app.close()
faulthandler.cancel_dump_traceback_later()
