"""Pinned Task3-2 data download, audit and immutable episode split."""
import concurrent.futures, hashlib, io, json, os
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download

ROOT=Path('/nvme4/tower-challenge-training')
C=ROOT/'comparison'
CAMERAS=['left_back_camera','left_wrist_camera','back_wrist_camera']

def process(record):
    rel=record['path']; eid=Path(rel).stem
    path=Path(hf_hub_download('tower-benchmark/TOWER-SimData',rel,repo_type='dataset',
                    revision=REVISION,local_dir=ROOT/'data'))
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha==record['sha256'], rel
    dest=C/'prepared'/eid; dest.mkdir(parents=True,exist_ok=True)
    if (dest/'audit.json').exists(): return json.loads((dest/'audit.json').read_text())
    with h5py.File(path) as f:
        t=f['sim/time'][:]; valid=f['sim/action_valid'][:]
        assert np.all(np.diff(t)>0) and not valid[-1]
        grid=np.arange(t[0], t[np.flatnonzero(valid)[-1]]+1e-8,.1)
        hi=np.searchsorted(t,grid).clip(0,len(t)-1);lo=(hi-1).clip(0)
        ids=np.where(abs(t[hi]-grid)<abs(t[lo]-grid),hi,lo)
        ids=ids[valid[ids]]
        assert len(set(ids))==len(ids) and abs(np.diff(t[ids])-.1).max()<.04
        state=np.concatenate([f['observations/qpos'][:],f['observations/lifter/position_mm'][:]],1)
        action=np.concatenate([f['leader/qpos'][:],f['lifter/action_mm'][:]],1)
        assert np.isfinite(state).all() and np.isfinite(action).all()
        images=np.lib.format.open_memmap(dest/'images.npy',mode='w+',dtype='uint8',shape=(len(ids),3,224,224,3))
        for cam_id,cam in enumerate(CAMERAS):
            for row,index in enumerate(ids):
                blob=f['observations/images/'+cam][index]
                raw=blob.tobytes() if isinstance(blob,np.ndarray) else bytes(blob)
                with Image.open(io.BytesIO(raw)) as im:
                    images[row,cam_id]=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
        images.flush(); del images
        np.save(dest/'state.npy',state[ids].astype('float32'))
        np.save(dest/'actions.npy',action[ids].astype('float32'))
        np.save(dest/'times.npy',t[ids]);np.save(dest/'source_indices.npy',ids)
        phase=f['sim/task_phase'][:][ids]
        np.save(dest/'phase.npy',phase) # diagnostics only; not fed to policies
        initial=f['sim/block_poses'][0]
        audit={'episode':eid,'sha256':sha,'frames_raw':len(t),'frames_10hz':len(ids),'duration':float(t[-1]-t[0]),
          'terminal_success':bool(f['sim/success'][-1]),'initial_layout_rounded_mm':np.round(initial,3).tolist(),
          'action_min':action.min(0).tolist(),'action_max':action.max(0).tolist(),
          'trajectory_hash':hashlib.sha256(np.round(action[ids],5).tobytes()).hexdigest()}
        (dest/'audit.json').write_text(json.dumps(audit,indent=2))
    print('PREPARED',eid,len(ids),flush=True)
    return audit

if __name__=='__main__':
    C.mkdir(exist_ok=True)
    REVISION=json.loads((ROOT/'first_batch.json').read_text())['revision']
    records=[json.loads(x) for x in (ROOT/'data/MANIFEST.jsonl').read_text().splitlines()]
    records=sorted([r for r in records if r['task']=='task3-2_vertical_stacking_2'],key=lambda r:r['path'])
    assert len(records)==55
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        audits=list(pool.map(process,records))
    ids=[a['episode'] for a in audits]
    hashes=[a['trajectory_hash'] for a in audits]
    assert len(set(hashes))==len(hashes), 'Exact trajectory duplicates: group split required'
    rng=np.random.default_rng(20261011); rest=rng.permutation(ids[3:]).tolist()
    split={'train':ids[:3]+rest[:37],'validation':rest[37:44],'test':rest[44:]}
    assert list(map(len,split.values()))==[40,7,8]
    stats=np.concatenate([np.load(C/'prepared'/e/'actions.npy') for e in split['train']])
    states=np.concatenate([np.load(C/'prepared'/e/'state.npy') for e in split['train']])
    norms={'action_mean':stats.mean(0),'action_std':np.maximum(stats.std(0),1e-3),
           'state_mean':states.mean(0),'state_std':np.maximum(states.std(0),1e-3),
           'active':np.ptp(stats,axis=0)>1e-4,'action_min':stats.min(0),'action_max':stats.max(0)}
    np.savez(C/'norms.npz',**norms)
    layout_hashes={hashlib.sha256(json.dumps(a['initial_layout_rounded_mm']).encode()).hexdigest() for a in audits}
    protocol={'revision':REVISION,'seed':20261011,'cameras':CAMERAS,'split':split,
      'audit':audits,'unique_initial_layouts_rounded_mm':len(layout_hashes),
      'note':'Episode generalization only; no claim of unseen-layout generalization.'}
    encoded=json.dumps(protocol,sort_keys=True,indent=2)
    if (C/'data_protocol.json').exists(): assert (C/'data_protocol.json').read_text()==encoded
    else: (C/'data_protocol.json').write_text(encoded)
    (C/'data_protocol.sha256').write_text(hashlib.sha256(encoded.encode()).hexdigest())
    print('ALL_DATA_READY',json.dumps({k:len(v) for k,v in split.items()}),'layouts',len(layout_hashes),flush=True)
