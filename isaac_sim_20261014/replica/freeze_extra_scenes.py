"""Archive exact initialization of completed training-only diagnostics; no simulation."""
import pathlib,json,numpy as np,hashlib
W=pathlib.Path('/root/autodl-tmp/tower_sim');out=W/'replica/scenes';out.mkdir(exist_ok=True)
for eid in ['000001','000002','000003','000008','000041']:
 tag='m2_v005_probe' if eid=='000001' else 'm2_v005_extra_train'
 p=W/'replica/results'/tag/(eid+'.npz');d=np.load(p)
 dest=out/(eid+'.json')
 record={'episode':eid,'qpos':d['refq'][0].tolist(),'block_poses':d['refblocks'][0].tolist(),'provenance':{'split':'train','source':str(p.relative_to(W)),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'scope':'Exact frame-0 initialization archived after diagnostic replay; not an independently sampled scene'}}
 if dest.exists():assert json.loads(dest.read_text())==record
 else:dest.write_text(json.dumps(record,indent=2))
 print(eid,hashlib.sha256(dest.read_bytes()).hexdigest())
