import pathlib,json,hashlib,datetime,numpy as np
R=pathlib.Path(__file__).resolve().parent
rows=json.loads((R/'results/task3_expert_v006/summary.json').read_text())
assert len(rows)==7 and all(r['completed'] and r['both_stacked']['5'] and all(r['grasp_success_each']) for r in rows)
audit=json.loads((R/'results/task3_recorded_audit.json').read_text());base={r['scene']:r for r in audit['v005_validation']};comp=[]
for r in rows:
 eid=r['episode'].split('_')[1];v=np.load(R/'results/task3_expert_v006'/f'{eid}.npz');rmse=float(np.sqrt(np.mean((v['q'][:,:7]-v['refq'][:,:7])**2)))
 assert rmse<base[eid]['left_rmse']/2
 comp.append(dict(scene=eid,v005_left_rmse=base[eid]['left_rmse'],v006_left_rmse=rmse,improvement_percent=100*(1-rmse/base[eid]['left_rmse']),final_xy_mm=r['final_xy_mm']))
candidate=R/'configs/v006_candidate002.json';cfg=json.loads(candidate.read_text());cfg['version']='v006_controller_creep';cfg['freeze_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
cfg['acceptance']='7/7 expert replays <5mm and left RMSE at least halved before any v006 learned-policy evaluation. Numeric parameters identical to candidate002.'
dest=R/'configs/v006_controller_creep.json';assert not dest.exists();dest.write_text(json.dumps(cfg,indent=2))
registry={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [R/'configs/v005_response_filter.json',dest]}
(R/'configs/task3_frozen.json').write_text(json.dumps(registry,indent=2))
out=dict(frozen_utc=cfg['freeze_utc'],configs=registry,comparison=comp,mean_v005_left_rmse=float(np.mean([r['v005_left_rmse'] for r in comp])),mean_v006_left_rmse=float(np.mean([r['v006_left_rmse'] for r in comp])),candidate002_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())
(R/'results/task3_freeze.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
