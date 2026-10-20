"""Run frozen v007 for ten seconds on one frozen train scene; engineering only."""
import sys,pathlib,json,hashlib,importlib.util,os,runpy,argparse,datetime
sys.dont_write_bytecode=True
ROOT=pathlib.Path('/root/autodl-tmp/tower_sim');HERE=ROOT/'rlinf_integration_20261019';V007=ROOT/'v007'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
ap=argparse.ArgumentParser();ap.add_argument('--expected-policy-id',required=True);ap.add_argument('--gpu',type=int,required=True);args=ap.parse_args()
spec=importlib.util.spec_from_file_location('dev_checker',ROOT/'precision_20261019/devset/run_dev_v007.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
pins=json.loads((HERE/'sim_preflight.json').read_text())
def verify():
    assert d.check_v007()==pins['v007_sha256']
    assert sha(V007/'scenes/000001.json')==pins['scene_sha256']
    assert sha(V007/'scenes/MANIFEST.json')==pins['manifest_sha256']
    assert json.loads((V007/'scenes/000001.json').read_text())['split']=='train'
verify()
shadow=HERE/'shadow_v007';shadow.mkdir(exist_ok=False)
results=HERE/'results';results.mkdir(exist_ok=False)
for name in ['closed_loop_v007.py','v007_env.py','v007_metrics.py','boot.py','official_config_v007.json','configs','scenes']:
    os.symlink(V007/name,shadow/name)
os.symlink(results,shadow/'results')
tag='rlinf_fp32_smoke_train000001_s42'
rec={'started_utc':now(),'scope':'10-second engineering connectivity only; no policy score acceptance',
    'scene':'000001','split':'train','seed':42,'seconds':10,'gpu':args.gpu,'policy_id':args.expected_policy_id,
    'source_sha256':pins,'runner_sha256':sha(__file__),'status':'running'}
record=HERE/'smoke_record.json';record.write_text(json.dumps(rec,indent=2))
try:
    sys.path.insert(0,str(V007))
    import v007_env as V
    V.V=shadow
    sys.argv=[str(V007/'closed_loop_v007.py'),'--port','19419','--expected-policy-id',args.expected_policy_id,
        '--episodes','000001','--tag',tag,'--seed','42','--envs','1','--seconds','10','--image-orientation','official','--gpu',str(args.gpu)]
    runpy.run_path(str(V007/'closed_loop_v007.py'),run_name='__main__')
    import numpy as np
    out=results/tag;z=np.load(out/'000001.npz')
    assert z['actions'].shape==(100,16) and len(z['q'])==101
    summary=json.loads((out/'summary.json').read_text())[0];agg=json.loads((out/'aggregate.json').read_text())
    assert summary['requests']==7 and summary['sim_seconds']==10 and not summary['official_score']
    assert all(agg['code_sha256'][k]==pins['v007_sha256'][k] for k in agg['code_sha256'])
    rec.update(status='passed',actions=100,requests=7,mean_latency_s=summary['mean_latency_s'],
        result_files={str(p.relative_to(HERE)):sha(p) for p in out.iterdir() if p.is_file()})
except BaseException as e:
    rec.update(status='failed',error=repr(e));raise
finally:
    verify();rec.update(finished_utc=now(),frozen_inputs_unchanged=True)
    record.write_text(json.dumps(rec,indent=2))
