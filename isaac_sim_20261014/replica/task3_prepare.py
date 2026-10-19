"""Create separate Task 3 entrypoints, leaving Task 1/2 sources byte-for-byte intact."""
import pathlib,json
R=pathlib.Path(__file__).resolve().parent
s=(R/'closed_loop_fast.py').read_text().replace('from runtime_options import','from task3_runtime import').replace('from replica_fast_env import','from replica_v006_env import')
s=s.replace("'closed_loop_fast.py','replica_fast_env.py'","'closed_loop_task3.py','replica_v006_env.py','task3_runtime.py','replica_fast_env.py'")
(R/'closed_loop_task3.py').write_text(s)
s=(R/'replay.py').read_text().replace('from replica_env import','from replica_v006_env import')
s=s.replace("['replica_env.py','replay.py']","['replica_v006_env.py','replica_fast_env.py','replay_task3.py']")
(R/'replay_task3.py').write_text(s)
s=(R/'batch_runner.py').read_text().replace('from runtime_options import','from task3_runtime import')
s=s.replace("ap.add_argument('--episodes'","ap.add_argument('--config',default='configs/v005_response_filter.json');ap.add_argument('--episodes'")
s=s.replace("'closed_loop_fast.py'","'closed_loop_task3.py'").replace("'replica_fast_env.py','runtime_options.py'","'replica_v006_env.py','replica_fast_env.py','task3_runtime.py','runtime_options.py'")
s=s.replace("for key in ['port'","for key in ['config','port'")
s=s.replace("identity=dict(settings=settings", "identity=dict(config_sha256=hashlib.sha256(pathlib.Path(args.config).read_bytes()).hexdigest(),settings=settings")
(R/'batch_task3.py').write_text(s)
s=(R/'runtime_options.py').read_text();a=s.index('def frozen_config(');b=s.index('\ndef perturbations',a)
s=s[:a]+'''def frozen_config(path='configs/v005_response_filter.json'):
    raw=pathlib.Path(path).read_bytes();sha=hashlib.sha256(raw).hexdigest()
    registry=json.loads(pathlib.Path('configs/task3_frozen.json').read_text())
    assert sha==registry[pathlib.Path(path).name], 'Frozen Task 3 configuration mismatch'
    return json.loads(raw)

'''+s[b:]
(R/'task3_runtime.py').write_text(s)
print('Created independent Task 3 entrypoints')
