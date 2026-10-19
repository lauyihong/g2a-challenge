"""Read-only final completeness audit; run after task3_finish.sh finishes."""
import pathlib, json, itertools, hashlib, datetime

R = pathlib.Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())
batch = R / 'results/task3_matrix'
aggregate = read(batch / 'aggregate.json')
analysis = read(batch / 'task3_analysis.json')
verify = read(R / 'results/TASK3_VERIFICATION.json')
manifest = read(batch / 'manifest.json')
models = {
    'A': (18787, 'pi05v2_A_long_s42_20261013.final'),
    'G42hold': (18788, 'task32-pi05-G15000events-hold100-v1'),
    'G42': (18789, 'task32-pi05-G15000events-v1'),
}
scenes = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
seeds = [0, 42, 43, 44, 45, 46]
expected = set(itertools.product(models, scenes, seeds))
rows = aggregate['episodes']
assert aggregate['requested'] == aggregate['finished'] == aggregate['completed_210s'] == 126
assert len(rows) == 126
assert {(r['model'], r['scene'], r['seed']) for r in rows} == expected
assert len({r['folder'] for r in rows}) == 126
assert len(analysis['episodes']) == 126
assert len(verify['episodes']) == 133
for row in rows:
    assert (row['port'], row['policy_id']) == models[row['model']]
    assert row['returncode'] == 0 and not row['timed_out']
    assert row['summary']['completed'] and row['summary']['full_210s_evaluation']
    config = read(pathlib.Path(row['folder']) / 'config.json')
    assert config['policy_id'] == row['policy_id']
    assert config['args']['seed'] == row['seed']
    assert pathlib.Path(config['args']['scene']).stem == row['scene']
    assert config['frozen_config_sha256'] == manifest['config_sha256']
reused = [r for r in rows if r['reused']]
original_a = [r for r in rows if r['model'] == 'A' and r['seed'] == 0]
assert len(original_a) == 7 and all(r['reused'] for r in original_a)
assert all('task3_A_v006_s0' in r['folder'] for r in original_a)
for name, digest in manifest['code_sha256'].items():
    assert hashlib.sha256((R / name).read_bytes()).hexdigest() == digest
assert len(verify['expert_block_trajectories_unchanged']) == 7
assert all(r['bitwise_equal'] and r['back_state_bitwise_equal'] for r in verify['expert_block_trajectories_unchanged'])
assert not verify['telemetry_processes']
assert all(v == 0 for v in aggregate['active_per_port'].values())
assert all(m['n'] == 42 for m in analysis['models'].values())
out = dict(
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    status='pass', matrix_combinations=126, models=3, episodes_per_model=42,
    reused_a_seed0=7, newly_run_matrix=119, unique_complete_task3_policy_runs=133,
    existing_matrix_reused_on_last_invocation=len(reused)-7,
    scheduler=verify['matrix_concurrency'],
    expert_unchanged=True, frozen_runtime_unchanged=True,
    source='task3_final_audit.py',
)
(R / 'results/task3_final_audit.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out))
