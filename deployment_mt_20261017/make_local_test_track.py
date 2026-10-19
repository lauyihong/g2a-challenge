"""Writes test_track_task123_local.json: a LOCAL TEST track for serve_mt.py, NOT an official track.

It is the official Task3-2 10 Hz track (closed_loop_20261012/task3-2_track_10hz.json) with its six-variant list replaced:
ids = comparison_mt/mt_prompt.py OFFICIAL_VARIANTS for Task1-3 (task1-2/1-3/2-2/3-3 assumed from the dataset folders and
the website's id template, not yet seen in an official track file) and instruction = the documented official instruction
of each family (official_docs task-prompts). Bounds, cameras, schemas, action_dt_s and timeouts are copied from Task3-2;
identity fields are replaced so the file cannot pass for an official track. Use it only to exercise all six variants
locally; an official Task1-3 evaluation must use the downloaded official track.json. Standard library only.
"""
import sys
import json
import hashlib
import pathlib
import importlib.util

B = pathlib.Path('/nvme4/tower-challenge-training')
SRC = B / 'closed_loop_20261012/task3-2_track_10hz.json'
OUT = pathlib.Path(__file__).resolve().with_name('test_track_task123_local.json')
TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
         'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']

spec = importlib.util.spec_from_file_location('mt_prompt', B / 'comparison_mt/mt_prompt.py')
mt_prompt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt_prompt)

raw = SRC.read_bytes()
track = json.loads(raw)
assert track['id'] == 'tower-sim-task3-2' and track['variants'][0]['instruction'] == mt_prompt.official_instruction(TASKS[4])
track.update(id='local-test-task123-six', title='LOCAL TEST ONLY - Task1-3 six variants (not an official track)',
             official=False, version='local-test', policy_track_version='local-test',
             variants=[dict(id=t, episodes=10, instruction=mt_prompt.official_instruction(t)) for t in TASKS])
for k in ('tower_git_sha', 'runtime_identity', 'scorer_identity', 'scene_manifest_identity'):
    track[k] = 'local-test-not-official'
track['local_test_note'] = ('Derived from ' + str(SRC) + ' (sha256 ' + hashlib.sha256(raw).hexdigest() + '): variants '
                            'replaced by the six Task1-3 ids of mt_prompt.py with the documented instructions; bounds, '
                            'cameras, schemas, dt and timeouts copied from Task3-2. Not for official submission.')
OUT.write_text(json.dumps(track, indent=2) + '\n')
print('WROTE', OUT, hashlib.sha256(OUT.read_bytes()).hexdigest(), file=sys.stderr)
