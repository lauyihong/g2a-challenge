"""A clearly labeled incomplete result directory to exercise attempt preservation."""
import json,pathlib
p=pathlib.Path('/root/autodl-tmp/tower_sim/replica/results/task2_batch_dummy__0000_000046_s0__attempt001')
p.mkdir(exist_ok=False)
(p/'TEST_FIXTURE.json').write_text(json.dumps({'synthetic_incomplete_attempt':True,'note':'No simulation ran here. Batch runner must preserve this directory and use attempt002.'},indent=2))
print(p)
