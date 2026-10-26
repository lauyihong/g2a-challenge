"""Lighting scenes (rax-t5-20261026, AMEND5): the official 10th case, which tower_lab lacks, as a render-only
approximation (eval/lighting_t5.py). 2 scenes per variant on VALIDATION demo bases, physics nominal, light parameters
drawn from default_rng(seed). Frozen before any run. usage: python make_light_scenes_t5.py OUT_DIR"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, '/root/autodl-tmp/isaaclab_tower/src')
from tower_lab import assets as A  # noqa: E402

out = Path(sys.argv[1])
man = {}
for vi, v in enumerate(('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3')):
    eps = sorted(A.list_episodes(v, ('validation',)))
    man[v] = [dict(name=f'lighting_{r:02d}', episode=eps[(r * 3 + 1) % len(eps)], case='lighting', seed=2610262000 + 100 * vi + r)
              for r in range(2)]
p = out / 'dev_t5_light_v1.json'
p.write_text(json.dumps(dict(name='dev_t5_light_v1', split='validation', cases=['lighting'], scenes=man), indent=1))
print(p.name, hashlib.sha256(p.read_bytes()).hexdigest(), json.dumps(man))
