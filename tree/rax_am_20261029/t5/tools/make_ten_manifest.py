"""Official-style 10-case scene manifest for RAX-AM T5 (AutoDL): the rep-00 nine cases of rax_t5_20261026
scenes/dev_t5_v1.json plus lighting_00 of scenes/dev_t5_light_v1.json, entries copied verbatim (same episodes, cases,
seeds as every RAX / BC T5 table), so the 10 cases can be split into jobs of <= 60 min.
usage: make_ten_manifest.py OUT_JSON"""
import hashlib
import json
import sys
from pathlib import Path

S = Path('/root/autodl-tmp/tower_sim/rax_t5_20261026/scenes')
a = json.loads((S / 'dev_t5_v1.json').read_text())
b = json.loads((S / 'dev_t5_light_v1.json').read_text())
assert a['split'] == b['split'] == 'validation'
R00 = ['nominal_00', 'lightweight_00', 'heavy_00', 'uneven_00', 'slippery_00', 'high_friction_00', 'shifted_00',
       'irregular_00', 'combined_00']
out = dict(name='raxam_ten_t5_v1', split='validation', cases=a['cases'] + ['lighting'],
           sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (S / 'dev_t5_v1.json', S / 'dev_t5_light_v1.json')},
           scenes={})
for v in a['scenes']:
    sc = [s for s in a['scenes'][v] if s['name'] in R00] + [s for s in b['scenes'][v] if s['name'] == 'lighting_00']
    assert len(sc) == 10, (v, [s['name'] for s in sc])
    out['scenes'][v] = sc
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print('wrote', sys.argv[1], {v: [s['name'] for s in x] for v, x in out['scenes'].items()})
