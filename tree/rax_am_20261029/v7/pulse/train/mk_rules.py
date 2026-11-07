"""[v7t4 pulse] Writes teacher rule files rules_<tag>.json: the same push edit for both variants, working arm only (back arm, L2 layer), no idle-arm motion. usage: mk_rules.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
PAUSE = lambda dz=-2: [dict(op='move', n=16, dd=-24), dict(op='move', n=12, dz=dz), dict(op='wait', n=4), dict(op='move', n=16, dd=0)]  # noqa: E731
R = {
    'e': dict(s_start=-20.0, phases=[dict(op='adv', to=-14, zr=-0.2), dict(op='adv', to=40, zr=0.3), dict(op='adv', to=90)] + PAUSE() + [dict(op='adv', to=150, zr=0.15)]),
    'f': dict(s_start=-14.0, phases=[dict(op='adv', to=40, zr=0.25), dict(op='adv', to=90)] + PAUSE() + [dict(op='adv', to=150, zr=0.15)]),
    'g': dict(s_start=-20.0, phases=[dict(op='adv', to=-14, zr=-0.3), dict(op='adv', to=150, zr=0.08)]),
}
for t, r in R.items():
    x = dict(arm=1, layer=1, **r)
    (H / f'rules_{t}.json').write_text(json.dumps({'task4-2_full_tower_pushdown_2': [x], 'task4-3_full_tower_pushdown_3': [x]}))
    print(t)
