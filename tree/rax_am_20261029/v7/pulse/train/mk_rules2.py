"""[v7t4 pulse] Writes teacher rule files rules_<tag>.json, working arm only, no idle-arm motion. Round 2: low start before contact, then the finger climbs the rear face linearly in the stroke through the window where the target's weight is on the far edge of L1_2 (s 50-105), so it never slides down the face while in contact; the descent happens while out of contact (back-off). The last L2 push re-enters higher so its clearance to L1 equals the other pushes (official demo 2.3 mm against 5.3-5.5 mm).
Left arm on L3 of 4-3 (first three pushes): the rzl30 stroke measured in the open-loop replay x1_43.
usage: mk_rules2.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
V42, V43 = 'task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3'


def pause(dz):
    return [dict(op='move', n=16, dd=-24), dict(op='move', n=12, dz=dz), dict(op='wait', n=4), dict(op='move', n=16, dd=0)]


def low(L):
    return [dict(op='adv', to=-8, zto=-L)]


def back(ph01, ph2):
    return [dict(arm=1, layer=1, ks=[0, 1, 3, 4], s_start=-30.0, phases=ph01), dict(arm=1, layer=1, ks=[2, 5], s_start=-30.0, phases=ph2)]


LEFT = dict(arm=0, layer=2, s_start=-14.0, phases=[dict(op='adv', to=60, zr=0.3)])


def tag(L, top, S, after=-2.0, after2=1.0):
    head = low(L) + [dict(op='adv', to=S, zto=top)]
    return back(head + pause(after), head + pause(after2))


def saw(L, top1, mid, top2, S1=55, S2=105, after=-2.0, after2=1.0):
    head = low(L) + [dict(op='adv', to=S1, zto=top1)] + pause(mid) + [dict(op='adv', to=S2, zto=top2)]
    return back(head + pause(after), head + pause(after2))


R = {
    'h': tag(6, 11, 105),
    'i': tag(6, 10.7, 90),
    'j': tag(8, 11, 105),
    # saw-tooth: two strokes, each climbing while in contact, the descent only out of contact
    'k': saw(3, 8.5, 0.0, 10.0),
    # back-off soon after the target's centre passes the far edge of L1_2
    'm': tag(6, 9.0, 80),
    # m with the last push's re-entry lower (tail of the low-friction target rested on the pad at +1)
    's': tag(6, 9.0, 80, after2=-1.0),
    't': tag(6, 9.0, 80, after2=0.0),
    'p': tag(6, 8.0, 72),
    'q': tag(6, 9.6, 86),
    # m, but S=80 only where it is needed most: k0, k1 back off a little later (lower tilt at re-contact)
    'r': [dict(arm=1, layer=1, ks=[0, 1, 3, 4], s_start=-30.0, phases=low(6) + [dict(op='adv', to=90, zto=10.7)] + pause(-2.0)),
          dict(arm=1, layer=1, ks=[2, 5], s_start=-30.0, phases=low(6) + [dict(op='adv', to=80, zto=9.0)] + pause(1.0))],
    # steeper for the pushes with less hold-down on L1_2
    'o': [dict(arm=1, layer=1, ks=[0, 3], s_start=-30.0, phases=low(6) + [dict(op='adv', to=105, zto=11)] + pause(-2.0)),
          dict(arm=1, layer=1, ks=[1, 4], s_start=-30.0, phases=low(8) + [dict(op='adv', to=105, zto=13)] + pause(-2.0)),
          dict(arm=1, layer=1, ks=[2, 5], s_start=-30.0, phases=low(8) + [dict(op='adv', to=105, zto=13)] + pause(1.0))],
}
for t, r in R.items():
    (H / f'rules_{t}.json').write_text(json.dumps({V42: r, V43: r + [LEFT]}))
    print(t)
