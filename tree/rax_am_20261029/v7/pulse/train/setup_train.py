"""[v7t4 pulse] Aliyun, CPU. Copies t4/code (read only) into v7/pulse/train/code and patches the copy of build_data.py so that every demo is edited by pulse_teacher.edit before labels, offsets and retargeting. The perception and safety constants (percept.json) are still computed from the UNEDITED demos, and the run asserts that they equal the v2 bundle's percept.json, so no limit moves.
usage: setup_train.py"""
import shutil
from pathlib import Path

R = Path('/nvme4/tower-challenge-training/rax_am_20261029')
H = R / 'v7/pulse/train'
C = H / 'code'
if C.exists():
    shutil.rmtree(C)
shutil.copytree(R / 't4/code', C)
for f in C.rglob('*'):
    if f.is_file():
        f.chmod(0o644)
shutil.copy2(H / 'pulse_teacher.py', C / 'pulse_teacher.py')
p = C / 'build_data.py'
s = p.read_text()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep("from t4am_feat import CHUNK, wrap_half_pi  # noqa: E402\n",
    "from t4am_feat import CHUNK, wrap_half_pi  # noqa: E402\nimport pulse_teacher as PT  # noqa: E402  (v7p: edited teacher)\nRULES = {}  # v7p: variant -> dict(layers, rules)\n")
rep("    d = load_demo(f)\n    s = d['segs'][k]\n    s2 = dict(s, frames=dict(s['frames']))\n",
    "    d = load_demo(f)\n    v_ = Path(f).parent.name\n    d = PT.edit(d, RULES[v_]['layers'], RULES[v_]['rules'])  # v7p\n    s = d['segs'][k]\n    s2 = dict(s, frames=dict(s['frames']))\n")
rep("    ap.add_argument('--variants', default=','.join(VARIANTS))\n",
    "    ap.add_argument('--variants', default=','.join(VARIANTS))\n    ap.add_argument('--rules', required=True, help='v7p: json, variant -> rules of pulse_teacher')\n")
rep("        (od / 'percept.json').write_text(json.dumps(percept, indent=1))\n",
    "        (od / 'percept.json').write_text(json.dumps(percept, indent=1))\n"
    "        # v7p: the constants above come from the unedited demos; from here on every demo is the edited teacher\n"
    "        RULES[v] = dict(layers=layers, rules=json.loads(Path(args.rules).read_text())[v])\n"
    "        demos = {sp: [PT.edit(d, layers, RULES[v]['rules']) for d in ds] for sp, ds in demos.items()}\n"
    "        (od / 'pulse_info.json').write_text(json.dumps({sp: [dict(stem=d['stem'], n=len(d['cmd']), info=d['pulse_info']) for d in ds] for sp, ds in demos.items()}, indent=0))\n")
p.write_text(s)
print('setup ok', C)
