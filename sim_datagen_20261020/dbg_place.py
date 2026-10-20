import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from teacher import Template, Teacher, TeacherCfg, PH
from kin_np import BackArm
arm = BackArm()
for name in sys.argv[1:]:
    s = json.loads(Path(f'scenes_train_rand_v1_candidates/{name}.json').read_text())
    r = np.load(f'runs/i3_A_norebuild/records/{name}.npz')
    tpl = Template.load(Path('templates') / f"{s['gen']['base_episode']}.npz", s['target_mapping'])
    te = Teacher(tpl, arm)
    fr = r['frame']
    for n, op in enumerate(te.ops):
        g = op.goal
        k = op.block
        idx = lambda f0: int(np.argmax(fr == f0))
        rows = []
        for lab, f0 in [('ps-1', op.ps - 1), ('ps+5', op.ps + 5), ('rs', op.rs), ('r', op.r), ('r+5', op.r + 5), ('re', op.re), ('end', op.end)]:
            i = idx(f0)
            b = r['blocks'][i, k]
            pg, R = arm.fk(r['q'][i, 8:15])
            rows.append(f"{lab}:b-g=({(b[0]-g[0])*1e3:+.2f},{(b[1]-g[1])*1e3:+.2f},{(b[2]-g[2])*1e3:+.1f}) w={r['q'][i,15]*1e3:.1f}")
        fin = r['blocks'][-1, k]
        # template drift for comparison
        t = tpl
        tr = [f"{lab}:{(t.blocks10[f0,k,0]-g[0])*1e3:+.2f},{(t.blocks10[f0,k,1]-g[1])*1e3:+.2f},{(t.blocks10[f0,k,2]-g[2])*1e3:+.1f}" for lab, f0 in [('ps-1', op.ps-1), ('rs', op.rs), ('r', op.r), ('end', op.end)]]
        print(name, 'op', n, ' | '.join(rows), '| final', np.round((fin[:3]-g[:3])*1e3, 2))
        print('     template', ' | '.join(tr), '| tpl final', np.round((t.blocks10[-1,k,:3]-g[:3])*1e3, 2))
