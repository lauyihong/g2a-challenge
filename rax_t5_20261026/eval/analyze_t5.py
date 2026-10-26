"""Development analysis of Task5 program runs (rax-t5-20261026; privileged replica truth, never seen by the program).

Per scene and target k: block lift (max z rise during the segment), block in the gripper frame after the lift, the
block's lateral / axial / vertical error and yaw vs its goal at the program's release row (the block parked at the
channel entry, still held) and at the end, the working arm's ACTUAL tool point vs the template's actual tool point
(+ the measured destination shift) at the release row, and the program's own log (fits, grasp checks, re-grasps).
usage: python analyze_t5.py RESULT_DIR [RESULT_DIR ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'program'))
from kin2 import Arm, quat_xyzw_to_mat  # noqa: E402

LOW = Path('/root/autodl-tmp/isaaclab_tower/data/lowdim_t45')
ARMS = {0: Arm('left'), 1: Arm('back')}


def yaw(q):
    x, y, z, w = q
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def main(dirs):
    plan_all = json.loads((HERE.parent / 'program' / 'plan_t5.json').read_text())
    for d in map(Path, dirs):
        v = d.name
        P = plan_all[v]
        tq = np.load(HERE.parent / 'program' / f'plan_{v}.npz')['q']
        summ = json.loads((d / 'summary.json').read_text())
        for s in summ:
            z = np.load(d / f'{s["scene"]}.npz')
            pol = json.loads((d / f'{s["scene"]}_policy.json').read_text())
            recs = pol.get('records', [])
            A = json.loads((LOW / v / f'{s["episode"]}.json').read_text())['sim_attrs']
            tm = json.loads(A['target_mapping']) if isinstance(A['target_mapping'], str) else A['target_mapping']
            q, B = z['q'], z['blocks']
            dest = next((r for r in recs if r['step'] == 'perceive_dest'), None)
            dsh = np.array(dest['used']) if dest else np.zeros(2)
            tB0 = np.load(HERE.parent / 'program' / f'plan_{v}.npz')['blocks'][0]
            dm = [i for i, b in enumerate(P['block_ids']) if b.startswith('destination') and ('side' in b or 'roof' in b)]
            dtruth = (B[0, dm, :2] - tB0[dm, :2]).mean(0)
            line = dict(scene=s['scene'], case=s['case'], success=s['success_final'], ops=s['ops'], walls_mm=round(s['walls_disp_max_mm'] or 0, 1),
                        goal_err_mm=[round(g['pos_mm'], 2) for g in s['goal_err']], dest_used_mm=(dsh * 1000).round(2).tolist(),
                        dest_truth_mm=(dtruth * 1000).round(2).tolist(), error=pol.get('error'))
            ks = []
            # program row offsets: the log records executed_rows at every step; release row = segment start + (release - row0)
            starts = [r['executed_rows'] for r in recs if r['step'] == 'retarget' and 'attempt' not in r]
            regr = [r for r in recs if r['step'] == 'regrasp_perceive']
            for k, seg in enumerate(P['segments']):
                bi, arm = seg['block_index'], ARMS[seg['arm']]
                t = tm[k]
                goal = np.asarray(t['goal'])
                Rg = quat_xyzw_to_mat(goal[3:])
                gc = [r for r in recs if r['step'] == 'grasp_check' and r['k'] == k]
                src = next((r for r in recs if r['step'] == 'perceive_source' and r['k'] == k), None)
                e = dict(k=k, grasp=[(g['attempt'], g['ok'], round(g['measured'].get('width') or 0, 4)) for g in gc],
                         regrasps=len([r for r in regr if r['k'] == k]))
                if src:
                    e['src_fit_mm_deg'] = [round(src['measured']['dx'] * 1000, 2), round(src['measured']['dy'] * 1000, 2),
                                           round(float(np.degrees(src['measured']['dyaw'])), 2), round(src['measured']['score'], 3)]
                    e['src_truth_mm_deg'] = [round((B[0, bi, 0] - seg['ref_pose'][0]) * 1000, 2), round((B[0, bi, 1] - seg['ref_pose'][1]) * 1000, 2),
                                             round(yaw(B[0, bi, 3:]) - yaw(seg['ref_pose'][3:]), 2)]
                if k < len(starts):
                    r0 = starts[k] + (int(round(gc[-1]['executed_rows'])) - starts[k] - (seg['frames']['transport'] - seg['row0'])
                                      if len(gc) > 1 else 0)
                    rel = r0 + seg['frames']['release'] - seg['row0']
                    rel = min(rel, len(B) - 1)
                    lift = float((B[starts[k]:rel, bi, 2].max() - B[starts[k], bi, 2]) * 1000)
                    loc = Rg.T @ (B[rel, bi, :3] - goal[:3])  # goal frame: x along the block's long axis = insertion axis
                    e['lift_mm'] = round(lift, 1)
                    e['at_release_goalframe_mm'] = (loc * 1000).round(2).tolist()
                    e['at_release_yaw_err_deg'] = round(yaw(B[rel, bi, 3:]) - yaw(goal[3:]), 3)
                    pa, _ = arm.fk(q[rel, arm.cols])
                    pt, _ = arm.fk(tq[seg['frames']['release'], arm.cols])
                    e['tool_vs_template_actual_mm'] = ((pa - pt - np.r_[dsh, 0]) * 1000).round(2).tolist()
                    fin = Rg.T @ (B[-1, bi, :3] - goal[:3])
                    e['final_goalframe_mm'] = (fin * 1000).round(2).tolist()
                ks.append(e)
            line['targets'] = ks
            print(json.dumps(line, default=float), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
