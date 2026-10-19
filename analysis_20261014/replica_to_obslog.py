"""Convert an Isaac Sim replica closed-loop result folder into the obslog JSONL format of the public endpoints, so that
official_a_run.py can analyse a replica rollout exactly as it analyses the official traffic (2026-10-14).

usage: replica_to_obslog.py RESULT_DIR OUT_JSONL [CONN_NAME]
Uses requests.json (step, input_state = 16 values [left 7, left width, back 7, back width], action_chunk 16x16).
"""
import sys
import json
import pathlib

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
conn = sys.argv[3] if len(sys.argv) > 3 else src.name
req = json.loads((src / 'requests.json').read_text())
cfg = json.loads((src / 'config.json').read_text())
rows = [dict(t=0.0, conn=conn, type='reset', seed=cfg.get('args', {}).get('seed', cfg.get('seed')), trial_id=src.name, session_id='replica')]
for i, r in enumerate(req):
    s = r['input_state']
    rows.append(dict(t=float(i), conn=conn, type='infer', step_index=int(r['step']), sim_time_s=r['step'] / 10, task_variant='replica',
                     instruction='', joint_positions=[s[0:7], s[8:15]], gripper_widths_m=[s[7], s[15]], image_mean_rgb={}))
    rows.append(dict(t=float(i) + .5, conn=conn, type='result', sample_index=r.get('sample_index', i), infer_ms=0, actions=r['action_chunk']))
rows.append(dict(t=float(len(req)), conn=conn, type='closed'))
out.write_text('\n'.join(json.dumps(x) for x in rows) + '\n')
print('WROTE', out, len(req), 'requests')
