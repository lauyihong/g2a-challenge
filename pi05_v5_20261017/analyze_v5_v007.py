"""E4 / E2b vs E1 on v007 (local replica, NOT official scores), read-only analysis, 2026-10-17.

Input: evaluation/pi05_v5_20261017/v007_rollouts/<tag>/{summary.json, aggregate.json, <episode>.npz} (rsynced from
AutoDL v007/results without videos) and v007_rollouts/scenes/<episode>.json (frozen v007 scene files).
Models x seeds {0, 42, 43} x 7 validation nominal scenes; E1 seed 0 is the earlier cl_E1_camfix_official run (same
code hashes, arguments and server identity).

1. Outcome metrics per model: GSR, PSR 5/10/15 mm, TSR, LHPR, ODR (v007_metrics definitions), last_motion_s.
2. Paired vs E1 on identical (scene, seed): per-block final xy error, two-sided Wilcoxon signed-rank (42 blocks);
   per-episode McNemar (exact binomial on discordant pairs) for task success (both blocks within 5 mm) and for
   "both blocks within 10 mm"; per-block McNemar at 5 / 10 mm reported as supplementary (blocks in one episode are
   not independent).
3. Release kinematics, same rules as pi05_v3_20261014/local_release_fk.py (sha256 92c82607...): MuJoCo proxy FK of
   the back-gripper centre, release = open after a close whose settled observed width >= 47 mm, first two releases;
   commanded-FK offset from the mean of the training demonstrations' releases (signed xyz). Added for v007: observed
   gripper-centre speed over the 0.2 s before the release command, commanded speed over the last 0.1 s, and the
   released block's xy distance to its goal 1 s after the release (v007 block poses).
Writes evaluation/pi05_v5_20261017/v007_analysis.json.
"""
import sys
import json
import pathlib
import collections
import numpy as np
import mujoco
from scipy.stats import wilcoxon, binomtest
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))

C = B / 'comparison'
D = B / 'evaluation/pi05_v5_20261017'
ROLL = D / 'v007_rollouts'
MODELS = {'E1': {0: 'cl_E1_camfix_official', 42: 'cl_E1_camfix_official_s42', 43: 'cl_E1_camfix_official_s43'},
          'E4': {s: f'cl_E4_camfix_official_s{s}' for s in (0, 42, 43)},
          'E2b': {s: f'cl_E2b_camfix_official_s{s}' for s in (0, 42, 43)}}

# --- kinematics: verbatim from local_release_fk.py ---
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]
HOLD_MM, CLOSED = 47.0, .07


def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2


def gev(w):
    c = w < CLOSED
    return [('close' if c[i] else 'open', int(i)) for i in np.flatnonzero(np.diff(c.astype(int))) + 1]


DC = collections.defaultdict(list)
for ep in json.loads((C / 'data_protocol.json').read_text())['split']['train']:
    a = np.load(C / 'prepared' / ep / 'actions.npy')
    op = [i for k, i in gev(a[:, 15]) if k == 'open']
    for k in range(2):
        DC[k + 1].append(fk(a[op[k]]))
REF = {k: np.mean(v, 0) for k, v in DC.items()}
# --- end verbatim ---


def releases(q, act, blocks, scene):
    """First two releases of a held block (local_release_fk rules). act[i] runs between q[i] and q[i+1]."""
    ev = gev(act[:, 15])
    events = list(zip(ev, [x[1] for x in ev[1:]] + [len(act)]))
    n, last_close, out = 0, None, []
    for (kind, i), nxt in events:
        if kind == 'close':
            w = q[min(i + 11, len(q) - 1):min(nxt, len(q))][:20, 15] * 1000
            last_close = ('HOLD' if np.median(w) >= HOLD_MM else 'EMPTY') if len(w) else None
        elif last_close == 'HOLD' and n < 2:
            n += 1
            last_close = None
            tm = scene['target_mapping'][n - 1]
            k, goal = tm['block_index'], np.asarray(tm['goal'][:3])
            j = min(i + 10, len(blocks) - 1)
            out.append({'release': n, 't_s': i / 10,
                        'cmd_fk_offset_xyz_mm': ((fk(act[i]) - REF[n]) * 1000).round(2).tolist(),
                        'obs_speed_mm_s': float(np.linalg.norm(fk(q[i]) - fk(q[max(i - 2, 0)])) * 1000 / 0.2),
                        'cmd_speed_mm_s': float(np.linalg.norm(fk(act[i - 1]) - fk(act[i - 2])) * 1000 / 0.1),
                        'block_xy_to_goal_1s_mm': float(np.linalg.norm(blocks[j, k, :2] - goal[:2]) * 1000),
                        'block_z_to_goal_1s_mm': float((blocks[j, k, 2] - goal[2]) * 1000)})
    return out


def mcnemar(a, b):
    """a, b: paired bools (model, E1). Exact two-sided binomial on discordant pairs."""
    a, b = np.asarray(a), np.asarray(b)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {'model_only': n10, 'E1_only': n01, 'both': int((a & b).sum()), 'neither': int((~a & ~b).sum()), 'p_exact': float(p)}


rows, rel = {}, {}
for model, tags in MODELS.items():
    rows[model], rel[model] = {}, {}
    for seed, tag in tags.items():
        p = ROLL / tag / 'summary.json'
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            assert r['seed'] == seed and r['image_orientation'] == 'official' and r['sim_seconds'] == 210.0
            key = (r['episode'], seed)
            rows[model][key] = r
            z = np.load(ROLL / tag / f"{r['episode']}.npz")
            scene = json.loads((ROLL / 'scenes' / f"{r['episode']}.json").read_text())
            rel[model][key] = releases(z['q'], z['actions'], z['blocks'], scene)

out = {'note': 'v007 local replica, not official scores', 'models': {}, 'paired_vs_E1': {}, 'release': {}}
for model, rs in rows.items():
    rr = list(rs.values())
    if not rr:
        continue
    G = sum(r['grasp_successes'] for r in rr); P = 2 * len(rr)
    out['models'][model] = {
        'episodes': len(rr), 'seeds': sorted({s for _, s in rs}),
        'GSR': G / P, 'PSR_5mm': sum(r['place_successes'] for r in rr) / P,
        'PSR_10mm': sum(r['place_successes_10mm'] for r in rr) / P, 'PSR_15mm': sum(r['place_successes_15mm'] for r in rr) / P,
        'TSR': sum(r['task_success'] for r in rr) / len(rr),
        'LHPR': (G + sum(r['place_successes'] for r in rr)) / (2 * P),
        'ODR': sum(r['disturbed_block_occurrences'] for r in rr) / sum(r['odr_steps'] for r in rr),
        'xy_err_median_mm': float(np.median([b['xy_err_mm'] for r in rr for b in r['placement']])),
        'xy_err_mean_mm': float(np.mean([b['xy_err_mm'] for r in rr for b in r['placement']])),
        'block1_xy_median_mm': float(np.median([r['placement'][0]['xy_err_mm'] for r in rr])),
        'block2_xy_median_mm': float(np.median([r['placement'][1]['xy_err_mm'] for r in rr])),
        'last_motion_s_min_median_max': [float(np.min([r['last_motion_s'] for r in rr])), float(np.median([r['last_motion_s'] for r in rr])),
                                         float(np.max([r['last_motion_s'] for r in rr]))],
        'still_before_70s': int(sum(r['last_motion_s'] < 70 for r in rr)),
        'per_seed_PSR_5mm': {s: sum(rs[k]['place_successes'] for k in rs if k[1] == s) / (2 * sum(1 for k in rs if k[1] == s))
                             for s in sorted({s for _, s in rs})},
    }
    xs = [x for v in rel[model].values() for x in v]
    rs_ = {}
    for k in (1, 2):
        x = [r for r in xs if r['release'] == k]
        if not x:
            continue
        off = np.array([r['cmd_fk_offset_xyz_mm'] for r in x])
        rs_[f'release{k}'] = {'n': len(x), 't_s_median': float(np.median([r['t_s'] for r in x])),
                              'cmd_fk_offset_mean_xyz_mm': off.mean(0).round(1).tolist(),
                              'cmd_fk_offset_xy_norm_median_mm': float(np.median(np.linalg.norm(off[:, :2], axis=1))),
                              'obs_speed_median_mm_s': float(np.median([r['obs_speed_mm_s'] for r in x])),
                              'obs_speed_max_mm_s': float(np.max([r['obs_speed_mm_s'] for r in x])),
                              'cmd_speed_median_mm_s': float(np.median([r['cmd_speed_mm_s'] for r in x])),
                              'block_xy_to_goal_1s_median_mm': float(np.median([r['block_xy_to_goal_1s_mm'] for r in x]))}
    out['release'][model] = rs_

for model in ('E4', 'E2b'):
    keys = sorted(set(rows.get(model, {})) & set(rows['E1']))
    if not keys:
        continue
    a = [rows[model][k] for k in keys]; b = [rows['E1'][k] for k in keys]
    xa = np.array([p['xy_err_mm'] for r in a for p in r['placement']]); xb = np.array([p['xy_err_mm'] for r in b for p in r['placement']])
    res = {'pairs_episodes': len(keys), 'pairs_blocks': len(xa),
           'xy_err_wilcoxon': {'model_median_mm': float(np.median(xa)), 'E1_median_mm': float(np.median(xb)),
                               'median_diff_mm': float(np.median(xa - xb)), 'model_smaller': int((xa < xb).sum()),
                               'p': float(wilcoxon(xa, xb).pvalue)},
           'episode_task_success_5mm': mcnemar([r['task_success'] for r in a], [r['task_success'] for r in b]),
           'episode_both_10mm': mcnemar([r['place_successes_10mm'] == 2 for r in a], [r['place_successes_10mm'] == 2 for r in b]),
           'block_5mm_supplementary': mcnemar([p['pass_5mm'] for r in a for p in r['placement']], [p['pass_5mm'] for r in b for p in r['placement']]),
           'block_10mm_supplementary': mcnemar([p['pass_10mm'] for r in a for p in r['placement']], [p['pass_10mm'] for r in b for p in r['placement']])}
    for blk in (0, 1):
        ya = np.array([r['placement'][blk]['xy_err_mm'] for r in a]); yb = np.array([r['placement'][blk]['xy_err_mm'] for r in b])
        res[f'block{blk + 1}_xy_wilcoxon'] = {'median_diff_mm': float(np.median(ya - yb)), 'model_smaller': int((ya < yb).sum()),
                                              'p': float(wilcoxon(ya, yb).pvalue)}
    # release kinematics, paired on (scene, seed, release index)
    pr = [(x, y) for k in keys for x in rel[model][k] for y in rel['E1'][k] if x['release'] == y['release']]
    if len(pr) > 5:
        for f in ('obs_speed_mm_s', 'block_xy_to_goal_1s_mm'):
            u = np.array([x[f] for x, _ in pr]); v = np.array([y[f] for _, y in pr])
            res[f'release_{f}_wilcoxon'] = {'n': len(pr), 'median_diff': float(np.median(u - v)), 'p': float(wilcoxon(u, v).pvalue)}
    out['paired_vs_E1'][model] = res
out['per_episode'] = {m: {f'{e}_s{s}': {'xy': [round(p['xy_err_mm'], 1) for p in r['placement']], 'task': r['task_success'],
                                         'last_motion_s': r['last_motion_s'],
                                         'releases': [{k: (v if not isinstance(v, float) else round(v, 1)) for k, v in x.items()} for x in rel[m][(e, s)]]}
                          for (e, s), r in sorted(rs.items())} for m, rs in rows.items()}
(D / 'v007_analysis.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('models', 'paired_vs_E1', 'release')}, indent=1))
print('V007_ANALYSIS_DONE')
