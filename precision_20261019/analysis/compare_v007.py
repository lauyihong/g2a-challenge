"""compare_v007.py -- candidate tag sets vs E1 mean8 on the v007 local replica (NOT official scores). 2026-10-20.

Read-only. Reads only result JSON/NPZ (v007/results/<tag>, devset/results/<tag>, devset/runs/<tag>.json), the 7
validation scene JSONs v007/scenes/<id>.json, the frozen dev-set scene JSONs and the frozen scorer file
v007/v007_metrics.py (loaded by path after a sha256 check, only to score episodes of runs that have no summary.json
yet). Never opens a test-split scene/demo: nominal scenes are the hard-coded 7 validation ids (split asserted), dev
scenes must be split 'dev' with a validation base. Writes nothing unless --json/--text is given.

Run on AutoDL (isolated interpreter):
  /root/autodl-tmp/envs/isaacsim62/bin/python -I compare_v007.py --cand E6
  ssh ... '/root/autodl-tmp/envs/isaacsim62/bin/python -I - --cand E6 --cand AUX' < compare_v007.py   # nothing on disk
Tag sets:  --cand NAME                -> cl_NAME_mean8_official_s0,_s42,_s43 + dev_NAME_mean8_s42
           --cand NAME=tag1,tag2,...  -> explicit (cl_* = v007 nominal, dev_* = pose dev set; seed read from results)
           --base defaults to E1 = cl_E1_mean8_official_s0/_s42/_s43 + dev_E1_mean8_s42.
           A missing tag falls back to <tag>_try2 (the queue's one segfault retry), reported.

Reported per tag set: PSR5/PSR10/TSR, per-block xy and 3D error medians, mean signed world error, by seed and by
dev case (shifted / irregular / combined). Versus the base: scene-paired mean 3D error (unit = scene; nominal = the
mean over selection seeds x 2 blocks; dev = seed-42 run x 2 blocks), exact sign-flip test, Wilcoxon signed-rank,
paired t 90% CI. Seed 0 is reported separately and never enters selection numbers (AGENTS.md 10-19 item 2).
Pre-registered mechanism metrics (PLACEMENT_PRECISION_PLAN_20261019.md):
  E6 : nominal, selection seeds: block-1 mean paired world-y shift <= -2.0 mm; block-1 paired mean 3D error drop
       >= 0.75 mm; block-2 paired mean 3D change <= +0.5 mm (point; 90% upper bound also shown).
  AUX: block-2 slope of in-hand y at lift on pre-grasp source y <= 0.5 (E1 sample10 0.85). Definition copied from
       the 10-19 review script aliyun_crit.py: t0 = first frame with block z - z(frame 0) > 15 mm; pre = t0 - 10
       (1 s at 10 Hz); in-hand = block(t0) - hand(t0) (world, mm); hand = MuJoCo-proxy back-gripper centre
       (mean of back_gripper_link1/2 origins at qpos0 fingers) from observed q. The FK is the same chain, embedded
       here in numpy (constants exported from evaluation/simulation/converted/scene.mjb sha256 f283cf93...,
       verified against mujoco on Aliyun to < 1e-9 m). Slope = OLS on scene/seed observations; CI = bootstrap over
       scenes (clusters). Pre-registered set = nominal selection seeds; the pose dev set (8-15 mm shifts) is shown as
       the better-resolved secondary.
Both mechanism families are computed for every candidate; the verdict line is printed for the candidate's own one.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import re
import sys
import time

import numpy as np

try:
    from scipy import stats as _st
except Exception:  # scipy is optional; Wilcoxon / t quantiles are then skipped
    _st = None

V007_DEFAULT = '/root/autodl-tmp/tower_sim/v007'
DEV_DEFAULT = '/root/autodl-tmp/tower_sim/precision_20261019/devset'
VAL_IDS = ('000021', '000023', '000032', '000033', '000040', '000044', '000046')  # v007 validation = nominal scenes
CASES = ('shifted', 'irregular', 'combined')
PINNED = {'v007_env.py': 'b059f1083c0f8ed09adcd1dc1d6b60db9eec08bf312a0aa155aedd07c6ff0c63',
          'closed_loop_v007.py': '603a4c0fbd1c74cc7bed04ac8e9c7782c654f06ad70e7cf018fe78bb6a843f78',
          'v007_metrics.py': '0d79e6bd84143ba4734bd3b873c77270d22671692a8492f5b5220f0aa46b1261',
          'configs/v007_frozen.json': '380c55ac32939156957beb0c4cdcf1606bf516953bb9f57ea72b18a841a7b485'}
DEV_MANIFEST_SHA = 'e96fb204b4392bd184bb95cdc0a83139366251d9f66c437a6d7a7a4c4c2f1a07'
E6_DY1_MAX, E6_DROP1_MIN, E6_NONINF2_MAX = -2.0, 0.75, 0.5
AUX_SLOPE_MAX, E1_SLOPE_SAMPLE10 = 0.5, 0.85

# >>> FK (MuJoCo proxy back-gripper centre; numpy port of local_release_fk.fk / aliyun_crit.fk)
# (body_pos, body_quat wxyz, q index of the hinge about local z or -1), world -> back_gripper_base, then TIP.
FK_CHAIN = (
    ([0.381, -0.774, 0.0], [-0.7071067811865477, 0.0, 0.0, 0.7071067811865477], -1),  # back_base_link
    ([0.0, 0.0, 0.1379999965], [1.0, 0.0, 0.0, 0.0], 8),  # back_link1
    ([0.0, 0.0, 0.0], [5.338508307898417e-08, 5.338507457898417e-08, 0.7071068109865449, -0.707106751386545], 9),  # back_link2
    ([-1.221245327e-15, -0.3100000173, 3.671275561e-09], [-5.338508307898417e-08, 5.338507457898417e-08, 0.7071068109865449, -0.707106751386545], 10),  # back_link3
    ([0.0, 0.0, 0.0], [1.1520232579780731e-07, 5.33850781289839e-08, 0.7071068109865413, -0.7071067513865413], 11),  # back_link4
    ([4.884981308e-15, -0.2700099945, 7.042179506e-09], [-0.5000000079, -0.4999999686, 0.5000000292, -0.4999999943], 12),  # back_link5
    ([0.0, 0.0, 0.0], [0.5000001503999915, 0.4999999116999915, -0.49999993899999146, 0.49999999889999147], 13),  # back_link6
    ([5.003931269e-09, -0.02350001037, -1.665334537e-15], [0.7071068357865425, 0.7071067265865425, -4.2464540069191834e-08, 8.063942966846529e-08], 14),  # back_link7
    ([0.03100001438, -3.547719007e-09, -0.02350000226], [0.5000000000249959, -0.49999998012499586, 0.5000000993249959, -0.4999999205249958], -1),  # back_gripper_flange
    ([2.110004971e-08, 2.038478897e-08, 0.005999982357], [1.0, 0.0, 0.0, 0.0], -1),  # back_gripper_base
)
FK_TIP = [4.853010722e-07, 4.688501462e-07, 0.138000071]  # back_gripper_link1 == link2 body_pos (finger slides at 0)


def _quat_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


_FK_R = [(np.asarray(p, float), _quat_mat(qq), qi) for p, qq, qi in FK_CHAIN]
_FK_TIP = np.asarray(FK_TIP, float)


def hand_fk(q16):
    """World position (m) of the back-gripper centre for a 16-dim robot q (back arm joints = q[8:15])."""
    R, p = np.eye(3), np.zeros(3)
    for pos, Rb, qi in _FK_R:
        p = p + R @ pos
        R = R @ Rb
        if qi >= 0:
            c, s = math.cos(q16[qi]), math.sin(q16[qi])
            R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return p + R @ _FK_TIP
# <<< FK


def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def load_scorer(v007):
    p = v007 / 'v007_metrics.py'
    h = sha256(p)
    if h != PINNED['v007_metrics.py']:
        return None, h
    sys.dont_write_bytecode = True  # never write __pycache__ next to the frozen v007 files
    spec = importlib.util.spec_from_file_location('v007_metrics_frozen', str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, h


# ---------------------------------------------------------------- loading
def tag_seed(tag, agg_args, rows):
    seeds = {r['seed'] for r in rows}
    if agg_args and 'seed' in agg_args:
        seeds.add(agg_args['seed'])
    if len(seeds) == 1:
        return seeds.pop(), 'results'
    if len(seeds) > 1:
        raise SystemExit(f'{tag}: inconsistent seeds {seeds}')
    m = re.search(r'_s(\d+)(_try\d+)?$', tag)
    if m:
        return int(m.group(1)), 'tag name (no summary yet)'
    raise SystemExit(f'{tag}: cannot determine seed')


def scene_info(kind, ep, v007, dev):
    if kind == 'nominal':
        assert ep in VAL_IDS, ep
        s = json.loads((v007 / 'scenes' / f'{ep}.json').read_text())
        assert s['split'] == 'validation' and s['episode'] == ep, (ep, s['split'])
        return s, ep, 'nominal'
    m = re.fullmatch(r'dev_(\d{6})_(shifted|irregular|combined)', ep)
    assert m and m.group(1) in VAL_IDS, ep
    s = json.loads((dev / 'scenes' / f'{ep}.json').read_text())
    assert s['split'] == 'dev' and s['dev']['base_episode'] == m.group(1) and s['dev']['case'] == m.group(2), ep
    return s, m.group(1), m.group(2)


def first_above(z, z0, thr=0.015):
    i = np.nonzero(z - z0 > thr)[0]
    return int(i[0]) if len(i) else None


def episode_record(scene, z, row):
    """Per-block geometry from npz + scorer row. block order 1 = target_mapping[0] (placed first)."""
    q, bl = z['q'], z['blocks'].astype(np.float64)
    out = {'task_success': bool(row['task_success']), 'place_successes': int(row['place_successes']),
           'place_successes_10mm': int(row['place_successes_10mm']), 'grasp_successes': int(row['grasp_successes']),
           'last_motion_s': row.get('last_motion_s'), 'blocks': []}
    pl = {p['block_id']: p for p in row['placement']}
    for tm in scene['target_mapping']:
        k, g = tm['block_index'], np.asarray(tm['goal'], float)
        p = pl[tm['block_id']]
        err = (bl[-1, k, :3] - g[:3]) * 1000
        b = {'block_id': tm['block_id'], 'err3d_mm': float(p['pos_err_mm']), 'xy_mm': float(p['xy_err_mm']),
             'signed_err_mm': err.tolist(), 'pass5': bool(p['pass_5mm']), 'pass10': bool(p['pass_10mm']),
             'pass15': bool(p['pass_15mm']), 'angle_deg': float(p['angle_err_deg']),
             'npz_vs_row_3d_diff_mm': float(abs(np.linalg.norm(err) - p['pos_err_mm']))}
        t0 = first_above(bl[:, k, 2], bl[0, k, 2])
        if t0 is not None:
            pre = max(0, t0 - 10)
            h0 = hand_fk(q[t0])
            after = np.nonzero((q[:, 15] >= 0.05) & (np.arange(len(q)) > t0))[0]
            b.update({'t_lift_s': t0 / 10, 'src0_mm': (bl[0, k, :3] * 1000).tolist(), 'srcpre_mm': (bl[pre, k, :3] * 1000).tolist(),
                      'inhand_lift_mm': ((bl[t0, k, :3] - h0) * 1000).tolist(),
                      'hand_lift_mm': (h0 * 1000).tolist()})
            if len(after):
                r = int(after[0]) - 1
                hr = hand_fk(q[r])
                b.update({'t_release_s': r / 10, 'inhand_release_mm': ((bl[r, k, :3] - hr) * 1000).tolist(),
                          'hand_release_minus_goal_mm': ((hr - g[:3]) * 1000).tolist()})
        out['blocks'].append(b)
    return out


def load_tag(tag, v007, dev, scorer, allow_partial, notes):
    kind = 'nominal' if tag.startswith('cl_') else 'dev' if tag.startswith('dev_') else None
    if kind is None:
        raise SystemExit(f'{tag}: tag must start with cl_ or dev_')
    root = (v007 / 'results') if kind == 'nominal' else (dev / 'results')
    d, used = root / tag, tag
    if not d.exists() and (root / f'{tag}_try2').exists():
        d, used = root / f'{tag}_try2', f'{tag}_try2'
        notes.append(f'{tag}: using retry {used}')
    info = {'tag': tag, 'dir_tag': used, 'kind': kind, 'status': 'missing', 'episodes': {}, 'checks': {}}
    if not d.exists():
        return info
    expected = list(VAL_IDS) if kind == 'nominal' else [f'dev_{b}_{c}' for b in VAL_IDS for c in ('combined', 'irregular', 'shifted')]
    rows, agg = {}, None
    try:  # summary.json is rewritten after each batch of a running job; a mid-write read falls back to rescoring
        if (d / 'summary.json').exists():
            rows = {r['episode']: r for r in json.loads((d / 'summary.json').read_text())}
        if (d / 'aggregate.json').exists():
            agg = json.loads((d / 'aggregate.json').read_text())
    except ValueError as e:
        notes.append(f'{used}: summary/aggregate not readable yet ({e}); using npz rescoring')
        rows, agg = {}, None
    seed, seed_src = tag_seed(tag, agg['args'] if agg else None, list(rows.values()))
    info.update(seed=seed, seed_source=seed_src)
    if agg:
        cs = agg.get('code_sha256', {})
        info['checks']['code_matches_pinned'] = all(cs.get(k) == v for k, v in PINNED.items())
        info['checks']['image_orientation'] = agg['args'].get('image_orientation')
        info['checks']['seconds'] = agg['args'].get('seconds')
        info['checks']['expected_policy_id'] = agg['args'].get('expected_policy_id')
    if kind == 'dev':
        rp = dev / 'runs' / f'{used}.json'
        if rp.exists():
            rr = json.loads(rp.read_text())
            info['checks']['run_status'] = rr.get('status')
            info['checks']['run_code_pinned'] = rr.get('closed_loop_code_matches_pinned')
            info['checks']['dev_manifest_ok'] = rr.get('dev_manifest_sha256') == DEV_MANIFEST_SHA
    pids = sorted({r['policy_id'] for r in rows.values()})
    info['policy_ids'] = pids
    for ep in expected:
        npz = d / f'{ep}.npz'
        row = rows.get(ep)
        if row is None and not (allow_partial and npz.exists()):
            continue
        if not npz.exists():
            notes.append(f'{used}/{ep}: summary row but no npz; skipped')
            continue
        try:
            z = np.load(npz)
            z = {k: z[k] for k in ('q', 'blocks', 'actions')}
        except Exception as e:  # being written
            notes.append(f'{used}/{ep}: npz not readable yet ({type(e).__name__}); skipped')
            continue
        scene, base, case = scene_info(kind, ep, v007, dev)
        src = 'summary'
        if scorer is not None:
            rs = scorer.episode_metrics(scene, z['q'], z['blocks'], z['actions'])
            if row is not None:
                same = (rs['place_successes'] == row['place_successes'] and rs['task_success'] == row['task_success'] and
                        all(abs(a['pos_err_mm'] - b['pos_err_mm']) < 1e-6 for a, b in zip(rs['placement'], row['placement'])))
                info['checks'].setdefault('rescore_matches_summary', True)
                info['checks']['rescore_matches_summary'] &= bool(same)
        if row is None:
            if scorer is None:
                notes.append(f'{used}/{ep}: no summary row and scorer unavailable; skipped')
                continue
            row, src = dict(rs, episode=ep, seed=seed), 'rescored (frozen v007_metrics; run not finished)'
        else:
            assert row['seed'] == seed and row['image_orientation'] == 'official' and row['sim_seconds'] == 210.0, (used, ep)
        rec = episode_record(scene, z, row)
        rec.update(scene=ep, base=base, case=case, seed=seed, source=src)
        info['episodes'][ep] = rec
    n = len(info['episodes'])
    complete = bool(rows) and agg is not None and n == len(expected) and all(e['source'] == 'summary' for e in info['episodes'].values())
    if kind == 'dev':
        complete = complete and info['checks'].get('run_status') == 'finished'
    info['status'] = 'complete' if complete else (f'PARTIAL {n}/{len(expected)}' if n else 'started, no finished episode')
    info['n_expected'] = len(expected)
    return info


# ---------------------------------------------------------------- statistics
def signflip_p(d):
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return None
    obs = abs(d.sum()) - 1e-12
    if n <= 22:
        bits = 1 << np.arange(n, dtype=np.int64)
        cnt = tot = 0
        for s in range(0, 1 << n, 1 << 15):
            idx = np.arange(s, min(s + (1 << 15), 1 << n), dtype=np.int64)
            sums = np.where((idx[:, None] & bits) > 0, -d, d).sum(1)
            cnt += int((np.abs(sums) >= obs).sum())
            tot += len(idx)
        return cnt / tot
    rng = np.random.default_rng(0)
    sg = rng.choice([-1.0, 1.0], size=(200000, n))
    return float((np.abs(sg @ d) >= obs).mean())


def paired_summary(d, alpha=0.10):
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return {'n': 0}
    out = {'n': n, 'mean': float(d.mean()), 'median': float(np.median(d)), 'n_negative': int((d < 0).sum()),
           'p_signflip_exact' if n <= 22 else 'p_signflip_mc': signflip_p(d)}
    if n >= 2:
        se = float(d.std(ddof=1) / math.sqrt(n))
        tq = float(_st.t.ppf(1 - alpha / 2, n - 1)) if _st is not None else 1.645
        out.update(sd=float(d.std(ddof=1)), ci90=[out['mean'] - tq * se, out['mean'] + tq * se])
        if _st is not None and np.any(d != 0):
            try:
                out['p_wilcoxon'] = float(_st.wilcoxon(d).pvalue)
            except Exception:
                pass
    return out


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def cluster_boot_slope(obs_by_cluster, other_by_cluster=None, B=4000, seed=0):
    """obs_by_cluster: {cluster: [(x, y), ...]}. Returns point slope, 95% percentile CI, P(slope <= 0.5) and, if
    other_by_cluster is given (same clusters), the paired difference slope(obs) - slope(other)."""
    keys = sorted(obs_by_cluster)
    if other_by_cluster is not None:
        keys = [k for k in keys if k in other_by_cluster]
    if len(keys) < 3:
        return None

    def sl(dct, ks):
        xy = [p for k in ks for p in dct[k]]
        return ols_slope([a for a, _ in xy], [b for _, b in xy])
    pt = sl(obs_by_cluster, keys)
    rng = np.random.default_rng(seed)
    bs, bd = [], []
    for _ in range(B):
        ks = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        s = sl(obs_by_cluster, ks)
        if s is None:
            continue
        bs.append(s)
        if other_by_cluster is not None:
            o = sl(other_by_cluster, ks)
            if o is not None:
                bd.append(s - o)
    xs = [p[0] for k in keys for p in obs_by_cluster[k]]
    out = {'slope': pt, 'n_obs': len(xs), 'n_clusters': len(keys), 'x_sd_mm': float(np.std(xs)),
           'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
           'p_boot_le_0.5': float(np.mean(np.asarray(bs) <= AUX_SLOPE_MAX)) if bs else None,
           'y_sd_mm': float(np.std([p[1] for k in keys for p in obs_by_cluster[k]]))}
    if other_by_cluster is not None:
        out['base_slope'] = sl(other_by_cluster, keys)
        out['diff_vs_base'] = (pt - out['base_slope']) if (pt is not None and out['base_slope'] is not None) else None
        out['diff_ci95'] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))] if bd else None
    return out


# ---------------------------------------------------------------- aggregation
def eps_of(ts, kind, seeds=None, case=None):
    out = []
    for info in ts['tags']:
        if info['kind'] != kind:
            continue
        for e in info['episodes'].values():
            if seeds is not None and e['seed'] not in seeds:
                continue
            if case is not None and e['case'] != case:
                continue
            out.append(e)
    return out


def outcome(eps):
    if not eps:
        return {'episodes': 0}
    b = [x for e in eps for x in e['blocks']]
    res = {'episodes': len(eps), 'placements': len(b),
           'PSR5': [sum(x['pass5'] for x in b), len(b)], 'PSR10': [sum(x['pass10'] for x in b), len(b)],
           'TSR': [sum(e['task_success'] for e in eps), len(eps)],
           'GSR': [sum(e['grasp_successes'] for e in eps), 2 * len(eps)],
           'xy_median_mm': float(np.median([x['xy_mm'] for x in b])), '3d_median_mm': float(np.median([x['err3d_mm'] for x in b]))}
    for i in (0, 1):
        bi = [e['blocks'][i] for e in eps]
        res[f'block{i + 1}'] = {'xy_median_mm': float(np.median([x['xy_mm'] for x in bi])),
                                '3d_median_mm': float(np.median([x['err3d_mm'] for x in bi])),
                                '3d_mean_mm': float(np.mean([x['err3d_mm'] for x in bi])),
                                'mean_signed_err_mm': np.mean([x['signed_err_mm'] for x in bi], 0).round(2).tolist(),
                                'PSR5': [sum(x['pass5'] for x in bi), len(bi)]}
    return res


def paired_rows(cand, base, kind, seeds, case=None):
    """[(unit, seed, cand_ep, base_ep)] for (scene, seed) present in both."""
    bmap = {(e['scene'], e['seed']): e for e in eps_of(base, kind, seeds, case)}
    return [(e['scene'], e['seed'], e, bmap[(e['scene'], e['seed'])]) for e in eps_of(cand, kind, seeds, case)
            if (e['scene'], e['seed']) in bmap]


def scene_paired(rows, blocks=(0, 1), field='err3d_mm'):
    per = {}
    for unit, _, c, b in rows:
        for i in blocks:
            per.setdefault(unit, []).append(c['blocks'][i][field] - b['blocks'][i][field])
    return {u: float(np.mean(v)) for u, v in sorted(per.items())}


def signed_paired(rows, block, axis):
    per = {}
    for unit, _, c, b in rows:
        per.setdefault(unit, []).append(c['blocks'][block]['signed_err_mm'][axis] - b['blocks'][block]['signed_err_mm'][axis])
    return {u: float(np.mean(v)) for u, v in sorted(per.items())}


def compare(cand, base, sel_seeds):
    out = {}
    sets = {'nominal_selection': ('nominal', sel_seeds, None), 'nominal_seed0_reported_only': ('nominal', [0], None),
            'dev_all': ('dev', sel_seeds, None)}
    sets.update({f'dev_{c}': ('dev', sel_seeds, c) for c in CASES})
    rows_by = {k: paired_rows(cand, base, *v) for k, v in sets.items()}
    rows_by['selection_pooled_nominal+dev'] = rows_by['nominal_selection'] + rows_by['dev_all']
    allnom = paired_rows(cand, base, 'nominal', None)  # PSR5 non-inferiority only (the rule's "-2/42" counts 3 seeds)
    out['psr5_noninferiority_nominal_all_seeds_paired'] = {
        'cand': sum(x['pass5'] for *_, c, _ in allnom for x in c['blocks']),
        'base': sum(x['pass5'] for *_, b in allnom for x in b['blocks']), 'n': 2 * len(allnom),
        'seeds': sorted({s for _, s, _, _ in allnom})}
    for k, rows in rows_by.items():
        if not rows:
            out[k] = {'pairs': 0}
            continue
        r = {'pairs_episodes': len(rows), 'units': len({u for u, *_ in rows})}
        for lbl, blocks in (('both_blocks', (0, 1)), ('block1', (0,)), ('block2', (1,))):
            sp = scene_paired(rows, blocks)
            r[f'{lbl}_3d'] = paired_summary(list(sp.values()))
            if lbl == 'both_blocks':
                r['both_blocks_3d']['per_unit'] = {u: round(v, 3) for u, v in sp.items()}
        r['both_blocks_xy'] = paired_summary(list(scene_paired(rows, (0, 1), 'xy_mm').values()))
        ca = [x for _, _, c, _ in rows for x in c['blocks']]
        ba = [x for _, _, _, b in rows for x in b['blocks']]
        r['PSR5_cand_base'] = [sum(x['pass5'] for x in ca), sum(x['pass5'] for x in ba), len(ca)]
        r['TSR_cand_base'] = [sum(c['task_success'] for *_, c, _ in rows), sum(b['task_success'] for *_, b in rows), len(rows)]
        # E6 mechanism family (signed world shifts of the settled block, per block)
        for i in (0, 1):
            for ax, nm in ((0, 'x'), (1, 'y')):
                r[f'block{i + 1}_d{nm}_signed'] = paired_summary(list(signed_paired(rows, i, ax).values()))
        out[k] = r
    return out


def aux_slopes(ts, base, sel_seeds):
    res = {}
    for blk in (0, 1):
        for setname, kind, seeds in (('nominal_selection', 'nominal', sel_seeds), ('nominal_seed0_reported_only', 'nominal', [0]),
                                     ('nominal_all_seeds', 'nominal', None), ('dev_all', 'dev', sel_seeds), ('selection_pooled_nominal+dev', None, None)):
            def obs(t):
                d = {}
                kinds = ['nominal', 'dev'] if kind is None else [kind]
                for kd in kinds:
                    sd = sel_seeds if kind is None else seeds
                    for e in eps_of(t, kd, sd):
                        b = e['blocks'][blk]
                        if 'inhand_lift_mm' in b:
                            d.setdefault(e['scene'], []).append((b['srcpre_mm'][1], b['inhand_lift_mm'][1]))
                return d
            o, ob = obs(ts), obs(base) if base is not None else None
            r = cluster_boot_slope(o, ob if (ob and ts is not base) else None) if o else None
            if r is not None:
                ys = [p[1] for v in o.values() for p in v]
                r['inhand_y_sd_mm'] = float(np.std(ys))
            res[f'block{blk + 1}:{setname}'] = r
    return res


def mech_verdicts(name, cmp_, aux, kind):
    v = {}
    n = cmp_.get('nominal_selection', {})
    if n.get('pairs_episodes'):
        dy1 = n['block1_dy_signed']['mean']
        d31 = n['block1_3d']['mean']
        d32 = n['block2_3d']
        v['E6'] = {'block1_mean_dy_mm': dy1, 'pass_dy': dy1 <= E6_DY1_MAX,
                   'block1_mean_3d_drop_mm': -d31, 'pass_drop': -d31 >= E6_DROP1_MIN,
                   'block2_mean_3d_change_mm': d32['mean'], 'block2_ci90_upper_mm': (d32.get('ci90') or [None, None])[1],
                   'pass_block2_noninferior_point': d32['mean'] <= E6_NONINF2_MAX,
                   'pass_block2_noninferior_ucb90': (d32.get('ci90') is not None and d32['ci90'][1] <= E6_NONINF2_MAX)}
        v['E6']['pass_all_point'] = bool(v['E6']['pass_dy'] and v['E6']['pass_drop'] and v['E6']['pass_block2_noninferior_point'])
    a = aux.get('block2:nominal_selection')
    if a and a.get('slope') is not None:
        v['AUX'] = {'block2_slope_nominal_selection': a['slope'], 'ci95': a['ci95'], 'pass_point': a['slope'] <= AUX_SLOPE_MAX,
                    'dev_slope': (aux.get('block2:dev_all') or {}).get('slope'),
                    'pooled_slope': (aux.get('block2:selection_pooled_nominal+dev') or {}).get('slope')}
    v['preregistered'] = kind
    return v


# ---------------------------------------------------------------- report
def fr(x):
    return f'{x[0]}/{x[1]}' if isinstance(x, (list, tuple)) else str(x)


def fmt(x, nd=2, sign=False):
    if x is None:
        return 'n/a'
    return f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'


def report(res):
    L = []
    w = L.append
    w('=' * 100)
    w('v007 LOCAL REPLICA comparison (not official scores) -- ' + res['generated_utc'])
    if res['partial']:
        w('*** PARTIAL: at least one tag is missing or unfinished; every number below covers only the finished episodes listed ***')
    w('=' * 100)
    for name, ts in [(res['base']['name'], res['base'])] + [(c['name'], c) for c in res['candidates']]:
        w(f'[{name}] tags:')
        for t in ts['tags']:
            ck = t['checks']
            w(f"  {t['tag']:<34} {t['status']:<26} seed={t.get('seed')} policy={','.join(t.get('policy_ids') or ['?'])} "
              f"code_pinned={ck.get('code_matches_pinned', ck.get('run_code_pinned'))} rescore_ok={ck.get('rescore_matches_summary')}")
    w('')
    w('Outcomes (count/n). xy / 3D medians in mm. Seed 0 is reported but never used for selection.')
    hdr = f"{'set':<12}{'subset':<22}{'eps':>4} {'PSR5':>7} {'PSR10':>7} {'TSR':>6}  {'xy med':>6} {'3D med':>6} | {'b1 xy':>5} {'b1 3D':>5} {'b2 xy':>5} {'b2 3D':>5} | b1 mean signed err (x,y,z) | b2 mean signed err"
    w(hdr)
    for name, ts in [(res['base']['name'], res['base'])] + [(c['name'], c) for c in res['candidates']]:
        for sub, o in ts['outcomes'].items():
            if not o.get('episodes'):
                continue
            w(f"{name:<12}{sub:<22}{o['episodes']:>4} {fr(o['PSR5']):>7} {fr(o['PSR10']):>7} {fr(o['TSR']):>6}  "
              f"{o['xy_median_mm']:>6.2f} {o['3d_median_mm']:>6.2f} | {o['block1']['xy_median_mm']:>5.2f} {o['block1']['3d_median_mm']:>5.2f} "
              f"{o['block2']['xy_median_mm']:>5.2f} {o['block2']['3d_median_mm']:>5.2f} | {o['block1']['mean_signed_err_mm']} | {o['block2']['mean_signed_err_mm']}")
    for c in res['candidates']:
        w('')
        w(f"--- {c['name']} vs {res['base']['name']}: scene-paired mean 3D error difference (cand - base, mm; negative = candidate better)")
        w(f"{'set':<30}{'pairs':>6}{'units':>6} {'both mean':>9} {'90% CI':>17} {'p_flip':>7} {'p_wilc':>7} {'neg':>5} | {'b1 mean':>7} {'p':>6} | {'b2 mean':>7} {'b2 UCB90':>8} | PSR5 c/b/n  TSR c/b/n")
        for k, r in c['paired'].items():
            if k.startswith('psr5_'):
                continue
            if not r.get('pairs_episodes'):
                w(f'{k:<30}{0:>6}  (no paired episodes yet)')
                continue
            b, b1, b2 = r['both_blocks_3d'], r['block1_3d'], r['block2_3d']
            pf = b.get('p_signflip_exact', b.get('p_signflip_mc'))
            p1 = b1.get('p_signflip_exact', b1.get('p_signflip_mc'))
            ci = b.get('ci90')
            w(f"{k:<30}{r['pairs_episodes']:>6}{r['units']:>6} {fmt(b['mean'], 2, True):>9} "
              f"{('[' + fmt(ci[0], 2, True) + ',' + fmt(ci[1], 2, True) + ']') if ci else 'n/a':>17} {fmt(pf, 3):>7} {fmt(b.get('p_wilcoxon'), 3):>7} "
              f"{b['n_negative']:>2}/{b['n']:<2} | {fmt(b1['mean'], 2, True):>7} {fmt(p1, 3):>6} | {fmt(b2['mean'], 2, True):>7} "
              f"{fmt((b2.get('ci90') or [None, None])[1], 2, True):>8} | {r['PSR5_cand_base'][0]}/{r['PSR5_cand_base'][1]}/{r['PSR5_cand_base'][2]}"
              f"  {r['TSR_cand_base'][0]}/{r['TSR_cand_base'][1]}/{r['TSR_cand_base'][2]}")
        w('  signed world shift of the settled block (cand - base, scene-paired mean, mm):')
        for k in ('nominal_selection', 'nominal_seed0_reported_only', 'dev_all'):
            r = c['paired'].get(k, {})
            if r.get('pairs_episodes'):
                w(f"    {k:<28} b1 dx {fmt(r['block1_dx_signed']['mean'], 2, True)}  b1 dy {fmt(r['block1_dy_signed']['mean'], 2, True)} "
                  f"(p_flip {fmt(r['block1_dy_signed'].get('p_signflip_exact', r['block1_dy_signed'].get('p_signflip_mc')), 3)})  "
                  f"b2 dx {fmt(r['block2_dx_signed']['mean'], 2, True)}  b2 dy {fmt(r['block2_dy_signed']['mean'], 2, True)}")
        w('  in-hand y at lift on pre-grasp source y (OLS slope; 95% cluster-bootstrap CI; base slope on same scenes):')
        for k, a in c['aux'].items():
            if a is None:
                w(f'    {k:<40} n/a')
                continue
            w(f"    {k:<40} slope {fmt(a['slope'], 2, True)} CI {['%+.2f' % x for x in a['ci95']] if a.get('ci95') else 'n/a'} "
              f"n={a['n_obs']} clusters={a['n_clusters']} src_y sd {a['x_sd_mm']:.2f} in-hand y sd {a['inhand_y_sd_mm']:.2f} | "
              f"base {fmt(a.get('base_slope'), 2, True)} diff {fmt(a.get('diff_vs_base'), 2, True)} "
              f"{(['%+.2f' % x for x in a['diff_ci95']]) if a.get('diff_ci95') else ''}")
        v = c['verdicts']
        w(f"  Mechanism metrics, nominal scenes, selection seeds {res['selection_seeds']} (pre-registered for this candidate: {v['preregistered']}; the other line is descriptive only):")

        def tagm(k):
            return '[PRE-REGISTERED]' if v['preregistered'] == k else '[descriptive]'
        if 'E6' in v:
            e = v['E6']
            w(f"    {tagm('E6')} E6: block1 mean dy {fmt(e['block1_mean_dy_mm'], 2, True)} mm (need <= {E6_DY1_MAX}) {'PASS' if e['pass_dy'] else 'FAIL'}; "
              f"block1 3D drop {fmt(e['block1_mean_3d_drop_mm'], 2, True)} mm (need >= {E6_DROP1_MIN}) {'PASS' if e['pass_drop'] else 'FAIL'}; "
              f"block2 3D change {fmt(e['block2_mean_3d_change_mm'], 2, True)} mm, UCB90 {fmt(e['block2_ci90_upper_mm'], 2, True)} "
              f"(need <= +{E6_NONINF2_MAX}) point {'PASS' if e['pass_block2_noninferior_point'] else 'FAIL'} / UCB {'PASS' if e['pass_block2_noninferior_ucb90'] else 'FAIL'}")
        if 'AUX' in v:
            a = v['AUX']
            w(f"    {tagm('AUX')} AUX: block2 slope {fmt(a['block2_slope_nominal_selection'], 2, True)} (need <= {AUX_SLOPE_MAX}; E1 sample10 {E1_SLOPE_SAMPLE10}) "
              f"{'PASS' if a['pass_point'] else 'FAIL'}; dev-set slope {fmt(a['dev_slope'], 2, True)}, pooled {fmt(a['pooled_slope'], 2, True)}")
        ni = c['paired'].get('nominal_selection', {})
        nn = c['paired']['psr5_noninferiority_nominal_all_seeds_paired']
        if nn['n']:
            ok = nn['cand'] >= nn['base'] - 2
            w(f"  PSR5 non-inferiority (cand >= base - 2, paired placements): nominal seeds {nn['seeds']}: {nn['cand']} vs {nn['base']} of {nn['n']} "
              f"{'OK' if ok else 'NOT MET'}{' (incomplete: rule is defined on 42)' if nn['n'] < 42 else ''}"
              + (f"; selection seeds only: {ni['PSR5_cand_base'][0]} vs {ni['PSR5_cand_base'][1]} of {ni['PSR5_cand_base'][2]}" if ni.get('pairs_episodes') else ''))
    if res['notes']:
        w('')
        w('notes:')
        for n in res['notes']:
            w('  - ' + n)
    return '\n'.join(L)


def selftest():
    """No result files needed. FK reference points are mujoco 3.15.0 values from scene.mjb (Aliyun, 2026-10-20)."""
    ok = True

    def chk(name, cond, info=''):
        nonlocal ok
        ok &= bool(cond)
        print(f"SELFTEST {'PASS' if cond else 'FAIL'} {name} {info}")
    q21 = [-0.03748243674635887, -0.8006505370140076, -0.0040744305588305, 1.7537988424301147, 0.011747204698622227, -0.02549573965370655,
           1.2400057315826416, 0.09999999403953552, -0.15732437372207642, -0.8276422023773193, 0.05131379887461662, 1.7955811023712158,
           0.0005275873700156808, -0.042790934443473816, 1.280299425125122, 0.10000000149011612]
    for nm, q, ref in (('fk_zero', np.zeros(16), [0.3810004165982558, -0.7740004011607635, 0.8930100797722103]),
                       ('fk_000021_qpos0', np.array(q21), [0.3852747473552128, -0.6429070816035035, 0.3907799750101725])):
        e = float(np.abs(hand_fk(q) - np.asarray(ref)).max())
        chk(nm, e < 1e-9, f'max abs diff {e:.2e} m')
    q = np.array(q21)
    q2 = q.copy(); q2[:8] += 0.3  # left arm + left gripper must not move the back gripper
    chk('fk_ignores_left_arm', np.allclose(hand_fk(q), hand_fk(q2), atol=0, rtol=0))
    chk('signflip_n7_all_positive', abs(signflip_p([1.0] * 7) - 2 / 128) < 1e-12, str(signflip_p([1.0] * 7)))
    chk('signflip_n3', abs(signflip_p([1.0, 2.0, 3.0]) - 0.25) < 1e-12, str(signflip_p([1.0, 2.0, 3.0])))
    chk('signflip_mc_n25', abs(signflip_p([1.0] * 25)) < 1e-3)
    rng = np.random.default_rng(1)
    obs = {f's{i}': [(x, 0.7 * x + rng.normal(0, 0.2)) for x in rng.normal(0, 5, 2)] for i in range(30)}
    r = cluster_boot_slope(obs, B=500)
    chk('slope_recovery_0.7', abs(r['slope'] - 0.7) < 0.05 and r['ci95'][0] < 0.7 < r['ci95'][1], f"{r['slope']:.3f} {r['ci95']}")
    ps = paired_summary([-1.0, -0.5, -2.0, 0.2, -1.5, -0.7, -0.9])
    chk('paired_summary', ps['n_negative'] == 6 and abs(ps['mean'] + 0.9142857) < 1e-6 and ps['ci90'][1] < 0, json.dumps(ps))
    print('SELFTEST', 'ALL_PASS' if ok else 'FAILED')
    return ok


def parse_set(spec, default_name=None):
    if '=' in spec:
        name, tags = spec.split('=', 1)
        return name, [t for t in tags.split(',') if t]
    name = spec
    return name, [f'cl_{name}_mean8_official_s{s}' for s in (0, 42, 43)] + [f'dev_{name}_mean8_s42']


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], allow_abbrev=False)
    ap.add_argument('--cand', action='append', default=[], help='NAME or NAME=tag1,tag2,... (repeatable)')
    ap.add_argument('--selftest', action='store_true', help='run built-in checks (no result files) and exit')
    ap.add_argument('--base', default='E1', help='NAME or NAME=tags (default E1 mean8)')
    ap.add_argument('--mech', action='append', default=[], help='NAME=E6|AUX|none (default: from the name prefix)')
    ap.add_argument('--selection-seeds', default='42,43')
    ap.add_argument('--complete-only', action='store_true', help='ignore finished episodes of unfinished runs')
    ap.add_argument('--v007', default=V007_DEFAULT)
    ap.add_argument('--dev', default=DEV_DEFAULT)
    ap.add_argument('--json', default=None, help='write full JSON here (default: none)')
    ap.add_argument('--text', default=None, help='write the text report here (default: none)')
    ap.add_argument('--print-json', action='store_true', help='also print the full JSON between JSON_BEGIN/JSON_END')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.cand:
        ap.error('--cand is required (or --selftest)')
    v007, dev = pathlib.Path(args.v007), pathlib.Path(args.dev)
    sel = [int(s) for s in args.selection_seeds.split(',')]
    assert 0 not in sel, 'seed 0 must not be a selection seed (AGENTS.md 10-19 item 2)'
    notes = []
    dm = sha256(dev / 'scenes' / 'MANIFEST.json')
    if dm != DEV_MANIFEST_SHA:
        notes.append(f'dev manifest sha256 {dm[:12]} != frozen {DEV_MANIFEST_SHA[:12]}')
    scorer, sh = load_scorer(v007)
    if scorer is None:
        notes.append(f'v007_metrics.py sha256 {sh[:12]} != pinned; unfinished runs cannot be scored')
    mech = dict(m.split('=', 1) for m in args.mech)

    def build(spec):
        name, tags = parse_set(spec)
        ts = {'name': name, 'tag_list': tags,
              'tags': [load_tag(t, v007, dev, scorer, not args.complete_only, notes) for t in tags]}
        ts['outcomes'] = {'nominal_all_seeds': outcome(eps_of(ts, 'nominal')),
                          'nominal_selection': outcome(eps_of(ts, 'nominal', sel)),
                          **{f'nominal_seed{s}': outcome(eps_of(ts, 'nominal', [s])) for s in sorted({e['seed'] for e in eps_of(ts, 'nominal')})},
                          'dev_all': outcome(eps_of(ts, 'dev')),
                          **{f'dev_{c}': outcome(eps_of(ts, 'dev', None, c)) for c in CASES}}
        return ts
    base = build(args.base)
    res = {'note': 'v007 local replica, NOT official scores', 'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'script': 'precision_20261019/analysis/compare_v007.py', 'selection_seeds': sel,
           'v007_metrics_sha256': sh, 'dev_manifest_sha256': dm, 'base': base, 'candidates': [], 'notes': notes}
    base['aux'] = aux_slopes(base, None, sel)
    for spec in args.cand:
        c = build(spec)
        kind = mech.get(c['name']) or ('E6' if c['name'].upper().startswith('E6') else 'AUX' if c['name'].upper().startswith('AUX') else 'none')
        c['paired'] = compare(c, base, sel)
        c['aux'] = aux_slopes(c, base, sel)
        c['verdicts'] = mech_verdicts(c['name'], c['paired'], c['aux'], kind)
        res['candidates'].append(c)
    res['partial'] = any(t['status'] != 'complete' for ts in [base] + res['candidates'] for t in ts['tags'])
    txt = report(res)
    print(txt)
    # base slope lines (base has no paired block)
    print('\nbase in-hand slopes:', json.dumps({k: (None if v is None else {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                                                                          for kk, vv in v.items() if kk in ('slope', 'ci95', 'n_obs', 'x_sd_mm', 'inhand_y_sd_mm')})
                                               for k, v in base['aux'].items()}))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(res, indent=1))
    if args.text:
        pathlib.Path(args.text).write_text(txt + '\n')
    if args.print_json:
        print('JSON_BEGIN')
        print(json.dumps(res))
        print('JSON_END')
    print('COMPARE_V007_DONE partial=%s' % res['partial'])


if __name__ == '__main__':
    main()
