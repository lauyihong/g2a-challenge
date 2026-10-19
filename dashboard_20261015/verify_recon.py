#!/usr/bin/env python3
"""Independent adversarial check of dashboard data (runs.json / models.json / official.json / meta.json).

Does NOT import or reuse build_data.py. Reads the raw per-episode files read-only and recomputes everything.
Run from /nvme4/tower-challenge-training/evaluation/dashboard_20261015 with the training venv python:
    python verify_recon.py [--scan DIR ...]
Writes only ./verify_recon.json (no hostnames, ports, URLs or ids in it). Local simulation results, not official.
"""
import sys
import re
import json
import glob
import random
import hashlib
import pathlib
import collections
import numpy as np

ROOT = pathlib.Path('/nvme4/tower-challenge-training')
EVAL = ROOT / 'evaluation'
HERE = pathlib.Path.cwd()
DATA = (HERE / sys.argv[sys.argv.index('--data') + 1]).resolve() if '--data' in sys.argv else HERE / 'data'
CACHE = HERE / 'replica_cache'
OPEN = 0.06
THRS = (5, 10, 12, 15)

mism = []
info = []


def bad(run, field, expected, got, **kw):
    d = dict(run=run, field=field, expected=expected, got=got)
    d.update(kw)
    mism.append(d)


def sha1(s):
    return hashlib.sha1(s.encode()).hexdigest()


def run_id(env, protocol, tag, chunk):
    return 'r' + sha1(f'{env}|{protocol}|{tag}|c{chunk}')[:10]


def model_id(tag, chunk):
    return 'm_' + sha1(f'{tag}|c{chunk}')[:10]


def rel(p):
    return str(pathlib.Path(p).resolve().relative_to(ROOT))


runs = json.loads((DATA / 'runs.json').read_text())
models = json.loads((DATA / 'models.json').read_text())
meta = json.loads((DATA / 'meta.json').read_text())
official = json.loads((DATA / 'official.json').read_text())
sprites = json.loads((DATA / 'sprites_manifest.json').read_text()) if (DATA / 'sprites_manifest.json').exists() else {}
mod_by_id = {m['id']: m for m in models}
MISSING = {'tag': '?', 'chunk': -1, 'label': '?'}

# ---------------------------------------------------------------- 4a. model ids / fields
seen_tc = collections.Counter((m['tag'], m['chunk']) for m in models)
for (t, c), n in seen_tc.items():
    if n > 1:
        bad(f'model {t}', 'duplicate (tag,chunk)', 1, n)
if len({m['id'] for m in models}) != len(models):
    bad('models.json', 'unique ids', len(models), len({m['id'] for m in models}))
for m in models:
    exp = model_id(m['tag'], m['chunk'])
    if m['id'] != exp:
        bad(f"model {m.get('label')}", 'id', exp, m['id'], tag=m['tag'])
    parts = m['tag'].split('__')
    ck = parts[1] if len(parts) > 1 else None
    wr = parts[2] if len(parts) > 2 else 'none'
    if m.get('checkpoint') != ck:
        bad(f"model {m.get('label')}", 'checkpoint', ck, m.get('checkpoint'))
    if m.get('wrapper') != wr:
        bad(f"model {m.get('label')}", 'wrapper', wr, m.get('wrapper'))

# ---------------------------------------------------------------- 4b. run ids / model refs
for r in runs:
    m = mod_by_id.get(r['model_id'])
    if m is None:
        bad(r['id'], 'model_id exists in models.json', True, False, model_id=r['model_id'])
        continue
    exp = run_id(r['env'], r['protocol'], m['tag'], m['chunk'])
    if r['id'] != exp:
        bad(f"{r['env']}|{r['protocol']}|{m['label']}", 'run id', exp, r['id'])
    for row in r['rows']:
        k = f"{r['id']}_s{row['seed']}_{row['scene']}"
        if row['k'] != k:
            bad(f"{r['env']}|{r['protocol']}|{m['label']}", 'episode_key', k, row['k'])
        if row.get('video') is not False:
            bad(f"{r['env']}|{r['protocol']}|{m['label']}", f"row {row['k']} video", False, row.get('video'))
if len({r['id'] for r in runs}) != len(runs):
    bad('runs.json', 'unique run ids', len(runs), len({r['id'] for r in runs}))
allk = [row['k'] for r in runs for row in r['rows']]
if len(set(allk)) != len(allk):
    bad('runs.json', 'unique episode keys', len(allk), len(set(allk)))
unused = [m['label'] for m in models if m['id'] not in {r['model_id'] for r in runs}]
if unused:
    info.append(dict(note='models without runs', labels=unused))


def label_of(r):
    m = mod_by_id.get(r['model_id'])
    return f"{r['env']}|{r['protocol']}|{m['label'] if m else '?'}"


# ---------------------------------------------------------------- 1/3. MuJoCo raw recompute
RAW_ROOTS = ['pi05_v2_20261013/closed_loop', 'pi05_v2_20261013/closed_loop_seeds', 'pi05_v2_20261013/closed_loop_round2',
             'pi05_v3_20261014/closed_loop', 'pi05_v3_20261014/closed_loop_full']


def mj_episode(folder):
    s = json.loads((folder / 'summary.json').read_text())
    c = json.loads((folder / 'config.json').read_text())
    ev = json.loads((folder / 'events.json').read_text())
    tr = np.load(folder / 'trajectory.npz')
    acts, b = tr['actions'], tr['block_poses']
    fin = ev[-1]
    xy = [float(x) * 1000 for x in fin['block_xy_error_m']]
    zok = all(float(z) < 0.010 for z in fin['block_z_error_m'])
    upok = all(float(u) > 0.94 for u in fin['upright_z'])
    rule = {t: bool(zok and upok and all(x < t for x in xy)) for t in THRS}
    stable, first = 0, None
    for e in ev:
        stable = stable + 1 if (e['success_candidate'] and not any(e['finger_contacts'])) else 0
        if stable >= 10 and first is None:
            first = e['step'] / 10
    end_local = stable >= 10
    g = acts[:, 15].astype(float)
    opens = [i for i in range(1, len(g)) if g[i - 1] < OPEN <= g[i]]
    closes = [i for i in range(1, len(g)) if g[i - 1] >= OPEN > g[i]]
    car = sum(1 for i in closes if i > opens[1]) if len(opens) >= 2 else None
    disp = np.linalg.norm(b[:, :6, :2] - b[0, :6, :2], axis=2).max(0) * 1000
    full = bool(s.get('full_run') is True and float(s['seconds']) >= 209.9)
    return dict(summary=s, env=s.get('environment'), cfg_env=c.get('environment'), seed=c.get('base_seed'), sum_seed=s.get('base_seed'),
                chunk=c.get('chunk'), sum_chunk=s.get('chunk'), scene=s['scene'], cfg_scene=c.get('scene', ''),
                seconds=float(s['seconds']), protocol='full_210' if full else 'early_stop', xy=xy, rule=rule,
                first_ev=first, end_local_ev=end_local, task_success=bool(s['task_success']),
                first_sum=s.get('first_success_s', 'absent'), end_sum=s.get('success_at_end', 'absent'),
                releases=[round(i / 10, 1) for i in opens], car=car, other=int((disp > 10).sum()), n_events=len(ev))


raw = []          # every calibrated episode with a summary
incomplete = []   # scene folders without summary.json
for rr in RAW_ROOTS:
    base = EVAL / rr
    for tagdir in sorted(p for p in base.iterdir() if p.is_dir()):
        tag = tagdir.name
        for sub in sorted(p for p in tagdir.iterdir() if p.is_dir()):
            if sub.name == 'frozen':
                continue
            # scene folders are 6-digit names at depth 1 or 2 below sub
            cand = [p for p in sub.iterdir() if p.is_dir()]
            scene_dirs = []
            for p in cand:
                if re.fullmatch(r'\d{6}', p.name):
                    scene_dirs.append((None, p))
                elif re.fullmatch(r's\d+', p.name):
                    scene_dirs += [(int(p.name[1:]), q) for q in sorted(p.iterdir()) if q.is_dir()]
                else:
                    info.append(dict(note='unexpected folder', path=rel(p)))
            for fseed, d in scene_dirs:
                if not (d / 'summary.json').exists():
                    incomplete.append(rel(d))
                    continue
                e = mj_episode(d)
                e.update(folder=d, root=rr, tag=tag, sub=sub.name, folder_seed=fseed, source=rel(sub))
                raw.append(e)

for e in raw:
    where = rel(e['folder'])
    if e['env'] != 'calibrated' or e['cfg_env'] != 'calibrated':
        bad(where, 'environment', 'calibrated', [e['env'], e['cfg_env']])
    if e['folder_seed'] is not None and e['folder_seed'] != e['seed']:
        bad(where, 'seed folder vs config base_seed', e['folder_seed'], e['seed'])
    if e['sum_seed'] is not None and e['sum_seed'] != e['seed']:
        bad(where, 'summary base_seed vs config', e['seed'], e['sum_seed'])
    if e['sub'].startswith('c') and e['sub'][1:].isdigit() and int(e['sub'][1:]) != e['chunk']:
        bad(where, 'chunk folder vs config', int(e['sub'][1:]), e['chunk'])
    if e['scene'] != e['folder'].name:
        bad(where, 'scene name', e['folder'].name, e['scene'])
    if e['protocol'] == 'full_210':
        if e['first_sum'] != e['first_ev']:
            bad(where, 'summary first_success_s vs events', e['first_ev'], e['first_sum'])
        if e['end_sum'] != e['end_local_ev'] or e['task_success'] != e['end_local_ev']:
            bad(where, 'summary success_at_end vs events', e['end_local_ev'], [e['end_sum'], e['task_success']])
    else:
        exp_ts = e['first_ev'] is not None
        if e['task_success'] != exp_ts:
            bad(where, 'early_stop task_success vs events', exp_ts, e['task_success'])
        if e['first_ev'] is not None and abs(e['first_ev'] - e['seconds']) > 1e-6:
            info.append(dict(note='early_stop success not at end', path=where, first=e['first_ev'], seconds=e['seconds']))

# group raw by (protocol, tag, chunk), dedup (seed, scene)
groups = collections.defaultdict(list)
for e in raw:
    groups[(e['protocol'], e['tag'], e['chunk'])].append(e)
dups = []
kept = {}
for key, lst in groups.items():
    by = collections.defaultdict(list)
    for e in lst:
        by[(e['seed'], e['scene'])].append(e)
    rows = {}
    for ss, cand in by.items():
        if len(cand) > 1:
            cand = sorted(cand, key=lambda x: (x['root'].startswith('pi05_v3'), str(x['folder'])), reverse=True)
            dups.append(dict(group=f'{key[0]}|{key[1]}|c{key[2]}', seed=ss[0], scene=ss[1], kept=rel(cand[0]['folder']),
                             dropped=[rel(x['folder']) for x in cand[1:]],
                             local15_kept=cand[0]['task_success'], local15_dropped=[x['task_success'] for x in cand[1:]],
                             rule15_kept=cand[0]['rule'][15], rule15_dropped=[x['rule'][15] for x in cand[1:]]))
        rows[ss] = cand[0]
    kept[key] = rows


def exp_row(e):
    full = e['protocol'] == 'full_210'
    ok = {str(t): e['rule'][t] for t in THRS}
    if not full:
        ok['15'] = e['task_success']
    return dict(seconds=e['seconds'], ok=ok, xy_mm=[round(x, 1) for x in e['xy']],
                first_success_s=e['first_ev'], lost=(e['first_ev'] is not None and not e['end_local_ev']) if full else None,
                closes_after_r2=e['car'] if full else None, releases_s=e['releases'], other_moved=e['other'])


def cmp_row(lab, k, exp, got, xy_raw=None):
    n = 0
    if abs(float(got['seconds']) - exp['seconds']) > 1e-6:
        bad(lab, f'{k} seconds', exp['seconds'], got['seconds']); n += 1
    for t in ('5', '10', '12', '15'):
        if got['ok'].get(t) != exp['ok'][t]:
            bad(lab, f'{k} ok[{t}]', exp['ok'][t], got['ok'].get(t), xy_raw=xy_raw); n += 1
    gx = got.get('xy_mm')
    if gx is None or len(gx) != 2 or any(abs(a - b) > 0.0501 for a, b in zip(gx, exp['xy_mm'])):
        bad(lab, f'{k} xy_mm', exp['xy_mm'], gx); n += 1
    for f in ('first_success_s',):
        a, b = exp[f], got.get(f)
        if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-6):
            bad(lab, f'{k} {f}', a, b); n += 1
    for f in ('lost', 'closes_after_r2', 'other_moved'):
        if exp[f] != got.get(f):
            bad(lab, f'{k} {f}', exp[f], got.get(f)); n += 1
    gr = got.get('releases_s') or []
    if len(gr) != len(exp['releases_s']) or any(abs(a - b) > 1e-6 for a, b in zip(gr, exp['releases_s'])):
        bad(lab, f'{k} releases_s', exp['releases_s'], gr); n += 1
    return n


# map runs.json mujoco runs
mj_runs = {}
for r in runs:
    if r['env'] == 'mujoco_cal':
        m = mod_by_id.get(r['model_id'], MISSING)
        mj_runs[(r['protocol'], m['tag'], m['chunk'])] = r
        if any('/frozen' in s or s.startswith('/') for s in r['sources']):
            bad(label_of(r), 'sources (frozen or absolute)', 'calibrated relative', r['sources'])

for key in sorted(set(kept) | set(mj_runs), key=str):
    protocol, tag, chunk = key
    rws = kept.get(key, {})
    r = mj_runs.get(key)
    lab = label_of(r) if r else f'mujoco_cal|{protocol}|{tag}|c{chunk}'
    if r is None:
        bad(lab, 'run present in runs.json', True, False, n_raw=len(rws)); continue
    if not rws:
        bad(lab, 'raw episodes exist', True, False); continue
    exp_id = run_id('mujoco_cal', protocol, tag, chunk)
    if r['id'] != exp_id:
        bad(lab, 'run id from raw grouping', exp_id, r['id'])
    got_rows = {}
    for row in r['rows']:
        ss = (row['seed'], row['scene'])
        if ss in got_rows:
            bad(lab, 'duplicate (seed,scene) row', 1, 2, seed=row['seed'], scene=row['scene'])
        got_rows[ss] = row
    if len(r['rows']) != len(rws):
        bad(lab, 'n rows', len(rws), len(r['rows']))
    for ss in sorted(set(rws) - set(got_rows)):
        bad(lab, 'missing row', f's{ss[0]}_{ss[1]}', None)
    for ss in sorted(set(got_rows) - set(rws)):
        bad(lab, 'extra row (no raw episode)', None, f's{ss[0]}_{ss[1]}')
    for ss in sorted(set(rws) & set(got_rows)):
        e = rws[ss]
        cmp_row(lab, f's{ss[0]}_{ss[1]}', exp_row(e), got_rows[ss], xy_raw=[round(x, 4) for x in e['xy']])
        if e['protocol'] != r['protocol']:
            bad(lab, f's{ss[0]}_{ss[1]} protocol', e['protocol'], r['protocol'])
    exp_sources = sorted({e['source'] for e in rws.values()})
    if sorted(r['sources']) != exp_sources:
        bad(lab, 'sources', exp_sources, sorted(r['sources']))

# ---------------------------------------------------------------- run-level consistency (all envs)
for r in runs:
    lab = label_of(r)
    rows = r['rows']
    if r['seeds'] != sorted({x['seed'] for x in rows}):
        bad(lab, 'seeds list', sorted({x['seed'] for x in rows}), r['seeds'])
    if r['scenes'] != sorted({x['scene'] for x in rows}):
        bad(lab, 'scenes list', sorted({x['scene'] for x in rows}), r['scenes'])
    if r['n_completed'] != len(rows):
        bad(lab, 'n_completed', len(rows), r['n_completed'])
    thr = [t for t in THRS if any(x['ok'].get(str(t)) is not None for x in rows)]
    if r['thresholds'] != thr:
        bad(lab, 'thresholds', thr, r['thresholds'])
    for t in thr:
        k = sum(1 for x in rows if x['ok'].get(str(t)) is True)
        n = sum(1 for x in rows if x['ok'].get(str(t)) is not None)
        if r['summary'].get(str(t)) != {'k': k, 'n': n}:
            bad(lab, f'summary[{t}]', {'k': k, 'n': n}, r['summary'].get(str(t)))
    extra = set(r['summary']) - {str(t) for t in thr}
    if extra:
        bad(lab, 'summary has thresholds without values', [], sorted(extra))
    for x in rows:
        oks = [x['ok'].get(str(t)) for t in THRS]
        vals = [(t, v) for t, v in zip(THRS, oks) if v is not None]
        for (t1, v1), (t2, v2) in zip(vals, vals[1:]):
            if v1 and not v2:
                info.append(dict(note='non-monotone ok', run=lab, k=x['k'], ok=x['ok']))
    if r['env'].startswith('isaac') and r['protocol'] != 'full_210':
        bad(lab, 'isaac protocol', 'full_210', r['protocol'])
    sp = r.get('sprite')
    if sp is not None:
        ms = sprites.get(r['id'])
        if ms is None:
            bad(lab, 'sprite present in sprites_manifest', True, False)
        else:
            for f in ('file', 'cell_w', 'cell_h', 'cols', 'rows'):
                if sp.get(f) != ms.get(f):
                    bad(lab, f'sprite.{f}', ms.get(f), sp.get(f))
            if not set(r['seeds']) <= set(sp['rows']) or not set(r['scenes']) <= set(sp['cols']):
                bad(lab, 'sprite covers seeds/scenes', True, False)
    elif r['id'] in sprites:
        bad(lab, 'sprite null but manifest has entry', sprites[r['id']].get('file'), None)

# ---------------------------------------------------------------- 4c. Isaac rows vs replica cache
POLICY_TAG = {'pi05v2_A_long_s42_20261013.final': 'pi05v2_A_long_s42_20261013__final',
              'task32-pi05-G15000events-v1': 'pi05v3_G_events_s42_20261014__final',
              'task32-pi05-G15000events-hold100-v1': 'pi05v3_G_events_s42_20261014__final__hold100'}
MATRIX_MODEL = {'A': 'pi05v2_A_long_s42_20261013__final', 'G42': 'pi05v3_G_events_s42_20261014__final',
                'G42hold': 'pi05v3_G_events_s42_20261014__final__hold100'}
iso = collections.defaultdict(dict)
iso_policy_note = []
batch_ref = {}
for b in ('task3_A_v005_s0', 'task3_A_v006_s0', 'task3_matrix'):
    a = json.loads((CACHE / b / 'aggregate.json').read_text())
    for ep in a['episodes']:
        sc = re.search(r'(\d{6})', ep['scene']).group(1)
        batch_ref[(b, ep.get('model', 'A'), sc, ep['seed'])] = pathlib.PurePosixPath(ep['folder']).name if ep.get('folder') else None
for d in sorted(p for p in CACHE.iterdir() if p.is_dir() and (p / 'summary.json').exists()):
    s = json.loads((d / 'summary.json').read_text())
    c = json.loads((d / 'config.json').read_text())
    ev = json.loads((d / 'events.json').read_text())
    args = c['args']
    env = 'isaac_v005' if 'v005' in args['config'] else ('isaac_v006' if 'v006' in args['config'] else 'isaac_?')
    if env == 'isaac_v005' and c['config'].get('version', '').find('v005') < 0:
        bad(d.name, 'config version', 'v005', c['config'].get('version'))
    if env == 'isaac_v006' and c['config'].get('version', '').find('v006') < 0:
        bad(d.name, 'config version', 'v006', c['config'].get('version'))
    pol = args.get('expected_policy_id')
    tag = POLICY_TAG.get(pol)
    mm = re.match(r'task3_matrix__(\w+?)_(\d{6})_s(\d+)__attempt\d+$', d.name)
    if mm:
        tag2 = MATRIX_MODEL.get(mm.group(1))
        if tag2 != tag:
            bad(d.name, 'matrix model vs expected_policy_id', tag2, tag)
    if pol not in POLICY_TAG:
        bad(d.name, 'known policy id', list(POLICY_TAG), pol)
    scene = pathlib.PurePosixPath(args['scene']).stem
    seed = args['seed']
    if f'_{scene}_s{seed}__' not in d.name:
        bad(d.name, 'folder name scene/seed', f'{scene}/s{seed}', d.name)
    fs = s['final_status']
    xy = [float(x) for x in fs['xy_error_mm']]
    rule = {t: all(x < t for x in xy) and all(float(z) < 10 for z in fs['z_error_mm_sorted']) and all(float(u) > .94 for u in fs['upright'])
            for t in (5, 10, 15)}
    for t in (5, 10, 15):
        if fs['success_by_xy_mm'][str(t)] != rule[t]:
            info.append(dict(note='isaac success_by_xy_mm differs from xy/z/upright rule', folder=d.name, t=t,
                             stored=fs['success_by_xy_mm'][str(t)], rule=rule[t]))
    rel_ev = [e['step'] / 10 for e in ev if e['type'] == 'gripper_release_command' and e.get('arm') == 1]
    rel_other = [e for e in ev if e['type'] == 'gripper_release_command' and e.get('arm') != 1]
    car_ev = sum(1 for e in ev if e['type'] == 'gripper_close_command' and e.get('arm') == 1 and e.get('after_second_release'))
    car = s['metrics']['gripper_closes_after_second_release']
    if car != car_ev:
        info.append(dict(note='isaac summary closes_after_r2 differs from events count', folder=d.name, summary=car, events=car_ev))
    if rel_other:
        info.append(dict(note='isaac non-back-arm releases', folder=d.name, n=len(rel_other)))
    if not s.get('completed') or float(s['sim_seconds']) < 209.9:
        bad(d.name, 'completed 210 s', True, [s.get('completed'), s.get('sim_seconds')])
    exp = dict(seconds=float(s['sim_seconds']), ok={'5': fs['success_by_xy_mm']['5'], '10': fs['success_by_xy_mm']['10'], '12': None,
               '15': fs['success_by_xy_mm']['15']}, xy_mm=[round(x, 1) for x in xy], first_success_s=None, lost=None,
               closes_after_r2=car, releases_s=[round(x, 1) for x in rel_ev], other_moved=None)
    batch = 'task3_matrix' if d.name.startswith('task3_matrix') else d.name.split('__')[0]
    model = mm.group(1) if mm else 'A'
    ref = batch_ref.get((batch, model, scene, seed))
    if ref != d.name:
        bad(d.name, 'aggregate.json folder reference', d.name, ref)
    key = (env, tag)
    if (seed, scene) in iso[key]:
        bad(f'{env}|{tag}', 'duplicate replica episode', 1, 2, seed=seed, scene=scene)
    iso[key][(seed, scene)] = (exp, d.name)

# requested counts from manifests
req = collections.Counter()
for b, env in (('task3_A_v005_s0', 'isaac_v005'), ('task3_A_v006_s0', 'isaac_v006')):
    pass
man5 = json.loads((CACHE / 'task3_A_v005_s0' / 'manifest.json').read_text())
manx = json.loads((CACHE / 'task3_matrix' / 'manifest.json').read_text())
req[('isaac_v005', MATRIX_MODEL['A'])] = len(man5['episodes'])
for ep in manx['episodes']:
    req[('isaac_v006', MATRIX_MODEL[ep['model']])] += 1

iso_runs = {}
for r in runs:
    if r['env'].startswith('isaac'):
        iso_runs[(r['env'], mod_by_id.get(r['model_id'], MISSING)['tag'])] = r
for key in sorted(set(iso) | set(iso_runs)):
    env, tag = key
    r = iso_runs.get(key)
    lab = label_of(r) if r else f'{env}|{tag}'
    if r is None:
        bad(lab, 'isaac run present', True, False); continue
    if mod_by_id.get(r['model_id'], MISSING)['chunk'] != 16:
        bad(lab, 'chunk', 16, mod_by_id.get(r['model_id'], MISSING)['chunk'])
    ex = iso.get(key, {})
    got = {(x['seed'], x['scene']): x for x in r['rows']}
    if len(r['rows']) != len(ex):
        bad(lab, 'n rows', len(ex), len(r['rows']))
    for ss in sorted(set(ex) - set(got)):
        bad(lab, 'missing row', f's{ss[0]}_{ss[1]}', None)
    for ss in sorted(set(got) - set(ex)):
        bad(lab, 'extra row', None, f's{ss[0]}_{ss[1]}')
    for ss in sorted(set(ex) & set(got)):
        cmp_row(lab, f's{ss[0]}_{ss[1]}', ex[ss][0], got[ss])
    if r['n_requested'] != req.get(key):
        bad(lab, 'n_requested', req.get(key), r['n_requested'])

# ---------------------------------------------------------------- 2. expected headline numbers (from raw)
A, G42, G43 = 'pi05v2_A_long_s42_20261013__final', 'pi05v3_G_events_s42_20261014__final', 'pi05v3_G_events_s43_20261014__final'
GP42, GP43 = 'pi05v3_Gpad_events_s42_20261014__final', 'pi05v3_Gpad_events_s43_20261014__final'
S43, L = 'pi05v3_S43_long_s43_20261014__final', 'pi05v3_L_inactive0_s42_20261014__final'
LABEL = {A: 'A', A + '__hold100': 'A+hold', G42: 'G42', G42 + '__hold100': 'G42+hold', G43: 'G43', G43 + '__hold100': 'G43+hold',
         GP42: 'G-pad42', GP43: 'G-pad43', S43: 'S43', L: 'L', A + '__mean8': 'A mean8', A + '__medoid8': 'A medoid8',
         A + '__reject8': 'A reject8'}
expected = []


def rawk(protocol, tag, fn, chunk=16):
    rws = kept.get((protocol, tag, chunk), {})
    return sum(1 for e in rws.values() if fn(e)), len(rws)


def runsk(protocol, tag, fn, chunk=16):
    for r in runs:
        m = mod_by_id.get(r['model_id'], MISSING)
        if r['env'] == 'mujoco_cal' and r['protocol'] == protocol and m['tag'] == tag and m['chunk'] == chunk:
            return sum(1 for x in r['rows'] if fn(x)), len(r['rows'])
    return None, None


def expect(item, protocol, tag, want_k, want_n, fn_raw, fn_runs):
    k, n = rawk(protocol, tag, fn_raw)
    gk, gn = runsk(protocol, tag, fn_runs)
    ok = (k == want_k and n == want_n and gk == want_k and gn == want_n)
    expected.append(dict(item=item, expected=f'{want_k}/{want_n}', raw=f'{k}/{n}', runs_json=f'{gk}/{gn}', match=ok))
    if not ok:
        bad(item, 'expected number', f'{want_k}/{want_n}', dict(raw=f'{k}/{n}', runs_json=f'{gk}/{gn}'))


for tag, k in ((A, 4), (A + '__hold100', 4), (G42, 7), (G42 + '__hold100', 19), (G43, 0), (G43 + '__hold100', 8), (GP42, 6), (GP43, 0)):
    expect(f'full_210 15mm {LABEL[tag]}', 'full_210', tag, k, 42, lambda e: e['rule'][15], lambda x: x['ok']['15'] is True)
for tag, k in ((A, 5), (G42, 30), (G43, 10)):
    expect(f'full_210 ever-success {LABEL[tag]}', 'full_210', tag, k, 42, lambda e: e['first_ev'] is not None,
           lambda x: x['first_success_s'] is not None)
expect('full_210 succeeded_then_lost G42 (builder-reported 23)', 'full_210', G42, 23, 42,
       lambda e: e['first_ev'] is not None and not e['end_local_ev'], lambda x: x['lost'] is True)
for tag, k in ((G42, 50), (G43, 33), (A, 7), (S43, 0), (L, 0)):
    expect(f'early_stop 15mm local {LABEL[tag]}', 'early_stop', tag, k, 91, lambda e: e['task_success'], lambda x: x['ok']['15'] is True)
for tag, k in ((A + '__mean8', 5), (A + '__medoid8', 2), (A + '__reject8', 5)):
    expect(f'early_stop 15mm local {LABEL[tag]}', 'early_stop', tag, k, 42, lambda e: e['task_success'], lambda x: x['ok']['15'] is True)
# informational: early_stop final-state rule at 15 mm vs local success
es_rule_vs_local = []
for (p, tag, ch), rws in kept.items():
    if p == 'early_stop':
        d = [f"s{e['seed']}_{e['scene']}" for e in rws.values() if e['rule'][15] != e['task_success']]
        if d:
            es_rule_vs_local.append(dict(tag=tag, chunk=ch, n=len(d), eps=d[:10]))
# labels used for the expected numbers
for tag, lab in LABEL.items():
    ms = [m for m in models if m['tag'] == tag and m['chunk'] == 16]
    if not ms or ms[0]['label'] != lab:
        bad(f'model {tag}', 'label', lab, ms[0]['label'] if ms else None)

# ---------------------------------------------------------------- 3. 15 random spot-check rows (detail)
rng = random.Random(20261015)
pool = []
for key, rws in kept.items():
    r = mj_runs.get(key)
    if r:
        for ss, e in rws.items():
            pool.append((r, ss, e))
spots = []
for r, ss, e in rng.sample(pool, 12):
    row = next(x for x in r['rows'] if (x['seed'], x['scene']) == ss)
    ex = exp_row(e)
    spots.append(dict(run=label_of(r), k=row['k'], raw_folder=rel(e['folder']),
                      xy_mm=[ex['xy_mm'], row['xy_mm']], first_success_s=[ex['first_success_s'], row['first_success_s']],
                      releases_s=[ex['releases_s'], row['releases_s']], closes_after_r2=[ex['closes_after_r2'], row['closes_after_r2']],
                      agree=all(abs(a - b) < .0501 for a, b in zip(ex['xy_mm'], row['xy_mm'])) and ex['first_success_s'] == row['first_success_s']
                      and ex['releases_s'] == row['releases_s'] and ex['closes_after_r2'] == row['closes_after_r2']))
ipool = [(key, ss, v) for key, d in iso.items() for ss, v in d.items()]
for key, ss, (ex, fname) in rng.sample(ipool, 3):
    r = iso_runs[key]
    row = next(x for x in r['rows'] if (x['seed'], x['scene']) == ss)
    spots.append(dict(run=label_of(r), k=row['k'], raw_folder='replica_cache/' + fname,
                      xy_mm=[ex['xy_mm'], row['xy_mm']], first_success_s=[ex['first_success_s'], row['first_success_s']],
                      releases_s=[ex['releases_s'], row['releases_s']], closes_after_r2=[ex['closes_after_r2'], row['closes_after_r2']],
                      agree=ex['xy_mm'] == row['xy_mm'] and ex['releases_s'] == row['releases_s'] and ex['closes_after_r2'] == row['closes_after_r2']))
for s in spots:
    if not s['agree']:
        bad(s['run'], f"spot-check {s['k']}", 'agree', 'disagree')

# ---------------------------------------------------------------- official.json cross-check (numeric fields only)
oa = json.loads((EVAL / 'analysis_20261014' / 'official_a_run.json').read_text())
full_eps = [e for e in oa['episodes'] if e['ran_to_210s']]
oexp = []
for i, e in enumerate(full_eps, 1):
    empties = [c for c in e['closes'] if c.get('after_second_release') and c.get('result') not in ('HOLD',)]
    oexp.append(dict(i=i, ran_to_210s=True, releases_s=[x['t_s'] for x in e['releases']], closes_after_r2=e['closes_after_second_release'],
                     empty_closes=e['empty_closes']))
og = official.get('episodes', [])
if len(og) != len(oexp):
    bad('official.json', 'episodes to 210 s', len(oexp), len(og))
for a, b in zip(oexp, og):
    for f in ('i', 'ran_to_210s', 'releases_s', 'closes_after_r2', 'empty_closes'):
        if a[f] != b.get(f):
            bad('official.json', f"episode {a['i']} {f}", a[f], b.get(f))
if official.get('interrupted') != len(oa['interrupted']):
    bad('official.json', 'interrupted', len(oa['interrupted']), official.get('interrupted'))
if official.get('episodes_logged') != oa['episodes_logged']:
    bad('official.json', 'episodes_logged', oa['episodes_logged'], official.get('episodes_logged'))
first_empty = []
for e, b in zip(full_eps, og):
    ts = [c['t_s'] for c in e['closes'] if c.get('after_second_release') and isinstance(c.get('settled_widths_mm'), list) and c['settled_widths_mm']
          and min(c['settled_widths_mm']) < 46.5 and c.get('result') != 'HOLD']
    first_empty.append(dict(i=b.get('i'), got=b.get('first_empty_close_s'), close_results_after_r2=[(c['t_s'], c.get('result')) for c in e['closes'] if c.get('after_second_release')][:3]))

# ---------------------------------------------------------------- meta.json counts
cnt = meta.get('counts', {})
calc = dict(models=len(models), runs=len(runs), episodes=sum(len(r['rows']) for r in runs))
for k, v in calc.items():
    if cnt.get(k) != v:
        bad('meta.json', f'counts.{k}', v, cnt.get(k))
ebe = collections.Counter()
rbe = collections.Counter()
for r in runs:
    ebe[r['env']] += len(r['rows'])
    rbe[f"{r['env']}|{r['protocol']}"] += 1
if cnt.get('episodes_by_env') != dict(ebe):
    bad('meta.json', 'counts.episodes_by_env', dict(ebe), cnt.get('episodes_by_env'))
if cnt.get('runs_by_env_protocol') != dict(rbe):
    bad('meta.json', 'counts.runs_by_env_protocol', dict(rbe), cnt.get('runs_by_env_protocol'))
if cnt.get('duplicate_rollouts_dropped') != sum(len(d['dropped']) for d in dups):
    bad('meta.json', 'counts.duplicate_rollouts_dropped', sum(len(d['dropped']) for d in dups), cnt.get('duplicate_rollouts_dropped'))
if cnt.get('mujoco_incomplete_folders') != len(incomplete):
    bad('meta.json', 'counts.mujoco_incomplete_folders', len(incomplete), cnt.get('mujoco_incomplete_folders'))

# ---------------------------------------------------------------- 5. privacy scan
PAT = {
    'ws_url': re.compile(r'wss?://', re.I),
    'http': re.compile(r'https?', re.I),
    'ipv4': re.compile(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])'),
    'uuid': re.compile(r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'),
    'private': re.compile(r'private', re.I),
    'seetacloud': re.compile(r'seetacloud', re.I),
    'trycloudflare': re.compile(r'trycloudflare|cloudflare', re.I),
    'key_path': re.compile(r'\.ssh|id_rsa|id_ed25519|aliyun_tower_deploy|authorized_keys|\.pem\b|USERPROFILE', re.I),
    'abs_path': re.compile(r'/root/|/nvme4/|/home/|[A-Za-z]:\\\\|autodl-tmp'),
    'host_port': re.compile(r'[A-Za-z0-9\]\-]:\d{2,5}\b'),
    'port_word': re.compile(r'"port"|\bport\b', re.I),
    'hostname': re.compile(r'\b[a-z0-9-]+\.(?:com|net|org|cn|io|dev|cloud|ai|xyz|top)\b', re.I),
    'conn_or_trial': re.compile(r'trial_id|"conn"|connection_id', re.I),
    'hex32': re.compile(r'(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])'),
}
ISO_TIME = re.compile(r'\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?')
privacy = []
scan_dirs = [DATA] + [(HERE / a).resolve() for a in sys.argv[sys.argv.index('--scan') + 1:] if not a.startswith('--')] if '--scan' in sys.argv else [DATA]
OUT = (HERE / sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else HERE / 'verify_recon.json'
scanned = []
for sd in scan_dirs:
    for f in sorted(sd.glob('*.json')):
        txt = f.read_text(encoding='utf-8')
        scanned.append(dict(file=str(f.relative_to(HERE)), sha256=hashlib.sha256(txt.encode('utf-8')).hexdigest()))
        for name, pat in PAT.items():
            t2 = ISO_TIME.sub('', txt) if name == 'host_port' else txt
            for mo in pat.finditer(t2):
                a, b = max(0, mo.start() - 40), min(len(t2), mo.end() + 40)
                privacy.append(dict(file=str(f.relative_to(HERE)), pattern=name, match=mo.group(0), context=t2[a:b].replace('\n', ' ')))
for p in privacy:
    bad(p['file'], f"privacy:{p['pattern']}", 'no match', p['match'], context=p['context'])

# ---------------------------------------------------------------- output
out = dict(scope='independent check of dashboard data; local simulation results, not official scores',
           ok=not mism, n_mismatches=len(mism), mismatches=mism[:500],
           n_raw_mujoco=len(raw), n_kept_mujoco=sum(len(v) for v in kept.values()), incomplete_mujoco_folders=incomplete,
           duplicates=dups, expected_numbers=expected, early_stop_rule15_vs_local=es_rule_vs_local,
           isaac_rows={f'{k[0]}|{LABEL.get(k[1], k[1])}': len(v) for k, v in iso.items()}, isaac_requested={f'{k[0]}|{LABEL.get(k[1], k[1])}': v for k, v in req.items()},
           spot_checks=spots, official_first_empty=first_empty, privacy_scanned=scanned, info=info[:300], n_info=len(info))
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(dict(ok=out['ok'], n_mismatches=len(mism), n_raw=len(raw), n_kept=out['n_kept_mujoco'], incomplete=len(incomplete),
                      dups=len(dups), isaac_rows=out['isaac_rows'], isaac_requested=out['isaac_requested'], n_info=len(info)), ensure_ascii=False))
for e in expected:
    print('EXPECT', json.dumps(e, ensure_ascii=False))
for m in mism[:80]:
    print('MISMATCH', json.dumps(m, ensure_ascii=False, default=str)[:600])
for d in dups:
    print('DUP', json.dumps(d))
for s in spots:
    print('SPOT', json.dumps(s, ensure_ascii=False))
print('ES_RULE_VS_LOCAL', json.dumps(es_rule_vs_local))
print('OFFICIAL_FIRST_EMPTY', json.dumps(first_empty, ensure_ascii=False))
for i in info[:60]:
    print('INFO', json.dumps(i, ensure_ascii=False, default=str)[:400])
print('VERIFY_DONE')
