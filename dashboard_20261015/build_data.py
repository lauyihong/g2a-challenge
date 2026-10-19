#!/usr/bin/env python3
"""Dashboard data builder (2026-10-15). CPU only, read-only over the result folders.

Writes, next to this file:
  data/models.json, data/runs.json, data/official.json, data/meta.json   (contract: SCHEMA.md)
  reconcile.json                                                          (checks against the existing aggregates)
Nothing else is written; data/videos.json belongs to make_media and is not touched. make_media's
data/sprites_manifest.json is read (if present) only to fill run.sprite; row.video stays false for the merge step.

These are LOCAL simulation results (calibrated MuJoCo env and the Isaac replica), not official scores.

Sources (relative to the training root /nvme4/tower-challenge-training):
  evaluation/pi05_v3_20261014/closed_loop{,_full}/<tag>/calibrated/s<seed>/<scene>/   round-3 rollouts
  evaluation/pi05_v2_20261013/closed_loop/<tag>/calibrated/<scene>/                   2026-10-13, seed 42
  evaluation/pi05_v2_20261013/closed_loop_round2/<tag>/calibrated/s<seed>/<scene>/    Y, Z
  evaluation/pi05_v2_20261013/closed_loop_seeds/<tag>/c<chunk>/s<seed>/<scene>/       A seeds 43-46, chunk 8
  evaluation/dashboard_20261015/replica_cache/task3_*        small json copies (summary/events/config of finished
                                                             episodes, manifest/aggregate/task3_analysis of batches)
                                                             of the Isaac replica, filled by a separate rsync whose
                                                             host is deliberately not written in this file
  evaluation/analysis_20261014/official_a_run.json           official A traffic analysis
The frozen MuJoCo env is excluded. Per-episode MuJoCo logic is copied from pi05_v3_20261014/full_summary.py and
round3_summary.py (not imported: both write files on import).
"""
import re
import sys
import json
import hashlib
import pathlib
import datetime
import collections
import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
EV = B / 'evaluation'
V3 = EV / 'pi05_v3_20261014'
V2 = EV / 'pi05_v2_20261013'
HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / 'data'
CACHE = HERE / 'replica_cache'
OFFICIAL = EV / 'analysis_20261014' / 'official_a_run.json'
LOCAL_FULL_SUMMARY = HERE / 'ref_local' / 'full_summary.json'   # copy of the workstation's pi05_v3_20261014/results/
OPEN = 0.06            # m; pi05_v3_phase.OPEN (checked below against the file, not imported)
THRESHOLDS = (5, 10, 12, 15)
WARN = []

# ----------------------------------------------------------------------------------------------- identifiers


def sha10(s):
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def run_id(env, protocol, tag, chunk):
    return 'r' + sha10(f'{env}|{protocol}|{tag}|c{chunk}')


def model_id(tag, chunk):
    return 'm_' + sha10(f'{tag}|c{chunk}')


def rel(p):
    return pathlib.Path(p).relative_to(B).as_posix()


def utc(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_open():
    m = re.search(r'^OPEN\s*=\s*([0-9.]+)', (B / 'pi05_v3_phase.py').read_text(), re.M)
    if not m or float(m.group(1)) != OPEN:
        raise SystemExit(f'OPEN in pi05_v3_phase.py is {m and m.group(1)}, expected {OPEN}')


# ----------------------------------------------------------------------------------------------- MuJoCo episodes


def mujoco_episode(folder):
    """One calibrated MuJoCo rollout -> (protocol, tag-independent row) or None (other env / incomplete)."""
    s = json.loads((folder / 'summary.json').read_text())
    if s.get('environment') != 'calibrated':
        return None
    cfg = json.loads((folder / 'config.json').read_text()) if (folder / 'config.json').exists() else {}
    seed = s.get('base_seed', cfg.get('base_seed'))
    chunk = int(s.get('chunk', cfg.get('chunk', 16)))
    ev = json.loads((folder / 'events.json').read_text())
    tr = np.load(folder / 'trajectory.npz')
    acts, b = tr['actions'], tr['block_poses']
    fin = ev[-1]
    xy = np.array(fin['block_xy_error_m']) * 1000
    z_up = bool((np.array(fin['block_z_error_m']) < .010).all() and (np.array(fin['upright_z']) > .94).all())
    opens = [i for i in range(1, len(acts)) if acts[i - 1, 15] < OPEN <= acts[i, 15]]
    closes = [i for i in range(1, len(acts)) if acts[i - 1, 15] >= OPEN > acts[i, 15]]
    others = np.linalg.norm(b[:, :6, :2] - b[0, :6, :2], axis=2).max(0) * 1000
    seconds = float(s['seconds'])
    recomputed = {str(t): z_up and bool((xy < t).all()) for t in THRESHOLDS}
    if s.get('full_run') and seconds >= 209.9:
        protocol = 'full_210'
        ok = dict(recomputed)
        first = s.get('first_success_s')
        lost = first is not None and not s['success_at_end']
        car = int(sum(c > opens[1] for c in closes)) if len(opens) >= 2 else None
    elif s.get('full_run'):
        WARN.append(f'full run stopped before 210 s, skipped: {rel(folder)} ({seconds} s)')
        return None
    else:
        protocol = 'early_stop'
        ok = dict(recomputed)
        ok['15'] = bool(s['task_success'])        # stored local success (rule held 1 s, no finger contact)
        # an early-stop rollout ends at the step its first local success is declared
        first = s.get('first_success_s', seconds if s['task_success'] else None)
        lost = None
        car = None
    row = dict(k=None, seed=int(seed), scene=str(s['scene']), seconds=seconds, ok=ok,
               xy_mm=xy.round(1).tolist(), first_success_s=first, lost=lost, closes_after_r2=car,
               releases_s=[round(i / 10, 1) for i in opens], other_moved=int((others > 10).sum()), video=False,
               t_utc=utc((folder / 'summary.json').stat().st_mtime),     # when the episode finished (summary written)
               _chunk=chunk, _task_success=bool(s['task_success']), _success_at_end=s.get('success_at_end'),
               _recomputed15=recomputed['15'], _after2=int(sum(c > opens[1] for c in closes)) if len(opens) >= 2 else 0,
               _src=folder)
    return protocol, row


def mujoco_folders():
    """(tag, source dir, episode folder, fallback protocol) in priority order: round 3 before 2026-10-13 copies."""
    out = []
    for top, proto in (('closed_loop_full', 'full_210'), ('closed_loop', 'early_stop')):
        for f in sorted((V3 / top).glob('*/calibrated/s*/*')):
            out.append((f.parts[-4], f.parent.parent, f, proto))
    for f in sorted((V2 / 'closed_loop_seeds').glob('*/c*/s*/*')):
        out.append((f.parts[-4], f.parent.parent, f, 'early_stop'))
    for f in sorted((V2 / 'closed_loop_round2').glob('*/calibrated/s*/*')):
        out.append((f.parts[-4], f.parent.parent, f, 'early_stop'))
    for f in sorted((V2 / 'closed_loop').glob('*/calibrated/*')):
        out.append((f.parts[-3], f.parent, f, 'early_stop'))
    return [x for x in out if x[2].is_dir()]


# ----------------------------------------------------------------------------------------------- Isaac replica

REPLICA_POLICY = {
    'pi05v2_A_long_s42_20261013.final': 'pi05v2_A_long_s42_20261013__final',
    'task32-pi05-G15000events-hold100-v1': 'pi05v3_G_events_s42_20261014__final__hold100',
    'task32-pi05-G15000events-v1': 'pi05v3_G_events_s42_20261014__final',
}
EPISODE_DIR = re.compile(r'^(?P<batch>task3_.+?)__.*?(?P<scene>\d{6})_s(?P<seed>\d+)__attempt(?P<att>\d+)$')


def isaac_env(*hints):
    for h in hints:
        m = re.search(r'v00([56])', str(h or ''))
        if m:
            return f'isaac_v00{m.group(1)}'
    return None


def replica():
    """Rows and requested episodes of the replica batches in replica_cache."""
    batches = {p.name: p for p in sorted(CACHE.glob('task3_*')) if p.is_dir() and '__' not in p.name and (p / 'manifest.json').exists()}
    requested = collections.defaultdict(set)      # (env, tag) -> {(seed, scene)}
    req_src = collections.defaultdict(set)
    batch_env = {}
    for name, p in batches.items():
        m = json.loads((p / 'manifest.json').read_text())
        st = m.get('settings', {})
        env = isaac_env(st.get('config'), m.get('config'), name)
        batch_env[name] = env
        for e in m.get('episodes', []):
            pol = e.get('policy_id', st.get('expected_policy_id'))
            tag = REPLICA_POLICY.get(pol)
            if tag is None or env is None:
                WARN.append(f'replica: unmapped policy or env in {name} manifest: {pol} / {env}')
                continue
            scene = re.sub(r'\.json$', '', pathlib.PurePosixPath(str(e['scene'])).name)
            requested[(env, tag)].add((int(e['seed']), scene))
            req_src[(env, tag)].add(name)
    best = {}   # (env, tag, seed, scene) -> (attempt, row, batch)
    unfinished = []
    for p in sorted(CACHE.glob('task3_*__*')):
        mm = EPISODE_DIR.match(p.name)
        if not mm or mm.group('batch') not in batches or not (p / 'summary.json').exists():
            continue
        s = json.loads((p / 'summary.json').read_text())
        cfg = json.loads((p / 'config.json').read_text()) if (p / 'config.json').exists() else {}
        env = isaac_env((cfg.get('config') or {}).get('version') if isinstance(cfg.get('config'), dict) else None,
                        batch_env.get(mm.group('batch')))
        tag = REPLICA_POLICY.get(cfg.get('policy_id'))
        if tag is None or env is None:
            WARN.append(f'replica: unmapped episode {p.name}: {cfg.get("policy_id")} / {env}')
            continue
        if not (s.get('completed') and float(s.get('sim_seconds') or 0) >= 209.9):
            unfinished.append(p.name)
            continue
        fs, met = s['final_status'], s.get('metrics', {})
        sb = fs.get('success_by_xy_mm', {})
        each = met.get('gripper_closes_after_second_release_each_arm')
        car = each[1] if isinstance(each, list) and len(each) > 1 else met.get('gripper_closes_after_second_release')
        if isinstance(each, list) and len(each) > 1 and met.get('gripper_closes_after_second_release') not in (None, each[1]):
            WARN.append(f'replica {p.name}: scalar close count is not the back-arm (index 1) value')
        if (p / 'events.json').exists():
            evs = json.loads((p / 'events.json').read_text())
            releases = [round(e['step'] / 10, 1) for e in evs if e.get('type') == 'gripper_release_command' and e.get('arm') == 1]
        else:
            releases = None
        xy = fs.get('xy_error_mm')
        row = dict(k=None, seed=int(mm.group('seed')), scene=mm.group('scene'), seconds=float(s['sim_seconds']),
                   ok={'5': sb.get('5'), '10': sb.get('10'), '12': None, '15': sb.get('15')},
                   xy_mm=[round(float(x), 1) for x in xy] if xy else None, first_success_s=None, lost=None,
                   closes_after_r2=None if car is None else int(car), releases_s=releases, other_moved=None, video=False,
                   t_utc=utc((p / 'summary.json').stat().st_mtime),          # rsync -a keeps the replica's own mtime
                   _folder=p.name, _batch=mm.group('batch'))
        key = (env, tag, row['seed'], row['scene'])
        att = int(mm.group('att'))
        if key not in best or att > best[key][0]:
            best[key] = (att, row, mm.group('batch'))
    runs = collections.defaultdict(dict)
    srcs = collections.defaultdict(set)
    for (env, tag, seed, scene), (_, row, batch) in best.items():
        runs[(env, tag)][(seed, scene)] = row
        srcs[(env, tag)].add(batch)
    for k in requested:
        runs.setdefault(k, {})
    return runs, requested, srcs, req_src, unfinished, batches


# ----------------------------------------------------------------------------------------------- model registry

FAMILY = {  # run name -> (family label, group, order, one-line Chinese description of the recipe)
    'pi05v2_A_long_s42_20261013': ('A', 'current', 10, 'v2 长训练 A（训练种子 42），官网已提交的同一配方'),
    'pi05v3_G_events_s42_20261014': ('G42', 'current', 20, 'G：A 的配方 + 夹爪开合事件计数器输入（距上次事件步数、已松手次数），训练种子 42'),
    'pi05v3_G_events_s43_20261014': ('G43', 'current', 30, 'G 配方换训练种子 43'),
    'pi05v3_Gpad_events_s42_20261014': ('G-pad42', 'current', 40, 'G-pad：G 配方 + 每条示范末尾补 250 帧“原地保持”，训练种子 42'),
    'pi05v3_Gpad_events_s43_20261014': ('G-pad43', 'current', 45, 'G-pad 配方换训练种子 43'),
    'pi05v3_S43_long_s43_20261014': ('S43', 'current', 50, 'S43：A 的配方换训练种子 43（种子对照）'),
    'pi05v3_L_inactive0_s42_20261014': ('L', 'current', 60, 'L：不活动维度置零的变体，训练种子 42'),
    'pi05_full_s42_20261012': ('10-12 首版', 'history', 100, '2026-10-12 首个 pi0.5 全量微调（约 2000 步）历史基线'),
    'pi05v2_B_robust_s42_20261013': ('B', 'history', 110, 'v2 B：状态鲁棒（削弱状态依赖）'),
    'pi05v2_C_nostate_s42_20261013': ('C', 'history', 120, 'v2 C：完全去掉状态输入'),
    'pi05v2_D_grasp_s42_20261013': ('D', 'history', 130, 'v2 D：抓取阶段加权'),
    'pi05v2_E_optim_s42_20261013': ('E', 'history', 140, 'v2 E：换优化器配置（学习率、EMA、batch）'),
    'pi05v2_Y_cont_b32_s42_20261013': ('Y', 'history', 150, 'v2 Y：在 A 基础上续训，batch 32'),
    'pi05v2_Z_cont_b16_ema_s42_20261013': ('Z', 'history', 160, 'v2 Z：在 A 基础上续训，batch 16 + EMA'),
}
WRAPPER_NOTE = {
    'none': '',
    'hold100': '；推理侧“完成后保持”规则：已松手 2 次且距上次开合事件满 100 步后保持最后命令',
    'mean8': '；推理时每次取 8 个采样的逐元素均值',
    'medoid8': '；推理时每次取 8 个采样中最接近均值的一个',
    'reject8': '；松手前后臂仍在运动时改用 8 个采样中第一个可接受的',
}
WRAPPER_ORDER = {'none': 0, 'hold100': 2, 'mean8': 3, 'medoid8': 4, 'reject8': 5}


def lookup_step(base, ckpt):
    for d in (V3 / 'offline', V2 / 'offline'):
        f = d / f'{base}__{ckpt}.json'
        if f.exists():
            return int(json.loads(f.read_text())['step'])
    for d in (B / 'comparison' / 'runs' / base, B / 'runs' / base):
        f = d / f'{ckpt}_metrics.json'
        if f.exists():
            return int(json.loads(f.read_text())['step'])
    return None


def model_entry(tag, chunk):
    parts = tag.split('__')
    base, ckpt = parts[0], parts[1] if len(parts) > 1 else 'final'
    wrapper = parts[2] if len(parts) > 2 else 'none'
    if base not in FAMILY:
        WARN.append(f'model registry: unknown run {base}')
    fam, group, order, note = FAMILY.get(base, (base, 'history', 900, base))
    if wrapper not in WRAPPER_NOTE:
        WARN.append(f'model registry: unknown wrapper {wrapper} in {tag}')
    step = lookup_step(base, ckpt)
    label = fam + (' best' if ckpt == 'best' else '')
    label += '+hold' if wrapper == 'hold100' else ('' if wrapper == 'none' else f' {wrapper}')
    note += f'，{ckpt}（第 {step} 步）' if step else f'，{ckpt}'
    note += WRAPPER_NOTE.get(wrapper, f'；推理侧变体 {wrapper}')
    if chunk != 16:
        label += f' chunk{chunk}'
        note += f'；每次只执行 {chunk} 步（chunk {chunk}）'
        group = 'history'
    return dict(id=model_id(tag, chunk), tag=tag, label=label, family=fam, checkpoint=ckpt, step=step, wrapper=wrapper,
                chunk=chunk, group=group, order=order + (1 if ckpt == 'best' else 0) + WRAPPER_ORDER.get(wrapper, 7) + (8 if chunk != 16 else 0),
                note=note)


RULES = {
    ('mujoco_cal', 'full_210'): '本地校准 MuJoCo，跑满 210 s、按结束时状态判定：两块目标积木 XY 误差均严格小于阈值、Z 误差 < 10 mm、'
                                'upright_z > 0.94（本地代理，非官方成绩）',
    ('mujoco_cal', 'early_stop'): '本地校准 MuJoCo，15 mm 本地规则首次连续 1 s 成立即结束；15 mm 取存储的本地成功，5/10/12 mm 用结束时'
                                  '未取整误差严格小于阈值并检查 Z/直立重算（本地代理，非官方成绩）',
    ('isaac_v005', 'full_210'): 'Isaac 复刻（物理配置 v005），跑满 210 s、按结束时 success_by_xy_mm 判定 5/10/15 mm（无 12 mm）；松手/闭爪按后臂'
                                ' 50/70 mm 滞回事件统计；非目标积木是固定基座，扰动指标不可用（本地复刻，非官方成绩）',
    ('isaac_v006', 'full_210'): 'Isaac 复刻（物理配置 v006），跑满 210 s、按结束时 success_by_xy_mm 判定 5/10/15 mm（无 12 mm）；松手/闭爪按后臂'
                                ' 50/70 mm 滞回事件统计；非目标积木是固定基座，扰动指标不可用（本地复刻，非官方成绩）',
}

# ----------------------------------------------------------------------------------------------- reconciliation

CHECKS = []


def check(item, expected, got):
    match = expected == got
    CHECKS.append(dict(item=item, expected=json.dumps(expected, ensure_ascii=False), got=json.dumps(got, ensure_ascii=False), match=match))
    if not match:
        print('MISMATCH', item, 'expected', expected, 'got', got, flush=True)
    return match


def k_of(rows, t, pred=None):
    return sum(1 for r in rows if r['ok'].get(str(t)) and (pred is None or pred(r)))


def reconcile(runs_by_key, dups):
    def rows(env, proto, tag, chunk=16, seeds=None):
        run = runs_by_key.get((env, proto, tag, chunk))
        if run is None:
            return None
        return [r for r in run['rows'] if seeds is None or r['seed'] in seeds]

    S42 = {0, 42, 43, 44, 45, 46}
    S91 = S42 | set(range(47, 54))
    A, G42, G43 = 'pi05v2_A_long_s42_20261013', 'pi05v3_G_events_s42_20261014', 'pi05v3_G_events_s43_20261014'
    GP42, GP43 = 'pi05v3_Gpad_events_s42_20261014', 'pi05v3_Gpad_events_s43_20261014'
    # 1. task-given numbers
    full15 = {'A': f'{A}__final', 'A+hold': f'{A}__final__hold100', 'G42': f'{G42}__final', 'G42+hold': f'{G42}__final__hold100',
              'G43': f'{G43}__final', 'G43+hold': f'{G43}__final__hold100', 'G-pad42': f'{GP42}__final', 'G-pad43': f'{GP43}__final'}
    exp15 = {'A': 4, 'A+hold': 4, 'G42': 7, 'G42+hold': 19, 'G43': 0, 'G43+hold': 8, 'G-pad42': 6, 'G-pad43': 0}
    for lab, tag in full15.items():
        rs = rows('mujoco_cal', 'full_210', tag, seeds=S42) or []
        check(f'full_210 15mm {lab} (seeds 0,42-46)', dict(k=exp15[lab], n=42), dict(k=k_of(rs, 15), n=len(rs)))
    for lab, exp in (('A', 5), ('G42', 30), ('G43', 10)):
        rs = rows('mujoco_cal', 'full_210', full15[lab]) or []
        check(f'full_210 success_at_some_point {lab}', exp, sum(r['first_success_s'] is not None for r in rs))
    rs = rows('mujoco_cal', 'full_210', full15['G42']) or []
    check('full_210 succeeded_then_lost G42', 23, sum(bool(r['lost']) for r in rs))
    for lab, tag, exp in (('G42 final', f'{G42}__final', 50), ('G43 final', f'{G43}__final', 33), ('A final', f'{A}__final', 7),
                          ('S43 final', 'pi05v3_S43_long_s43_20261014__final', 0), ('L final', 'pi05v3_L_inactive0_s42_20261014__final', 0)):
        rs = rows('mujoco_cal', 'early_stop', tag, seeds=S91) or []
        check(f'early_stop 15mm {lab} (seeds 0,42-53)', dict(k=exp, n=91), dict(k=k_of(rs, 15), n=len(rs)))
    for lab, w, exp in (('A mean8', 'mean8', 5), ('A medoid8', 'medoid8', 2), ('A reject8', 'reject8', 5)):
        rs = rows('mujoco_cal', 'early_stop', f'{A}__final__{w}', seeds=S42) or []
        check(f'early_stop 15mm {lab} (seeds 0,42-46)', dict(k=exp, n=42), dict(k=k_of(rs, 15), n=len(rs)))

    # 2. full_summary.json (server copy, and the workstation copy where present)
    for name, path in (('server', V3 / 'full_summary.json'), ('local', LOCAL_FULL_SUMMARY)):
        if not path.exists():
            WARN.append(f'full_summary {name} copy missing: {path.name}')
            continue
        fsum = json.loads(path.read_text())
        for tag, agg in fsum.items():
            rs = rows('mujoco_cal', 'full_210', tag)
            if rs is None:
                check(f'full_summary[{name}] {tag} present', True, False)
                continue
            car = [r['closes_after_r2'] for r in rs if r['closes_after_r2'] is not None]
            got = dict(rollouts=len(rs), all_ran_210s=all(r['seconds'] >= 209.9 for r in rs),
                       success_at_some_point_local=sum(r['first_success_s'] is not None for r in rs),
                       success_at_end_local=sum(bool(r['_success_at_end']) for r in rs),
                       success_at_end_by_threshold={str(t): k_of(rs, t) for t in (10, 12, 15)},
                       succeeded_then_lost=sum(bool(r['lost']) for r in rs),
                       seed0_success_at_end_15mm=k_of(rs, 15, lambda r: r['seed'] == 0),
                       closes_after_second_release_mean=round(float(np.mean(car)), 2) if car else None,
                       rollouts_with_other_blocks_moved=sum(r['other_moved'] > 0 for r in rs))
            check(f'full_summary[{name}] {tag} aggregates', {k: agg[k] for k in got}, got)
            mine = {(r['seed'], r['scene']): r for r in rs}
            bad = []
            for x in agg['rows']:
                r = mine.get((x['seed'], x['scene']))
                if r is None or (r['xy_mm'], r['first_success_s'], r['closes_after_r2'], r['other_moved'], r['ok']['15'], r['_success_at_end']) != \
                        (x['xy'], x['first_success_s'], x['closes_after_second_release'], x['other_blocks_moved'], x['end']['15'], x['end_local']):
                    bad.append(f"s{x['seed']}_{x['scene']}")
            check(f'full_summary[{name}] {tag} per-row identical', [], bad)

    # 3. round3_summary.json (early stop)
    r3 = json.loads((V3 / 'round3_summary.json').read_text())
    for tag, m in r3['models'].items():
        rs = rows('mujoco_cal', 'early_stop', tag)
        if rs is None:
            check(f'round3 {tag} present', True, False)
            continue
        a = m['all']
        got = dict(rollouts=len(rs), seeds_present=sorted({r['seed'] for r in rs}),
                   **{f'{t}mm': k_of(rs, t) for t in (5, 10, 15)}, local_success=sum(r['_task_success'] for r in rs),
                   success15_by_seed={str(s): k_of(rs, 15, lambda r, s=s: r['seed'] == s) for s in sorted({r['seed'] for r in rs})},
                   seed0_15mm=k_of(rs, 15, lambda r: r['seed'] == 0) if m['seed0'] else None,
                   seeds42_46_15mm=k_of(rs, 15, lambda r: 42 <= r['seed'] <= 46) if m['seeds42_46'] else None,
                   closes_after_second_release_mean=round(float(np.mean([r['_after2'] for r in rs])), 2),
                   rollouts_with_other_blocks_moved=sum(r['other_moved'] > 0 for r in rs))
        exp = dict(rollouts=a['rollouts'], seeds_present=m['seeds_present'], **{f'{t}mm': a[f'{t}mm']['task_success'] for t in (5, 10, 15)},
                   local_success=a['local_success'], success15_by_seed=m['success15_by_seed'],
                   seed0_15mm=m['seed0']['15mm']['task_success'] if m['seed0'] else None,
                   seeds42_46_15mm=m['seeds42_46']['15mm']['task_success'] if m['seeds42_46'] else None,
                   closes_after_second_release_mean=a['closes_after_second_release_mean'],
                   rollouts_with_other_blocks_moved=a['rollouts_with_other_blocks_moved'])
        check(f'round3_summary {tag} (early_stop)', exp, got)

    # 4. v2 aggregates (early stop, local 15 mm rule = stored success)
    ss = json.loads((V2 / 'seed_study.json').read_text())
    for grp, (tag, chunk) in (('best_chunk16', (f'{A}__best', 16)), ('final_chunk8', (f'{A}__final', 8)), ('final_chunk16', (f'{A}__final', 16))):
        g = ss['groups'][grp]
        rs = rows('mujoco_cal', 'early_stop', tag, chunk, seeds=set(g['seeds'])) or []
        check(f'seed_study {grp}', dict(rollouts=g['rollouts'], success=g['success'], by_seed=g['success_by_seed'], by_scene=g['success_by_scene']),
              dict(rollouts=len(rs), success=k_of(rs, 15), by_seed={str(s): k_of(rs, 15, lambda r, s=s: r['seed'] == s) for s in g['seeds']},
                   by_scene={sc: k_of(rs, 15, lambda r, sc=sc: r['scene'] == sc) for sc in g['success_by_scene']}))
        mine = {(r['seed'], r['scene']): r for r in rs}
        bad = [f"s{x['seed']}_{x['scene']}" for x in g['rows'] if (x['seed'], x['scene']) not in mine
               or mine[(x['seed'], x['scene'])]['ok']['15'] != x['success'] or mine[(x['seed'], x['scene'])]['xy_mm'] != x['final_xy_error_mm']
               or mine[(x['seed'], x['scene'])]['seconds'] != x['seconds']]
        check(f'seed_study {grp} per-row identical (success, final xy, seconds)', [], bad)
    r2 = json.loads((V2 / 'round2_summary.json').read_text())
    r2map = {'A long (final)': f'{A}__final', 'A long (best)': f'{A}__best', 'Y continue, batch 32 (best)': 'pi05v2_Y_cont_b32_s42_20261013__best',
             'Y continue, batch 32 (final)': 'pi05v2_Y_cont_b32_s42_20261013__final', 'Z continue, batch 16 + EMA (best)': 'pi05v2_Z_cont_b16_ema_s42_20261013__best'}
    for name, m in r2['models'].items():
        tag = r2map.get(name)
        if tag is None:
            WARN.append(f'round2_summary: unmapped model {name}')
            continue
        c = m['calibrated']
        seeds = {int(s) for s in c['success_by_seed']}
        rs = rows('mujoco_cal', 'early_stop', tag, 16, seeds=seeds) or []
        check(f'round2_summary {name}', dict(rollouts=c['rollouts'], success=c['success'], by_seed=c['success_by_seed'], by_scene=c['success_by_scene']),
              dict(rollouts=len(rs), success=k_of(rs, 15), by_seed={s: k_of(rs, 15, lambda r, s=s: r['seed'] == int(s)) for s in c['success_by_seed']},
                   by_scene={sc: k_of(rs, 15, lambda r, sc=sc: r['scene'] == sc) for sc in c['success_by_scene']}))
    sm = json.loads((V2 / 'summary.json').read_text())
    for m in sm['models']:
        rs = rows('mujoco_cal', 'early_stop', m['tag'], 16, seeds={42}) or []
        c = m['calibrated']
        check(f'v2 summary.json {m["tag"]} seed 42', dict(scenes=c['scenes'], task_success=c['task_success'],
                                                          per_scene={sc: v['success'] for sc, v in c['per_scene'].items()}),
              dict(scenes=len(rs), task_success=k_of(rs, 15), per_scene={sc: any(r['ok']['15'] for r in rs if r['scene'] == sc) for sc in c['per_scene']}))
    # rows present twice (round 3 and 2026-10-13 copies): the dropped copy must agree
    check('duplicate rollouts (kept round-3 copy) agree on 15mm success', [], [d for d in dups if not d['agree']])
    # stored early-stop success versus recomputed 15 mm rule
    inc = [f"{run['label']} s{r['seed']}_{r['scene']}" for run in runs_by_key.values() if run['env'] == 'mujoco_cal' and run['protocol'] == 'early_stop'
           for r in run['rows'] if r['_task_success'] != r['_recomputed15']]
    check('early_stop stored 15mm success equals recomputed 15mm rule', [], inc)
    mono = [f"{run['label']} s{r['seed']}_{r['scene']}" for run in runs_by_key.values() if run['env'] == 'mujoco_cal'
            for r in run['rows'] if any(r['ok'][str(t)] and not r['ok']['15'] for t in (5, 10, 12))]
    check('mujoco tighter threshold never succeeds where 15mm fails', [], mono)


def reconcile_replica(runs_by_key, batches):
    for name, p in batches.items():
        agg = json.loads((p / 'aggregate.json').read_text()) if (p / 'aggregate.json').exists() else None
        if agg is None:
            continue
        mine = {}
        for run in runs_by_key.values():
            if run['env'].startswith('isaac'):
                for r in run['rows']:
                    mine[r['_folder']] = (run, r)
        bad, n = [], 0
        for e in agg.get('episodes', []):
            folder = pathlib.PurePosixPath(str(e.get('folder', ''))).name
            s = e.get('summary') or {}
            if not s.get('completed'):
                continue
            n += 1
            got = mine.get(folder)
            exp_ok = s['final_status']['success_by_xy_mm']
            if got is None or any(got[1]['ok'][t] != exp_ok.get(t) for t in ('5', '10', '15')):
                bad.append(folder[-30:])
        check(f'replica {name} aggregate episodes match rows (5/10/15 mm)', dict(n=n, mismatched=[]), dict(n=n, mismatched=bad))
        if 'success_at_210s' in agg:
            own = [r for (run, r) in mine.values() if r['_batch'] == name]
            check(f'replica {name} success_at_210s and closes',
                  dict(completed=agg['completed_210s'], **{t: v['count'] for t, v in agg['success_at_210s'].items()},
                       closes=agg.get('gripper_closes_after_second_release')),
                  dict(completed=len(own), **{t: k_of(own, t) for t in agg['success_at_210s']},
                       closes=sum(r['closes_after_r2'] or 0 for r in own)))
    run = runs_by_key.get(('isaac_v005', 'full_210', 'pi05v2_A_long_s42_20261013__final', 16))
    check('replica task3_A_v005_s0: A final, seed 0, episodes', 7,
          sum(1 for r in (run['rows'] if run else []) if r['_batch'] == 'task3_A_v005_s0' and r['seed'] == 0))


# ----------------------------------------------------------------------------------------------- main

PRIVACY = [('ws://', r'ws://'), ('http', r'http'), ('IPv4', r'\b\d{1,3}(?:\.\d{1,3}){3}\b'),
           ('UUID', r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'), ('PRIVATE', r'(?i)private'),
           ('trycloudflare', r'(?i)trycloudflare'), ('seetacloud', r'(?i)seetacloud'), ('port-like', r':\d{4,5}'),
           ('abs path', r'/(?:root|nvme4|home)/'), ('key path', r'(?i)\.ssh|id_rsa|aliyun_tower')]


def public(row):
    return {k: v for k, v in row.items() if not k.startswith('_')}


_SPRITES = None


def sprite_for(rid, env, protocol, tag, chunk):
    """Sprite block from make_media's data/sprites_manifest.json (read only), when it lists this run; else null."""
    global _SPRITES
    if _SPRITES is None:
        try:
            _SPRITES = json.loads((DATA / 'sprites_manifest.json').read_text())
        except (OSError, ValueError):
            _SPRITES = {}
    s = _SPRITES.get(rid) if isinstance(_SPRITES, dict) else None
    if not s or s.get('tag', tag) != tag or s.get('protocol', protocol) != protocol or int(s.get('chunk', chunk)) != chunk:
        return None
    if not re.fullmatch(rf'sprites/{rid}\.jpg', str(s.get('file', ''))):
        WARN.append(f'sprite manifest entry for {rid} has an unexpected file name, ignored')
        return None
    return dict(file=s['file'], cell_w=s['cell_w'], cell_h=s['cell_h'], cols=s['cols'], rows=s['rows'])


def main():
    check_open()
    DATA.mkdir(exist_ok=True)
    src_mtime = collections.defaultdict(float)
    # MuJoCo
    groups = collections.OrderedDict()   # (env, protocol, tag, chunk) -> dict(rows={(seed,scene): row}, sources=set, requested=set)
    dups, incomplete = [], []
    for tag, src, folder, fallback in mujoco_folders():
        if not (folder / 'summary.json').exists():
            incomplete.append(rel(folder))
            cfg = json.loads((folder / 'config.json').read_text()) if (folder / 'config.json').exists() else {}
            if cfg.get('environment') == 'calibrated':
                key = ('mujoco_cal', fallback, tag, int(cfg.get('chunk', 16)))
                g = groups.setdefault(key, dict(rows={}, sources=set(), requested=set()))
                g['requested'].add((int(cfg.get('base_seed', -1)), folder.name))
            continue
        res = mujoco_episode(folder)
        if res is None:
            continue
        protocol, row = res
        key = ('mujoco_cal', protocol, tag, row['_chunk'])
        g = groups.setdefault(key, dict(rows={}, sources=set(), requested=set()))
        sk = (row['seed'], row['scene'])
        g['requested'].add(sk)
        if sk in g['rows']:
            kept = g['rows'][sk]
            dups.append(dict(run=f'{protocol}|{tag}|c{row["_chunk"]}', episode=f's{sk[0]}_{sk[1]}', kept=rel(kept['_src']), dropped=rel(folder),
                             agree=kept['ok']['15'] == row['ok']['15']))
            continue
        g['rows'][sk] = row
        g['sources'].add(rel(src))
        top = '/'.join(rel(src).split('/')[:3])
        src_mtime[top] = max(src_mtime[top], (folder / 'summary.json').stat().st_mtime)
    # Isaac replica
    rep_runs, rep_req, rep_src, rep_req_src, unfinished, batches = replica()
    for (env, tag), rows in rep_runs.items():
        key = (env, 'full_210', tag, 16)
        g = groups.setdefault(key, dict(rows={}, sources=set(), requested=set()))
        g['rows'].update(rows)
        g['requested'] |= rep_req.get((env, tag), set()) | set(rows)
        g['sources'] |= {rel(CACHE / b) for b in rep_src.get((env, tag), set()) | rep_req_src.get((env, tag), set())}
    for name, p in batches.items():
        for f in list(p.glob('*.json')) + list(CACHE.glob(f'{name}__*/summary.json')):
            src_mtime[rel(p)] = max(src_mtime[rel(p)], f.stat().st_mtime)
    # assemble
    models, runs, runs_by_key = {}, [], {}
    for (env, protocol, tag, chunk), g in groups.items():
        rows = [g['rows'][k] for k in sorted(g['rows'])]
        mid = model_id(tag, chunk)
        if mid not in models:
            models[mid] = model_entry(tag, chunk)
        rid = run_id(env, protocol, tag, chunk)
        for r in rows:
            r['k'] = f"{rid}_s{r['seed']}_{r['scene']}"
        thr = [t for t in THRESHOLDS if any(r['ok'][str(t)] is not None for r in rows)] if rows else ([5, 10, 15] if env.startswith('isaac') else list(THRESHOLDS))
        summary = {str(t): dict(k=sum(1 for r in rows if r['ok'][str(t)]), n=sum(1 for r in rows if r['ok'][str(t)] is not None)) for t in thr}
        times = sorted(r['t_utc'] for r in rows if r.get('t_utc'))
        run = dict(id=rid, model_id=mid, env=env, protocol=protocol, seeds=sorted({r['seed'] for r in rows}),
                   first_utc=times[0] if times else None, last_utc=times[-1] if times else None,
                   scenes=sorted({r['scene'] for r in rows}), n_requested=len(g['requested']), n_completed=len(rows),
                   thresholds=thr, rule=RULES[(env, protocol)], sources=sorted(g['sources']), sprite=sprite_for(rid, env, protocol, tag, chunk), rows=rows, summary=summary)
        runs.append(run)
        runs_by_key[(env, protocol, tag, chunk)] = dict(run, label=models[mid]['label'], tag=tag)
    env_order = {'mujoco_cal': 0, 'isaac_v005': 1, 'isaac_v006': 2}
    runs.sort(key=lambda r: (env_order[r['env']], r['protocol'] != 'full_210', models[r['model_id']]['order'], r['id']))
    model_list = sorted(models.values(), key=lambda m: (m['group'] != 'current', m['order'], m['tag'], m['chunk']))
    # official
    o = json.loads(OFFICIAL.read_text())
    off_eps = []
    for e in o['episodes']:
        if not e.get('ran_to_210s'):
            continue
        empty = [c['t_s'] for c in e.get('closes', []) if c.get('result') == 'EMPTY']
        off_eps.append(dict(i=len(off_eps) + 1, ran_to_210s=True, releases_s=[r['t_s'] for r in sorted(e.get('releases', []), key=lambda r: r['n'])],
                            closes_after_r2=e['closes_after_second_release'], empty_closes=e['empty_closes'],
                            first_empty_close_s=min(empty) if empty else None))
    n_interrupted = sum(1 for e in o['episodes'] if not e.get('ran_to_210s'))
    official = dict(scope='官网 Task3-2 模型 A（A final，第 15000 步）官方运行的事后分析：只列跑满 210 s 的条目；松手、闭爪时间来自官方观测'
                          '日志与代理机器人模型的估计，empty_closes = 第二次松手后闭爪且夹爪合到空（约 44 mm）的次数；不是官方成绩',
                    episodes=off_eps, interrupted=n_interrupted, episodes_logged=len(o['episodes']))
    check('official: episodes ran to 210 s', o['episodes_to_210s'], len(off_eps))
    check('official: interrupted count', len(o['interrupted']), n_interrupted)
    check('official: empty closes per episode (complete_empty_closes)', sorted(o['complete_empty_closes'].values()), sorted(e['empty_closes'] for e in off_eps))
    src_mtime[rel(OFFICIAL)] = OFFICIAL.stat().st_mtime
    # reconciliation
    reconcile(runs_by_key, dups)
    reconcile_replica(runs_by_key, batches)
    # write
    now = datetime.datetime.now(datetime.timezone.utc)
    by_env = collections.Counter()
    for r in runs:
        by_env[r['env']] += len(r['rows'])
    meta = dict(refresh_id=now.strftime('%Y%m%dT%H%MZ'), built_utc=now.strftime('%Y-%m-%dT%H:%M:%SZ'),
                scope='本地仿真结果（校准 MuJoCo 与 Isaac 复刻），不是官方成绩',
                counts=dict(models=len(model_list), runs=len(runs), episodes=sum(by_env.values()), episodes_by_env=dict(by_env),
                            runs_by_env_protocol=dict(collections.Counter(f"{r['env']}|{r['protocol']}" for r in runs)),
                            duplicate_rollouts_dropped=len(dups), mujoco_incomplete_folders=len(incomplete),
                            replica_unfinished_or_failed=len(unfinished), official_episodes_to_210s=len(off_eps),
                            checks=len(CHECKS), checks_failed=sum(not c['match'] for c in CHECKS)),
                sources={k: utc(v) for k, v in sorted(src_mtime.items())})
    outs = {'models.json': model_list, 'runs.json': [dict(r, rows=[public(x) for x in r['rows']]) for r in runs],
            'official.json': official, 'meta.json': meta}
    for name, obj in outs.items():
        (DATA / name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    # privacy scan of the four outputs
    hits = {}
    for name in outs:
        txt = (DATA / name).read_text(encoding='utf-8')
        for lab, pat in PRIVACY:
            found = re.findall(pat, txt)
            if found:
                hits[f'{name}:{lab}'] = sorted(set(found))[:5]
    rec = dict(checks=CHECKS, warnings=WARN, duplicates=dups, incomplete=incomplete, replica_unfinished=unfinished, privacy_hits=hits)
    (HERE / 'reconcile.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str) + '\n', encoding='utf-8')
    for w in WARN:
        print('WARN', w)
    print(f"models {len(model_list)} runs {len(runs)} episodes {dict(by_env)} dups {len(dups)} incomplete {len(incomplete)} "
          f"replica_unfinished {len(unfinished)}")
    print(f"checks {len(CHECKS)} failed {sum(not c['match'] for c in CHECKS)}")
    print('PRIVACY', 'clean' if not hits else hits)
    print('BUILD_DATA_DONE')
    return 0 if all(c['match'] for c in CHECKS) and not hits else 2


if __name__ == '__main__':
    sys.exit(main())
