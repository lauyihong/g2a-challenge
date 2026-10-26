"""Compare official Task4 results of RAX v3 with the local v3 dev predictions (t4-discussion-20261025).

Local numbers are replica proxies (v007t4 + t4_proxy_v0 / v0b), not official scores. Official results carry no case
label (scene seeds are withheld), so the comparison has two levels:
  1. count level: official successes out of 10 vs the distribution predicted from the per-case local rates
     (one episode per case, Poisson-binomial with Jeffreys rates (k+0.5)/(n+1));
  2. episode level: each official episode's metrics next to what the program itself logged for that episode in the
     endpoint obslog (its own push verification), with the local joint table of "program verified all pushes" vs proxy
     success as the reference.
Episodes are joined to obslog only by exact id match (official attempt id == obslog trial_id); otherwise both lists
are printed side by side and nothing is matched by guess.

usage: python -I compare_official_t4.py [--official 4-2=PATH] [--official 4-3=PATH] [--obslog 4-2=PATH] [--obslog 4-3=PATH]
                                        [--local DIR] [--out REPORT.md]
"""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ('nominal', 'lightweight', 'heavy', 'uneven', 'slippery', 'high_friction', 'shifted', 'irregular', 'lighting', 'combined')
VARIANTS = {'4-2': 'task4-2_full_tower_pushdown_2', '4-3': 'task4-3_full_tower_pushdown_3'}
DEV_TAGS = ('dev_v3', 'dev2_v3')  # dev_t4_v1 and the held-out dev_t4_v2, both 40 scenes per variant, v3 bundle


def load_local(d):
    out = {}
    for v, full in VARIANTS.items():
        rows = []
        for tag in DEV_TAGS:
            resc = json.loads((d / f'rescore_{tag}.json').read_text())[f'{tag}/{full}']['rows']
            summ = {r['episode']: r for r in json.loads((d / f'summary_{tag}_task{v}.json').read_text())}
            for r in resc:
                s = summ[r['episode']]
                why = (s.get('program_result') or {}).get('why')
                rows.append(dict(tag=tag, episode=r['episode'], case=r['case'], v0=r['v0'], v0b=r['v0b'],
                                 verified_all=why == 'all pushes verified', why=why, completion_s=s.get('completion_s'),
                                 block_progress=s.get('block_progress'), funnel=s['funnel'].split(':')[0]))
        nom = json.loads((d / f'summary_e1025_rax3_task{v}.json').read_text())
        out[v] = dict(rows=rows, nominal_e1025=nom)
    return out


def poisson_binomial(ps):
    pmf = [1.0]
    for p in ps:
        nxt = [0.0] * (len(pmf) + 1)
        for k, q in enumerate(pmf):
            nxt[k] += q * (1 - p)
            nxt[k + 1] += q * p
        pmf = nxt
    return pmf


def interval(pmf, mass=0.9):
    lo_tail = (1 - mass) / 2
    cdf, lo, hi = 0.0, None, None
    for k, q in enumerate(pmf):
        cdf += q
        if lo is None and cdf >= lo_tail:
            lo = k
        if hi is None and cdf >= 1 - lo_tail:
            hi = k
    return lo, hi


def predict(rows, reading):
    per = {}
    for c in CASES:
        rr = [r for r in rows if r['case'] == c]
        per[c] = (sum(r[reading] for r in rr), len(rr))
    raw = [k / n for k, n in per.values()]
    jeff = [(k + 0.5) / (n + 1) for k, n in per.values()]
    pmf = poisson_binomial(jeff)
    return dict(per_case=per, expected_raw=sum(raw), expected_jeffreys=sum(jeff), pmf=pmf, interval90=interval(pmf))


def parse_obslog(path):
    """Episodes reconstructed from the event stream: a reset starts one; infer/result/error rows attach to the current
    episode of that connection; the connection's closed summary (program result) attaches to its last episode."""
    eps, cur, probes = [], {}, 0
    for line in Path(path).read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        conn, ty = d.get('conn'), d.get('type')
        if ty == 'reset':
            cur[conn] = dict(conn=conn, trial_id=d.get('trial_id'), seed=d.get('seed'), t0=d['t'], t1=d['t'], infers=0,
                             results=0, kinds=Counter(), errors=[], variants=set(), max_step=None, executed=None, closed=None)
            eps.append(cur[conn])
            continue
        e = cur.get(conn)
        if ty == 'closed':
            if e is None:
                probes += not d.get('requests')
                continue
            e['closed'] = d
            cur.pop(conn)
            continue
        if e is None:
            continue
        e['t1'] = d['t']
        if ty == 'infer':
            e['infers'] += 1
            e['variants'].add(d.get('task_variant'))
            e['max_step'] = max(e['max_step'] or 0, d.get('step_index') or 0)
        elif ty == 'result':
            e['results'] += 1
            e['kinds'][d.get('kind')] += 1
            e['executed'] = d.get('executed')
        elif ty == 'error':
            e['errors'].append(d.get('code'))
    return eps, probes


def official_episodes(path):
    r = json.loads(Path(path).read_text())
    res = r.get('result', r)
    return r, res, res.get('episode_metrics') or {}


def fmt_ops(ops):
    return ', '.join(f'{k}={v}' for k, v in (ops or {}).items())


def report(args):
    local = load_local(Path(args.local))
    L = ['# Task4 RAX v3: official vs local prediction', '',
         'Local numbers: v007t4 replica proxy (t4_proxy_v0 strict / v0b support-based), v3 bundle, dev_t4_v1 + dev_t4_v2 '
         'pooled (8 scenes per case). Not official scores.', '']
    for v in VARIANTS:
        rows = local[v]['rows']
        L += [f'## Task{v}', '']
        pv = {rd: predict(rows, rd) for rd in ('v0', 'v0b', 'verified_all')}
        L += ['### Local per-case rates (k/8) and prediction for 10 official episodes (one per case)', '',
              '| reading | ' + ' | '.join(CASES) + ' | expected (raw) | 90 % interval |', '|' + '---|' * (len(CASES) + 3)]
        for rd, p in pv.items():
            L.append(f'| {rd} | ' + ' | '.join(f'{k}/{n}' for k, n in p['per_case'].values()) +
                     f" | {p['expected_raw']:.2f} | {p['interval90'][0]}–{p['interval90'][1]} |")
        tab = Counter((r['verified_all'], r['v0'], r['v0b']) for r in rows)
        L += ['', 'Local joint table, program verification vs proxy (80 episodes):', '',
              '| program says | v0 ✓ v0b ✓ | v0 ✗ v0b ✓ | v0 ✗ v0b ✗ |', '|---|---|---|---|']
        for va in (True, False):
            L.append(f"| {'all pushes verified' if va else 'some push unverified'} | {tab[(va, True, True)]} | "
                     f"{tab[(va, False, True)]} | {tab[(va, False, False)]} |")
        cs = [r['completion_s'] for r in rows if r['completion_s']] + \
             [r['completion_s'] for r in local[v]['nominal_e1025'] if r.get('completion_s')]
        L += ['', f"Local completion time of successes: median {statistics.median(cs):.1f} s, range {min(cs):.1f}–{max(cs):.1f} s "
              f"(n={len(cs)}). Local funnels: {dict(Counter(r['funnel'] for r in rows))}.", '']

        eps, probes = parse_obslog(args.obslog[v]) if v in args.obslog else ([], 0)
        if v in args.official:
            top, res, em = official_episodes(args.official[v])
            cov = res.get('coverage') or top.get('coverage') or {}
            succ = cov.get('successes', sum(bool(m.get('success')) for m in em.values()))
            n = cov.get('resolved_episodes', len(em))
            L += ['### Official', '',
                  f"model `{res.get('model_name')}`, track `{res.get('track_id')}` {res.get('track_version')}, action_dt_s "
                  f"{res.get('action_dt_s')}, status {res.get('status')}, metric_protocol {res.get('metric_protocol')}, "
                  f"evaluated_at {res.get('evaluated_at')}.", '',
                  f"**Successes {succ}/{n}** (planned {cov.get('planned_episodes')}). Metrics: " +
                  ', '.join(f'{k}={v_}' for k, v_ in (res.get('metrics') or {}).items()), '']
            if n == 10:
                L.append('Count-level check (Jeffreys Poisson-binomial over the 10 cases):')
                L.append('')
                for rd in ('v0', 'v0b', 'verified_all'):
                    pmf = pv[rd]['pmf']
                    L.append(f'- {rd}: P(X ≤ {succ}) = {sum(pmf[:succ + 1]):.3f}, P(X ≥ {succ}) = {sum(pmf[succ:]):.3f}, '
                             f'expected {pv[rd]["expected_jeffreys"]:.2f}, 90 % {pv[rd]["interval90"][0]}–{pv[rd]["interval90"][1]}')
                L.append('')
            by_trial = {str(e['trial_id']): e for e in eps if e['trial_id'] is not None}
            L += ['| official episode | success | progress | collapsed | completion s | operations | obslog match | '
                  'program result |', '|---|---|---|---|---|---|---|---|']
            matched = set()
            for eid, m in sorted(em.items(), key=lambda kv: (not kv[1].get('success'), kv[0])):
                e = by_trial.get(eid)
                if e:
                    matched.add(eid)
                pr = ((e or {}).get('closed') or {}).get('program_result') if e else None
                L.append(f"| {eid[:8]} | {m.get('success')} | {m.get('progress_numerator')}/{m.get('progress_denominator')} | "
                         f"{m.get('collapsed')} | {m.get('completion_sim_time_s') and round(m['completion_sim_time_s'], 1)} | "
                         f"{fmt_ops(m.get('operations'))} | {'yes' if e else '—'} | {pr.get('why') if pr else '—'} |")
            L += ['', f'{len(matched)}/{len(em)} official episodes matched to obslog by id.', '']
        L += ['### Endpoint obslog', '', f'{len(eps)} episodes (resets), {probes} probe-only connections.', '']
        if eps:
            L += ['| # | start (UTC) | dur s | trial_id | infers | kinds | errors | executed | variants | program result |',
                  '|---|---|---|---|---|---|---|---|---|---|']
            import time
            for i, e in enumerate(eps, 1):
                pr = (e['closed'] or {}).get('program_result')
                L.append(f"| {i} | {time.strftime('%m-%d %H:%M:%S', time.gmtime(e['t0']))} | {e['t1'] - e['t0']:.0f} | "
                         f"{str(e['trial_id'])[:8]} | {e['infers']} | {dict(e['kinds'])} | {e['errors'] or ''} | {e['executed']} | "
                         f"{','.join(sorted(map(str, e['variants'])))} | {pr.get('why') if pr else ('open' if e['closed'] is None else '—')} |")
            va = [e for e in eps if e['closed'] and (e['closed'].get('program_result') or {}).get('why') == 'all pushes verified']
            L += ['', f"Program verified all pushes in {len(va)}/{sum(1 for e in eps if e['closed'])} closed episodes.", '']
    Path(args.out).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'wrote {args.out}')


def kv(s):
    k, _, p = s.partition('=')
    if k not in VARIANTS:
        raise argparse.ArgumentTypeError(f'variant must be one of {list(VARIANTS)}')
    return k, p


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--official', type=kv, action='append', default=[])
    ap.add_argument('--obslog', type=kv, action='append', default=[])
    ap.add_argument('--local', default=str(HERE / 'local'))
    ap.add_argument('--out', default=str(HERE / 'REPORT_OFFICIAL_T4.md'))
    a = ap.parse_args()
    a.official, a.obslog = dict(a.official), dict(a.obslog)
    report(a)
