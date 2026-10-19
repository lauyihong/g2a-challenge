"""Paired replica comparison (2026-10-15): a new batch tag vs a baseline from the Task 3 matrix, on the (scene, seed)
pairs where both have a complete 210 s episode. Read-only; stdlib only; prints one JSON object.
usage: python3 compare_pairs.py RESULTS_DIR NEW_PREFIX BASE_PREFIX
  NEW_PREFIX  e.g. e1_v006_raw__        (folders <prefix><index>_<scene>_s<seed>__attemptNNN)
  BASE_PREFIX e.g. task3_matrix__G42_   (folders <prefix><scene>_s<seed>__attemptNNN)
"""
import json, math, pathlib, re, sys

root, new_prefix, base_prefix = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]


def collect(prefix):
    out = {}
    for d in sorted(root.glob(prefix + '*__attempt*')):
        m = re.search(r'(\d{6})_s(\d+)__attempt(\d+)$', d.name)
        if not m or not d.name.startswith(prefix) or not (d / 'summary.json').exists():
            continue
        rest = d.name[len(prefix):]
        if not re.fullmatch(r'(\d{4}_)?\d{6}_s\d+__attempt\d+', rest):  # e.g. G42_ must not swallow G42hold_
            continue
        j = json.loads((d / 'summary.json').read_text())
        if not (j.get('completed') and j.get('full_210s_evaluation') and (j.get('sim_seconds') or 0) >= 209.9):
            continue
        key = (m.group(1), int(m.group(2)))
        f = j['final_status']
        out[key] = dict(folder=d.name, success={t: bool(f['success_by_xy_mm'][t]) for t in ('5', '10', '15')},
                        xy_max_mm=max(f['xy_error_mm']), xy_mm=[round(x, 2) for x in f['xy_error_mm']],
                        wall_min=round((j.get('total_wall_s') or 0) / 60, 1))
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


new, base = collect(new_prefix), collect(base_prefix)
pairs = sorted(set(new) & set(base))
res = dict(new_prefix=new_prefix, base_prefix=base_prefix, new_complete=len(new), base_complete=len(base), paired=len(pairs),
           new_only=[f'{s}_s{d}' for s, d in sorted(set(new) - set(base))], thresholds={})
for t in ('5', '10', '15'):
    both = sum(new[p]['success'][t] and base[p]['success'][t] for p in pairs)
    only_new = sum(new[p]['success'][t] and not base[p]['success'][t] for p in pairs)
    only_base = sum(base[p]['success'][t] and not new[p]['success'][t] for p in pairs)
    res['thresholds'][t + 'mm'] = dict(new=both + only_new, base=both + only_base, n=len(pairs), both=both, only_new=only_new,
                                       only_base=only_base, mcnemar_exact_p=round(mcnemar_exact(only_new, only_base), 4))
med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
res['median_xy_max_mm'] = dict(new=med([new[p]['xy_max_mm'] for p in pairs]), base=med([base[p]['xy_max_mm'] for p in pairs]))
res['new_better_xy'] = sum(new[p]['xy_max_mm'] < base[p]['xy_max_mm'] for p in pairs)
res['episodes'] = [dict(pair=f'{s}_s{d}', new_xy=new[(s, d)]['xy_mm'], base_xy=base[(s, d)]['xy_mm'],
                        new_ok=[t for t in ('5', '10', '15') if new[(s, d)]['success'][t]],
                        base_ok=[t for t in ('5', '10', '15') if base[(s, d)]['success'][t]]) for s, d in pairs]
print(json.dumps(res, ensure_ascii=False))
