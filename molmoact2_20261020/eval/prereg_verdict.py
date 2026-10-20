#!/usr/bin/env python3
"""Mechanical verdict of eval/PREREG.md (MolmoAct2-E1 'MOLMO' vs E1 mean8) from a compare_v007.py JSON. CPU only.

usage: python3 prereg_verdict.py COMPARE_JSON [--cand MOLMO] [--allow-incomplete]
  COMPARE_JSON: the --json output (or the JSON_BEGIN/JSON_END block of --print-json) of
  precision_20261019/analysis/compare_v007.py --cand MOLMO --mech MOLMO=none   (base E1 = E1 mean8, selection seeds 42,43)
Prints one JSON object and a final line 'PREREG_VERDICT <ADOPT|KEEP_E1|STOP|INCOMPLETE>'.
All thresholds are the ones registered in PREREG.md (2026-10-20); do not edit them after MOLMO closed-loop results exist.
v007 local replica numbers; NOT official scores.
"""
import sys
sys.dont_write_bytecode = True
import json
import argparse

A1_POOLED_MAX = -0.5        # mm, pooled (nominal seeds 42/43 + dev seed 42) scene-paired mean 3D diff, point
A2_NOMINAL_MAX = +0.5       # mm, nominal seeds 42/43 scene-paired mean 3D diff, point
A4_MARGIN = 2               # PSR5 placements, nominal seeds 0/42/43: cand >= base - 2  (E1 mean8 31/42 -> >= 29/42)
A5_PSR10_MIN = 40           # of 42 nominal placements (>= 0.95)
M_SLOPE_DIFF_MAX = -0.10    # per block, dev_all source-following slope diff (cand - E1), point
STOP_POOLED_MIN = +1.0      # mm: pooled diff >= this -> STOP
E1_EXPECT = dict(psr5_all=31, n=42)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('compare_json')
    ap.add_argument('--cand', default='MOLMO')
    ap.add_argument('--allow-incomplete', action='store_true', help='compute every field even if a tag is unfinished (verdict stays INCOMPLETE)')
    a = ap.parse_args()
    txt = open(a.compare_json).read()
    if 'JSON_BEGIN' in txt:
        txt = txt.split('JSON_BEGIN', 1)[1].split('JSON_END', 1)[0]
    res = json.loads(txt)
    assert res['base']['name'] == 'E1', res['base']['name']
    assert res['selection_seeds'] == [42, 43], res['selection_seeds']
    c = next(x for x in res['candidates'] if x['name'] == a.cand)
    status = {t['tag']: t['status'] for ts in (res['base'], c) for t in ts['tags']}
    complete = all(s == 'complete' for s in status.values()) and not res.get('partial')
    out = dict(candidate=a.cand, complete=complete, tag_status=status, note='v007 local replica; not official scores')
    if not complete and not a.allow_incomplete:
        print(json.dumps(out, indent=1))
        print('PREREG_VERDICT INCOMPLETE')
        return
    P = c['paired']
    pooled = P.get('selection_pooled_nominal+dev', {}).get('both_blocks_3d', {})
    nominal = P.get('nominal_selection', {}).get('both_blocks_3d', {})
    ni = P['psr5_noninferiority_nominal_all_seeds_paired']
    oc = c['outcomes']['nominal_all_seeds']
    units = P.get('selection_pooled_nominal+dev', {}).get('units')
    out['A1_primary_pooled'] = dict(mean_mm=pooled.get('mean'), ci90=pooled.get('ci90'), units=units, expected_units=28,
                                    p_signflip=pooled.get('p_signflip_exact', pooled.get('p_signflip_mc')),
                                    pass_=pooled.get('mean') is not None and pooled['mean'] <= A1_POOLED_MAX)
    out['A2_nominal_no_regression'] = dict(mean_mm=nominal.get('mean'), ci90=nominal.get('ci90'),
                                           pass_=nominal.get('mean') is not None and nominal['mean'] <= A2_NOMINAL_MAX)
    mech = {}
    for blk in (1, 2):
        s = (c.get('aux') or {}).get(f'block{blk}:dev_all') or {}
        mech[f'block{blk}'] = dict(slope=s.get('slope'), e1_slope=s.get('base_slope'), diff=s.get('diff_vs_base'),
                                   diff_ci95=s.get('diff_ci95'), n_clusters=s.get('n_clusters'))
    ds = [m['diff'] for m in mech.values()]
    cis = [m['diff_ci95'] for m in mech.values()]
    mech['pass_'] = (all(d is not None and d <= M_SLOPE_DIFF_MAX for d in ds)
                     and any(ci is not None and ci[1] < 0 for ci in cis))
    out['A3_mechanism_source_following_dev'] = mech
    out['A4_psr5_noninferiority_veto'] = dict(cand=ni['cand'], base=ni['base'], n=ni['n'], seeds=ni['seeds'],
                                              base_as_registered=(ni['base'], ni['n']) == (E1_EXPECT['psr5_all'], E1_EXPECT['n']),
                                              pass_=ni['n'] == 42 and ni['cand'] >= ni['base'] - A4_MARGIN)
    gsr, psr10 = oc.get('GSR'), oc.get('PSR10')
    out['A5_safety_veto'] = dict(GSR=gsr, PSR10=psr10, TSR=oc.get('TSR'),
                                 pass_=bool(gsr and gsr[0] == gsr[1] == 42 and psr10 and psr10[0] >= A5_PSR10_MIN))
    out['secondary_reported_only'] = dict(
        dev_shifted=c['outcomes'].get('dev_shifted'), dev_all=c['outcomes'].get('dev_all'),
        nominal_seed0=c['outcomes'].get('nominal_seed0'),
        nominal_selection_slopes={k: (c.get('aux') or {}).get(k) and {kk: c['aux'][k].get(kk) for kk in ('slope', 'base_slope', 'diff_vs_base', 'diff_ci95')}
                                  for k in ('block1:nominal_selection', 'block2:nominal_selection')})
    passes = [out['A1_primary_pooled']['pass_'], out['A2_nominal_no_regression']['pass_'], mech['pass_'],
              out['A4_psr5_noninferiority_veto']['pass_'], out['A5_safety_veto']['pass_']]
    stop = ((pooled.get('mean') is not None and pooled['mean'] >= STOP_POOLED_MIN)
            or not out['A4_psr5_noninferiority_veto']['pass_'] or not out['A5_safety_veto']['pass_'])
    verdict = 'INCOMPLETE' if not complete else 'ADOPT' if all(passes) else 'STOP' if stop else 'KEEP_E1'
    out['verdict'] = verdict
    print(json.dumps(out, indent=1, default=str))
    print('PREREG_VERDICT', verdict)


if __name__ == '__main__':
    main()
