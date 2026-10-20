#!/usr/bin/env python3
"""Combine the parity_gate.py outputs into the gate verdict (2026-10-20). CPU only; reads files, writes two reports.

usage: $W/venv/bin/python -I -B parity_report.py [--parity-dir $W/eval/parity/002000] [--step 2000] [--base-dir DIR]
Inputs  <parity-dir>/<model>_<dtype>.json and _preds.npz for model in {ckpt, base}, dtype in {fp32-amp, bf16}
        (base from --base-dir if given); the run's steps.jsonl (logged training loss); E1's logged validation metrics
        (comparison/runs/.../metrics.jsonl).
Outputs <parity-dir>/parity_report.json, <parity-dir>/PARITY_REPORT.md.

Gate criteria (declared 2026-10-20 ~16:50 UTC, before any GPU result of the real checkpoint was read):
  P1 inputs       the server-path tensors (uint8 HWC -> /255 images, 10-dim state with counters from the recorded
                  commands, task) equal the LeRobotDataset training tensors bitwise on all 112 windows.
  P2 server path  MolmoCandidate.raw (frozen-adapter validation, camfix of an official-orientation observation,
                  EpisodeHistory counters fed the recorded commands) gives the same counters as the dataset and the
                  same back-arm actions as a direct predict() with the same seed (max |diff| <= 1e-6), per dtype.
  P3 far below base  checkpoint nmse_e1 <= 0.20 x base nmse_e1, for each dtype and each mode.
  P4 consistent with training (fp32-amp, the training numerics):
                  (a) eval-mode flow loss on the 112 validation windows <= 3 x the same loss on 120 train windows;
                  (b) eval-mode, no-augmentation train-window flow loss <= 1.5 x the logged training loss (mean of the
                      logged steps step-99 .. step, augmentation and LoRA dropout on).
  Dtype           serve fp32-amp (training numerics) if it passes P2-P4; bf16 is reported with its difference to
                  fp32-amp for the same seeds (RMS over windows, mrad for joints, mm for the gripper).
  E1 learning-curve numbers (G42 validation normalized_active_mse) are reported for context only, not gated.
"""
import sys
sys.dont_write_bytecode = True
import json
import argparse
import pathlib
import statistics

import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
W = B / 'molmoact2_20261020'
RUN = W / 'runs/molmo_e1_lora_b16_s42_20261020'
STEPS = W / 'logs/molmo_e1_lora_b16_s42_20261020.steps.jsonl'
E1_RUNS = {'G42 (E1 stage 1, batch 8)': B / 'comparison/runs/pi05v3_G_events_s42_20261014/metrics.jsonl',
           'E1 (G42@15000 + cont7500)': B / 'comparison/runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015/metrics.jsonl'}
JOINTS = [f'J{i}' for i in range(1, 8)] + ['grip']
P3_RATIO, P4A_RATIO, P4B_RATIO, P2_TOL = 0.20, 3.0, 1.5, 1e-6


def load(pd, tag):
    j, n = pd / f'{tag}.json', pd / f'{tag}_preds.npz'
    if not j.exists():
        return None, None
    return json.loads(j.read_text()), (dict(np.load(n)) if n.exists() else None)


def rms_diff(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    per = np.sqrt(np.mean(d ** 2, axis=(0, 1)))
    return dict(per_dim=per.tolist(), joints_rms_mrad=float(np.sqrt(np.mean(d[:, :, :7] ** 2)) * 1000),
                gripper_rms_mm=float(per[7] * 1000), max_abs_joint_mrad=float(np.abs(d[:, :, :7]).max() * 1000),
                max_abs_gripper_mm=float(np.abs(d[:, :, 7]).max() * 1000))


def logged_loss(step):
    rows = [json.loads(l) for l in STEPS.read_text().splitlines() if l.strip()]
    s = [r for r in rows if 'step' in r and r.get('loss') is not None]
    win = [r['loss'] for r in s if step - 99 <= r['step'] <= step]
    return dict(mean=statistics.mean(win), median=statistics.median(win), n=len(win), window=[step - 99, step],
                last_logged_step=s[-1]['step'] if s else None)


def e1_curve():
    out = {}
    for name, p in E1_RUNS.items():
        if p.exists():
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            out[name] = {r['step']: dict(nmse=r['normalized_active_mse'], joint_rmse_rad=r['active_joint_rmse_rad'])
                         for r in rows if r['step'] in (1000, 2000, 4000, 6000, 7500, 15000)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parity-dir', type=pathlib.Path, default=W / 'eval/parity/002000')
    ap.add_argument('--step', type=int, default=2000)
    ap.add_argument('--base-dir', type=pathlib.Path, default=None,
                    help='take the base results from here (they do not depend on the checkpoint step); default --parity-dir')
    a = ap.parse_args()
    pd = a.parity_dir
    bd = a.base_dir or pd
    R = {'step': a.step, 'note': 'offline replay of the 7 validation demos; not a closed-loop or official result',
         'parity_dir': str(pd), 'base_dir': str(bd)}
    res = {}
    for model in ('ckpt', 'base'):
        for dt in ('fp32-amp', 'bf16'):
            s, n = load(pd if model == 'ckpt' else bd, f'{model}_{dt}')
            if model == 'ckpt' and s is not None:
                assert s['checkpoint'].rstrip('/').endswith(f'{a.step:06d}'), (s['checkpoint'], a.step)
            res[(model, dt)] = (s, n)
    table = []
    for (model, dt), (s, n) in res.items():
        if s is None:
            continue
        for mode, m in (s.get('modes') or {}).items():
            table.append(dict(model=model, dtype=dt, mode=mode, nmse_e1=m['nmse_e1'], nmse_e1_per_dim=m['nmse_e1_per_dim'],
                              nmse_e1_trainscale=m['nmse_e1_trainscale'], active_joint_rmse_mrad=m['active_joint_rmse_rad'] * 1000,
                              first_step_joint_rmse_mrad=m['first_step_joint_rmse_rad'] * 1000, gripper_mae_mm=m['gripper_mae_mm'],
                              rmse_per_dim=[x * 1000 for x in m['rmse_raw_per_dim']], latency_ms_median=m['latency_ms']['median'],
                              latency_ms_p90=m['latency_ms']['p90']))
    R['table'] = table
    get = {(r['model'], r['dtype'], r['mode']): r for r in table}
    # P1 / P2
    R['P1'] = {f'{m}_{d}': (s or {}).get('dataset_vs_server_inputs', {}).get('ok') for (m, d), (s, _) in res.items() if s}
    p2 = {}
    for (m, d), (s, _) in res.items():
        sp = (s or {}).get('server_path') or {}
        if 'rows' in sp:
            p2[f'{m}_{d}'] = dict(counters_equal=sp['all_counters_equal'], bit_equal=f"{sp['n_bit_equal']}/{sp['n']}",
                                  max_abs_diff=sp['max_abs_diff'], pass_=bool(sp['all_counters_equal'] and sp['max_abs_diff'] <= P2_TOL))
        elif s:
            p2[f'{m}_{d}'] = dict(error=sp.get('error', 'missing')[-300:], pass_=False)
    R['P2'] = p2
    # P3
    p3 = {}
    for dt in ('fp32-amp', 'bf16'):
        for mode in ('sample', 'mean8'):
            c, b = get.get(('ckpt', dt, mode)), get.get(('base', dt, mode))
            if c and b:
                p3[f'{dt}/{mode}'] = dict(ckpt=c['nmse_e1'], base=b['nmse_e1'], ratio=c['nmse_e1'] / b['nmse_e1'],
                                          pass_=c['nmse_e1'] <= P3_RATIO * b['nmse_e1'])
    R['P3'] = p3
    # P4
    s, _ = res[('ckpt', 'fp32-amp')]
    fl = (s or {}).get('flow_loss') or {}
    sb, _ = res[('base', 'fp32-amp')]
    flb = (sb or {}).get('flow_loss') or {}
    lg = logged_loss(a.step) if STEPS.exists() else None
    p4 = dict(logged_train_loss=lg, ckpt_flow=fl if 'error' in fl else {k: fl.get(k) for k in ('val_112', 'train_120_noaug', 'mode')},
              base_flow={k: flb.get(k) for k in ('val_112', 'train_120_noaug')} if flb and 'error' not in flb else flb or None)
    if 'val_112' in fl and lg:
        p4['a_val_over_train'] = fl['val_112'] / fl['train_120_noaug']
        p4['b_train_noaug_over_logged'] = fl['train_120_noaug'] / lg['mean']
        p4['pass_a'] = p4['a_val_over_train'] <= P4A_RATIO
        p4['pass_b'] = p4['b_train_noaug_over_logged'] <= P4B_RATIO
        p4['pass_'] = bool(p4['pass_a'] and p4['pass_b'])
    R['P4'] = p4
    # dtype differences (same seeds)
    dd = {}
    for model in ('ckpt', 'base'):
        (sa, na), (sb_, nb) = res[(model, 'fp32-amp')], res[(model, 'bf16')]
        if na is not None and nb is not None:
            for mode in ('sample', 'mean8'):
                k = f'pred_{mode}'
                if k in na and k in nb:
                    x = rms_diff(nb[k], na[k])
                    err = get[(model, 'fp32-amp', mode)]['active_joint_rmse_mrad']
                    x['joint_diff_over_fp32amp_error'] = x['joints_rms_mrad'] / err if err else None
                    dd[f'{model}/{mode}'] = x
    R['dtype_bf16_minus_fp32amp'] = dd
    # mean8 vs sample (same model/dtype)
    R['e1_val_curve_context'] = e1_curve()
    gates = dict(P1=all(v for v in R['P1'].values()) if R['P1'] else None,
                 P2=all(v['pass_'] for v in p2.values()) if p2 else None,
                 P3=all(v['pass_'] for v in p3.values()) if p3 else None,
                 P4=p4.get('pass_'))
    R['gates'] = gates
    R['PASS'] = bool(gates['P1'] and gates['P2'] and gates['P3'] and gates['P4'])
    fp_ok = bool(R['PASS'] and p2.get('ckpt_fp32-amp', {}).get('pass_'))
    R['serve_dtype_choice'] = 'fp32-amp' if fp_ok else 'undecided (gate not passed)'
    (pd / 'parity_report.json').write_text(json.dumps(R, indent=1))

    # markdown
    L = [f'# MolmoAct2-E1 train-to-serve parity gate, checkpoint {a.step:06d}', '',
         'Offline replay of the 7 validation demos (112 E1 validation windows) through serve_molmo.MolmoPredictor. '
         'Not a closed-loop or official result.', '',
         f"**Verdict: {'PASS' if R['PASS'] else 'FAIL / incomplete'}**  (P1 {gates['P1']}, P2 {gates['P2']}, P3 {gates['P3']}, P4 {gates['P4']}); "
         f"serving dtype: {R['serve_dtype_choice']}", '',
         '## Normalized action error (E1 normalization: comparison/norms.npz action_std, back arm dims 8:16)', '',
         '| model | dtype | mode | nmse_e1 | joint RMSE mrad | first-step joint RMSE mrad | gripper MAE mm | latency median ms |',
         '|---|---|---|---:|---:|---:|---:|---:|']
    for r in table:
        L.append(f"| {r['model']} | {r['dtype']} | {r['mode']} | {r['nmse_e1']:.5f} | {r['active_joint_rmse_mrad']:.2f} | "
                 f"{r['first_step_joint_rmse_mrad']:.2f} | {r['gripper_mae_mm']:.2f} | {r['latency_ms_median']:.0f} |")
    L += ['', 'Per-dim nmse_e1 (J1..J7, gripper):', '']
    for r in table:
        L.append(f"- {r['model']} {r['dtype']} {r['mode']}: " + ', '.join(f'{x:.4f}' for x in r['nmse_e1_per_dim']))
    L += ['', '## Gates', '', f"- P1 inputs bitwise equal to the training tensors: {R['P1']}",
          f"- P2 server request path: {json.dumps(p2)}",
          '- P3 checkpoint / base nmse_e1 (need <= 0.20): ' + '; '.join(f"{k} {v['ratio']:.4f}" for k, v in p3.items()),
          f"- P4 training consistency: {json.dumps({k: v for k, v in p4.items() if k not in ('ckpt_flow',)}, default=str)}",
          f"  - checkpoint flow loss (eval mode, no aug): {json.dumps(p4.get('ckpt_flow'))}", '',
          '## bf16 minus fp32-amp (same seeds)', '']
    for k, v in dd.items():
        L.append(f"- {k}: joints RMS {v['joints_rms_mrad']:.3f} mrad (max {v['max_abs_joint_mrad']:.2f}), gripper RMS "
                 f"{v['gripper_rms_mm']:.3f} mm (max {v['max_abs_gripper_mm']:.2f}); ratio to the fp32-amp joint error "
                 f"{(v['joint_diff_over_fp32amp_error'] or 0):.3f}")
    L += ['', '## E1 validation curve (context only, sample mode, same metric)', '']
    for name, c in R['e1_val_curve_context'].items():
        L.append(f"- {name}: " + ', '.join(f"step {st}: {v['nmse']:.5f}" for st, v in sorted(c.items())))
    (pd / 'PARITY_REPORT.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('PARITY_REPORT_DONE PASS=%s' % R['PASS'])


if __name__ == '__main__':
    main()
