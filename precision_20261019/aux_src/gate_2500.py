"""AUX-src step-2500 gate (2026-10-19, PLACEMENT_PRECISION_PLAN_20261019.md rank 3).

Rule (pre-registered, aux_common.GATE): at training step 2500, on the held-out VALIDATION approach frames
(t_grasp - 4.5 .. -2.5 s of both blocks of the 7 validation demonstrations = the 7 v007 scenes; 284 frames), the head's
R^2 for the source-block y offset (world frame, pooled over both blocks) must be
    >= 0.3   and   >= ridge R^2_y + 0.2,
where ridge = the state-only baseline (20 model state numbers -> label, fitted on the train approach frames,
ridge/ridge_baseline.json). Head prediction = token mean of the head on the zero-noise t=1 suffix pass, no augmentation.

usage
  run_aux.sh gate RUN_DIR               CPU: reads what the trainer recorded at the gate step (aux_metrics.jsonl
                                        'validation' row, gate_2500.json), re-applies the rule, checks provenance
                                        (labels / ridge sha256, gate step, run config) and prints PASS/FAIL.
  run_aux.sh gate RUN_DIR --recompute   GPU4: also recomputes the validation R^2 from checkpoints/2500/params and
                                        aux_head/step2500.npz (forward only) and compares with the recorded value.
  gate_2500.py --run RUN_DIR [--step N] [--checkpoint-dir DIR --head NPZ] [--recompute]
Writes results/gate2500_<run name>[_recomputed].json. Exit code 0 = gate passed, 1 = failed, 2 = cannot decide.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aux_common as AC  # noqa: E402
GUARD = AC.TestSplitGuard.install()
import numpy as np  # noqa: E402


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def provenance(run, cfg):
    """The labels and ridge baseline the run used must be the ones the gate reads now."""
    aux = cfg.get('aux_src') or {}
    ridge = json.loads(AC.RIDGE.read_text())
    meta = json.loads(AC.LABELS_META.read_text())
    out = {'labels_sha256_run': aux.get('labels_sha256'), 'labels_sha256_now': AC.sha256(AC.LABELS),
           'ridge_sha256_run': aux.get('ridge_sha256'), 'ridge_sha256_now': AC.sha256(AC.RIDGE),
           'ridge_fitted_on_labels': ridge['labels_sha256'], 'labels_manifest_ok': meta['outputs'][AC.LABELS.name] == AC.sha256(AC.LABELS)}
    out['ok'] = bool(out['labels_sha256_run'] == out['labels_sha256_now'] == out['ridge_fitted_on_labels']
                     and out['ridge_sha256_run'] == out['ridge_sha256_now'] and out['labels_manifest_ok'])
    return out, ridge['gate_reference']['ridge_validation_r2_y_pooled']


def recompute(run, step, ckpt_dir, head_npz):
    """Validation R^2 of the head on the checkpoint at `step` (forward only; GPU4, run_aux.sh)."""
    AC.assert_gpu_env()
    import train_aux as T
    import aux_jax as AJ
    from openpi.models import model as _model
    jax, nnx = T.jax, T.nnx
    jax.config.update('jax_compilation_cache_dir', str(HERE / 'jax-cache'))
    data = T.TrainValData()
    batcher = T.Batcher(data, 'events', 'recorded', 0.0, 42, 0)
    labels, _ = AC.load_labels()
    lab = T.labelled_sets(data, batcher, labels)
    mc = T.model_config_for(tiny=False)
    model = mc.load(_model.restore_params(ckpt_dir), remove_extra_params=False)   # = V2Predictor's loading path
    graph, params = nnx.split(model)
    z = np.load(head_npz)
    head = {k: jax.numpy.asarray(z[k]) for k in ('ln_scale', 'ln_bias', 'w1', 'b1', 'w2', 'b2')}
    predict = jax.jit(lambda p, h, o: AJ.predict_eval(graph, p, h, o))
    ids = lab['validation']['ids']
    preds = []
    for off in range(0, len(ids), 8):
        sub = ids[off:off + 8]
        ob, _ = batcher(sub + [sub[-1]] * (8 - len(sub)), train=False)
        preds.append(np.asarray(predict(params, head, jax.device_put(ob)))[:len(sub)])
    pred = np.concatenate(preds).astype(np.float64) * labels['norm_std'] + labels['norm_mean']
    raw, order = lab['validation']['raw'], lab['validation']['order']
    y, py = raw[:, AC.Y], pred[:, AC.Y]
    return {'r2': AC.r2_table(raw, pred, order), 'rmse_y_mm': float(np.sqrt(np.mean((py - y) ** 2))),
            'slope_y': float(np.cov(py, y)[0, 1] / np.var(y, ddof=1)), 'rows': len(raw), 'head_step': int(z['step']),
            'checkpoint': str(ckpt_dir), 'head': str(head_npz), 'head_sha256': AC.sha256(head_npz)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--step', type=int, default=AC.GATE['step'])
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--checkpoint-dir', default=None, help='default RUN/checkpoints/<step>/params')
    ap.add_argument('--head', default=None, help='default RUN/aux_head/step<step>.npz')
    args = ap.parse_args()
    run = Path(args.run).resolve()
    cfg = json.loads((run / 'config.json').read_text())
    res = {'run': str(run), 'step': args.step, 'rule': AC.GATE, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'beta': (cfg.get('aux_src') or {}).get('beta'), 'gate_step_configured': cfg.get('aux_gate_step')}
    prov, ridge_r2_y = provenance(run, cfg)
    res['provenance'] = prov
    rows = [r for r in read_jsonl(run / 'aux_metrics.jsonl') if r.get('stage') == 'validation' and r.get('step') == args.step]
    gate_file = run / f'gate_{args.step}.json'
    recorded = rows[-1]['val_r2_y'] if rows else None
    res['recorded'] = {'val_r2_y': recorded, 'gate_file': json.loads(gate_file.read_text()) if gate_file.exists() else None,
                       'after_prefit': (cfg.get('aux_src') or {}).get('after_prefit')}
    if rows:
        v = rows[-1]['validation']
        res['recorded'].update(val_r2_per_block_y=v['r2'][AC.LABEL_NAMES[AC.Y]], val_r2_x=v['r2'][AC.LABEL_NAMES[0]],
                               val_rmse_y_mm=rows[-1].get('val_rmse_y_mm'), val_slope_y=rows[-1].get('val_slope_y'),
                               train_r2_y=rows[-1].get('train_r2_y'))
    head_r2_y = recorded
    if args.recompute:
        ck = Path(args.checkpoint_dir) if args.checkpoint_dir else run / 'checkpoints' / str(args.step) / 'params'
        hd = Path(args.head) if args.head else run / 'aux_head' / f'step{args.step}.npz'
        rc = recompute(run, args.step, ck, hd)
        res['recomputed'] = rc
        head_r2_y = rc['r2'][AC.LABEL_NAMES[AC.Y]]['pooled']
        if recorded is not None:
            res['recomputed_minus_recorded'] = head_r2_y - recorded
    if head_r2_y is None or not prov['ok']:
        res['decision'] = None
        res['reason'] = 'no recorded value at this step' if head_r2_y is None else 'labels/ridge provenance mismatch'
        code = 2
    else:
        res['decision'] = AC.gate_decision(head_r2_y, ridge_r2_y)
        code = 0 if res['decision']['passed'] else 1
    res['code_sha256'] = {n: AC.sha256(HERE / n) for n in ('gate_2500.py', 'aux_common.py')}
    res['test_guard_checks'] = GUARD.checked
    out = HERE / 'results' / f'gate{args.step}_{run.name}{"_recomputed" if args.recompute else ""}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=AC.json_default))
    d = res['decision']
    print('AUX_GATE', 'UNDECIDED' if d is None else ('PASS' if d['passed'] else 'FAIL'),
          json.dumps({'head_r2_y': head_r2_y, 'ridge_r2_y': ridge_r2_y, 'required': None if d is None else d['required_r2_y'],
                      'provenance_ok': prov['ok']}), out, flush=True)
    sys.exit(code)


if __name__ == '__main__':
    main()
