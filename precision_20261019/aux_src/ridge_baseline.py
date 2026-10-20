"""AUX-src state-only ridge baseline (2026-10-19). CPU only.

usage (training root, openpi venv):
  comparison/vendor/openpi/.venv/bin/python -B evaluation/precision_20261019/aux/ridge_baseline.py

Ridge regression from the 20 model state numbers (18 clipped normalized state values + 2 events counters, exactly the
state the policy is given) to the normalised source-block label (dx, dy, dyaw) on the same approach frames as the head.
Fit on the train split (alpha per dimension by 5-fold episode-grouped CV over the train episodes); evaluated on the
validation approach frames (held out). Its validation R^2 of source y is the reference of the step-2500 gate:
head R^2_y >= 0.3 and >= ridge R^2_y + 0.2.
Writes ridge/ridge_baseline.json (+ ridge/SHA256SUMS); refuses to overwrite.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aux_common as AC  # noqa: E402

GUARD = AC.TestSplitGuard.install()
import numpy as np  # noqa: E402

ALPHAS = np.logspace(-3, 4, 29)


def main():
    out = AC.RIDGE
    out.parent.mkdir(exist_ok=True)
    assert not out.exists(), 'ridge baseline already computed; refusing to overwrite'
    d, meta = AC.load_labels()
    tr, va = d['split'] == 'train', d['split'] == 'validation'
    x, y = d['state20'].astype(np.float64), d['label_norm'].astype(np.float64)
    std, mean = d['norm_std'], d['norm_mean']
    alphas, cv = AC.ridge_cv_alpha(x[tr], y[tr], list(d['episode'][tr]), ALPHAS)
    result = {'per_dim': {}}
    pred_val = np.zeros((va.sum(), 3))
    pred_tr = np.zeros((tr.sum(), 3))
    for k, name in enumerate(AC.LABEL_NAMES):
        model = AC.Ridge(alphas[k]).fit(x[tr], y[tr][:, k:k + 1])
        pred_val[:, k] = model.predict(x[va])[:, 0]
        pred_tr[:, k] = model.predict(x[tr])[:, 0]
        result['per_dim'][name] = {'alpha': alphas[k], 'cv_mse_norm': float(cv[:, k].min()),
                                   'inputs_used': int(model.keep.sum())}
    raw = lambda z: z * std + mean  # noqa: E731
    result['validation_r2'] = AC.r2_table(d['label_raw'][va], raw(pred_val), d['order'][va])
    result['train_r2'] = AC.r2_table(d['label_raw'][tr], raw(pred_tr), d['order'][tr])
    # Reference predictors on validation: train mean (R^2 <= 0 by construction) for scale.
    result['validation_r2_train_mean_predictor'] = AC.r2_table(d['label_raw'][va], np.tile(raw(y[tr].mean(0)), (va.sum(), 1)),
                                                               d['order'][va])
    result['validation_rmse_raw'] = {n: float(np.sqrt(np.mean((d['label_raw'][va][:, k] - raw(pred_val)[:, k]) ** 2)))
                                     for k, n in enumerate(AC.LABEL_NAMES)}
    ridge_r2_y = result['validation_r2'][AC.LABEL_NAMES[AC.Y]]['pooled']
    gate_needed = max(AC.GATE['min_r2_y'], ridge_r2_y + AC.GATE['margin_over_ridge'])
    record = {
        'what': 'AUX-src ridge baseline: 20 state numbers -> normalised source label, approach frames',
        'fit': 'train split approach frames; alpha per dimension by 5-fold episode-grouped CV (folds = sorted episode rank % 5)',
        'evaluated_on': 'validation approach frames (held out; the 7 v007 scenes)', 'alpha_grid': ALPHAS.tolist(),
        'rows': {'train': int(tr.sum()), 'validation': int(va.sum())},
        **result,
        'gate_reference': {'ridge_validation_r2_y_pooled': ridge_r2_y, 'head_r2_y_required': gate_needed, 'rule': AC.GATE},
        'labels_sha256': meta['outputs'][AC.LABELS.name], 'labels_meta_sha256': AC.sha256(AC.LABELS_META),
        'code_sha256': {n: AC.sha256(HERE / n) for n in ('ridge_baseline.py', 'aux_common.py')},
        'test_split_opened': False, 'test_guard_checks': GUARD.checked,
    }
    out.write_text(json.dumps(record, indent=1, default=AC.json_default))
    AC.write_manifest(out.parent, [out.name])
    print('RIDGE_BASELINE', json.dumps({'validation_r2': result['validation_r2'], 'train_r2_y': result['train_r2'][AC.LABEL_NAMES[1]],
                                        'alphas': alphas, 'head_r2_y_required': gate_needed}, default=AC.json_default), flush=True)


if __name__ == '__main__':
    main()
