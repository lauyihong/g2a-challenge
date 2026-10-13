"""Static plots and evidence manifest from completed offline acceptance. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(root):
    read = lambda name: json.loads((root / name).read_text())
    assert read('complete.json')['passed']
    comparison = read('comparison.json')['rows']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    short = {'pi05_full_s42_20261012': 'Pi0.5 full s42', 'act_s43': 'ACT frozen s43', 'act_e2e_s43': 'ACT visual FT s43',
             'dp_minmax_s42': 'Diffusion Policy s42', 'pi05_lora_s42_extended': 'Pi0.5 LoRA s42', 'pi05_lora_s43_extended': 'Pi0.5 LoRA s43'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, split, title in zip(axes, ['validation', 'test'], ['448 validation windows', '512 regression windows (previously exposed)']):
        rows = [r for r in comparison if r['split'] == split]
        y = np.arange(len(rows))
        values = [r['active_joint_rmse_rad'] for r in rows]
        ax.barh(y, values, color=['#315bc4' if r['run'].startswith('pi05_full') else '#a7b2c4' for r in rows])
        ax.set_yticks(y, [short[r['run']] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel('Active-joint RMSE (rad), lower is better')
        ax.set_title(title)
        ax.set_xlim(0, max(values) * 1.24)
        for i, value in enumerate(values):
            ax.text(value + .0003, i, f'{value:.5f}', va='center')
    fig.savefig(root / 'model_comparison.png', dpi=180)
    plt.close(fig)
    robust = read('robustness.json')
    conditions = list(robust['conditions'])
    names = ['pi05_full_s42_20261012', 'act_s43', 'pi05_lora_s43_extended', 'dp_minmax_s42']
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    for name in names:
        results = {c: robust['conditions'][c]['aggregate'] for c in conditions} if name.startswith('pi05_full') else robust['comparison'][name]
        values = [results[c]['active_joint_rmse_rad'] for c in conditions]
        ax.plot(range(len(conditions)), values, marker='o', label=short[name])
    ax.set_xticks(range(len(conditions)), ['Clean', 'Brightness x0.7', 'Brightness x1.3', 'External camera black', 'State noise 0.01 rad'])
    ax.set_ylabel('Active-joint RMSE (rad)')
    ax.set_title('Same 112 windows and identical perturbations; no rollout success measurement')
    ax.legend(ncol=2)
    fig.savefig(root / 'input_sensitivity.png', dpi=180)
    plt.close(fig)
    dense = read('dense_validation.json')
    fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
    ax.plot(np.arange(16) / 10, dense['joint_rmse_by_chunk_step_rad'], marker='o', color='#315bc4')
    ax.set_xlabel('Offset from observation (s)')
    ax.set_ylabel('Active-joint RMSE (rad)')
    ax.set_title('Full pi0.5: error across the 16-action chunk')
    fig.savefig(root / 'chunk_error.png', dpi=180)
    plt.close(fig)
    values = np.load(root / 'dense_validation.npz')
    errors = np.mean((values['pred'][:, :, 8:15] - values['target'][:, :, 8:15]) ** 2, axis=(1, 2))
    order = np.argsort(errors)
    for label, index in [('median_window', int(order[len(order) // 2])), ('worst_window', int(order[-1]))]:
        fig, axes = plt.subplots(2, 4, figsize=(12, 5.5), constrained_layout=True)
        for ax, dim in zip(axes.flat, range(8, 16)):
            t = np.arange(16) / 10
            ax.plot(t, values['target'][index, :, dim], label='Demonstration', color='#222222')
            ax.plot(t, values['pred'][index, :, dim], label='Full pi0.5', color='#315bc4')
            ax.set_title('Back gripper' if dim == 15 else f'Back joint {dim - 7}')
            ax.set_xlabel('Chunk offset (s)')
            ax.set_ylabel('Command' if dim == 15 else 'rad')
        axes.flat[0].legend()
        fig.suptitle(f"{label}: {str(values['episode'][index])}, frame {int(values['frame'][index])}\nOffline prediction against recorded actions; not a generated rollout")
        fig.savefig(root / (label + '.png'), dpi=160)
        plt.close(fig)
    files = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name not in ['delivery_manifest.json', 'delivery_verification.json']:
            with path.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            files.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest})
    (root / 'delivery_manifest.json').write_text(json.dumps({'files': files}, indent=2))
    print('REPORT_COMPLETE', len(files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    main(parser.parse_args().results)
