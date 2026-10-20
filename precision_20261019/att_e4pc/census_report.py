"""Aggregate the ATT-census results and apply the pre-registered decision rule (CPU only).

Decision rule (PLACEMENT_PRECISION_PLAN_20261019.md section 1, item 4; critic wf_51949181):
  train E4-PC only if E1's camera-attention share on approach frames is NOT higher than on post-convergence
  (place) frames.
Primary statistic: camera share = attention mass of the 16 action queries on the image tokens of all three cameras
(fraction of all keys, incl. the action tokens), averaged over the 8 heads and the 16 queries, then over the 18
layers uniformly, then over all frames of the class (both blocks, 7 validation demonstrations), zero1 operating point.
Also reported: the same per layer, per camera, as a share of the prefix (cameras + text + state), the transport
window, and a paired comparison per (episode, block) with a bootstrap 95% CI (10,000 resamples of the 14 pairs, seed 0).
Writes results/census_report.json (+ .sha256).
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LABELS = ['E1', 'E3', 'G42', 'E4']
CAM = (0, 1, 2)


def load(label):
    j = HERE / 'results' / f'census_{label}.json'
    if not j.exists():
        return None
    import pc_windows as W   # noqa: F401  (sha helpers only; no data access here)
    doc, _ = W.read_with_sha(j)
    z = np.load(HERE / 'results' / f'census_{label}.npz')
    assert W.sha256_file(HERE / 'results' / f'census_{label}.npz') == doc['npz_sha256']
    return doc, {k: z[k] for k in z.files}


def per_frame_shares(z):
    mass = z['mass'].mean(axis=2)                      # [N, L, G] (mean over heads)
    groups = list(z['groups'])
    cam = mass[:, :, list(CAM)].sum(-1)                # [N, L]
    pre = mass[:, :, [groups.index(g) for g in groups if g not in ('action', 'pad')]].sum(-1)
    return {'cam': cam, 'cam_of_prefix': cam / pre,
            **{f'cam_{g[4:]}': mass[:, :, i] for i, g in enumerate(groups) if g.startswith('cam_')},
            'text': mass[:, :, groups.index('text')], 'state': mass[:, :, groups.index('state')],
            'action': mass[:, :, groups.index('action')]}


def select(z, cls):
    classes = list(z['classes'])
    return ((z['label_bits'] >> classes.index(cls)) & 1) == 1


def paired(z, sh, a_cls, b_cls, rng):
    """Per (episode, block): layer-mean camera share in window a minus in window b."""
    diffs = []
    for ei in np.unique(z['episode_index']):
        for k in (1, 2):
            sa = select(z, f'{a_cls}_{k}') & (z['episode_index'] == ei)
            sb = select(z, f'{b_cls}_{k}') & (z['episode_index'] == ei)
            if sa.any() and sb.any():
                diffs.append(sh[sa].mean() - sh[sb].mean())
    d = np.asarray(diffs)
    boot = rng.choice(d, size=(10000, len(d)), replace=True).mean(1)
    return {'pairs': int(len(d)), 'mean_diff': float(d.mean()), 'ci95': [float(np.quantile(boot, .025)),
            float(np.quantile(boot, .975))], 'pairs_a_higher': int((d > 0).sum())}


def main():
    report, decision = {'models': {}}, None
    for label in LABELS:
        got = load(label)
        if got is None:
            continue
        doc, z = got
        sh = per_frame_shares(z)
        rng = np.random.default_rng(0)
        m = {'run': doc['run'], 'step': doc['step'], 'frames': doc['frames'],
             'bit_equality_all_passed': doc['bit_equality_all_passed'], 'bit_equality': doc['bit_equality']}
        for cls in ('approach', 'transport', 'place'):
            sel = select(z, f'{cls}_1') | select(z, f'{cls}_2')
            m[cls] = {'frames': int(sel.sum()),
                      **{k: float(v[sel].mean()) for k, v in sh.items()},
                      'camera_share_per_layer': [round(float(x), 5) for x in sh['cam'][sel].mean(0)]}
            for k in (1, 2):
                s = select(z, f'{cls}_{k}')
                m[f'{cls}_{k}'] = {'frames': int(s.sum()), 'cam': float(sh['cam'][s].mean()),
                                   'cam_of_prefix': float(sh['cam_of_prefix'][s].mean())}
        layer_cam = sh['cam'].mean(1)                     # layer-mean per frame
        m['paired_approach_minus_place'] = paired(z, layer_cam, 'approach', 'place', rng)
        m['paired_transport_minus_place'] = paired(z, layer_cam, 'transport', 'place', rng)
        m['layers_where_approach_higher_than_place'] = int((np.asarray(m['approach']['camera_share_per_layer'])
                                                            > np.asarray(m['place']['camera_share_per_layer'])).sum())
        tl = select(z, 'timeline')
        t = z['frame'][tl] / 10.0
        bins = np.arange(0, t.max() + 2, 2.0)
        idx = np.digitize(t, bins) - 1
        m['timeline_camera_share_2s_bins'] = [[float(bins[i]), round(float(layer_cam[tl][idx == i].mean()), 5)]
                                              for i in np.unique(idx)]
        report['models'][label] = m
        if label == 'E1':
            a, p = m['approach']['cam'], m['place']['cam']
            decision = {
                'rule': "train E4-PC only if E1's camera-attention share on approach frames is NOT higher than on "
                        'post-convergence (place) frames',
                'E1_camera_share_approach': a, 'E1_camera_share_place': p,
                'approach_higher': bool(a > p),
                'train_E4_PC': bool(not a > p),
                'robustness': {'paired_approach_minus_place': m['paired_approach_minus_place'],
                               'prefix_normalised': {'approach': m['approach']['cam_of_prefix'],
                                                     'place': m['place']['cam_of_prefix']},
                               'layers_where_approach_higher_than_place': m['layers_where_approach_higher_than_place']},
            }
    report['decision'] = decision
    import pc_windows as W
    sha = W.write_with_sha(HERE / 'results' / 'census_report.json', report)
    print(json.dumps({'decision': decision, 'sha256': sha}, indent=1))
    for label, m in report['models'].items():
        print(label, 'bits_ok', m['bit_equality_all_passed'],
              ' '.join(f"{c}: cam {m[c]['cam']:.4f} (prefix {m[c]['cam_of_prefix']:.4f})" for c in ('approach', 'transport', 'place')))


if __name__ == '__main__':
    main()
