"""Placement-precision batch 2 (2026-10-20): four single-GPU trainings for GPU0-3 after MT v2 stage 2.

Plan: PLACEMENT_PRECISION_PLAN_20261019.md (section 3, batch 2) and AGENTS.md "补充批准：放置精度实验 (2026-10-19)";
user 2026-10-20: "四卡可以暂定给精度实验" (GPU0-3 tentatively to the precision experiments).

Every run is E1's recipe (pi05v3_G_events_s42_cont7500_lr5e6_20261015): init G42 step-15000 params, 7500 steps, batch 8,
peak lr 5e-6 -> 5e-7 cosine, warmup 100, events counters, best_and_final, validation every 500 (7 x 16 windows),
run through the EXISTING trainers, imported and unmodified (their sha256 are pinned below and checked at start):

  auxe6   E6 + AUX-src combined. aux/train_aux.py (AUX-src, beta auto, ratio target 0.35, data seed 42, i.e. the settings of
          aux_src_bauto_s42_g42at15000_cont7500_lr5e6_20261019) on comparison/prepared_relabel_v6. The data object is
          e6/train_e6.py's RelabelData() exactly as the E6 run built it: train = prepared_relabel_v6/train, validation =
          prepared_relabel_v6/validation_eval, normalization = E1's pi_normalization.npz pinned by sha256, test split never
          opened. Control (hyperparameters, normalization, step-1 action loss, stop rule): the E6 run.
  e1twin  E1 twin: comparison_pi05_v3.py (E1's trainer) with data seed 43 (fine-tune noise floor). Data = RelabelData(
          ORIGINAL, ORIGINAL), i.e. train_e6's 'e1ref' mode = E1's own prepared data and normalization, train + validation
          only (its 2026-10-19 3-step preflight reproduced E1's step-1 loss bit for bit).
  auxr07  AUX-src with twice the auxiliary weight. train_aux.py on E1's data, data seed 42, control E1, beta GIVEN as
          2 x the beta that aux_src_bauto_s42_... calibrated (0.0037040105522658804 at ratio target 0.35), i.e. ratio 0.70 at
          the same calibration point (same init, same pre-fit seeds and batches). train_aux.py refuses
          --aux-ratio-target > 0.5 (plan range 0.2-0.5), so beta is passed explicitly; the realized ratio of this run's own
          calibration is recorded in aux_start.json ('batch2_ratio').
  e6s43   E6 with data seed 43 (E6 noise floor; the 4th card because the attention-census rule rejected E4-PC, see
          att_e4pc/results/census_report.json). comparison_pi05_v3.py on RelabelData() (the E6 run's data), seed 43.
          Same sample stream as e1twin (paired, like E6/E1 at seed 42).

'data seed' = the trainer's --seed (batch sampler numpy default_rng(seed) and the JAX train rng key(seed)); the init
parameters are G42@15000 for every run.
Run directories: evaluation/precision_20261019/batch2/runs/<name> (config.json gets a 'batch2' block, plus 'e6_data' /
'e6' for the relabelled runs). JAX compilation cache: batch2/jax-cache.

usage (training root, openpi venv; run_b2.sh / launch_<variant>.sh do this, GPU0-3 only):
  python -u train_b2.py --variant {auxe6,e1twin,auxr07,e6s43} --deadline-utc ISO [--name NAME]
  python train_b2.py --variant V --print-name             (no heavy imports)
  python -u train_b2.py --variant {auxe6,auxr07} --cpu-tiny-test SCRATCH_ROOT --deadline-utc ISO
                                                          (tests only: AUX_TINY_TEST=1, JAX_PLATFORMS=cpu, 2 steps,
                                                           dummy model, scratch root under batch2/scratch)
check_b2.py imports this module for the CPU checks (dry modes of run()).
"""
import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

B = Path('/nvme4/tower-challenge-training')
C = B / 'comparison'
HERE = Path(__file__).resolve().parent            # evaluation/precision_20261019/batch2
P = HERE.parent
AUX_DIR, E6_DIR, ATT_DIR = P / 'aux', P / 'e6', P / 'att_e4pc'
JAX_CACHE = HERE / 'jax-cache'

E1_NAME = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
E6_NAME = 'pi05v6_G_events_relabel_s42_cont7500_lr5e6_20261019'
AUX_REF = 'aux_src_bauto_s42_g42at15000_cont7500_lr5e6_20261019'
AUX_REF_BETA = 0.0037040105522658804                 # comparison/runs/AUX_REF/config.json aux_src.beta (ratio 0.35)
G42_15000 = C / 'runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params'
RELABEL_MANIFEST_SHA256 = '6b269755b99fadb0e7ae00899a7c9ef2db45dce79f1190053ab2803be5d43e39'   # = E6 run config
CENSUS_REPORT = ATT_DIR / 'results/census_report.json'
CENSUS_REPORT_SHA256 = 'df04a464740da5f53574974d638cdd912c6d9b0498aaf8c417e5854acc57a7bc'

# The code these runs execute (reviewed 2026-10-20); any change refuses the launch.
PINNED = {
    'comparison_pi05.py': '973816153a25ff282bf573343a8b3337290775f0dc1717b502677b29e35110d3',
    'comparison_pi05_v3.py': 'e0aa2a614e0ffe2637bd57c0aa2f687d28b902392d738789b9fc8c4083e9fe79',
    'pi05_v2_state.py': '60bd0508f7c67699a3e6c48d2e587b1720166f3d86332da5310b5595856bc9ee',
    'pi05_v3_phase.py': 'a9d23328920638c08479773ec77a2350d530ffbd2572a62b9390375881bfb510',
    'evaluation/precision_20261019/e6/train_e6.py': 'cf756a08e142ca20cf2e7981de133941a4431c3262fb52e3073b6ffe6b13c96c',
    'evaluation/precision_20261019/aux/train_aux.py': '61d515a6ac2aaa737109b981c62fa2191f9a29d40e26f61cf9b81960183a0635',
    'evaluation/precision_20261019/aux/aux_jax.py': 'b269723db390a2357d319d16d2ca19bcec95297ef9324a2c9de4a96170756f06',
    'evaluation/precision_20261019/aux/aux_common.py': 'e6cab09e5b4b5df342ea424b9b2365cbe7027576521374a4d9eecfebd99f6d6b',
    'evaluation/precision_20261019/aux/labels/aux_src_labels_v2.npz': '82327c2b3606b2f41abc884a3eb71e22d7fd35a3f2333491aa4fbb9798a2ef96',
    'comparison/prepared_relabel_v6/MANIFEST.sha256': RELABEL_MANIFEST_SHA256,
}

# train_aux.py arguments of E1's recipe, exactly run_aux.sh E1_ARGS (the seed is set per variant).
AUX_E1_ARGS = ['--steps', '7500', '--batch-size', '8', '--peak-lr', '5e-6', '--warmup-steps', '100', '--ema', '0',
               '--state-mode', 'recorded', '--state-noise', '0', '--phase-input', 'events', '--checkpoints', 'best_and_final',
               '--transition-weight', '1', '--pad-end', '0', '--pad-stride', '5', '--eval-every', '500',
               '--init-params', str(G42_15000)]
STEP1_RTOL = '2e-2'   # as run_aux.sh: the fused beta > 0 program moves the step-1 action loss by ~1.4e-3 rel; a wrong batch 10%+

VARIANTS = {
    'auxe6': dict(
        trainer='aux', data='e6', seed=42, compare=E6_NAME, beta='auto', ratio_target=0.35,
        name='aux_src_e6relabel_bauto_s42_g42at15000_cont7500_lr5e6_20261020',
        what='E6 + AUX-src combined: AUX-src (beta auto, ratio target 0.35) on the E6 relabelled data with E1 normalization',
        differences_from_E1=['training data = comparison/prepared_relabel_v6/train (E6 goal-corrected release labels + '
                             'matching state[:,8:15] shift), validation = prepared_relabel_v6/validation_eval (as the E6 run)',
                             'AUX-src head + loss (train_aux.py), beta auto at ratio target 0.35 (as ' + AUX_REF + ')']),
    'e1twin': dict(
        trainer='v3', data='e1ref', seed=43,
        name='pi05v3_G_events_e1twin_s43_g42at15000_cont7500_lr5e6_20261020',
        what='E1 twin with data seed 43 (fine-tune noise floor)',
        differences_from_E1=['--seed 43 (batch sampler and JAX train rng); init params unchanged (G42@15000)']),
    'auxr07': dict(
        trainer='aux', data='orig', seed=42, compare=E1_NAME, beta=2 * AUX_REF_BETA, ratio_target=0.70,
        name='aux_src_r070_s42_g42at15000_cont7500_lr5e6_20261020',
        what='AUX-src with twice the auxiliary weight (ratio 0.70 at the reference calibration point)',
        differences_from_E1=['AUX-src head + loss (train_aux.py) with beta = 2 x %r = %r (given; train_aux.py accepts '
                             '--aux-ratio-target only up to 0.5, its --aux-ratio-target argument is then used only for the '
                             'logged calibration norms)' % (AUX_REF_BETA, 2 * AUX_REF_BETA)]),
    'e6s43': dict(
        trainer='v3', data='e6', seed=43,
        name='pi05v6_G_events_relabel_s43_g42at15000_cont7500_lr5e6_20261020',
        what='E6 with data seed 43 (E6 noise floor; replaces E4-PC, which the attention census rejected)',
        differences_from_E1=['training data = prepared_relabel_v6/train, validation = prepared_relabel_v6/validation_eval '
                             '(the E6 run\'s data)', '--seed 43 (paired with e1twin)']),
}


class DryStop(Exception):
    """Raised by the dry modes of run() (CPU checks): args[0] = what was reached (parsed namespace or a message)."""


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def verify_pinned():
    bad = {p: (sha256(B / p)[:12], s[:12]) for p, s in PINNED.items() if sha256(B / p) != s}
    assert not bad, f'pinned code/data changed since the batch-2 review: {bad}'
    return True


def setup_paths():
    for d in (str(E6_DIR), str(AUX_DIR), str(B)):
        if d not in sys.path:
            sys.path.insert(0, d)


def import_e6():
    """e6/train_e6.py (imports comparison_pi05_v3 as .v3; installs its test-split audit hook)."""
    setup_paths()
    import train_e6 as E6M
    return E6M


def import_ta():
    """aux/train_aux.py (installs aux_common.TestSplitGuard). AUX_TINY_TEST must be set before the first import."""
    setup_paths()
    import train_aux as TA
    return TA


def census_decision():
    raw = CENSUS_REPORT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CENSUS_REPORT_SHA256, 'census_report.json changed'
    d = json.loads(raw)['decision']
    return {'rule': d['rule'], 'train_E4_PC': d['train_E4_PC'], 'E1_camera_share_approach': d['E1_camera_share_approach'],
            'E1_camera_share_place': d['E1_camera_share_place'], 'paired_approach_minus_place': d['robustness']['paired_approach_minus_place'],
            'layers_where_approach_higher_than_place': d['robustness']['layers_where_approach_higher_than_place'],
            'report': str(CENSUS_REPORT), 'report_sha256': CENSUS_REPORT_SHA256}


def make_data(variant, E6M=None, TA=None):
    """The data object of a variant (train + validation only, E1 normalization)."""
    kind = VARIANTS[variant]['data']
    if kind == 'e6':      # the E6 run: train_e6.main(val_labels='relabeled') -> RelabelData(validation_root=RELABEL/'validation_eval')
        E6M = E6M or import_e6()
        return E6M.RelabelData(train_root=E6M.RELABEL / 'train', validation_root=E6M.RELABEL / 'validation_eval')
    if kind == 'e1ref':   # train_e6 'e1ref': E1's own prepared arrays, E1's pinned normalization
        E6M = E6M or import_e6()
        return E6M.RelabelData(train_root=E6M.ORIGINAL, validation_root=E6M.ORIGINAL)
    assert kind == 'orig'
    TA = TA or import_ta()
    return TA.TrainValData()   # train_aux's own data (train-only quantiles == E1's normalization, checked vs the control)


def b2_block(variant, name, runs_root):
    v = VARIANTS[variant]
    block = {
        'batch': 'placement-precision batch 2 (2026-10-20)', 'variant': variant, 'what': v['what'],
        'plan': 'PLACEMENT_PRECISION_PLAN_20261019.md', 'user_authorization':
            '2026-10-20 user: "四卡可以暂定给精度实验" (GPU0-3 tentatively to the precision experiments); E6 label/state '
            'rewrite approved 2026-10-19 (AGENTS.md 补充批准 item 1, must be declared in the method description)',
        'recipe': 'E1 = ' + E1_NAME, 'differences_from_E1': v['differences_from_E1'], 'data_seed': v['seed'],
        'init_params': str(G42_15000), 'trainer': 'aux/train_aux.py' if v['trainer'] == 'aux' else 'comparison_pi05_v3.py',
        'control_run': v.get('compare'), 'wrapper': str(HERE / 'train_b2.py'), 'wrapper_sha256': sha256(HERE / 'train_b2.py'),
        'pinned_sha256': PINNED, 'runs_root': str(runs_root), 'launcher': str(HERE / 'run_b2.sh'),
    }
    if v['trainer'] == 'aux':
        block['aux_beta'] = v['beta']
        block['aux_ratio_target_intended'] = v['ratio_target']
        if v['beta'] != 'auto':
            block['aux_beta_rule'] = f'2 x {AUX_REF} calibrated beta ({AUX_REF_BETA!r}) = {v["beta"]!r}'
    if variant == 'e6s43':
        block['census_decision'] = census_decision()
    return block


def aux_argv(variant, name, deadline, runs_root):
    v = VARIANTS[variant]
    runs_root = Path(runs_root)
    argv = ['--name', name, '--seed', str(v['seed'])] + AUX_E1_ARGS + ['--aux-compare-run', v['compare'], '--step1-rtol', STEP1_RTOL]
    if v['beta'] == 'auto':
        argv += ['--aux-beta', 'auto', '--aux-ratio-target', str(v['ratio_target'])]
    else:
        argv += ['--aux-beta', repr(float(v['beta']))]
    jax_cache = JAX_CACHE if runs_root.resolve() == HERE else runs_root / 'jax-cache'
    argv += ['--deadline-utc', deadline, '--runs-dir', str(runs_root / 'runs'), '--jax-cache', str(jax_cache)]
    return argv


def v3_recipe(variant, E6M):
    recipe = list(E6M.E1_RECIPE)
    recipe[recipe.index('--seed') + 1] = str(VARIANTS[variant]['seed'])
    return recipe


def check_v3_config(value, variant, e1_config, E6M):
    """The comparison_pi05_v3 config of a batch-2 run equals E1's on every recipe key except the data seed."""
    seed = VARIANTS[variant]['seed']
    for k in E6M.E1_KEYS:
        if k == 'seed':
            assert value['seed'] == seed and e1_config['seed'] == 42, f'seed {value["seed"]!r} (expected {seed})'
        else:
            assert value[k] == e1_config[k], f'recipe differs from E1 in {k}: {value[k]!r} != {e1_config[k]!r}'
    for k in ('protocol_sha', 'tokenizer_sha256', 'train_windows', 'padded_windows', 'transition_windows'):
        assert value[k] == e1_config[k], f'{k} differs from E1: {value[k]!r} != {e1_config[k]!r}'
    return True


def _parse_shim(argparse_module):
    class Parser(argparse_module.ArgumentParser):
        def parse_args(self, args=None, namespace=None):
            raise DryStop(super().parse_args(args, namespace))
    return types.SimpleNamespace(ArgumentParser=Parser)


def run(variant, name, deadline, runs_root=HERE, data=None, dry=None, extra_argv=()):
    """dry=None: the real run. dry='parse': stop at the trainer's own parse_args (DryStop(namespace)).
    dry='compare' (train_aux only): stop right after the data, the batch probes and the control-run comparison
    (hyperparameters + normalization), before the model is built."""
    v = VARIANTS[variant]
    verify_pinned()
    runs_root = Path(runs_root)
    if v['trainer'] == 'aux':
        return _run_aux(variant, name, deadline, runs_root, data, dry, extra_argv)
    assert dry in (None, 'parse') and not extra_argv
    return _run_v3(variant, name, deadline, runs_root, data, dry)


def _run_aux(variant, name, deadline, runs_root, data, dry, extra_argv):
    v = VARIANTS[variant]
    TA = import_ta()
    E6M = import_e6() if v['data'] == 'e6' else None
    if data is None:
        data = make_data(variant, E6M=E6M, TA=TA)
    block = b2_block(variant, name, runs_root)
    saved = {k: getattr(TA, k) for k in ('TrainValData', 'write_json', 'model_config_for', 'argparse')}
    original_write_json = saved['write_json']

    def write_json(path, value):
        path = Path(path)
        if path.name == 'config.json':
            value = {**value, 'batch2': block}
            if v['data'] == 'e6':
                value['e6_data'] = E6M.e6_block(types.SimpleNamespace(val_labels='relabeled', data='e6'), data)
                value['data_access'] = ('train_e6.RelabelData: prepared_relabel_v6/train + prepared_relabel_v6/validation_eval, '
                                        "E1's pi_normalization.npz pinned; test split never opened")
            if v['beta'] != 'auto' and value.get('aux_src'):
                assert value['aux_src']['beta'] == v['beta'], (value['aux_src']['beta'], v['beta'])
        elif path.name == 'aux_start.json' and v['beta'] != 'auto':
            cal = value['calibration']
            value = {**value, 'batch2_ratio': {
                'intended_ratio': v['ratio_target'], 'realized_ratio': cal['realized_ratio'], 'beta': cal['beta'],
                'reference_beta': AUX_REF_BETA, 'reference_run': AUX_REF,
                'within_5pct_of_intended': abs(cal['realized_ratio'] - v['ratio_target']) <= 0.05 * v['ratio_target']}}
        return original_write_json(path, value)

    def stop_before_model(*_a, **_k):
        raise DryStop('reached the model build: data, batch probes and control-run comparison passed')

    TA.TrainValData = lambda: data
    TA.write_json = write_json
    if dry == 'parse':
        TA.argparse = _parse_shim(saved['argparse'])
    elif dry == 'compare':
        TA.model_config_for = stop_before_model
    else:
        assert dry is None, dry
    argv = aux_argv(variant, name, deadline, runs_root) + list(extra_argv)
    sys.argv = ['train_aux.py'] + argv
    print('B2_TRAIN', json.dumps({'variant': variant, 'trainer': 'aux/train_aux.py', 'argv': argv, 'dry': dry}), flush=True)
    try:
        return TA.main()
    finally:
        for k, f in saved.items():
            setattr(TA, k, f)


def _run_v3(variant, name, deadline, runs_root, data, dry):
    v = VARIANTS[variant]
    E6M = import_e6()
    v3 = E6M.v3
    if data is None:
        data = make_data(variant, E6M=E6M)
    (runs_root / 'runs').mkdir(parents=True, exist_ok=True)
    link = runs_root / 'data_protocol.sha256'
    try:                       # e1twin and e6s43 start seconds apart and share this link
        link.symlink_to(C / 'data_protocol.sha256')
    except FileExistsError:
        pass
    assert link.read_text() == (C / 'data_protocol.sha256').read_text()
    e1_config = json.loads((C / 'runs' / E1_NAME / 'config.json').read_text())
    block = b2_block(variant, name, runs_root)
    saved = {k: getattr(v3, k) for k in ('R', 'Data', 'write_json', 'argparse')}
    original_write_json = saved['write_json']

    def write_json(path, value):
        if Path(path).name == 'config.json':
            check_v3_config(value, variant, e1_config, E6M)
            value = {**value, 'batch2': block}
            if v['data'] == 'e6':
                value['e6'] = E6M.e6_block(types.SimpleNamespace(val_labels='relabeled', data='e6'), data)
            else:
                value['data_access'] = ("train_e6.RelabelData(ORIGINAL, ORIGINAL) ('e1ref'): comparison/prepared train + "
                                        "validation only, E1's pi_normalization.npz pinned; test split never opened")
        original_write_json(path, value)

    v3.R = runs_root          # run dir runs_root/runs/<name>, compile cache runs_root/jax-cache; data roots are absolute
    v3.Data = lambda: data
    v3.write_json = write_json
    if dry == 'parse':
        v3.argparse = _parse_shim(saved['argparse'])
    sys.argv = ['comparison_pi05_v3.py', '--name', name, '--deadline-utc', deadline] + v3_recipe(variant, E6M)
    print('B2_TRAIN', json.dumps({'variant': variant, 'trainer': 'comparison_pi05_v3.py', 'argv': sys.argv[1:],
                                  'runs_root': str(runs_root), 'dry': dry}), flush=True)
    try:
        return v3.main()
    finally:
        for k, f in saved.items():
            setattr(v3, k, f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--variant', choices=sorted(VARIANTS), required=True)
    ap.add_argument('--name', default=None)
    ap.add_argument('--deadline-utc', default=None)
    ap.add_argument('--print-name', action='store_true')
    ap.add_argument('--cpu-tiny-test', metavar='SCRATCH_ROOT', default=None)
    a = ap.parse_args(argv)
    v = VARIANTS[a.variant]
    if a.print_name:
        print(v['name'])
        return
    assert a.deadline_utc, '--deadline-utc required'
    name = a.name or v['name']
    if a.cpu_tiny_test:
        assert v['trainer'] == 'aux', 'tiny CPU test exists for the train_aux.py variants only'
        assert os.environ.get('AUX_TINY_TEST') == '1' and os.environ.get('JAX_PLATFORMS') == 'cpu', 'AUX_TINY_TEST=1 JAX_PLATFORMS=cpu'
        root = Path(a.cpu_tiny_test).resolve()
        assert str(root).startswith(str(HERE / 'scratch') + os.sep), 'tiny tests write under batch2/scratch only'
        extra = ['--steps', '2', '--eval-every', '2', '--aux-compare-ignore', 'steps,eval_every', '--aux-prefit-steps', '2',
                 '--aux-prefit-warmup', '1', '--aux-head-warmup', '1', '--aux-gate-step', '2', '--aux-calib-batches', '1',
                 '--step1-rtol', '1e12', '--no-save']
        return run(a.variant, name, a.deadline_utc, runs_root=root, extra_argv=extra)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('0', '1', '2', '3'), 'batch-2 runs use GPU0-3 only (start them with run_b2.sh)'
    assert '--xla_gpu_enable_triton_gemm=false' in os.environ.get('XLA_FLAGS', ''), 'triton gemm must be off (E1 environment)'
    assert name == v['name'], f'run name must be the registered one ({v["name"]})'
    assert not (HERE / 'runs' / name).exists(), f'run {name} exists'
    return run(a.variant, name, a.deadline_utc)


if __name__ == '__main__':
    main()
