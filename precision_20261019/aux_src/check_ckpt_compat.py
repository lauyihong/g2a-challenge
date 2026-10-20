"""AUX-src: prove a run's checkpoint loads and serves through serve_v4 / serve_v6 unchanged (2026-10-19).
Run through `run_aux.sh compat4 RUN_DIR [best|final]` (GPU4 once GPU4_OPEN exists, flock gpu4.lock, memory fraction 0.25).

Static (no model):
  * config.json carries every field V2Predictor/V3Predictor read (params, protocol_sha == sha256(data_protocol.json),
    state_mode 'recorded', phase_input 'events', phase_constants == pi05_v3_phase.constants());
    <checkpoint>_metrics.json names a step whose checkpoints/<step>/params exists; pi_normalization.npz == E1's (bitwise);
  * orbax metadata of the checkpoint == E1's final checkpoint metadata: same parameter paths, shapes and dtypes, and
    the only entry of checkpoints/<step>/ is params/ (the AUX head lives apart in aux_head/*.npz).
Functional (GPU4), with the serving code imported unmodified:
  * pi05_v3_policy.V3Predictor(<absolute run path>, checkpoint) restores it (V2Predictor: R / 'runs' / <absolute path>
    is the absolute path, so the run may live in this component's directory);
  * serve_v4.freeze(...) and serve_v6.freeze(..., mode) accept it (manifests written under results/compat/ only);
  * serve_v4.CamFixCandidate and serve_v6.V6Candidate ('sample10', 'zero1') answer serve_v4's own warm-up probe
    (all-zero images, two steps) with finite (16, 16) chunks;
  * fixed real inputs (4 validation approach frames, labels file) -> V3Predictor.predict (sample10, key 0) and the
    zero1 sampler; arrays saved to results/compat/<name>.npz. With --reference-run NAME|PATH the same is computed in
    a subprocess for that run and compared (bit-identical expected when the checkpoint is a re-save of the reference,
    e.g. the 2026-10-19 GPU5 smoke checkpoint vs G42@15000).
The persistent XLA cache is redirected to this directory (never comparison/jax-cache). Nothing outside
evaluation/precision_20261019/aux/ is written. The test split is never opened.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = Path('/nvme4/tower-challenge-training')
V4 = B / 'deployment/task32_v4_20261016'
E5 = B / 'evaluation/precision_20261019/e5'
H = B / 'closed_loop_20261012'
sys.dont_write_bytecode = True
for p in (str(HERE), str(B), str(H), str(V4), str(E5)):
    if p not in sys.path:
        sys.path.insert(0, p)
import aux_common as AC  # noqa: E402
GUARD = AC.TestSplitGuard.install()
import numpy as np  # noqa: E402

E1 = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
OUT = HERE / 'results' / 'compat'
REPORT = {'checks': {}}


def check(name, ok, **info):
    REPORT['checks'][name] = {'ok': bool(ok), **info}
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=AC.json_default)[:1500], flush=True)


def redirect_jax_cache(jax, path):
    """Same as e5_sampling.redirect_jax_cache: every later jax_compilation_cache_dir update (V2Predictor sets the shared
    comparison/jax-cache) is pointed at `path`."""
    path.mkdir(parents=True, exist_ok=True)
    orig = jax.config.update

    def update(name, value):
        return orig(name, str(path) if name == 'jax_compilation_cache_dir' else value)
    jax.config.update = update
    jax.config.update('jax_compilation_cache_dir', str(path))


def run_path(run):
    p = Path(run)
    return p if p.is_absolute() else B / 'comparison' / 'runs' / run


def tree_meta(ckpt):
    """{path: (shape, dtype)} of an orbax params checkpoint, from metadata only (no array is read)."""
    import orbax.checkpoint as ocp
    from flax import traverse_util
    meta = ocp.PyTreeCheckpointer().metadata(ckpt)
    tree = meta.get('params') if isinstance(meta, dict) else getattr(meta, 'tree', meta)['params']
    flat = traverse_util.flatten_dict(tree)
    return {'/'.join(map(str, k)): (tuple(getattr(v, 'shape', ())), str(getattr(v, 'dtype', ''))) for k, v in flat.items()}


def static_checks(run, checkpoint):
    from pi05_v3_phase import constants
    cfg = json.loads((run / 'config.json').read_text())
    need = ('params', 'protocol_sha', 'state_mode', 'phase_input', 'phase_constants')
    proto = AC.sha256(B / 'comparison/data_protocol.json')
    check('config.json has the fields V3Predictor reads, protocol sha == sha256(data_protocol.json), events + recorded state',
          all(k in cfg for k in need) and cfg['protocol_sha'] == proto and cfg['state_mode'] == 'recorded'
          and cfg['phase_input'] == 'events' and cfg['phase_constants'] == constants(),
          missing=[k for k in need if k not in cfg])
    step = json.loads((run / f'{checkpoint}_metrics.json').read_text())['step']
    ck = run / 'checkpoints' / str(step) / 'params'
    entries = sorted(p.name for p in ck.parent.iterdir())
    check(f'{checkpoint}_metrics.json step {step}: checkpoints/{step}/ holds only params/', ck.is_dir() and entries == ['params'],
          entries=entries)
    e1 = B / 'comparison/runs' / E1
    q, q1 = dict(np.load(run / 'pi_normalization.npz')), dict(np.load(e1 / 'pi_normalization.npz'))
    check('pi_normalization.npz == E1 (bitwise)', set(q) == set(q1) and all(np.array_equal(q[k], q1[k]) for k in q))
    mine = tree_meta(ck)
    e1_step = json.loads((e1 / 'final_metrics.json').read_text())['step']
    ref = tree_meta(e1 / 'checkpoints' / str(e1_step) / 'params')
    diff_keys = sorted(set(mine) ^ set(ref))
    diff_spec = sorted(k for k in set(mine) & set(ref) if mine[k] != ref[k])
    # The model itself has 'head' paths (SigLIP's PaliGemma/img/head), so a substring test is wrong (it failed the
    # 2026-10-19 18:12 run with zero differing paths). The AUX head would add top-level keys (or its leaf names
    # ln_scale/w1/b1/w2/b2 at the top level); equality of the key set with E1's already excludes both.
    head_like = sorted(k for k in mine if k.split('/')[0] in ('aux', 'aux_head', 'head', 'ln_scale', 'ln_bias', 'w1', 'b1', 'w2', 'b2'))
    check('checkpoint metadata == E1 final checkpoint: same parameter paths, shapes, dtypes; no AUX head entries',
          not diff_keys and not diff_spec and not head_like,
          leaves=len(mine), differing_paths=diff_keys[:10], differing_specs=diff_spec[:10], head_like=head_like[:10],
          model_paths_containing_head=sorted(k for k in ref if 'head' in k.lower())[:6],
          dtypes=sorted({v[1] for v in mine.values()}))
    heads = sorted(p.name for p in (run / 'aux_head').glob('*.npz')) if (run / 'aux_head').exists() else []
    REPORT['static'] = {'run': str(run), 'checkpoint': checkpoint, 'step': step, 'aux_head_files': heads,
                        'checkpoint_files_sha256': None}
    return step


def fixed_inputs():
    """4 validation approach frames (label file): uint8 images [4,3,224,224,3], raw state [4,18], events features [4,2]."""
    from pi05_v3_phase import episode_features
    d, _ = AC.load_labels()
    va = np.flatnonzero(d['split'] == 'validation')
    rows = va[np.linspace(0, len(va) - 1, 4).astype(int)]
    R = B / 'comparison'
    e1q = dict(np.load(R / 'runs' / E1 / 'pi_normalization.npz'))
    imgs, state, phase, ids = [], [], [], []
    for r in rows:
        e, i = str(d['episode'][r]), int(d['frame'][r])
        imgs.append(np.load(R / 'prepared' / e / 'images.npy', mmap_mode='r')[i])
        state.append(np.load(R / 'prepared' / e / 'state.npy')[i])
        phase.append(episode_features(np.load(R / 'prepared' / e / 'actions.npy'), e1q['action_scale'], 'events')[i])
        ids.append((e, i))
    return np.stack(imgs).astype(np.uint8), np.stack(state).astype(np.float32), np.stack(phase).astype(np.float32), ids


def dump(run, checkpoint, out_npz):
    """Load through V3Predictor, predict on the fixed inputs (sample10 key 0, zero1); save to out_npz."""
    from pi05_v3_policy import V3Predictor, jax
    redirect_jax_cache(jax, HERE / 'jax-cache')
    import jax.numpy as jnp
    import flax.nnx as nnx
    t = time.monotonic()
    pred = V3Predictor(str(run), checkpoint)
    load_s = time.monotonic() - t
    images, state, phase, ids = fixed_inputs()
    a10 = pred.predict(images, state, jax.random.key(0), None, phase)
    graph = pred.graph

    @jax.jit
    def zero1(params, observation):
        model = nnx.merge(graph, params)
        model.eval()
        return model.sample_actions(jax.random.key(0), observation, num_steps=1,
                                    noise=jnp.zeros((observation.state.shape[0], 16, 32), jnp.float32))
    out = np.asarray(zero1(pred.params, jax.device_put(pred.observation(images, state, None, phase))))[:, :, :18]
    z1 = out * pred.q['action_scale'] + pred.q['action_center']
    z1[:, :, ~pred.norm['active']] = pred.norm['action_mean'][~pred.norm['active']]
    np.savez(out_npz, sample10=a10, zero1=z1.astype(np.float32), step=np.int64(pred.step))
    return pred, {'load_seconds': round(load_s, 1), 'step': pred.step, 'inputs': ids,
                  'sample10_finite': bool(np.isfinite(a10).all()), 'zero1_finite': bool(np.isfinite(z1).all())}


def serving_checks(run, checkpoint, pred):
    """serve_v4 / serve_v6 freeze + candidates + serve_v4's warm-up probe, with the predictor already loaded."""
    import serve_v4
    import tower_current_adapter as A
    from pi05_v3_policy import jax
    track_path = H / 'task3-2_track_10hz.json'
    track = json.loads(track_path.read_text())
    probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=track['variants'][0]['id'],
                 instruction=track['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                 gripper_widths_m=np.full(2, .05, dtype='<f4'),
                 images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
    tag = f'{run.name}_{checkpoint}'

    def warm(candidate):
        c = candidate.connection()
        shapes = []
        for i in range(2):
            actions, _ = c.infer(dict(probe, step_index=16 * i, sim_time_s=1.6 * i), A.sample_seed(42, i))
            shapes.append(list(actions.shape))
            assert actions.shape == (16, 16) and np.isfinite(actions).all()
        return shapes
    assert pred.phase_input == 'events' and pred.state_mode == 'recorded'
    try:
        m4 = serve_v4.freeze(str(run), pred, f'aux-compat-{tag}', track_path, OUT / f'{tag}_serve_v4_manifest.json', 100)
        shapes = warm(serve_v4.CamFixCandidate(track, m4, pred, jax, done_hold=100))
        check('serve_v4: freeze() accepts the run; CamFixCandidate(done_hold=100) answers the warm-up probe with (16,16) finite chunks',
              True, identity=m4['artifact_identity'][:23], shapes=shapes, serve_v4_sha256=AC.sha256(V4 / 'serve_v4.py'))
    except Exception as error:
        check('serve_v4 freeze + CamFixCandidate warm-up', False, error=repr(error)[:600], tb=traceback.format_exc()[-1500:])
    if not (E5 / 'serve_v6.py').exists():
        check('serve_v6 present (E5 component)', False, path=str(E5 / 'serve_v6.py'))
        return
    try:
        import serve_v6
        for mode in ('sample10', 'zero1'):
            m6 = serve_v6.freeze(str(run), pred, f'aux-compat-{tag}-{mode}', track_path, OUT / f'{tag}_serve_v6_{mode}_manifest.json', 100, mode)
            shapes = warm(serve_v6.V6Candidate(track, m6, pred, jax, mode, done_hold=100))
            check(f'serve_v6 --inference-mode {mode}: freeze() accepts the run; V6Candidate answers the warm-up probe',
                  True, identity=m6['artifact_identity'][:23], shapes=shapes, serve_v6_sha256=AC.sha256(E5 / 'serve_v6.py'))
    except Exception as error:
        check('serve_v6 freeze + V6Candidate warm-up', False, error=repr(error)[:600], tb=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='absolute run directory, or a name under comparison/runs')
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    ap.add_argument('--reference-run', default=None, help='compare predictions with this run (subprocess)')
    ap.add_argument('--reference-checkpoint', choices=['best', 'final'], default='final')
    ap.add_argument('--dump-only', default=None, help='internal: only write predictions of --run to this npz')
    args = ap.parse_args()
    AC.assert_gpu_env()
    OUT.mkdir(parents=True, exist_ok=True)
    run = run_path(args.run)
    if args.dump_only:
        _, info = dump(run, args.checkpoint, Path(args.dump_only))
        print('DUMP_DONE', json.dumps(info, default=AC.json_default), flush=True)
        return
    tag = f'{run.name}_{args.checkpoint}'
    report_path = OUT / f'compat_{tag}_{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.json'
    REPORT.update(run=str(run), checkpoint=args.checkpoint, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    try:
        ref_npz = code = None
        if args.reference_run:   # first, in its own process, before this process touches the GPU (one model at a time)
            ref = run_path(args.reference_run)
            ref_npz = OUT / f'{tag}_reference_{ref.name}_{args.reference_checkpoint}.npz'
            code = subprocess.run([sys.executable, '-B', '-u', __file__, '--run', str(ref), '--checkpoint', args.reference_checkpoint,
                                   '--dump-only', str(ref_npz)], env=os.environ.copy()).returncode
        static_checks(run, args.checkpoint)
        npz = OUT / f'{tag}_predictions.npz'
        pred, info = dump(run, args.checkpoint, npz)
        check('V3Predictor restores the checkpoint by absolute run path; predict (sample10) and zero1 finite',
              info['sample10_finite'] and info['zero1_finite'], **info)
        serving_checks(run, args.checkpoint, pred)
        del pred
        if args.reference_run:
            a, b = np.load(npz), np.load(ref_npz)
            d10 = float(np.abs(a['sample10'] - b['sample10']).max())
            dz = float(np.abs(a['zero1'] - b['zero1']).max())
            REPORT['reference'] = {'run': str(ref), 'checkpoint': args.reference_checkpoint, 'subprocess_exit': code,
                                   'max_abs_diff_sample10': d10, 'max_abs_diff_zero1': dz, 'bit_identical': d10 == 0.0 and dz == 0.0}
            print('REFERENCE', json.dumps(REPORT['reference']), flush=True)
    except Exception as error:
        check('compat: no exception', False, error=repr(error)[:800], tb=traceback.format_exc()[-3000:])
    REPORT['passed'] = all(c['ok'] for c in REPORT['checks'].values())
    REPORT['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    REPORT['code_sha256'] = {n: AC.sha256(HERE / n) for n in ('check_ckpt_compat.py', 'aux_common.py')}
    REPORT['test_guard_checks'] = GUARD.checked
    report_path.write_text(json.dumps(REPORT, indent=1, default=AC.json_default))
    print('COMPAT', 'PASSED' if REPORT['passed'] else 'FAILED', report_path, flush=True)
    sys.exit(0 if REPORT['passed'] else 1)


if __name__ == '__main__':
    main()
