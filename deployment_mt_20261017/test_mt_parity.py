"""Parity of serve_mt.py with the trainer's own prediction path, all six tasks (one GPU, one process, no server/port).

Reference = train_mt.py's own code, not a re-implementation: train_mt.py cannot be imported off GPU7 (module-level GPU7
guard and forced environment), so its sha256 is checked against the run's config.json, it is parsed with `ast`, and only
the needed module-level constants/functions/classes (MTData, protocol_integrity, quantile_norm, task_stats, ...) plus the
statements model_config / mesh / ds and the nested functions make_sampler / evaluate / restore_params of _main are
executed (with their original filename and line numbers) in one namespace. MTData is built on the real protocol and
norms (asserts the norms re-derive from the train split; tokenizes every frame). The trainer model is restored by its
restore_params(30000); serve_mt.MTPredictor loads its own copy.

Inputs: trainer = data.batch(windows) from prepared/ (dataset-orientation images, as trained); server = official-format
observations rebuilt from the raw HDF5 frames (mt_testlib.official_observation: static cameras rotated to the delivered
orientation, joints/grippers from qpos, documented instruction) through MTCandidate (frozen validation, camera fix,
PIL resize, prompt rule, state mapping).
Gates (tolerance --tol, default 1e-6; 0.0 expected):
  G0  every validation window (eval_windows(N)): server pre-model images, state, prompt and the whole model Observation
      equal the trainer's data.batch([w]) byte for byte;
  G1  batch 8, exactly evaluate()'s batches/padding/keys 100+offset: server MTPredictor.predict vs the trainer's
      evaluate() predictions (captured through its metrics call);
  G2  the per-task metrics of the server predictions (and of the re-run trainer evaluate) vs the numbers recorded on
      GPU7 at step 30000 (best_metrics.json for N=4, final_metrics.json full_validation for N=16) - reported; a
      difference here can only come from cross-process/cross-GPU kernel choice;
  G3  batch 1, serving path: per task the windows at in-task offsets 0, 8, 16, 24: MTCandidate.raw/infer(official obs,
      sample_seed) vs the trainer at batch 1 with the same derived key (and the bounded chunk vs the clipped trainer
      chunk); also server vs trainer at batch 1 with key 100+offset. Not gated: trainer batch 1 vs batch 8 row 0 (same
      noise; measures batch-shape kernel differences only);
  Controls (must differ by > 100 x tol): dataset-orientation images sent to the camera-fixed server; the sibling
      task_variant (other layer count: prompt suffix and mask change); the V2 single-task Task3-2 mask
      (comparison/norms.npz) instead of the per-task mask (equal for Task3-2 itself, reported);
  Track gate: with the official Task3-2 track the same candidate rejects every other variant (invalid_task_variant)
      and returns identical actions for Task3-2.
Writes tests/parity_<tag>.json and tests/wire_reference_<tag>.npz (bounded trainer chunks + seeds for the over-the-wire
check in test_mt_protocol.py).
"""
import sys
sys.dont_write_bytecode = True
import ast  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import builtins  # noqa: E402
import hashlib  # noqa: E402
import argparse  # noqa: E402
import pathlib  # noqa: E402
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve_mt as S  # noqa: E402  (environment, idle-GPU guard, openpi imports)
from serve_mt import np, jax, nnx, M, pi0_config, sharding, tokenizer, A, mt_prompt, B, MT  # noqa: E402
from comparison_pi05 import metrics as METRICS  # noqa: E402  (what train_mt.py calls `metrics`)
import mt_testlib as L  # noqa: E402

TRAIN = MT / 'train_mt.py'
TOP = {'TASKS', 'T32', 'CAMERAS', 'Q_KEYS', 'HORIZON', 'DIMS', 'PAD', 'MAX_TOKENS', 'ACTIVE_PTP', 'EVAL_BATCH',
       'SUMMARY_KEYS', 'TOKENIZER_SHA', 'sha256_file', 'count', 'task_stats', 'quantile_norm', 'dataset_instruction',
       'protocol_integrity', 'apply_lighting', 'MTData'}
IN_MAIN = {'model_config', 'mesh', 'ds', 'make_sampler', 'evaluate', 'restore_params'}


def defined(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return set()


def trainer_code(cfg, metrics_fn):
    raw = TRAIN.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == cfg['code_sha256']['train_mt.py'], 'train_mt.py changed since the run'
    tree = ast.parse(raw.decode(), str(TRAIN))
    top = [n for n in tree.body if defined(n) & TOP]
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_main')
    inner = [n for n in main.body if defined(n) & IN_MAIN]
    for group, nodes in ((TOP, top), (IN_MAIN, inner)):
        names = [x for n in nodes for x in defined(n) if x in group]
        assert sorted(names) == sorted(group), (sorted(group - set(names)), names)   # each defined exactly once
    ns = dict(__builtins__=builtins, __name__='train_mt_extract', np=np, json=json, time=time, hashlib=hashlib,
              Path=pathlib.Path, jax=jax, nnx=nnx, M=M, pi0_config=pi0_config, sharding=sharding, metrics=metrics_fn,
              mt_prompt=mt_prompt, MT=MT, ROOT=B)
    exec(compile(ast.Module(body=top, type_ignores=[]), str(TRAIN), 'exec'), ns)
    exec(compile(ast.Module(body=inner, type_ignores=[]), str(TRAIN), 'exec'), ns)
    return ns, dict(sha256=digest, module_level=[[n.lineno, n.end_lineno, sorted(defined(n))] for n in top],
                    from__main=[[n.lineno, n.end_lineno, sorted(defined(n))] for n in inner])


def tree_equal(a, b):
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    return ta == tb and len(la) == len(lb) and all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def mx(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def main(a):
    t_start = time.monotonic()
    out_dir = HERE / 'tests'
    out_dir.mkdir(exist_ok=True)
    run = S.RUN_DEFAULT
    cfg = json.loads((run / 'config.json').read_text())
    captured = []

    def capture_metrics(predicted, actions, states, norm):
        captured.append(np.array(predicted, copy=True))
        return METRICS(predicted, actions, states, norm)
    ns, extracted = trainer_code(cfg, capture_metrics)
    tok = tokenizer.PaligemmaTokenizer(max_len=ns['MAX_TOKENS'])
    assert ns['sha256_file'](S.TOKENIZER) == ns['TOKENIZER_SHA']
    t0 = time.monotonic()
    data = ns['MTData'](MT / 'data_protocol_mt.json', MT / 'norms_mt.npz', tok)
    ns['data'] = data
    data_seconds = time.monotonic() - t0
    assert data.tasks == S.TASKS and S.sha(MT / 'norms_mt.npz') == S.sha(run / 'norms_mt.npz')

    # Trainer model (its restore_params) and the server's own model.
    step = json.loads((run / 'best_metrics.json').read_text())['step']
    ns['run'], ns['total'] = run, cfg['params']
    graph_t, params_t = ns['restore_params'](step)
    sampler_t = ns['make_sampler'](graph_t)
    pred = S.MTPredictor(run, 'best')
    owner = S.gpu_owner_check()
    track6 = L.load_track(HERE / 'test_track_task123_local.json')
    track32 = L.load_track(S.H / 'task3-2_track_10hz.json')
    stub = dict(policy_id='parity-test', artifact_identity='sha256:parity-test', track_sha256='-')
    c6, c32 = S.MTCandidate.build(track6, stub, pred), S.MTCandidate.build(track32, stub, pred)
    instr = {v['id']: v['instruction'] for v in track6['variants']}
    assert all(instr[t] == mt_prompt.official_instruction(t) for t in data.tasks)
    windows = data.eval_windows(a.windows_per_episode)

    # G0: inputs, every window.
    t0 = time.monotonic()
    server_in, g0 = {}, {t: dict(windows=0, images_equal=0, state_equal=0, prompt_equal=0, observation_equal=0)
                         for t in data.tasks}
    raw_index = {}
    for w in windows:
        t, e, i = w
        obs, idx = L.official_observation(track6, t, e, i, instr[t])
        raw_index[w] = idx
        rgb, st, tasks, prompts = c6.model_inputs(obs)
        server_in[w] = (rgb[0], st[0], prompts[0])
        ref_obs, _ = data.batch([w])
        g = g0[t]
        g['windows'] += 1
        g['images_equal'] += int(np.array_equal(rgb[0], data.items[t, e]['images'][i]))
        g['state_equal'] += int(st.dtype == np.float32 and np.array_equal(st[0], data.items[t, e]['state'][i]))
        g['prompt_equal'] += int(tasks == [t] and prompts[0] == data.prompts[t])
        g['observation_equal'] += int(tree_equal(pred.observation(rgb, st, prompts), ref_obs))
    g0_ok = all(g['windows'] == g['images_equal'] == g['state_equal'] == g['prompt_equal'] == g['observation_equal']
                for g in g0.values())
    g0_seconds = time.monotonic() - t0

    # G1: batch 8, the trainer's evaluate() itself vs the server predictor on the server inputs.
    t0 = time.monotonic()
    res_t = ns['evaluate'](sampler_t, params_t, windows)
    assert len(captured) == len(data.tasks)
    trainer_pred = dict(zip(data.tasks, captured))
    srv_pred, g1 = {}, {}
    for t in data.tasks:
        tw = [w for w in windows if w[0] == t]
        preds = []
        for offset in range(0, len(tw), ns['EVAL_BATCH']):
            subset = tw[offset:offset + ns['EVAL_BATCH']]
            padded = subset + [subset[-1]] * (ns['EVAL_BATCH'] - len(subset))
            out = pred.predict(np.stack([server_in[w][0] for w in padded]), np.stack([server_in[w][1] for w in padded]),
                               [t] * len(padded), [server_in[w][2] for w in padded], jax.random.key(100 + offset))
            preds.append(out[:len(subset)])
        srv_pred[t] = np.concatenate(preds)
        g1[t] = mx(srv_pred[t], trainer_pred[t])
    g1_seconds = time.monotonic() - t0

    # G2: recorded numbers (GPU7, during training).
    if a.windows_per_episode == 4:
        recorded, recorded_src = json.loads((run / 'best_metrics.json').read_text()), 'best_metrics.json'
    else:
        recorded, recorded_src = json.loads((run / 'final_metrics.json').read_text())['full_validation'], 'final_metrics.json full_validation'
    keys = sorted(k for k in recorded['per_task'][data.tasks[0]] if k != 'windows')
    g2 = {'reference': recorded_src, 'summary_keys': ns['SUMMARY_KEYS'], 'trainer_rerun_vs_recorded': {}, 'server_vs_recorded': {},
          'server_metrics': {}}
    for t in data.tasks:
        tw = [w for w in windows if w[0] == t]
        actions = np.stack([data.items[t, e]['actions'][i:i + ns['HORIZON']] for _, e, i in tw])
        states = np.stack([data.items[t, e]['state'][i] for _, e, i in tw])
        r = METRICS(srv_pred[t], actions, states, data.metric_norm[t])
        r['gripper_mae_mm'] = r['gripper_mae'] * 1000.0
        g2['server_metrics'][t] = {k: float(r[k]) for k in ns['SUMMARY_KEYS']}
        g2['server_vs_recorded'][t] = max(abs(float(r[k]) - recorded['per_task'][t][k]) for k in keys)
        g2['trainer_rerun_vs_recorded'][t] = max(abs(float(res_t['per_task'][t][k]) - recorded['per_task'][t][k]) for k in keys)
    g2['server_mean_normalized_active_mse'] = float(np.mean([g2['server_metrics'][t]['normalized_active_mse'] for t in data.tasks]))
    g2['recorded_mean_normalized_active_mse'] = recorded['mean_normalized_active_mse']
    g2['max_abs_all_metric_keys'] = max(g2['server_vs_recorded'].values())
    g2['within_tol'] = g2['max_abs_all_metric_keys'] <= a.tol

    # G3: batch 1, serving path, plus controls and the Task3-2-track gate.
    v2 = dict(np.load(B / 'comparison/norms.npz'))
    q, ds = data.q, ns['ds']

    def trainer_b1(w, key):
        t = w[0]
        observation, _ = data.batch([w])
        out = np.asarray(sampler_t(params_t, key, jax.device_put(observation, ds)))
        predicted = out[:1, :, :ns['DIMS']] * q['action_scale'] + q['action_center']
        predicted[:, :, ~data.active[t]] = data.action_mean[t][~data.active[t]]
        return predicted[0]
    rows, wire, latencies = [], [], []
    for k_t, t in enumerate(data.tasks):
        tw = [w for w in windows if w[0] == t]
        for offset in (0, 8, 16, 24):
            w = tw[offset]
            _, e, i = w
            rgb, st, prompt = server_in[w]
            k100 = jax.random.key(100 + offset)
            t1 = trainer_b1(w, k100)
            s1 = pred.predict(rgb[None], st[None], [t], [prompt], k100)[0]
            base = 1000 + 10 * k_t + offset // 8
            ss = A.sample_seed(base, 0)
            key = jax.random.fold_in(jax.random.key(ss & 0xffffffff), (ss >> 32) & 0xffffffff)
            ref = trainer_b1(w, key)
            ref_bounded = np.clip(ref[:, :16], c6.lo, c6.hi).astype('<f4')
            obs, _ = L.official_observation(track6, t, e, i, instr[t])
            tic = time.perf_counter()
            act, am = c6.infer(obs, ss)
            latencies.append((time.perf_counter() - tic) * 1000)
            raw = c6.raw(obs, ss)
            obs_d, _ = L.official_observation(track6, t, e, i, instr[t], orientation='dataset')
            unmasked = pred.unmasked(rgb[None], st[None], [prompt], key)[0]
            v2_out = unmasked.copy()
            v2_out[:, ~v2['active']] = v2['action_mean'][~v2['active']]
            try:
                r32 = c32.raw(obs, ss)
                track32 = dict(accepted=True, equal_to_six_variant_track=bool(np.array_equal(r32, raw)))
            except ValueError as exc:
                track32 = dict(accepted=False, error=str(exc))
            rows.append(dict(
                task=t, episode=e, frame=i, raw_hdf5_index=raw_index[w], in_task_offset=offset, base_seed=base, sample_seed=ss,
                serving_raw_vs_trainer_b1=mx(raw, ref), serving_bounded_vs_trainer_clipped=mx(act, ref_bounded),
                bounded_dtype=act.dtype.str, bounded_shape=list(act.shape), action_metadata=am,
                server_vs_trainer_b1_key100=mx(s1, t1), info_trainer_b1_vs_b8_row0=mx(t1, trainer_pred[t][offset]),
                control_dataset_orientation=mx(c6.raw(obs_d, ss), ref),
                control_sibling_variant=dict(variant=L.SIBLING[t], max_abs=mx(c6.raw(dict(obs, task_variant=L.SIBLING[t]), ss), ref)),
                control_v2_single_task_mask=mx(v2_out, ref), task32_track=track32))
            wire.append((t, e, i, base, ref_bounded))
    gated = ['serving_raw_vs_trainer_b1', 'serving_bounded_vs_trainer_clipped', 'server_vs_trainer_b1_key100']
    g3_max = {k: max(r[k] for r in rows) for k in gated}
    controls = {
        'dataset_orientation_min': min(r['control_dataset_orientation'] for r in rows),
        'sibling_variant_min': min(r['control_sibling_variant']['max_abs'] for r in rows),
        'v2_mask_min_tasks_other_than_task3_2': min(r['control_v2_single_task_mask'] for r in rows if r['task'] != ns['T32']),
        'v2_mask_task3_2_max': max(r['control_v2_single_task_mask'] for r in rows if r['task'] == ns['T32'])}
    track32_ok = all((r['task32_track'] == dict(accepted=True, equal_to_six_variant_track=True)) if r['task'] == ns['T32']
                     else (r['task32_track'] == dict(accepted=False, error='invalid_task_variant')) for r in rows)
    bogus = dict(L.official_observation(track6, *tw[0], instr[tw[0][0]])[0], task_variant='task4-2_full_tower_pushdown_2')
    try:
        c6.infer(bogus, 1)
        bogus_result = 'accepted'
    except ValueError as exc:
        bogus_result = str(exc)
    floor = 100 * max(a.tol, 1e-7)
    passed = dict(
        g0_inputs_identical=g0_ok,
        g1_batch8_within_tol=max(g1.values()) <= a.tol,
        g3_serving_within_tol=all(v <= a.tol for v in g3_max.values()),
        g3_bounded_shape_dtype=all(r['bounded_shape'] == [16, 16] and r['bounded_dtype'] == '<f4' for r in rows),
        controls_differ=controls['dataset_orientation_min'] > floor and controls['sibling_variant_min'] > floor
        and controls['v2_mask_min_tasks_other_than_task3_2'] > floor,
        task32_track_gate=track32_ok, untrained_variant_rejected=bogus_result == 'invalid_task_variant')
    np.savez(out_dir / f'wire_reference_{a.tag}.npz', task=np.array([x[0] for x in wire]), episode=np.array([x[1] for x in wire]),
             frame=np.array([x[2] for x in wire]), base_seed=np.array([x[3] for x in wire]), reference=np.stack([x[4] for x in wire]))
    result = dict(
        scope='GPU parity of serve_mt.py (in-process MTPredictor/MTCandidate) against train_mt.py\'s own prediction path '
              'on validation windows; static demonstration inputs, not a closed-loop result',
        run=run.name, checkpoint_step=step, tol=a.tol, windows_per_episode=a.windows_per_episode, windows=len(windows),
        trainer_code=extracted, tokenizer_sha256=ns['TOKENIZER_SHA'], gpu=S.GPU_INFO, gpu_owner_check=owner,
        env={k: S.os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'XLA_FLAGS', 'XLA_PYTHON_CLIENT_MEM_FRACTION']},
        jax=jax.__version__, g0=g0, g1_max_abs_per_task=g1, g2=g2, g3_max=g3_max, g3_rows=rows, controls=controls,
        untrained_variant_task4_2=bogus_result, passed=passed, all_passed=all(passed.values()),
        trainer_evaluate_mean_normalized_active_mse=res_t['mean_normalized_active_mse'],
        serving_latency_ms=dict(min=min(latencies), median=float(np.median(latencies)), max=max(latencies)),
        seconds=dict(data=data_seconds, g0=g0_seconds, g1=g1_seconds, total=time.monotonic() - t_start),
        device_memory=jax.devices()[0].memory_stats())
    path = out_dir / f'parity_{a.tag}.json'
    path.write_text(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    print('MT_PARITY', json.dumps(dict(path=str(path), passed=passed, g1=max(g1.values()), g3=g3_max, g2=g2['max_abs_all_metric_keys'],
                                        controls=controls)), flush=True)
    sys.exit(0 if result['all_passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--windows-per-episode', type=int, choices=[4, 16], default=4)
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--tag', default='w4')
    main(ap.parse_args())
