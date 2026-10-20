"""Test 2a of serve_mt2.py: parity with train_mt_v2.py's OWN prediction path (one GPU, one process, no server, no
port), plus the wire references for test_mt2_protocol.py. Copy-and-extend of deployment/task_mt_20261017/
test_mt_parity.py (that file is not edited).

Reference = train_mt_v2.py's own code, not a re-implementation: its sha256 must equal the run's config.json; it is parsed
with `ast` and only the needed module-level definitions (MTData, protocol_integrity, quantile_norm, task_stats, ...)
plus the statements mesh / ds and the nested functions make_sampler / evaluate of _main are executed (original filename
and line numbers) in one namespace. MTData is built on a TRAIN+VALIDATION view of the real protocol (written to
tests/trainer_view/: the test split emptied, its episodes and audits dropped, prepared_root = comparison_mt/prepared,
the run's norms copied), so no test-split episode is ever opened; MTData still re-derives the norms from the train
split, runs protocol_integrity on that view, computes mt_phase.episode_features for every episode and tokenises every
frame. The model is restored ONCE by serve_mt2.MT2Predictor; the trainer's make_sampler(graph) jit runs on the same
params (the restore code is the trainer's restore_params body; v1 showed equality of the two restores).

Server inputs = official-format observations rebuilt from the raw HDF5 frames of VALIDATION episodes
(mt2_testlib.official_observation: static cameras rotated to the delivered orientation, joints/grippers from qpos,
documented instruction) through MT2Candidate (frozen validation, camfix, PIL resize, prompt rule, state mapping), with
the connection's EpisodeHistory primed with the demonstration commands before the frame (sync(0); returned(actions[:i]);
the request's own sync(i) commits them), i.e. the counters the server computes for a worker that executed exactly the
recorded commands.
Gates (tolerance --tol, default 1e-6; 0.0 expected):
  G0  every validation window (eval_windows(N)): server pre-model images, state, counters, prompt and the whole model
      Observation equal the trainer's data.batch([w]) byte for byte (counters == item['phase'][i]);
  G1  batch 8, exactly evaluate()'s batches/padding/keys 100+offset: server MT2Predictor.predict vs the trainer's
      evaluate() predictions (captured through its metrics call);
  G2  reported only: per-task metrics vs the numbers recorded during training (best_metrics.json for N=4,
      final_metrics.json full_validation for N=16; training evaluated on 4 GPUs);
  G3  batch 1, serving path, both inference modes: per task the windows at in-task offsets 0, 9, 18, 27 (with 4
      windows per episode: window 0..3 of validation episodes 0, 2, 4, 6, i.e. frame 0 and three frames with
      non-trivial counters; the v1 offsets 0, 8, 16, 24 all fell on frame 0):
      MT2Candidate.raw/infer(official obs, sample_seed) vs the trainer: sample10 = trainer batch 1 with the derived key;
      mean8 = mean(trainer batch 1 with key, trainer batch 7 with fold_in(key, 1)) then the task fill; bounded chunk vs
      the clipped trainer chunk;
  Controls (must differ by > 100 x max(tol, 1e-7)): dataset-orientation images; the sibling task_variant; an unprimed
      history (counters [-1,-1,-1]) at frames > 0;
  Track gate: with the official Task3-2 track the same candidate rejects every other variant (invalid_task_variant)
      and returns identical actions for Task3-2; task4-2 is rejected by the six-variant candidate.
Wire references (tests/wire_reference_<tag>.npz, mode --wire-mode): per task two scripted trials on the first
validation episode: 'regular' requests at step 0/16/32 (frames f0+step) and 'partial' at 0/16/21/37 (the worker
executed only 5 commands of one chunk). Computed with a fresh in-process MT2Candidate connection; the counters of every
request are checked independently against mt_phase.features_after(the executed prefix of the returned chunks).
Usage: run_tests_gpu7.sh (flock gpu7b.lock, GPU7 checks) -> python -u test_mt2_parity.py --tag w4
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
import serve_mt2 as S  # noqa: E402  (environment, openpi imports)
from serve_mt2 import np, jax, nnx, M, pi0_config, sharding, tokenizer, A, mt_prompt, mt_phase, B, MT  # noqa: E402
from comparison_pi05 import metrics as METRICS  # noqa: E402  (what train_mt_v2.py calls `metrics`)
import mt2_testlib as L  # noqa: E402

TRAIN = MT / 'train_mt_v2.py'
TOP = {'PHASE_INPUTS', 'SAMPLINGS', 'TASKS', 'T32', 'CAMERAS', 'Q_KEYS', 'HORIZON', 'DIMS', 'PAD', 'MAX_TOKENS',
       'ACTIVE_PTP', 'EVAL_BATCH', 'SUMMARY_KEYS', 'sha256_file', 'count', 'task_stats', 'quantile_norm',
       'dataset_instruction', 'protocol_integrity', 'apply_lighting', 'MTData'}
IN_MAIN = {'mesh', 'ds', 'make_sampler', 'evaluate'}
VIEW = HERE / 'tests/trainer_view'
TRIALS = {'regular': [0, 16, 32], 'partial': [0, 16, 21, 37]}


def defined(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return set()


def trainer_code(cfg, metrics_fn):
    raw = TRAIN.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == cfg['code_sha256']['train_mt_v2.py'] == S.TRAINER_SHA, 'train_mt_v2.py changed since the run'
    tree = ast.parse(raw.decode(), str(TRAIN))
    top = [n for n in tree.body if defined(n) & TOP]
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_main')
    inner = [n for n in main.body if defined(n) & IN_MAIN]
    for group, nodes in ((TOP, top), (IN_MAIN, inner)):
        names = [x for n in nodes for x in defined(n) if x in group]
        assert sorted(names) == sorted(group), (sorted(group - set(names)), names)   # each defined exactly once
    ns = dict(__builtins__=builtins, __name__='train_mt_v2_extract', np=np, json=json, time=time, hashlib=hashlib,
              Path=pathlib.Path, jax=jax, nnx=nnx, M=M, pi0_config=pi0_config, sharding=sharding, metrics=metrics_fn,
              mt_prompt=mt_prompt, mt_phase=mt_phase, MT=VIEW, ROOT=B)
    exec(compile(ast.Module(body=top, type_ignores=[]), str(TRAIN), 'exec'), ns)
    exec(compile(ast.Module(body=inner, type_ignores=[]), str(TRAIN), 'exec'), ns)
    return ns, dict(sha256=digest, module_level=[[n.lineno, n.end_lineno, sorted(defined(n))] for n in top],
                    from__main=[[n.lineno, n.end_lineno, sorted(defined(n))] for n in inner])


def trainer_view(run):
    """Train+validation view of the protocol for MTData (MTData requires protocol and norms inside its MT)."""
    VIEW.mkdir(parents=True, exist_ok=True)
    p = json.loads((MT / 'data_protocol_mt.json').read_text())
    dropped = 0
    for t, spec in p['tasks'].items():
        test = set(spec['split']['test'])
        dropped += len(test)
        spec['split']['test'] = []
        spec['episodes'] = [e for e in spec['episodes'] if e not in test]
        p['audits'] = [a for a in p['audits'] if not (a.get('task') == t and a.get('episode') in test)]
    p['prepared_root'] = str(MT / 'prepared')
    p['serve_mt2_test_view'] = ('derived from comparison_mt/data_protocol_mt.json for test_mt2_parity.py: test split '
                                'emptied, its episodes and audits dropped; never used for training')
    (VIEW / 'data_protocol_mt.json').write_text(json.dumps(p))
    (VIEW / 'norms_mt.npz').write_bytes((run / 'norms_mt.npz').read_bytes())
    assert S.sha(VIEW / 'norms_mt.npz') == S.sha(run / 'norms_mt.npz')
    return dropped


def tree_equal(a, b):
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    return ta == tb and len(la) == len(lb) and all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def mx(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def prime(conn, actions, frame):
    """History of a worker that executed exactly the recorded commands 0..frame-1 (committed by the request's sync)."""
    conn.on_reset('prime')
    conn.history.sync(0)
    if frame:
        conn.history.returned(np.asarray(actions[:frame]))


def main(a):
    t_start = time.monotonic()
    out_dir = HERE / 'tests'
    run = pathlib.Path(a.run)
    cfg = json.loads((run / 'config.json').read_text())
    gpu = S.gpu_guard()
    captured = []

    def capture_metrics(predicted, actions, states, norm):
        captured.append(np.array(predicted, copy=True))
        return METRICS(predicted, actions, states, norm)
    ns, extracted = trainer_code(cfg, capture_metrics)
    dropped = trainer_view(run)
    tok = tokenizer.PaligemmaTokenizer(max_len=ns['MAX_TOKENS'])
    t0 = time.monotonic()
    data = ns['MTData'](VIEW / 'data_protocol_mt.json', VIEW / 'norms_mt.npz', tok, phase_input='events', sampling='proportional')
    ns['data'] = data
    data_seconds = time.monotonic() - t0
    assert data.tasks == S.TASKS and data.state_dims == S.STATE_DIMS and data.state_pad == S.STATE_PAD
    assert all(not data.split[t]['test'] for t in data.tasks)

    pred = S.MT2Predictor(run, 'final')
    owner = S.gpu_owner_check(gpu)
    assert pred.step == json.loads((run / 'final_metrics.json').read_text())['step']
    sampler_t = ns['make_sampler'](pred.graph)
    params, ds, q = pred.params, ns['ds'], data.q
    track6 = L.load_track(HERE / 'test_track_task123_local.json')
    track32 = L.load_track(S.H / 'task3-2_track_10hz.json')
    stub = dict(policy_id='parity-test', artifact_identity='sha256:parity-test', track_sha256='-')
    cand = {m: S.MT2Candidate.build(track6, stub, pred, m) for m in S.MODES}
    c32 = S.MT2Candidate.build(track32, stub, pred, 'sample10')
    instr = {v['id']: v['instruction'] for v in track6['variants']}
    assert all(instr[t] == mt_prompt.official_instruction(t) for t in data.tasks)
    windows = data.eval_windows(a.windows_per_episode)
    for t, e, _ in windows:
        assert L.allowed(t, e) == 'validation'

    # G0: inputs, every window.
    t0 = time.monotonic()
    server_in, raw_index = {}, {}
    g0 = {t: dict(windows=0, images_equal=0, state_equal=0, counters_equal=0, prompt_equal=0, observation_equal=0)
          for t in data.tasks}
    for w in windows:
        t, e, i = w
        obs, idx = L.official_observation(track6, t, e, i, instr[t])
        raw_index[w] = idx
        c = cand['sample10'].connection()
        prime(c, data.items[t, e]['actions'], i)
        rgb, st, feat, tasks, prompts = c.model_request(obs)
        assert c.history.executed == i and c.history.anomalies == 0
        server_in[w] = (rgb[0], st[0], feat[0], prompts[0])
        ref_obs, _ = data.batch([w])
        g = g0[t]
        g['windows'] += 1
        g['images_equal'] += int(np.array_equal(rgb[0], data.items[t, e]['images'][i]))
        g['state_equal'] += int(st.dtype == np.float32 and np.array_equal(st[0], data.items[t, e]['state'][i]))
        g['counters_equal'] += int(feat.dtype == np.float32 and np.array_equal(feat[0], data.items[t, e]['phase'][i]))
        g['prompt_equal'] += int(tasks == [t] and prompts[0] == data.prompts[t])
        g['observation_equal'] += int(tree_equal(pred.observation(rgb, st, feat, prompts), ref_obs))
    g0_ok = all(g['windows'] == g['images_equal'] == g['state_equal'] == g['counters_equal'] == g['prompt_equal']
                == g['observation_equal'] for g in g0.values())
    counters_nontrivial = int(sum(not np.all(server_in[w][2] == -1) for w in windows))
    g0_seconds = time.monotonic() - t0

    # G1: batch 8, the trainer's evaluate() itself vs the server predictor on the server inputs.
    t0 = time.monotonic()
    res_t = ns['evaluate'](sampler_t, params, windows)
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
                               np.stack([server_in[w][2] for w in padded]), [t] * len(padded),
                               [server_in[w][3] for w in padded], jax.random.key(100 + offset))
            preds.append(out[:len(subset)])
        srv_pred[t] = np.concatenate(preds)
        g1[t] = mx(srv_pred[t], trainer_pred[t])
    g1_seconds = time.monotonic() - t0

    # G2: recorded numbers (reported only).
    if a.windows_per_episode == 4:
        recorded, recorded_src = json.loads((run / 'best_metrics.json').read_text()), 'best_metrics.json'
    else:
        recorded, recorded_src = json.loads((run / 'final_metrics.json').read_text())['full_validation'], 'final_metrics.json full_validation'
    g2 = {'reference': recorded_src, 'recorded_step': recorded.get('step', pred.step), 'trainer_rerun_vs_recorded': {},
          'server_vs_recorded': {}}
    if recorded.get('step', pred.step) == pred.step:
        keys = sorted(k for k in recorded['per_task'][data.tasks[0]] if k != 'windows')
        for t in data.tasks:
            tw = [w for w in windows if w[0] == t]
            actions = np.stack([data.items[t, e]['actions'][i:i + ns['HORIZON']] for _, e, i in tw])
            states = np.stack([data.items[t, e]['state'][i] for _, e, i in tw])
            r = METRICS(srv_pred[t], actions, states, data.metric_norm[t])
            r['gripper_mae_mm'] = r['gripper_mae'] * 1000.0
            g2['server_vs_recorded'][t] = max(abs(float(r[k]) - recorded['per_task'][t][k]) for k in keys)
            g2['trainer_rerun_vs_recorded'][t] = max(abs(float(res_t['per_task'][t][k]) - recorded['per_task'][t][k]) for k in keys)
        g2['recorded_mean_normalized_active_mse'] = recorded['mean_normalized_active_mse']
    g2['trainer_rerun_mean_normalized_active_mse'] = res_t['mean_normalized_active_mse']

    # G3: batch 1, serving path, both modes, plus controls and the Task3-2-track gate.
    def trainer_unmasked(ws, key):
        observation, _ = data.batch(ws)
        out = np.asarray(sampler_t(params, key, jax.device_put(observation, ds)))
        return out[:, :, :ns['DIMS']] * q['action_scale'] + q['action_center']

    def trainer_fill(predicted, t):     # train_mt_v2.py:1734
        predicted = np.array(predicted, copy=True)
        predicted[:, :, ~data.active[t]] = data.action_mean[t][~data.active[t]]
        return predicted

    def served(mode, obs, ss, w, primed=True, call='infer'):
        c = cand[mode].connection()
        if primed:
            prime(c, data.items[w[0], w[1]]['actions'], w[2])
        else:
            c.on_reset('unprimed')
        return c.infer(obs, ss) if call == 'infer' else c.raw(obs, ss)

    rows, latencies = [], {m: [] for m in S.MODES}
    lo, hi = cand['sample10'].lo, cand['sample10'].hi
    for k_t, t in enumerate(data.tasks):
        tw = [w for w in windows if w[0] == t]
        for offset in (0, 9, 18, 27):
            w = tw[offset]
            _, e, i = w
            base = 1000 + 10 * k_t + offset // 9
            ss = A.sample_seed(base, 0)
            key = jax.random.fold_in(jax.random.key(ss & 0xffffffff), (ss >> 32) & 0xffffffff)
            tb1 = trainer_unmasked([w], key)
            tb7 = trainer_unmasked([w] * 7, jax.random.fold_in(key, 1))
            ref = {'sample10': trainer_fill(tb1, t)[0],
                   'mean8': trainer_fill(np.concatenate([tb1, tb7]).mean(0).astype('<f4')[None], t)[0]}
            obs, _ = L.official_observation(track6, t, e, i, instr[t])
            row = dict(task=t, episode=e, frame=i, raw_hdf5_index=raw_index[w], in_task_offset=offset, base_seed=base,
                       sample_seed=ss, counters=server_in[w][2].tolist())
            for m in S.MODES:
                tic = time.perf_counter()
                act, am = served(m, obs, ss, w)
                latencies[m].append((time.perf_counter() - tic) * 1000)
                raw = served(m, obs, ss, w, call='raw')
                ref_bounded = np.clip(ref[m][:, :16], lo, hi).astype('<f4')
                row[m] = dict(serving_raw_vs_trainer=mx(raw, ref[m]), serving_bounded_vs_trainer_clipped=mx(act, ref_bounded),
                              bounded_dtype=act.dtype.str, bounded_shape=list(act.shape), action_metadata=am)
            row['mean8_vs_sample10'] = mx(ref['mean8'], ref['sample10'])
            obs_d, _ = L.official_observation(track6, t, e, i, instr[t], orientation='dataset')
            row['control_dataset_orientation'] = mx(served('sample10', obs_d, ss, w, call='raw'), ref['sample10'])
            row['control_sibling_variant'] = dict(variant=L.SIBLING[t], max_abs=mx(
                served('sample10', dict(obs, task_variant=L.SIBLING[t]), ss, w, call='raw'), ref['sample10']))
            row['control_unprimed_counters'] = (mx(served('sample10', obs, ss, w, primed=False, call='raw'), ref['sample10'])
                                                if not np.all(server_in[w][2] == -1) else None)
            try:
                c = c32.connection()
                prime(c, data.items[t, e]['actions'], i)
                r32 = c.raw(obs, ss)
                row['task32_track'] = dict(accepted=True, equal_to_six_variant_track=bool(np.array_equal(r32, served('sample10', obs, ss, w, call='raw'))))
            except ValueError as exc:
                row['task32_track'] = dict(accepted=False, error=str(exc))
            rows.append(row)
    gated = {f'{m}_{k}': max(r[m][k] for r in rows) for m in S.MODES
             for k in ('serving_raw_vs_trainer', 'serving_bounded_vs_trainer_clipped')}
    unprimed = [r['control_unprimed_counters'] for r in rows if r['control_unprimed_counters'] is not None]
    controls = {'dataset_orientation_min': min(r['control_dataset_orientation'] for r in rows),
                'sibling_variant_min': min(r['control_sibling_variant']['max_abs'] for r in rows),
                'unprimed_counters_min': min(unprimed) if unprimed else None, 'unprimed_counters_n': len(unprimed),
                'mean8_vs_sample10_min': min(r['mean8_vs_sample10'] for r in rows)}
    track32_ok = all((r['task32_track'] == dict(accepted=True, equal_to_six_variant_track=True)) if r['task'] == ns['T32']
                     else (r['task32_track'] == dict(accepted=False, error='invalid_task_variant')) for r in rows)
    w0 = windows[0]
    bogus = dict(L.official_observation(track6, w0[0], w0[1], w0[2], instr[w0[0]])[0], task_variant='task4-2_full_tower_pushdown_2')
    try:
        cand['sample10'].connection().infer(bogus, 1)
        bogus_result = 'accepted'
    except ValueError as exc:
        bogus_result = str(exc)

    # Wire references: scripted multi-request trials through a fresh in-process connection.
    wire_trials, wire_req = [], []
    m = a.wire_mode
    for k_t, t in enumerate(data.tasks):
        e = data.split[t]['validation'][0]
        n = len(data.items[t, e]['state'])
        f0 = min(int(n * 0.3), n - 60)
        for kind, steps in TRIALS.items():
            base = 5000 + 10 * k_t + (kind == 'partial')
            c = cand[m].connection()
            c.on_reset(f'wire-{t}-{kind}')
            returned, ok_feat = [], True
            for k, s in enumerate(steps):
                obs, _ = L.official_observation(track6, t, e, f0 + s, instr[t], step_index=s)
                act, _ = c.infer(obs, A.sample_seed(base, k))
                executed = [returned[j][:min(steps[j + 1] - steps[j], 16)] for j in range(k)]
                cmds = np.concatenate(executed) if executed else np.zeros((0, 16), np.float32)
                indep = mt_phase.features_after(cmds)
                ok_feat &= bool(np.array_equal(np.asarray(c.last_features, np.float32), indep) and c.history.executed == s)
                wire_req.append(dict(trial=len(wire_trials), k=k, step=s, frame=f0 + s, base_seed=base,
                                     actions=act, features=np.asarray(c.last_features, np.float32)))
                returned.append(act)
            wire_trials.append(dict(task=t, episode=e, kind=kind, f0=f0, steps=steps, base_seed=base,
                                    counters_match_independent=ok_feat, anomalies=c.history.anomalies,
                                    final_counters=c.history.counter.raw()))
    np.savez(out_dir / f'wire_reference_{a.tag}.npz', mode=np.array(m),
             trial_task=np.array([x['task'] for x in wire_trials]), trial_episode=np.array([x['episode'] for x in wire_trials]),
             trial_kind=np.array([x['kind'] for x in wire_trials]), trial_base_seed=np.array([x['base_seed'] for x in wire_trials]),
             req_trial=np.array([x['trial'] for x in wire_req]), req_k=np.array([x['k'] for x in wire_req]),
             req_step=np.array([x['step'] for x in wire_req]), req_frame=np.array([x['frame'] for x in wire_req]),
             req_base_seed=np.array([x['base_seed'] for x in wire_req]),
             actions=np.stack([x['actions'] for x in wire_req]), features=np.stack([x['features'] for x in wire_req]))

    floor = 100 * max(a.tol, 1e-7)
    passed = dict(
        g0_inputs_identical=g0_ok,
        g1_batch8_within_tol=max(g1.values()) <= a.tol,
        g3_serving_within_tol=all(v <= a.tol for v in gated.values()),
        g3_bounded_shape_dtype=all(r[m_]['bounded_shape'] == [16, 16] and r[m_]['bounded_dtype'] == '<f4' for r in rows for m_ in S.MODES),
        controls_differ=controls['dataset_orientation_min'] > floor and controls['sibling_variant_min'] > floor
        and bool(unprimed) and controls['unprimed_counters_min'] > floor,
        task32_track_gate=track32_ok, untrained_variant_rejected=bogus_result == 'invalid_task_variant',
        wire_reference_counters_independent=all(x['counters_match_independent'] and x['anomalies'] == 0 for x in wire_trials))
    lat = {k: dict(n=len(v), min=round(min(v), 1), median=round(float(np.median(v)), 1), max=round(max(v), 1)) for k, v in latencies.items()}
    result = dict(
        scope='GPU parity of serve_mt2.py (in-process MT2Predictor/MT2Candidate) against train_mt_v2.py\'s own prediction '
              'path on validation windows; static demonstration inputs, not a closed-loop result',
        run=run.name, checkpoint_step=pred.step, tol=a.tol, windows_per_episode=a.windows_per_episode, windows=len(windows),
        trainer_code=extracted, trainer_view=dict(test_episodes_dropped=dropped, protocol=str(VIEW / 'data_protocol_mt.json')),
        gpu=gpu, gpu_owner_check=owner,
        env={k: S.os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'XLA_FLAGS', 'XLA_PYTHON_CLIENT_MEM_FRACTION',
                                              'XLA_PYTHON_CLIENT_PREALLOCATE']},
        jax=jax.__version__, g0=g0, g0_windows_with_nontrivial_counters=counters_nontrivial, g1_max_abs_per_task=g1, g2=g2,
        g3_max=gated, g3_rows=rows, controls=controls, untrained_variant_task4_2=bogus_result,
        wire=dict(mode=m, trials=wire_trials, requests=len(wire_req)), passed=passed, all_passed=all(passed.values()),
        in_process_latency_ms=lat,
        seconds=dict(data=data_seconds, g0=g0_seconds, g1=g1_seconds, total=time.monotonic() - t_start),
        device_memory=jax.devices()[0].memory_stats())
    path = out_dir / f'parity_{a.tag}.json'
    path.write_text(json.dumps(result, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    print('MT2_PARITY', json.dumps(dict(path=str(path), passed=passed, g1=max(g1.values()), g3=gated, controls=controls,
                                        latency=lat)), flush=True)
    sys.exit(0 if result['all_passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default=str(S.RUN_STAGE1))
    ap.add_argument('--windows-per-episode', type=int, choices=[4, 16], default=4)
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--wire-mode', choices=list(S.MODES), default='mean8')
    ap.add_argument('--tag', default='w4')
    main(ap.parse_args())
