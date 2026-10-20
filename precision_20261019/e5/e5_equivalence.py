"""In-process equivalence checks for serve_v6 (2026-10-19). One GPU (GPU5), one model load. Not a closed-loop result.

Static inputs: frames 0,16,...,112 of validation demonstration 0 in official orientation (e5_common), one reset with
seed --seed, the official sample-seed stream; each candidate runs through its connection()/on_reset()/infer() API,
exactly what the frozen handler calls per request.

  1. sample10 == serve_v4: serve_v6.V6Candidate('sample10') vs serve_v4.CamFixCandidate (imported, unmodified), same
     predictor, same seed: bit-identical bounded actions (and the serve_v4 reference repeats bit-identically).
  2. mean8 == V3Candidate(samples=8, selection='mean') under the same camfix: bit-identical.
  3. Sampler semantics against a separately written jit that passes `noise` explicitly to pi0.sample_actions:
       explicit(normal(key), 10 steps) == sample10;  explicit(normal(key), 1 step) == steps1;
       explicit(zeros, 1 step) == zero1.   (pass: max_abs <= 1e-5; bit identity reported, a different jit may fuse differently)
  4. zero1 is deterministic: seeds 7 and 1234 give bit-identical actions.
  5. metadata(): seed_mode 'deterministic' + zero1 seed_mapping only for zero1; others keep the adapter's values;
     serve_v6 sample10 metadata equals serve_v4's apart from policy_metadata.inference_mode.
  6. done-hold: with an injected executed history (two releases, then >= 100 steps without a gripper event) every
     mode returns the identical held command, as serve_v4 does; 20 steps earlier none holds.
  7. --ws MODE=PATH recordings of running serve_v6 endpoints (e5_ws_record.py, same frames and seed) equal the
     in-process outputs bit for bit (sample10 against the serve_v4 reference), including the sample seeds.
  8. camfix in every mode (the test_camfix_equivalence.py idea, validation inputs only): serve_v6 in mode m on the
     official orientation (O) == a plain V3Candidate without camfix (same sampler, same selection) on the dataset
     orientation (D), bit for bit; control: serve_v6 on D differs (the fix is really applied).
"""
import sys
sys.dont_write_bytecode = True
import copy
import json
import time
import argparse
import functools
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import serve_v6 as S6                   # puts deployment/task32_v4_20261016, closed_loop_20261012 and B on sys.path
import serve_v4
import tower_current_adapter as A
import e5_sampling as E
import e5_common as C
from pi05_v3_policy import V3Predictor, jax
from pi05_v3_candidate import V3Candidate


def main(a):
    E.redirect_jax_cache(jax, HERE / 'jax-cache')
    track = json.loads(C.TRACK_PATH.read_text())
    episode = C.split()['validation'][a.episode_index]
    steps = [int(s) for s in a.steps.split(',')]
    raw_obs = C.load_val_observations(episode, steps)
    obs = [C.tower_obs(track, o) for o in raw_obs]                                   # official orientation (O)
    obs_d = [dict(C.tower_obs(track, o), images=o['images']) for o in raw_obs]       # dataset orientation (D)
    p = V3Predictor(a.run, a.checkpoint)
    assert p.phase_input == 'events' and p.state_mode == 'recorded'
    stub = dict(policy_id='e5-equivalence-inprocess', artifact_identity='sha256:' + '0' * 64, track_sha256=A.sha(C.TRACK_PATH))
    hold = a.hold or None
    timing = {}

    def session(cand, seed, tag, inputs=None):
        c = cand.connection()
        c.on_reset(f'eq-{tag}')
        out = []
        t0 = time.perf_counter()
        for k, o in enumerate(obs if inputs is None else inputs):
            act, _ = c.infer(o, A.sample_seed(seed, k))
            out.append(act)
        timing[tag] = round((time.perf_counter() - t0) / len(obs) * 1000, 1)
        return np.stack(out)

    def same(x, y):
        return dict(bit_identical=bool(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()),
                    max_abs=float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))

    v4 = serve_v4.CamFixCandidate(track, stub, p, jax, done_hold=hold)
    v4m8 = serve_v4.CamFixCandidate(track, stub, p, jax, samples=8, selection='mean', done_hold=hold)
    v6 = {m: S6.V6Candidate(track, stub, p, jax, m, done_hold=hold) for m in E.MODES}
    out = dict(scope='in-process equivalence with static validation-demo inputs (official orientation); not a closed-loop result',
               run=a.run, checkpoint=a.checkpoint, step=p.step, episode=episode, steps=steps, seed=a.seed, done_hold=a.hold)
    ref4 = session(v4, a.seed, 'v4_sample10')
    ref4b = session(v4, a.seed, 'v4_sample10_repeat')
    s10 = session(v6['sample10'], a.seed, 'v6_sample10')
    out['check1_sample10_vs_serve_v4'] = dict(same(s10, ref4), v4_repeat=same(ref4b, ref4))
    m8ref = session(v4m8, a.seed, 'v4_V3Candidate_mean8')
    m8 = session(v6['mean8'], a.seed, 'v6_mean8')
    out['check2_mean8_vs_V3Candidate_mean'] = same(m8, m8ref)
    st1 = session(v6['steps1'], a.seed, 'v6_steps1')
    z1 = session(v6['zero1'], a.seed, 'v6_zero1')

    # 3. separately written sampler with the noise passed explicitly
    import jax.numpy as jnp
    import flax.nnx as nnx
    graph = p.graph

    @functools.partial(jax.jit, static_argnames=('num_steps', 'zero'))
    def explicit(params, rng, observation, num_steps, zero):
        model = nnx.merge(graph, params)
        model.eval()
        shape = (observation.state.shape[0], model.action_horizon, model.action_dim)
        assert shape[1:] == (16, 32), shape
        noise = jnp.zeros(shape, jnp.float32) if zero else jax.random.normal(rng, shape)
        return model.sample_actions(rng, observation, num_steps=num_steps, noise=noise)

    def explicit_candidate(num_steps, zero):
        proxy = copy.copy(p)
        proxy.sample = lambda params, rng, ob: explicit(params, rng, ob, num_steps=num_steps, zero=zero)
        return serve_v4.CamFixCandidate(track, stub, proxy, jax, done_hold=hold)
    x10 = session(explicit_candidate(10, False), a.seed, 'explicit_normal_10')
    x1 = session(explicit_candidate(1, False), a.seed, 'explicit_normal_1')
    x0 = session(explicit_candidate(1, True), a.seed, 'explicit_zeros_1')
    out['check3_explicit_noise'] = dict(sample10=same(s10, x10), steps1=same(st1, x1), zero1=same(z1, x0))

    # 4. zero1 ignores the seed
    z1b = session(v6['zero1'], 1234, 'v6_zero1_seed1234')
    out['check4_zero1_seed_independent'] = same(z1, z1b)
    J = list(range(7)) + list(range(8, 15))
    out['info_mode_differences_joint_rad_max'] = {k: float(np.abs(v - ref4)[..., J].max()) for k, v in
                                                  dict(steps1=st1, zero1=z1, mean8=m8).items()}
    out['info_mode_differences_joint_rad_mean'] = {k: float(np.abs(v - ref4)[..., J].mean()) for k, v in
                                                   dict(steps1=st1, zero1=z1, mean8=m8).items()}

    # 5. metadata
    md = {m: v6[m].connection().metadata() for m in E.MODES}
    md4 = v4.connection().metadata()
    adapter_mapping = md4['config_metadata']['seed_mapping']
    meta_ok = {}
    for m in E.MODES:
        want_mode = 'deterministic' if m == 'zero1' else 'sample_seed'
        want_map = E.ZERO1_SEED_MAPPING if m == 'zero1' else adapter_mapping
        meta_ok[m] = dict(seed_mode=md[m]['seed_mode'], seed_mapping=md[m]['config_metadata']['seed_mapping'],
                          inference_mode=md[m]['policy_metadata'].get('inference_mode'),
                          passed=bool(md[m]['seed_mode'] == want_mode and md[m]['config_metadata']['seed_mapping'] == want_map
                                      and md[m]['policy_metadata'].get('inference_mode') == m))
    s10md = copy.deepcopy(md['sample10'])
    s10md['policy_metadata'].pop('inference_mode')
    meta_ok['sample10_equals_v4_except_inference_mode'] = bool(json.dumps(s10md, sort_keys=True, default=str) == json.dumps(md4, sort_keys=True, default=str))
    out['check5_metadata'] = meta_ok

    # 6. done-hold path, injected executed history (gripper: open, close, open=release1, close, open=release2, still)
    def hold_case(cand, n_steps):
        c = cand.connection()
        c.on_reset('eq-hold')
        seq = np.repeat(ref4[0][:1], 16 * 16, 0).astype(np.float32)
        g = np.full(len(seq), .1, np.float32)
        for lo, hi in ((20, 40), (60, 80)):
            g[lo:hi] = .044
        seq[:, 15] = g
        for s in range(0, n_steps, 16):
            c.done.sync(s)
            c.done.returned(seq[s:s + 16])
        act, _ = c.infer(dict(obs[0], step_index=n_steps, sim_time_s=n_steps / 10), A.sample_seed(a.seed, 0))
        expected = np.repeat(np.clip(seq[n_steps - 1][None, :16], cand.lo, cand.hi), 16, 0).astype('<f4')
        return act, c.stats['held_requests'], (c.done.counter.releases, c.done.counter.since), expected
    if hold:
        held = {m: hold_case(v6[m], 192) for m in E.MODES}
        held4 = hold_case(v4, 192)
        early = {m: hold_case(v6[m], 176) for m in ('sample10',)}
        early4 = hold_case(v4, 176)
        out['check6_done_hold'] = dict(
            counters_at_192=list(map(int, held4[2])), counters_at_176=list(map(int, early4[2])),
            v4_held=int(held4[1]), modes_held={m: int(v[1]) for m, v in held.items()},
            held_equal_v4={m: same(v[0], held4[0])['bit_identical'] for m, v in held.items()},
            held_is_last_executed=bool(same(held4[0], held4[3])['bit_identical']),
            not_held_at_176=dict(v4=int(early4[1]), sample10=int(early['sample10'][1]),
                                 sample10_equals_v4=same(early['sample10'][0], early4[0])['bit_identical']))
        h = out['check6_done_hold']
        h['passed'] = bool(h['v4_held'] == 1 and all(v == 1 for v in h['modes_held'].values()) and all(h['held_equal_v4'].values())
                           and h['held_is_last_executed']
                           and h['not_held_at_176']['v4'] == 0 and h['not_held_at_176']['sample10'] == 0
                           and h['not_held_at_176']['sample10_equals_v4'])

    # 7. websocket recordings from running serve_v6 endpoints
    ws_ref = dict(sample10=ref4, zero1=z1, mean8=m8ref, steps1=st1)
    ws = {}
    for item in a.ws:
        mode, path = item.split('=', 1)
        z = np.load(path)
        md_ws = json.loads(str(z['metadata']))
        ok_seeds = [int(s) for s in z['sample_seeds']] == [A.sample_seed(int(z['seed']), k) for k in range(len(steps))]
        ws[mode] = dict(file=pathlib.Path(path).name, episode_match=bool(str(z['episode']) == episode and list(z['steps']) == steps and int(z['seed']) == a.seed),
                        sample_seeds_match=bool(ok_seeds), vs_inprocess=same(z['actions'], ws_ref[mode]),
                        plugin=md_ws.get('plugin'), plugin_version=md_ws.get('plugin_version'), seed_mode=md_ws.get('seed_mode'),
                        identity=md_ws.get('artifact_identity'))
    out['check7_websocket_vs_inprocess'] = ws

    # 8. camfix applied in every mode: v6(O) == plain V3Candidate(D) with the same sampler/selection; v6(D) differs
    v6_out = dict(sample10=s10, zero1=z1, mean8=m8, steps1=st1)
    cam = {}
    for m in ('sample10', 'zero1', 'mean8'):
        spec = E.MODES[m]
        plain = V3Candidate(track, stub, E.predictor_for(p, m), jax, samples=spec['samples'], selection=spec['selection'], done_hold=hold)
        ref_d = session(plain, a.seed, f'plain_noncamfix_{m}_D', obs_d)
        v6_d = session(v6[m], a.seed, f'v6_{m}_D_control', obs_d)
        main_ = same(v6_out[m], ref_d)
        ctrl = same(v6_d, ref_d)
        cam[m] = dict(v6_O_vs_plain_D=main_, control_v6_D_vs_plain_D_max_abs=ctrl['max_abs'],
                      passed=bool(main_['bit_identical'] and ctrl['max_abs'] > 100 * max(main_['max_abs'], 1e-7)))
    out['check8_camfix_every_mode'] = cam
    out['inprocess_ms_per_request'] = timing

    passed = (out['check1_sample10_vs_serve_v4']['bit_identical'] and out['check1_sample10_vs_serve_v4']['v4_repeat']['bit_identical']
              and out['check2_mean8_vs_V3Candidate_mean']['bit_identical']
              and all(v['max_abs'] <= 1e-5 for v in out['check3_explicit_noise'].values())
              and out['check4_zero1_seed_independent']['bit_identical']
              and all(v['passed'] for k, v in meta_ok.items() if isinstance(v, dict)) and meta_ok['sample10_equals_v4_except_inference_mode']
              and (not hold or out['check6_done_hold']['passed'])
              and all(v['episode_match'] and v['sample_seeds_match'] and v['vs_inprocess']['bit_identical'] for v in ws.values())
              and all(v['passed'] for v in cam.values()))
    out['passed'] = bool(passed)
    pathlib.Path(a.output).write_text(json.dumps(out, indent=2))
    print('E5_EQUIVALENCE', json.dumps(dict(passed=out['passed'], c1=out['check1_sample10_vs_serve_v4'], c2=out['check2_mean8_vs_V3Candidate_mean'],
                                             c3=out['check3_explicit_noise'], c4=out['check4_zero1_seed_independent'],
                                             ws={k: v['vs_inprocess'] for k, v in ws.items()},
                                             c8={k: v['passed'] for k, v in cam.items()})), flush=True)
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='pi05v3_G_events_s42_cont7500_lr5e6_20261015')
    ap.add_argument('--checkpoint', default='final')
    ap.add_argument('--hold', type=int, default=100)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--episode-index', type=int, default=0)
    ap.add_argument('--steps', default='0,16,32,48,64,80,96,112')
    ap.add_argument('--ws', nargs='*', default=[])
    ap.add_argument('--output', required=True)
    main(ap.parse_args())
