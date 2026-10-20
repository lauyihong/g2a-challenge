"""Test 1 of serve_mt2.py (CPU only, no model, no GPU, no port): the reviewer's serving replay
(evaluation/mt_v2_20261019/review_counters-leakage-serving/rv_counters.py R3 'replay' + 'serve_chunk') run through the
REAL server classes instead of a re-implementation.

For every task variant and every TRAIN and VALIDATION episode (the test split is never opened; the reviewer's script
also replayed test episodes, this one does not):
  * one serve_mt2.MT2Candidate connection copy (built on serve_mt2.MT2Predictor(load_params=False) of the run) is
    driven exactly as the frozen handler drives it: on_reset (the reset tap) for even-numbered episodes, nothing for
    odd ones (step_index 0 then starts the episode), then candidate.infer(observation, sample_seed) per request;
  * the observation is the official format with all-zero 480x640 images and joints / grippers from the prepared state
    row of that frame (mt2_testlib.state_observation), step_index = the frame;
  * the model is replaced by a 'perfect model' stub in place of the jitted sampler only (predictor.sample): it returns
    the demonstration chunk actions[t:t+16] (last row repeated past the end) normalised with the run's q, padded to 32;
    everything else (counters, sync / returned, state / counter / token construction, un-normalisation,
    inactive-dimension fill, mean8 averaging, track clipping) is the server's own code;
  * the worker executes 16 ('k16'), 1 ('k1') or a random 1..16 ('rand') of each returned chunk before the next request.
Checks per request (all must hold; any failure is recorded):
  F  the counters the server feeds the model (candidate.last_features, and Observation.state[:, 18:21] of every batch
     row the stub receives) are bit-equal to the trainer's row: mt_phase.episode_features(actions)[t] (the exact call of
     train_mt_v2.py:772), and history.executed == t (no anomaly);
  S  Observation.state[:, :18] == clip((state[t] - center) / scale, -1, 1) (train_mt_v2.py:835), state[:, 21:] == 0,
     and the tokenized prompt / mask == PaligemmaTokenizer.tokenize(TRAINING prompt of the task, concat(state18, row))
     (train_mt_v2.py:814-818);
  C  the returned chunk == the reviewer's serve_chunk(task, actions, t) (un-normalise, task fill, clip to the track
     bounds): bit-equal in sample10 mode; in mean8 mode the element-wise mean of 8 identical draws may differ by
     float32 rounding, the max deviation is reported (gate 1e-6).
Usage (Aliyun, CPU): comparison/vendor/openpi/.venv/bin/python -u test_mt2_replay.py --out tests/replay_<tag>.json
"""
import os
import sys
import json
import time
import argparse
import pathlib
import multiprocessing as mp

os.environ['MT2_CPU_TEST'] = '1'
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True


def run_job(job):
    import serve_mt2 as S
    import mt2_testlib as L
    np, A, ph = S.np, S.A, S.mt_phase
    t0 = time.time()
    task, eps, cadence, mode, run, seed = job['task'], job['episodes'], job['cadence'], job['mode'], job['run'], job['seed']
    pred = S.MT2Predictor(run, 'final', load_params=False)
    track = L.load_track(HERE / 'test_track_task123_local.json')
    instr = {v['id']: v['instruction'] for v in track['variants']}
    lo, hi = np.asarray(track['action_lower'], '<f4'), np.asarray(track['action_upper'], '<f4')
    q, active, fill = pred.q, pred.active[task], pred.fill[task]
    train_prompt = pred.config['prompts'][task]
    rng = np.random.default_rng(seed)
    ctx, stub_bad, calls = {}, [], [0]

    def stub(params, key, observation):
        c = ctx
        st = np.asarray(observation.state)
        tok, msk = np.asarray(observation.tokenized_prompt), np.asarray(observation.tokenized_prompt_mask)
        n = st.shape[0]
        calls[0] += 1
        ok = (st.shape == (n, 32) and st.dtype == np.float32
              and all(np.array_equal(st[b, :18], c['st18']) for b in range(n))
              and all(np.array_equal(st[b, 18:21], c['row']) for b in range(n)) and not st[:, 21:].any()
              and all(np.array_equal(tok[b], c['tokens']) and np.array_equal(msk[b], c['mask']) for b in range(n)))
        if not ok and len(stub_bad) < 5:
            stub_bad.append(dict(episode=c['episode'], t=c['t'], batch=n))
        a = c['acts'][np.minimum(np.arange(c['t'], c['t'] + 16), len(c['acts']) - 1)]
        out = np.zeros((n, 16, 32), np.float32)
        out[:, :, :18] = ((a - q['action_center']) / q['action_scale']).astype(np.float32)
        return out
    pred.sample = stub
    stub_manifest = dict(policy_id='replay-test', artifact_identity='sha256:replay-test', track_sha256='-')
    conn = S.MT2Candidate.build(track, stub_manifest, pred, mode).connection()

    def serve_chunk(acts, t):                       # rv_counters.py serve_chunk, verbatim arithmetic
        n = len(acts)
        a = acts[np.minimum(np.arange(t, t + 16), n - 1)]
        model_out = ((a - q['action_center']) / q['action_scale']).astype(np.float32)
        raw = (model_out * q['action_scale'] + q['action_center']).astype(np.float32)
        raw[:, ~active] = fill[~active]
        return np.clip(raw[:, :16], lo, hi).astype('<f4')

    requests, f_fail, c_fail, max_dev, splits = 0, [], [], 0.0, {}
    for idx, e in enumerate(eps):
        splits[e] = L.allowed(task, e)                     # raises for anything but train / validation
        acts = np.asarray(L.prepared(task, e, 'actions'))
        state = np.asarray(L.prepared(task, e, 'state'))
        assert acts.dtype == np.float32 and state.dtype == np.float32 and acts.shape == state.shape == (len(acts), 18)
        rows = ph.episode_features(acts)                   # train_mt_v2.py:772
        n = len(acts)
        if idx % 2 == 0:
            conn.on_reset(f'replay-{task}-{e}')
        step, k_req = 0, 0
        while step < n:
            st18 = np.clip((state[step] - q['state_center']) / q['state_scale'], -1, 1)
            tokens, mask = pred.tok.tokenize(train_prompt, np.concatenate([st18, rows[step]]))
            ctx.update(episode=e, t=step, acts=acts, row=rows[step], st18=st18, tokens=tokens, mask=mask)
            obs = L.state_observation(track, task, state[step], step, instr[task])
            actions, _ = conn.infer(obs, A.sample_seed(1000 + idx, k_req))
            requests += 1
            k_req += 1
            feat = np.asarray(conn.last_features, dtype=np.float32)
            if not np.array_equal(feat, rows[step]) or conn.history.executed != step:
                if len(f_fail) < 5:
                    f_fail.append(dict(episode=e, t=int(step), served=feat.tolist(), train=rows[step].tolist(),
                                       executed=int(conn.history.executed)))
            ref = serve_chunk(acts, step)
            dev = float(np.abs(actions.astype(np.float64) - ref).max())
            max_dev = max(max_dev, dev)
            if (mode == 'sample10' and not np.array_equal(actions, ref)) or dev > 1e-6:
                if len(c_fail) < 5:
                    c_fail.append(dict(episode=e, t=int(step), max_abs=dev))
            step += 16 if cadence == 'k16' else 1 if cadence == 'k1' else int(rng.integers(1, 17))
    return dict(task=task, cadence=cadence, mode=mode, episodes=len(eps), splits=sorted(set(splits.values())),
                requests=requests, stub_calls=calls[0], features_failures=f_fail, stub_input_failures=stub_bad,
                chunk_failures=c_fail, max_abs_returned_vs_serve_chunk=max_dev, anomalies=conn.history.anomalies,
                resets=conn.stats['resets'], seconds=round(time.time() - t0, 1),
                ok=not f_fail and not stub_bad and not c_fail and conn.history.anomalies == 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run', default='/nvme4/tower-challenge-training/comparison_mt/runs/pi05mt2_t123_events_s42_stage1_20261019')
    ap.add_argument('--cadences', default='k16,rand,k1')
    ap.add_argument('--modes', default='sample10,mean8')
    ap.add_argument('--chunk', type=int, default=6, help='episodes per job (one connection / history per job)')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit-episodes', type=int, default=0, help='timing probe: first N episodes per task only')
    a = ap.parse_args()
    import mt2_testlib as L
    tasks = sorted(L.protocol()['tasks'])
    jobs = []
    for mode in a.modes.split(','):
        for cadence in a.cadences.split(','):
            for t in tasks:
                eps = L.episodes(t)
                if a.limit_episodes:
                    eps = eps[:a.limit_episodes]
                for i in range(0, len(eps), a.chunk):
                    jobs.append(dict(task=t, episodes=eps[i:i + a.chunk], cadence=cadence, mode=mode, run=a.run,
                                     seed=7 + len(jobs)))
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    summary = {}
    for r in results:
        k = f"{r['mode']}/{r['cadence']}"
        s = summary.setdefault(k, dict(ok=True, requests=0, episodes=0, anomalies=0, max_abs_returned_vs_serve_chunk=0.0,
                                       tasks=set(), splits=set()))
        s['ok'] &= r['ok']
        s['requests'] += r['requests']
        s['episodes'] += r['episodes']
        s['anomalies'] += r['anomalies']
        s['max_abs_returned_vs_serve_chunk'] = max(s['max_abs_returned_vs_serve_chunk'], r['max_abs_returned_vs_serve_chunk'])
        s['tasks'].add(r['task'])
        s['splits'].update(r['splits'])
    for s in summary.values():
        s['tasks'], s['splits'] = sorted(s['tasks']), sorted(s['splits'])
    out = dict(scope='CPU replay of the reviewer R3 serving test through the REAL serve_mt2 classes (perfect-model stub '
                     'in place of the jitted sampler only); train + validation episodes only; not a closed-loop result',
               run=a.run, jobs=len(jobs), workers=a.workers, seconds=round(time.time() - t0, 1),
               summary=summary, all_ok=all(s['ok'] for s in summary.values()),
               failures=[r for r in results if not r['ok']][:10], results=results)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print('MT2_REPLAY', json.dumps(dict(all_ok=out['all_ok'], seconds=out['seconds'],
                                        summary={k: {kk: v[kk] for kk in ('ok', 'requests', 'episodes', 'anomalies',
                                                                         'max_abs_returned_vs_serve_chunk')}
                                                 for k, v in summary.items()})), flush=True)
    sys.exit(0 if out['all_ok'] else 1)


if __name__ == '__main__':
    main()
