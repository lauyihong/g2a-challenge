"""CPU logic test of serve_molmo.MolmoCandidate (no model, no GPU, no network), 2026-10-20.

A stub predictor replaces MolmoAct2. It returns scripted back-arm chunks: open, close, open (release 1), close, open
(release 2), then open for good, so the done-hold has to start. The same script also drives the ORIGINAL
pi05_v3_candidate.V3Candidate (E1's per-connection candidate, imported unchanged; its JAX handle is a stub, since that
module does not import JAX itself).

Checks:
  1. parity with V3Candidate, request by request: identical wire actions, including the held requests and clipping,
     identical counters fed to the model, the same requests held, and identical history anomalies;
  2. the done-hold actually starts, and a held reply equals the last executed command repeated;
  3. camfix: left_back and right_front reach the model rotated by 180 degrees, the wrist cameras unchanged;
  4. state layout [q_back(7), g_back, since, releases]; the model gets the official instruction and the per-request seed;
  5. the left arm on the wire equals the constant; lifter dims are dropped;
  6. mean8: the server returns the element-wise mean of the 8 samples it asked for (within 1 float32 ulp of
     V3Candidate selection='mean');
  7. reset and step_index==0 clear the counters and the hold; an invalid observation raises ValueError.
"""
import sys
sys.dont_write_bytecode = True
import json
import pathlib
import importlib.util
import numpy as np

SERVE = pathlib.Path(__file__).resolve().parent.parent / 'serve_molmo.py'
spec = importlib.util.spec_from_file_location('serve_molmo', SERVE)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
A, P = S.A, S.P
saved = list(sys.path)
try:
    sys.path.insert(0, str(S.B))
    import pi05_v3_candidate as V3
finally:
    sys.path[:] = saved
assert pathlib.Path(V3.__file__).resolve() == (S.B / 'pi05_v3_candidate.py').resolve()

TRACK_PATH = S.H / 'task3-2_track_10hz.json'
TRACK = json.loads(TRACK_PATH.read_text())
LEFT8 = np.array([-0.037489671260118484, -0.8001898527145386, -0.0040927971713244915, 1.7510714530944824,
                  0.01180715300142765, -0.025499260053038597, 1.232804536819458, 0.10000000149011612], dtype='<f4')
LO, HI = (np.asarray(TRACK[k], dtype='<f4') for k in ('action_lower', 'action_upper'))
MANIFEST = dict(policy_id='test-logic', artifact_identity='sha256:test', track_sha256=A.sha(TRACK_PATH),
                camera_order=['left_back_camera', 'left_wrist_camera', 'back_wrist_camera'])
GRIP = [0.09, 0.03, 0.09, 0.03, 0.09]      # chunk k gripper command; k >= 5 stays open (0.09)


def script_chunk(k, j=0):
    """Back-arm chunk number k (sample j): 7 joints and the gripper, float32 [16, 8]."""
    t = np.arange(16, dtype=np.float64)
    c = np.zeros((16, 8))
    for d in range(7):
        c[:, d] = 0.2 * np.sin(0.1 * (16 * k + t) + d) + 0.001 * j * (d + 1)
    c[:, 7] = GRIP[k] if k < len(GRIP) else 0.09
    if k == 2:
        c[5, 7] = 0.105                         # above the published gripper bound: exercises bounded() clipping
    return c.astype('<f4')


class StubModel:
    def __init__(self):
        self.calls = []

    def predict(self, images, state10, task, seed, n):
        k = len(self.calls)
        self.calls.append(dict(images=images, state10=np.array(state10), task=task, seed=seed, n=n))
        return np.stack([script_chunk(k, j) for j in range(n)])


class StubV3Predictor:
    """What V3Candidate needs from a V3Predictor: phase_input, q['action_scale'], norm, predict()."""
    phase_input = 'events'

    def __init__(self):
        self.q, self.norm, self.calls = dict(action_scale=np.ones(18, np.float32)), {}, []

    def predict(self, rgb, state, key, prompts, phase):
        # V3Candidate calls predict once per request with n=1 (sample 0); selection='mean' adds one n=7 call (samples 1..7).
        n = len(state)
        k = sum(1 for c in self.calls if c['n'] == 1) - (0 if n == 1 else 1)
        js = [0] if n == 1 else list(range(1, n + 1))
        self.calls.append(dict(n=n, phase=None if phase is None else np.array(phase[0])))
        out = np.zeros((n, 16, 18), dtype='<f4')
        for i, j in enumerate(js):
            out[i, :, :8] = LEFT8
            out[i, :, 8:16] = script_chunk(k, j)
        return out


class StubJax:
    class random:
        @staticmethod
        def key(x):
            return ('key', x)

        @staticmethod
        def fold_in(k, d):
            return ('fold', k, d)


def observation(step, rng):
    return dict(schema=TRACK['observation_schema'], step_index=step, sim_time_s=step / 10, task_variant=TRACK['variants'][0]['id'],
                instruction=TRACK['variants'][0]['instruction'],
                joint_positions=rng.uniform(-1, 1, (2, 7)).astype('<f4'), gripper_widths_m=rng.uniform(0, .1, 2).astype('<f4'),
                images={k: rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for k, hw in TRACK['cameras'].items()})


def run_parity(mode, steps, seed_base=42):
    rng = np.random.default_rng(7)
    model = StubModel()
    mc = S.MolmoCandidate(TRACK, MANIFEST, model, mode, LEFT8, done_hold=100).connection()
    vp = StubV3Predictor()
    v3 = V3.V3Candidate(TRACK, MANIFEST, vp, StubJax, samples=S.MODES[mode]['samples'],
                        selection='mean' if mode == 'mean8' else 'none', done_hold=100).connection()
    mc.on_reset('t0')
    v3.on_reset('t0')
    rows = []
    for i, step in enumerate(steps):
        obs = observation(step, rng)
        seed = A.sample_seed(seed_base, i)
        n_calls = len(model.calls)
        a_m, md_m = mc.infer(obs, seed)
        a_v, md_v = v3.infer(obs, seed)
        called = len(model.calls) > n_calls
        rows.append(dict(obs=obs, seed=seed, a_m=a_m, a_v=a_v, md_m=md_m, md_v=md_v, called=called,
                         held=mc.last_held, feats=mc.last_features))
    return model, vp, mc, v3, rows


def main():
    report = {}
    steps = [16 * i for i in range(20)]
    # 1-2. sample mode: exact parity with V3Candidate selection='none'
    model, vp, mc, v3, rows = run_parity('sample', steps)
    diffs = [float(np.abs(r['a_m'] - r['a_v']).max()) for r in rows]
    assert all(d == 0.0 for d in diffs), diffs
    assert [r['md_m'] for r in rows] == [r['md_v'] for r in rows]
    v3_phases = [c['phase'] for c in vp.calls if c['n'] == 1]
    m_phases = [c['state10'][8:10] for c in model.calls]
    assert len(v3_phases) == len(m_phases) and all(np.array_equal(a, b) for a, b in zip(v3_phases, m_phases))
    held = [r['held'] for r in rows]
    assert any(held), 'done-hold never started'
    first_hold = held.index(True)
    assert all(held[first_hold:]), held
    assert mc.stats['held_requests'] == v3.stats['held_requests'] == sum(held)
    assert mc.history.anomalies == v3.history.anomalies == 0
    executed_before = rows[first_hold - 1]['a_m'][-1]
    assert np.array_equal(rows[first_hold]['a_m'], np.repeat(executed_before[None], 16, 0))
    assert rows[2]['md_m']['clipped_values'] >= 1      # the 0.105 gripper value was clipped to 0.1
    report['sample_parity'] = dict(requests=len(rows), model_calls=len(model.calls), first_held_request=first_hold,
                                   held_requests=sum(held), max_abs_diff_vs_V3Candidate=max(diffs),
                                   counters_fed=[c.tolist() for c in m_phases])
    # 3-5. inputs and wire layout
    for r, call in zip([r for r in rows if r['called']], model.calls):
        o = r['obs']
        im = call['images']
        assert np.array_equal(im['left_back_camera'], o['images']['left_back_camera'][::-1, ::-1])
        assert np.array_equal(im['right_front_camera'], o['images']['right_front_camera'][::-1, ::-1])
        assert np.array_equal(im['left_wrist_camera'], o['images']['left_wrist_camera'])
        assert np.array_equal(im['back_wrist_camera'], o['images']['back_wrist_camera'])
        assert np.array_equal(call['state10'][:7], o['joint_positions'][1]) and call['state10'][7] == o['gripper_widths_m'][1]
        assert call['task'] == o['instruction'] and call['seed'] == r['seed'] and call['n'] == 1
        assert np.array_equal(r['a_m'][:, :8], np.repeat(np.clip(LEFT8, LO[:8], HI[:8])[None], 16, 0))
        assert r['a_m'].shape == (16, 16) and r['a_m'].dtype == np.dtype('<f4')
    report['inputs'] = 'camfix, state layout, instruction, seed and left-arm constant checked on every model call'
    # 6. mean8
    model8, vp8, mc8, v38, rows8 = run_parity('mean8', steps[:6])
    for r, call, k in zip(rows8, model8.calls, range(6)):
        assert call['n'] == 8
        exp = np.clip(np.concatenate([np.repeat(LEFT8[None], 16, 0),
                                      np.stack([script_chunk(k, j) for j in range(8)]).astype(np.float64).mean(0).astype('<f4')], 1),
                      LO, HI)
        assert np.array_equal(r['a_m'], exp)
    d8 = max(float(np.abs(r['a_m'] - r['a_v']).max()) for r in rows8)
    assert d8 <= 1e-6, d8
    report['mean8'] = dict(requests=len(rows8), samples_per_call=8, max_abs_diff_vs_V3Candidate_mean=d8)
    # 7. reset / step 0 / invalid input
    mc.on_reset('t1')
    assert mc.history.features().tolist() == [-1.0, -1.0] and not mc.holding()
    rng = np.random.default_rng(1)
    n0 = len(model.calls)
    mc.infer(observation(0, rng), A.sample_seed(1, 0))
    assert len(model.calls) == n0 + 1 and mc.last_features == [-1.0, -1.0] and not mc.last_held
    bad = observation(16, rng)
    bad['joint_positions'] = bad['joint_positions'].astype('<f8')
    try:
        mc.infer(bad, 0)
        raise AssertionError('invalid observation accepted')
    except ValueError as exc:
        report['invalid_observation'] = str(exc)
    # metadata is msgpack-serializable and honest about the seed use
    md = S.MolmoCandidate(TRACK, MANIFEST, StubModel(), 'mean8', LEFT8, done_hold=100).metadata()
    A.pack(md)
    assert md['seed_mode'] == 'sample_seed' and md['policy_metadata']['inference_mode'] == 'mean8'
    report['metadata_keys'] = sorted(md)
    report['passed'] = True
    print('LOGIC_TEST', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
