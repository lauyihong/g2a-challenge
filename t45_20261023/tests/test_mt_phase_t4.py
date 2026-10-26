"""CPU tests of the push-stroke phase input (mt_phase-t4s1) and its trainer hook (PREREG_T4S.md, step 0).

Runs on Aliyun with the PyTorch venv's python and JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES= (no GPU, no model):
  S1 module: row 0 = -1; row t independent of actions[t:]; check_constants refuses a changed constant; a chain file
     with a wrong sha256 is refused; EpisodeHistory anomalies (first request at step > 0, gap larger than the chunk,
     request with no chunk recorded) and the step-0 reset.
  S2 trainer hook, real T4 protocol: MTData(phase_input='strokes') via train_t45_torch's loading rule; state_dims 21;
     train_t45.phase_parity ok for both variants (batch state[18:21] == mt_phase_t4.features_after(actions[:i]), tokens,
     labels, images); 256 random training windows: state[18:21] == the episode's episode_features row, tokens
     within MAX_TOKENS; the counters reach the demo's final per-arm stroke counts in every train episode.
  S3 default paths unchanged: T4 'none' recipe_a_parity ok; T5 'events3' phase_parity ok (mt_phase-3 loaded).
  S4 refusals: train_t45.py main() refuses --phase-input strokes; --phase-input strokes at --rate 10 is refused by
     PHASE_RATE.
usage: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -I -B test_mt_phase_t4.py OUT_JSON
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

assert os.environ.get('JAX_PLATFORMS') == 'cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
HERE = Path(__file__).resolve().parent
T45 = HERE.parent
D = Path('/nvme2/tower-challenge-data/t45')
P4 = (D / 'prepared30_t4/data_protocol_n30_t4.json', D / 'prepared30_t4/norms_n30_t4.npz')
P5 = (D / 'prepared30_t5/data_protocol_n30_t5.json', D / 'prepared30_t5/norms_n30_t5.npz')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


tr = load('train_t45', T45 / 'train_t45.py')
np = tr.np
S = load('mt_phase_t4', T45 / 'mt_phase_t4.py')
out = {}

# ---- S1 module
acts = np.load(next((D / 'prepared30_t4/prepared/task4-3_full_tower_pushdown_3').iterdir()) / 'actions.npy')
f = S.episode_features(acts)
cut = len(acts) // 2
g = S.episode_features(np.concatenate([acts[:cut], np.zeros_like(acts[cut:])]))
s1 = dict(row0=bool(np.all(f[0] == -1)), prefix=bool(np.array_equal(f[:cut + 1], g[:cut + 1])))
c = S.constants()
c2 = json.loads(json.dumps(c))
c2['ADVANCE_M'] = 0.1
try:
    S.check_constants(c2)
    s1['refuses_changed_constants'] = False
except ValueError:
    s1['refuses_changed_constants'] = True
S.check_constants(json.loads(json.dumps(c)))     # the JSON round trip of the recorded constants must pass
s1['accepts_recorded_constants'] = True
with tempfile.TemporaryDirectory() as td:
    bad = Path(td) / 'nero_left_chain.json'
    shutil.copy(S.CHAIN_FILES['left'], bad)
    bad.write_bytes(bad.read_bytes() + b' ')
    old = dict(S.CHAIN_FILES)
    S.CHAIN_FILES['left'] = bad
    try:
        S.Chain('left')
        s1['refuses_bad_chain_sha'] = False
    except ValueError:
        s1['refuses_bad_chain_sha'] = True
    S.CHAIN_FILES.update(old)
h = S.EpisodeHistory()
h.sync(5)
a1 = h.anomalies                                         # first request at step 5
h.returned(acts[:4])
h.sync(12)
a2 = h.anomalies                                         # gap 7 > chunk 4: only 4 committed
h.sync(20)
a3 = h.anomalies                                         # no chunk recorded
ex = h.executed
h.sync(0)
s1['anomalies'] = dict(first_at_5=a1 == 1, gap_gt_chunk=a2 == 2, no_chunk=a3 == 3, executed_after=ex == 4,
                       reset_at_0=h.executed == 0 and h.counter.pushed == 0)
s1['ok'] = all(v for k, v in s1.items() if k != 'anomalies') and all(s1['anomalies'].values())
out['S1_module'] = s1

# ---- S2 trainer hook on the real T4 protocol (train_t45_torch's loading rule)
tr.mt_phase, tr.MT_PHASE_PATH = tr.load_phase_module('strokes')
assert tr.mt_phase.VERSION == 'mt_phase-t4s1' and tr.mt_phase.EVENT_CAP == 1800
tok = tr.tokenizer.PaligemmaTokenizer(max_len=tr.MAX_TOKENS)
data = tr.MTData(*map(str, P4), tok, phase_input='strokes', sampling='proportional')
s2 = dict(state_dims=data.state_dims, phase_features=data.phase_features, rate=data.rate)
par = tr.phase_parity(data, tok)
s2['phase_parity'] = {t: v['ok'] for t, v in par.items()}
s2['phase_parity_event_frames'] = {t: v['event_frames_checked'] for t, v in par.items()}
rng = np.random.default_rng(20261026)
ids = [data.ids['train'][t][int(i)] for t in data.tasks for i in rng.integers(0, len(data.ids['train'][t]), 128)]
ob, ac = data.batch(ids)
st = np.asarray(ob.state)
s2['random_windows_feature_rows'] = bool(all(np.array_equal(st[j, 18:21], data.items[t, e]['phase'][i])
                                             for j, (t, e, i) in enumerate(ids)))
s2['tokens_within_max'] = bool(np.asarray(ob.tokenized_prompt_mask).sum(1).max() <= tr.MAX_TOKENS)
s2['max_prompt_tokens'] = int(np.asarray(ob.tokenized_prompt_mask).sum(1).max())
final = {}
for t in data.tasks:
    fin = {tuple(np.round(data.items[t, e]['phase'][-1][1:], 6)) for e in data.split[t]['train']}
    final[t] = sorted(fin)
s2['final_stroke_features_train'] = final
want = {'task4-2_full_tower_pushdown_2': [(round(3 / 6 * 2 - 1, 6), 1.0)], 'task4-3_full_tower_pushdown_3': [(1.0, 1.0)]}
s2['final_counts_as_demos'] = {t: [tuple(x) for x in final[t]] == want[t] for t in data.tasks}
s2['ok'] = (data.state_dims == 21 and all(s2['phase_parity'].values()) and s2['random_windows_feature_rows']
            and s2['tokens_within_max'] and all(s2['final_counts_as_demos'].values()))
out['S2_trainer_hook_t4'] = s2
del data

# ---- S3 default paths unchanged
tr.mt_phase, tr.MT_PHASE_PATH = tr.load_phase_module('none')
d4 = tr.MTData(*map(str, P4), tok, phase_input='none', sampling='proportional')
s3 = dict(t4_none_state_dims=d4.state_dims, t4_none_recipe_a=tr.recipe_a_parity(d4, tok))
del d4
tr.mt_phase, tr.MT_PHASE_PATH = tr.load_phase_module('events3')
assert tr.mt_phase.VERSION == 'mt_phase-3'
d5 = tr.MTData(*map(str, P5), tok, phase_input='events3', sampling='proportional')
s3['t5_events3_phase_parity'] = {t: v['ok'] for t, v in tr.phase_parity(d5, tok).items()}
s3['ok'] = s3['t4_none_state_dims'] == 18 and all(s3['t4_none_recipe_a'].values()) and all(s3['t5_events3_phase_parity'].values())
out['S3_default_paths'] = s3
del d5

# ---- S4 refusals
s4 = dict(phase_rate_strokes=list(tr.PHASE_RATE['strokes']), rate10_refused=10 not in tr.PHASE_RATE['strokes'])
r = subprocess.run([sys.executable, '-I', '-B', str(T45 / 'train_t45.py'), '--name', 'refuse_strokes_t4s', '--tasks', 't4',
                    '--rate', '30', '--protocol', str(P4[0]), '--norms', str(P4[1]), '--phase-input', 'strokes',
                    '--steps', '4', '--deadline-utc', '2099-01-01T00:00:00+00:00', '--dry-plan'],
                   capture_output=True, text=True, timeout=900)
s4['jax_main_exit'] = r.returncode
s4['jax_main_refused_by_t8_assert'] = r.returncode != 0 and 'train_t45_torch.py only (T8)' in (r.stderr + r.stdout)
s4['ok'] = s4['rate10_refused'] and s4['jax_main_refused_by_t8_assert']
out['S4_refusals'] = s4

out['ALL'] = 'PASS' if all(v['ok'] for v in out.values() if isinstance(v, dict)) else 'FAIL'
out['code_sha256'] = {p: tr.sha256_file(T45 / p) for p in ('mt_phase_t4.py', 'train_t45.py', 'pytorch/train_t45_torch.py')}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: (v['ok'] if isinstance(v, dict) and 'ok' in v else v) for k, v in out.items()}))
print('T4S_CPU_TEST', out['ALL'])
