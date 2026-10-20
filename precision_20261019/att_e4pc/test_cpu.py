"""CPU tests for ATT-census + E4-PC (no GPU, no model weights). Exit 0 only if all pass; writes results/test_cpu.json.

1 guard      the test guard refuses np.load / open / h5py.File of test-split paths (before any OS open) and allows train
2 windows    re-deriving the windows from the data reproduces both frozen manifests (sha256-checked)
3 patch      CensusAttention on a tiny 2-expert gemma (openpi 'dummy' config, 4 layers) under jit: prefix+suffix pass
             outputs bitwise equal with the patch on/off; exported probs have shape [L, B, T, heads, S], sum to 1 and
             are 0 on masked keys; the patch is restored afterwards
4 groups     key_groups on real tokenized validation observations (V3Predictor.observation, E1 normaliser): 20 state
             numbers, decoded digits equal np.digitize of the normalised state + event features
5 mask       E4-PC mask statistics on the train windows (what E4's main will compute: step share, c, weight share)
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
sys.path.insert(0, str(HERE))
import pc_windows as W
W.install_test_guard()
import numpy as np

results = {}


def record(name, ok, **info):
    results[name] = {'passed': bool(ok), **info}
    print('TEST', name, 'PASS' if ok else 'FAIL', json.dumps(info)[:600], flush=True)


# 1 guard ------------------------------------------------------------------------------------------------
import h5py
t = sorted(W.TEST)[0]
blocked = []
for fn in (lambda: np.load(W.R / 'prepared' / t / 'state.npy'),
           lambda: open(W.R / 'prepared' / t / 'times.npy', 'rb'),
           lambda: h5py.File(W.RAW / f'{t}.hdf5', 'r')):
    try:
        fn()
        blocked.append(False)
    except PermissionError:
        blocked.append(True)
ok_train = np.load(W.R / 'prepared' / W.TRAIN[0] / 'times.npy').shape[0] > 0
record('guard', all(blocked) and ok_train, blocked=blocked, train_allowed=bool(ok_train), status=W.guard_status())

# 2 windows ----------------------------------------------------------------------------------------------
tr, tr_sha = W.read_with_sha(HERE / 'e4pc_windows_train.json')
va, va_sha = W.read_with_sha(HERE / 'census_frames_val.json')
same = all(W.episode_windows(e, W.TRAIN)[0] == tr['episodes'][e]['windows'] for e in W.TRAIN) and \
       all(W.episode_windows(e, W.VALIDATION)[0] == va['episodes'][e]['windows'] for e in W.VALIDATION)
record('windows', same and set(tr['episodes']) == set(W.TRAIN) and set(va['episodes']) == set(W.VALIDATION),
       train_sha256=tr_sha, val_sha256=va_sha, train_pc_fraction=tr['summary']['pre_convergence_frame_fraction'])

# 3 patch ------------------------------------------------------------------------------------------------
import jax
import jax.numpy as jnp
from flax import nnx
import flax.nnx.bridge as nnx_bridge
import census_attention as CA
G = CA.G
cfg = G.get_config('dummy')
llm = nnx_bridge.ToNNX(G.Module(configs=[cfg, cfg], embed_dtype='bfloat16', adarms=True))
llm.lazy_init(rngs=nnx.Rngs(0), method='init', use_adarms=[False, True])
graphdef, state = nnx.split(llm)
Bsz, P, T = 2, 12, 4
rng = np.random.default_rng(0)
prefix = jnp.asarray(rng.normal(size=(Bsz, P, cfg.width)), jnp.float32)
suffix = jnp.asarray(rng.normal(size=(Bsz, T, cfg.width)), jnp.float32)
cond = jnp.asarray(rng.normal(size=(Bsz, cfg.width)), jnp.float32)
pmask = np.ones((Bsz, P), bool)
pmask[1, -3:] = False                                   # padded prefix keys in sample 1
pmask = jnp.asarray(pmask)
from openpi.models import pi0 as _pi0


def run(st):
    m = nnx.merge(graphdef, st)
    am = _pi0.make_attn_mask(pmask, jnp.zeros((P,), bool))
    pos = jnp.cumsum(pmask, axis=1) - 1
    _, kv = m([prefix, None], mask=am, positions=pos)
    smask = jnp.ones((Bsz, T), bool)
    sm = _pi0.make_attn_mask(smask, jnp.array([True] + [False] * (T - 1)))
    full = jnp.concatenate([jnp.repeat(pmask[:, None, :], T, axis=1), sm], axis=-1)
    pos2 = jnp.sum(pmask, axis=-1)[:, None] + jnp.cumsum(smask, axis=-1) - 1
    (po, so), second = m([None, suffix], mask=full, positions=pos2, kv_cache=kv, adarms_cond=[None, cond])
    return so, second, kv


plain = jax.jit(run)
so0, second0, kv0 = plain(state)
with CA.patched():
    patched_fn = jax.jit(lambda st: run(st))
    so1, second1, kv1 = patched_fn(state)
restored = not CA.is_patched()
probs = np.asarray(second1[1])
eq_out = np.asarray(so0).tobytes() == np.asarray(so1).tobytes()
eq_kv = all(np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in zip(kv0, kv1))
sums = probs.sum(-1)
masked = probs[:, 1, :, :, P - 3:P]                     # sample 1's padded prefix keys, all layers/queries/heads
record('patch', eq_out and eq_kv and restored and probs.shape == (cfg.depth, Bsz, T, cfg.num_heads, P + T)
       and float(np.abs(sums - 1).max()) < 1e-5 and float(masked.max()) == 0.0,
       suffix_out_bitwise_equal=bool(eq_out), prefix_kv_bitwise_equal=bool(eq_kv), probs_shape=list(probs.shape),
       max_abs_sum_minus_1=float(np.abs(sums - 1).max()), max_masked_prob=float(masked.max()), restored=bool(restored),
       unpatched_second_is_v=bool(np.asarray(second0[1]).shape[-1] == cfg.head_dim))

# 4 groups -----------------------------------------------------------------------------------------------
from pi05_v3_policy import V3Predictor, M
from pi05_v3_phase import episode_features
from openpi.models import tokenizer as _tok
run_dir = W.R / 'runs' / 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
p = V3Predictor.__new__(V3Predictor)
p.q = dict(np.load(run_dir / 'pi_normalization.npz'))
p.norm = dict(np.load(W.R / 'norms.npz'))
p.state_mode, p.phase_input = 'recorded', 'events'
p.tok = _tok.PaligemmaTokenizer(max_len=128)
e = W.VALIDATION[0]
fr = va['episodes'][e]['windows']['approach_1'][:3] + va['episodes'][e]['windows']['place_2'][:3]
acts = np.load(W.R / 'prepared' / e / 'actions.npy')
feats = episode_features(acts, p.q['action_scale'], 'events')
st = np.load(W.R / 'prepared' / e / 'state.npy')[fr].astype(np.float32)
imgs = np.load(W.R / 'prepared' / e / 'images.npy', mmap_mode='r')
ob = p.observation(np.stack([np.asarray(imgs[f]) for f in fr]), st, None, feats[fr])
groups, nstate = CA.key_groups(p.tok, ob.tokenized_prompt, ob.tokenized_prompt_mask, 256, M.IMAGE_KEYS, 16)
norm = np.clip((st - p.q['state_center']) / p.q['state_scale'], -1, 1)
want = np.digitize(np.concatenate([norm, feats[fr]], 1), bins=np.linspace(-1, 1, 257)[:-1]) - 1
sp = p.tok._tokenizer
ok = True
for r in range(len(fr)):
    sidx = np.nonzero(groups[r] == CA.GROUPS.index('state'))[0] - 3 * 256
    txt = ''.join(sp.id_to_piece(int(t)) for t in np.asarray(ob.tokenized_prompt)[r][sidx]).replace('▁', ' ').split()
    ok &= [int(x) for x in txt] == list(want[r])
counts = {g: int((groups == i).sum()) for i, g in enumerate(CA.GROUPS)}
record('groups', ok and nstate == 20 and groups.shape[1] == 3 * 256 + 128 + 16, state_numbers=nstate, counts=counts,
       image_keys=list(M.IMAGE_KEYS))

# 5 mask -------------------------------------------------------------------------------------------------
n_of = {e: tr['episodes'][e]['events']['n_frames'] for e in W.TRAIN}
for e in W.TRAIN[:3]:
    assert len(np.load(W.R / 'prepared' / e / 'state.npy', mmap_mode='r')) == n_of[e]
ids = [(e, i) for e in W.TRAIN for i in range(n_of[e] - 15)]
stats = {}
for anchor in ('obs', 'target'):
    rows = []
    for e, i in ids:
        f = np.zeros(n_of[e], bool)
        for cls in W.PRE_CONVERGENCE:
            for k in (1, 2):
                f[tr['episodes'][e]['windows'][f'{cls}_{k}']] = True
        rows.append(np.repeat(f[i], 16) if anchor == 'obs' else f[np.minimum(np.arange(i, i + 16), n_of[e] - 1)])
    m = np.asarray(rows)
    raw = np.where(m, 3.0, 1.0)
    c = float(raw.mean(1).mean())
    stats[anchor] = {'train_windows': len(ids), 'step_share': float(m.mean()), 'windows_with_weighted_steps': int(m.any(1).sum()),
                     'c_W3': c, 'weight_share_W3': float((raw * m).mean(1).mean() / c)}
record('mask', stats['obs']['train_windows'] == 22973 and 0.10 < stats['obs']['step_share'] < 0.18, **stats)

all_ok = all(v['passed'] for v in results.values())
results['all_passed'] = all_ok
results['code_sha256'] = {f: W.sha256_file(HERE / f) for f in ('test_cpu.py', 'census_attention.py', 'pc_windows.py')}
(HERE / 'results').mkdir(exist_ok=True)
W.write_with_sha(HERE / 'results' / 'test_cpu.json', results)
print('ALL_PASSED', all_ok)
sys.exit(0 if all_ok else 1)
