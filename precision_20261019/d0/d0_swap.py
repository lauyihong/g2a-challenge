"""D0 image-swap probe, GPU stage (openpi venv; one GPU; zero-noise one-step inference).

usage (run through run_d0.sh, which sets the GPU, the lock and the memory limits):
  d0_swap.py --run RUN [--checkpoint final|best|STEP] [--sets validation,train_ref] [--variants all,back_wrist,left_wrist]
             [--stride 0.2] [--batch 16] [--prompt official|train] [--tag NAME] [--limit N] [--parity]

RUN is a directory name under comparison/runs or an absolute run directory (config.json, pi_normalization.npz,
checkpoints/<step>/params, <best|final>_metrics.json), so later checkpoints (AUX, E4-PC, any step) work unchanged.

For every recipient frame (validation / train_ref demonstration x placed block x window x delta, from the D0 labels)
the recipient's recorded state, gripper-event phase features and the prompt are kept, and the images are either the
recipient's own ('none') or, per variant, the chosen camera slots taken from every other demonstration of the same set
at the phase-aligned frame (same block, same window, same delta before that demonstration's own event). Each input
gets one deterministic action chunk:
  zero1 = Pi0.sample_actions(num_steps=1, noise=zeros): one Euler step from t=1 with zero noise (implemented here,
          independent of serve_v6), then the run's action de-normalisation, inactive dims at their training mean and
          the published track bounds, exactly as V3Predictor.predict / the adapter do.
A second pass of every 'none' input in reverse batch order ('none_repeat') measures the numerical noise floor.
Writes dumps/<tag>.npz (+ .json, + .sha256.json). d0_analyze.py turns the dump into FK and g.
Offline, recorded data only; not a closed-loop result.
"""
import os
import sys
import json
import time
import argparse
import hashlib
import pathlib
import threading
os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_triton_gemm=false')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.25')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('TOWER_DEADLINE', '2099-01-01T00:00:00+00:00')
os.environ.update(WANDB_MODE='disabled', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
HERE = pathlib.Path(__file__).resolve().parent
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(B))
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
import numpy as np
from d0_common import CAMERAS, VARIANTS, DEFAULT_VARIANTS, WINDOWS, Split, sha256_file, write_manifest

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--run', required=True)
ap.add_argument('--checkpoint', default='final', help='best | final | integer step')
ap.add_argument('--labels', default=str(HERE / 'labels/d0_labels_v1.npz'))
ap.add_argument('--sets', default='validation,train_ref')
ap.add_argument('--train-subset', type=int, default=8)
ap.add_argument('--variants', default=','.join(DEFAULT_VARIANTS))
ap.add_argument('--windows', default='', help='comma list of label windows (default: all non-post-convergence)')
ap.add_argument('--stride', type=float, default=0.2, help='delta stride in seconds (multiple of 0.1)')
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--prompt', choices=['official', 'train'], default='official')
ap.add_argument('--tag', default=None)
ap.add_argument('--out-dir', default=str(HERE / 'dumps'))
ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N jobs')
ap.add_argument('--parity', action='store_true', help='also reproduce one stored V3Predictor sample (G42 final only)')
ap.add_argument('--no-hash-params', action='store_true')
ap.add_argument('--e5-check', default='', help='an e5_offline_dump.py npz of the same run/step: recompute its zero1 windows with '
                'this loader and report the difference (cross-check with the E5 component; validation frames only)')
args = ap.parse_args()

vis = os.environ.get('CUDA_VISIBLE_DEVICES', '')
# GPU policy of 2026-10-19 18:15 UTC: GPU4 only, once the main session has created precision_20261019/GPU4_OPEN;
# GPU0/1/3 only after the main session has released them (D0_ALLOW_GPU0_3); never GPU2 (other project), GPU5 (official
# endpoint) or GPU6/7 (production endpoints).
assert (vis == '4' and (B / 'evaluation/precision_20261019/GPU4_OPEN').exists()) or \
    (vis in ('0', '1', '3') and os.environ.get('D0_ALLOW_GPU0_3') == 'yes-main-session'), \
    f'CUDA_VISIBLE_DEVICES={vis!r}: D0 runs on GPU4 once GPU4_OPEN exists; GPU0/1/3 only when the main session has released them; never 2/5/6/7'

from comparison_pi05 import R, M, PROMPT, pi0_config, tokenizer, jax, nnx   # noqa: E402
import jax.numpy as jnp   # noqa: E402
from pi05_v3_policy import V3Predictor   # noqa: E402
from pi05_v3_phase import COUNTERS, constants, episode_features   # noqa: E402

TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
LO, HI = (np.asarray(TRACK[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
PROMPTS = {'official': TRACK['variants'][0]['instruction'], 'train': PROMPT}
CACHE = HERE / 'jax-cache'


def load_predictor(run, checkpoint):
    """V2Predictor.__init__ + V3Predictor.__init__ (pi05_v2_policy.py / pi05_v3_policy.py) with two changes:
    any integer step is accepted, and the compilation cache is this component's own directory."""
    run_dir = pathlib.Path(run) if os.path.isabs(run) else R / 'runs' / run
    assert jax.device_count() == 1, 'Expose one GPU only'
    p = V3Predictor.__new__(V3Predictor)
    p.name, p.run = run_dir.name, run_dir
    p.config = json.loads((run_dir / 'config.json').read_text())
    p.state_mode = p.config.get('state_mode', 'recorded')
    p.step = json.loads((run_dir / f'{checkpoint}_metrics.json').read_text())['step'] if checkpoint in ('best', 'final') else int(checkpoint)
    p.checkpoint = run_dir / 'checkpoints' / str(p.step) / 'params'
    assert p.checkpoint.is_dir(), p.checkpoint
    p.q = dict(np.load(run_dir / 'pi_normalization.npz'))
    p.norm = dict(np.load(R / 'norms.npz'))
    p.protocol = json.loads((R / 'data_protocol.json').read_text())
    assert tuple(p.protocol['cameras']) == CAMERAS
    assert hashlib.sha256((R / 'data_protocol.json').read_bytes()).hexdigest() == p.config['protocol_sha']
    p.tok = tokenizer.PaligemmaTokenizer(max_len=128)
    CACHE.mkdir(exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', str(CACHE))
    mc = pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128, discrete_state_input=True,
                              paligemma_variant='gemma_2b', action_expert_variant='gemma_300m')
    model = mc.load(M.restore_params(p.checkpoint), remove_extra_params=False)
    model.eval()
    p.graph, p.params = nnx.split(model)
    jax.block_until_ready(p.params)
    assert sum(x.size for x in jax.tree.leaves(p.params)) == p.config['params']
    p.phase_input = p.config.get('phase_input', 'none')
    assert p.phase_input == 'none' or p.phase_input in COUNTERS
    if p.phase_input == 'events':
        assert p.config.get('phase_constants') == constants(), 'pi05_v3_phase constants differ from the trained run'
    graph = p.graph

    @jax.jit
    def sample10(params, rng, observation):
        model = nnx.merge(graph, params)
        model.eval()
        return model.sample_actions(rng, observation, num_steps=10)

    @jax.jit
    def zero1(params, observation):
        model = nnx.merge(graph, params)
        model.eval()
        b = observation.state.shape[0]
        noise = jnp.zeros((b, model.action_horizon, model.action_dim), dtype=jnp.float32)
        return model.sample_actions(jax.random.key(0), observation, num_steps=1, noise=noise)

    p.sample, p.zero1 = sample10, zero1
    return p


def to_raw(p, out, n):
    """V3Predictor.predict's conversion, then the track bounds (the adapter's clip)."""
    out = np.asarray(out)[:, :, :18]
    raw = out * p.q['action_scale'] + p.q['action_center']
    raw[:, :, ~p.norm['active']] = p.norm['action_mean'][~p.norm['active']]
    if raw.shape != (n, 16, 18) or not np.isfinite(raw).all():
        raise ValueError('Invalid action chunk')
    return np.clip(raw[:, :, :16], LO, HI).astype(np.float32)


def predict_zero1(p, images, state, phase, prompt):
    n = len(state)
    ob = p.observation(images, state, [prompt] * n, phase)
    return to_raw(p, p.zero1(p.params, jax.device_put(ob)), n)


def hash_params(path, out):
    files = sorted(f for f in path.rglob('*') if f.is_file())
    entries = [dict(path=str(f.relative_to(B)) if str(f).startswith(str(B)) else str(f), bytes=f.stat().st_size, sha256=sha256_file(f)) for f in files]
    out['entries'] = len(entries)
    out['bytes'] = sum(e['bytes'] for e in entries)
    out['sha256_of_entries'] = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    out['entries_list'] = entries


def main():
    t0 = time.time()
    split = Split()
    labels_path = pathlib.Path(args.labels)
    z = np.load(labels_path)
    lab_eps = [str(e) for e in z['episodes']]
    win_names = [str(w) for w in z['windows']]
    lab_meta = json.loads(labels_path.with_suffix('.json').read_text())
    post = {w['label']: w['post_convergence'] for w in lab_meta['windows']}
    lo_of = {w['label']: w['lo'] for w in lab_meta['windows']}
    windows = [w for w in (args.windows.split(',') if args.windows else win_names) if w]
    assert all(w in win_names for w in windows), windows
    variants = [v for v in args.variants.split(',') if v]
    assert all(v in VARIANTS and v != 'none' for v in variants), variants
    k = round(args.stride / 0.1)
    assert k >= 1 and abs(k * 0.1 - args.stride) < 1e-9, 'stride must be a multiple of 0.1 s'
    p = load_predictor(args.run, args.checkpoint)
    tag = args.tag or f'{p.name}__{args.checkpoint}'
    ph_info = {}
    hinfo = {}
    hthread = None
    if not args.no_hash_params:
        hthread = threading.Thread(target=hash_params, args=(p.checkpoint, hinfo), daemon=True)
        hthread.start()
    print('D0_MODEL', json.dumps(dict(run=p.name, step=p.step, phase_input=p.phase_input, state_mode=p.state_mode, load_s=round(time.time() - t0, 1))), flush=True)

    # ---- frames and jobs
    sets = [s for s in args.sets.split(',') if s]
    rows_of = {}       # (episode, block, window_idx, delta) -> label row
    for i in range(len(z['ep'])):
        rows_of[(int(z['ep'][i]), int(z['block'][i]), int(z['window'][i]), round(float(z['delta'][i]), 3))] = i
    jobs = []          # (set_idx, rec_row, donor_row, variant_idx, repeat)
    vnames = ['none'] + variants + ['none_repeat']
    frames = {}        # label row -> (images, state, phase)
    set_eps = {}
    for si_, sname in enumerate(sets):
        eps = split.episode_set(sname, args.train_subset)
        set_eps[sname] = eps
        eidx = [lab_eps.index(e) for e in eps]
        rec_rows = []
        for ei in eidx:
            for wname in windows:
                wi = win_names.index(wname)
                for b in (1, 2):
                    for key in sorted(kk for kk in rows_of if kk[0] == ei and kk[1] == b and kk[2] == wi):
                        dl = key[3]
                        if abs(round((dl - lo_of[wname]) / 0.1) % k) > 0:
                            continue
                        rec_rows.append(rows_of[key])
        for r in rec_rows:
            jobs.append((si_, r, r, 0, 0))
            e, b, wi, dl = int(z['ep'][r]), int(z['block'][r]), int(z['window'][r]), round(float(z['delta'][r]), 3)
            for ej in eidx:
                if ej == e:
                    continue
                dr = rows_of[(ej, b, wi, dl)]
                for vi, v in enumerate(variants):
                    jobs.append((si_, r, dr, vi + 1, 0))
        frames.update({r: None for r in rec_rows})
    rep = [(s, r, d, len(vnames) - 1, 1) for (s, r, d, v, _) in jobs if v == 0][::-1]
    jobs += rep
    if args.limit:
        jobs = jobs[:args.limit]
        need = {j[1] for j in jobs} | {j[2] for j in jobs}
        frames = {r: None for r in frames if r in need}
    # ---- load the needed frames (prepared data of train/validation only, through the split guard)
    by_ep = {}
    for r in frames:
        by_ep.setdefault(int(z['ep'][r]), []).append(r)
    for ei, rs in by_ep.items():
        e = lab_eps[ei]
        pr = split.prepared(e)
        im = np.load(pr / 'images.npy', mmap_mode='r')
        st = np.load(pr / 'state.npy')
        ac = np.load(pr / 'actions.npy')
        feats = episode_features(ac, p.q['action_scale'], p.phase_input) if p.phase_input != 'none' else None
        ph_info[e] = None if feats is None else dict(rows=int(len(feats)))
        for r in rs:
            f = int(z['frame'][r])
            frames[r] = (np.ascontiguousarray(im[f]), st[f].astype(np.float32), None if feats is None else feats[f].astype(np.float32))
    opened = split.assert_clean()
    print('D0_JOBS', json.dumps(dict(jobs=len(jobs), frames=len(frames), sets={s: len(v) for s, v in set_eps.items()}, variants=vnames,
                                     windows=windows, stride=args.stride)), flush=True)

    prompt = PROMPTS[args.prompt]

    def inputs(js):
        imgs, sts, phs = [], [], []
        for (_, r, dr, vi, _) in js:
            rim, rst, rph = frames[r]
            if vnames[vi] in ('none', 'none_repeat'):
                im = rim
            else:
                dim = frames[dr][0]
                slots = VARIANTS[vnames[vi]]
                im = np.stack([dim[c] if c in slots else rim[c] for c in range(3)])
            imgs.append(im)
            sts.append(rst)
            phs.append(rph)
        return np.stack(imgs), np.stack(sts), (None if phs[0] is None else np.stack(phs))

    # ---- determinism / batch checks on the first batch
    bs = args.batch
    first = jobs[:bs] + [jobs[-1]] * (bs - len(jobs[:bs]))
    a1 = predict_zero1(p, *inputs(first), prompt)
    t_c = time.time()
    a2 = predict_zero1(p, *inputs(first), prompt)
    t_batch = time.time() - t_c
    det = dict(first_batch_repeat_max_abs_rad=float(np.abs(a1 - a2).max()), first_batch_bitwise_equal=bool(np.array_equal(a1, a2)),
               seconds_per_batch=round(t_batch, 3), batch=bs)
    print('D0_DETERMINISM', json.dumps(det), flush=True)

    # ---- optional parity with a stored V3Predictor sample (sampling_offline.py dump, G42 final)
    parity = None
    if args.parity:
        from tower_protocol import sample_seed
        dump = B / 'evaluation/pi05_v3_20261014/offline' / f'sampling_{p.name}__{args.checkpoint}_n8.npz'
        if dump.exists():
            dz = np.load(dump)
            ei, blk, back, t = (int(x) for x in dz['rel_meta'][0])
            e = str(dz['episodes'][ei])
            pr = split.prepared(e)
            im = np.asarray(np.load(pr / 'images.npy', mmap_mode='r')[t])
            s = np.load(pr / 'state.npy')[:, :16]
            ac = np.load(pr / 'actions.npy')[:, :16]
            feats = episode_features(ac, p.q['action_scale'], p.phase_input)
            seed = sample_seed(7000, 0)
            key = jax.random.fold_in(jax.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
            state = np.concatenate([s[t], np.zeros(2)]).astype('<f4')
            ob = p.observation(im[None], state[None], [PROMPTS['official']], feats[t][None])
            out = np.asarray(p.sample(p.params, key, jax.device_put(ob)))[:, :, :18]
            raw = out * p.q['action_scale'] + p.q['action_center']
            raw[:, :, ~p.norm['active']] = p.norm['action_mean'][~p.norm['active']]
            mine = np.clip(raw[0, :, :16], LO, HI)
            ref = dz['rel_chunks'][0, 0, 0]
            parity = dict(dump=dump.name, episode=e, frame=t, max_abs_rad=float(np.abs(mine - ref).max()),
                          bitwise_equal=bool(np.array_equal(mine.astype(np.float32), ref.astype(np.float32))))
        else:
            parity = dict(dump=dump.name, skipped='no stored dump for this run')
        print('D0_PARITY', json.dumps(parity), flush=True)
        split.assert_clean()

    # ---- optional cross-check with the E5 component's zero1 (e5_offline_dump.py: B=1 calls through V3Predictor.predict, unclipped)
    e5chk = None
    if args.e5_check:
        dz = np.load(args.e5_check)
        assert str(dz['run']) == p.name and int(dz['step']) == p.step, f"E5 dump is for {dz['run']} step {dz['step']}"
        eps5 = [str(e) for e in dz['episodes']]
        assert set(eps5) <= set(split.validation), 'E5 dump episodes must be validation episodes'
        ims, sts, phs, cache = [], [], [], {}
        for ei, _kind, _blk, _back, t, _r in dz['meta']:
            e = eps5[int(ei)]
            if e not in cache:
                pr = split.prepared(e)
                cache[e] = (np.load(pr / 'images.npy', mmap_mode='r'), np.load(pr / 'state.npy')[:, :16],
                            episode_features(np.load(pr / 'actions.npy')[:, :16], p.q['action_scale'], p.phase_input))
            im, s16, feats = cache[e]
            ims.append(np.asarray(im[int(t)]))
            sts.append(np.concatenate([s16[int(t)], np.zeros(2)]).astype('<f4'))
            phs.append(feats[int(t)])
        n5 = len(ims)
        res5 = []
        for s0 in range(0, n5, bs):
            sl = slice(s0, min(s0 + bs, n5))
            k_ = sl.stop - sl.start
            pad = lambda a: np.stack(a[sl] + [a[sl][-1]] * (bs - k_))   # noqa: E731  (same batch size as the main loop)
            ob = p.observation(pad(ims), pad(sts), [PROMPTS['official']] * bs, pad(phs))   # E5 dumps use the official prompt
            o = np.asarray(p.zero1(p.params, jax.device_put(ob)))[:k_, :, :18]
            raw = o * p.q['action_scale'] + p.q['action_center']
            raw[:, :, ~p.norm['active']] = p.norm['action_mean'][~p.norm['active']]
            res5.append(raw[:, :, :16])
        mine5, ref5 = np.concatenate(res5).astype(np.float32), dz['zero1'].astype(np.float32)
        e5chk = dict(dump=pathlib.Path(args.e5_check).name, dump_sha256=sha256_file(args.e5_check), windows=n5, batch=bs, e5_batch=1,
                     max_abs_rad=float(np.abs(mine5 - ref5).max()), bitwise_equal=bool(np.array_equal(mine5, ref5)))
        print('D0_E5_CHECK', json.dumps(e5chk), flush=True)
        split.assert_clean()

    # ---- main loop
    out = np.zeros((len(jobs), 16, 16), np.float32)
    t_loop = time.time()
    for s in range(0, len(jobs), bs):
        js = jobs[s:s + bs]
        n = len(js)
        pad = js + [js[-1]] * (bs - n)
        out[s:s + n] = predict_zero1(p, *inputs(pad), prompt)[:n]
        if (s // bs) % 50 == 0:
            el = time.time() - t_loop
            print('D0_PROGRESS', s + n, '/', len(jobs), f'{el:.0f}s', f'{(s + n) / max(el, 1e-9):.1f} inputs/s', flush=True)
    loop_s = time.time() - t_loop
    if hthread is not None:
        hthread.join()
    J = np.array(jobs, dtype=np.int64)
    dest = pathlib.Path(args.out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    npz = dest / f'{tag}.npz'
    np.savez_compressed(npz, set_idx=J[:, 0], rec_row=J[:, 1], donor_row=J[:, 2], variant_idx=J[:, 3], repeat=J[:, 4], chunks=out,
                        sets=np.array(sets), variants=np.array(vnames))
    meta = dict(
        what='D0 image-swap probe dump (offline, recorded data; not a closed-loop result)', tag=tag,
        run=p.name, run_dir=str(p.run), checkpoint=args.checkpoint, step=p.step, phase_input=p.phase_input, state_mode=p.state_mode,
        mode='zero1: sample_actions(num_steps=1, noise=zeros(B,16,32)); de-normalised as V3Predictor.predict; clipped to track bounds',
        prompt=args.prompt, prompt_text=prompt, sets={s: set_eps[s] for s in sets}, variants=vnames, camera_slots=list(CAMERAS),
        windows=windows, windows_post_convergence={w: post[w] for w in windows}, stride_s=args.stride, batch=bs, jobs=len(jobs), limit=args.limit,
        determinism=det, parity=parity, e5_check=e5chk, gpu_seconds_loop=round(loop_s, 1), wall_seconds=round(time.time() - t0, 1),
        inputs_per_second=round(len(jobs) / max(loop_s, 1e-9), 2), cuda_visible_devices=vis,
        jax_devices=[str(dv) for dv in jax.devices()], labels=labels_path.name, labels_sha256=sha256_file(labels_path),
        protocol_sha256=split.sha256, opened_episodes=opened, test_episodes_opened=0,
        run_files={n: sha256_file(p.run / n) for n in ['config.json', 'pi_normalization.npz'] if (p.run / n).exists()},
        params_hash={k_: v for k_, v in hinfo.items() if k_ != 'entries_list'} or None,
        code={f.name: sha256_file(f) for f in [HERE / 'd0_swap.py', HERE / 'd0_common.py']},
        shared_code={f.name: sha256_file(f) for f in [B / 'pi05_v3_policy.py', B / 'pi05_v2_policy.py', B / 'pi05_v3_phase.py', B / 'comparison_pi05.py']})
    npz.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    if hinfo.get('entries_list'):
        (dest / f'{tag}.params_sha256.json').write_text(json.dumps(hinfo['entries_list'], indent=0))
    write_manifest(dest / f'{tag}.sha256.json', [npz, npz.with_suffix('.json')], dict(labels_sha256=meta['labels_sha256'], protocol_sha256=split.sha256,
                   params_sha256_of_entries=(meta['params_hash'] or {}).get('sha256_of_entries')))
    print('D0_SWAP_DONE', npz, json.dumps(dict(jobs=len(jobs), loop_s=round(loop_s, 1), inputs_per_s=meta['inputs_per_second'])), flush=True)


if __name__ == '__main__':
    main()
