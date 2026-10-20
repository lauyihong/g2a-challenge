#!/usr/bin/env python3
"""Train-to-serve parity gate for the MolmoAct2 E1-recipe run (2026-10-20). Eval-only; NOT an official score.

One process = one (model, serve dtype):  --model ckpt|base  --serve-dtype fp32-amp|bf16  [--flow-loss]
Run with the MolmoAct2 venv:  $W/venv/bin/python -I -B parity_gate.py ...   (normally via run_parity_gpu7.sh)

What is replayed
  The eval-only dataset W/data/task32_e1_val (comparison/data_protocol.json split.validation, 7 episodes; the
  manifest's episode ids are asserted to be validation and not test). Windows = E1's validation windows
  (comparison_pi05.Data.eval_ids): per episode np.linspace(0, N-16, 16, dtype=int), 112 in all.
  Each window goes through serve_molmo.py's own MolmoPredictor (imported from the server file, unchanged), fed
  exactly as the server feeds it after its camfix:
    images  uint8 HxWx3 in training orientation, decoded with PIL from the dataset's PNG bytes; predict() then does
            torch.from_numpy(img).permute(2,0,1).float().div(255);
    state   [back J1-7, back gripper, since/300*2-1, releases-1]; the two counters are re-computed here from the
            recorded 10 Hz commands with pi05_v3_phase.episode_features(..., 'events')[:-1] and asserted equal
            to the stored dataset state;
    task    the official instruction (closed_loop_20261012/task3-2_track_10hz.json variants[0].instruction);
    seed    tower_protocol.sample_seed(42, k) for window k (the official per-request seed stream).
  Modes: sample (1 flow sample) and mean8 (mean of 8 postprocessed samples, float64 mean then float32, as the
  server's MolmoCandidate.raw does).
  base: the checkpoint's own config and saved pre/post-processors (same stats, prompt, cameras), but the weights
  are allenai/MolmoAct2 (cfg.checkpoint_path) with freshly initialised LoRA adapters (lora_B == 0, asserted), i.e.
  the untrained base. Implemented by skipping the fine-tuned safetensors load inside the unchanged
  MolmoPredictor (MolmoAct2Policy._load_as_safetensor -> no-op, this process only).

Extra parity checks (recorded in the summary)
  dataset_vs_server_inputs  for every window frame: LeRobotDataset (the training data path, no augmentation)
                            image tensors, state and task == the server-path tensors (bitwise).
  server_path               MolmoCandidate.raw (the server's request path: frozen-adapter validation, camfix on an
                            official-orientation observation, EpisodeHistory counters synced by step_index and fed
                            the recorded commands as 'returned' chunks) on chunk-aligned steps of 2 episodes, vs a
                            direct predict() with the same seed: counters equal and actions compared bitwise.
  flow_loss (--flow-loss)   policy.forward (the training loss, eval mode, bf16 autocast as in training,
                            torch.manual_seed fixed) on the 112 validation windows and on 120 train windows
                            (3 per train episode, no augmentation), for comparison with the logged training loss.

Error metric (E1's normalization): comparison/norms.npz action_std of the back-arm dims 8:16 (the normalization of
E1's logged validation 'normalized_active_mse'); also per dim, raw RMSE (mrad / mm) and the E1 training-scale
(q99-q01)/2 version.

GPU rules (2026-10-20 task): GPU7 headroom only; refuses unless torch.cuda.mem_get_info shows >= --min-free-gib
free; caps this process with torch.cuda.set_per_process_memory_fraction. The wrapper holds gpu7b.lock.
Never opens test-split episodes; reads only the train and validation datasets, norms.npz and the protocol file.
"""
import sys
sys.dont_write_bytecode = True
import os
import io
import json
import time
import hashlib
import argparse
import pathlib
import importlib.util
import traceback

import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
W = B / 'molmoact2_20261020'
EV = W / 'eval'
VAL_ROOT = W / 'data/task32_e1_val'
TRAIN_ROOT = W / 'data/task32_e1'
VAL_MANIFEST = W / 'data/task32_e1_val.manifest.json'
TRAIN_MANIFEST = W / 'data/task32_e1.manifest.json'
NORMS = B / 'comparison/norms.npz'
PROTOCOL = B / 'comparison/data_protocol.json'
SERVE = W / 'serve/serve_molmo.py'
TRACK = B / 'closed_loop_20261012/task3-2_track_10hz.json'
CAMS = ['left_back', 'left_wrist', 'back_wrist']          # dataset keys observation.images.<cam>
CHUNK = 16
BASE_SEED = 42


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(time.strftime('%H:%M:%SZ', time.gmtime()), *a, flush=True)


def load_serve():
    spec = importlib.util.spec_from_file_location('serve_molmo', SERVE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['serve_molmo'] = mod
    spec.loader.exec_module(mod)
    return mod


def split_check(manifest_path, split_name):
    split = json.loads(PROTOCOL.read_text())['split']
    man = json.loads(manifest_path.read_text())
    assert man['split'] == split_name, (manifest_path, man['split'])
    eps = sorted(man['episodes'], key=lambda e: e['episode_index'])
    for e in eps:
        assert e['episode'] in split[split_name] and e['episode'] not in split['test'], e['episode']
    assert [e['episode_index'] for e in eps] == list(range(len(eps)))
    return eps


def episode_files(root):
    """episode_index -> parquet file (each file of these datasets holds one episode; asserted)."""
    import pyarrow.parquet as pq
    out = {}
    for f in sorted((root / 'data').rglob('*.parquet')):
        idx = set(pq.read_table(f, columns=['episode_index']).column('episode_index').to_pylist())
        assert len(idx) == 1, (f, idx)
        out[idx.pop()] = f
    return out


def read_numeric(f):
    import pyarrow.parquet as pq
    t = pq.read_table(f, columns=['frame_index', 'observation.state', 'action', 'index'])
    fi = np.asarray(t.column('frame_index').to_pylist())
    assert np.array_equal(fi, np.arange(len(fi))), f
    state = np.asarray(t.column('observation.state').to_pylist(), dtype=np.float32)
    action = np.asarray(t.column('action').to_pylist(), dtype=np.float32)
    index = np.asarray(t.column('index').to_pylist())
    return state, action, index


def read_png_frames(f, rows):
    """uint8 HxWx3 (PIL RGB decode of the stored PNG) for the given frame rows, keyed by the official camera name
    (<cam>_camera), which is what MolmoPredictor.predict looks up after the server's camfix."""
    import pyarrow.parquet as pq
    from PIL import Image
    out = {r: {} for r in rows}
    for cam in CAMS:
        col = pq.read_table(f, columns=[f'observation.images.{cam}']).column(f'observation.images.{cam}')
        for r in rows:
            blob = col[int(r)].as_py()['bytes']
            with Image.open(io.BytesIO(blob)) as im:
                assert im.format == 'PNG', im.format
                arr = np.asarray(im.convert('RGB'))
            assert arr.shape == (480, 640, 3) and arr.dtype == np.uint8
            out[r][f'{cam}_camera'] = arr
        del col
    return out


def metrics(pred, tgt, std, qscale):
    err = np.asarray(pred, np.float64) - np.asarray(tgt, np.float64)        # [K,16,8]
    z = err / std
    zq = err / qscale
    return dict(
        nmse_e1=float(np.mean(z ** 2)),
        nmse_e1_per_dim=np.mean(z ** 2, axis=(0, 1)).tolist(),
        nmse_e1_per_step=np.mean(z ** 2, axis=(0, 2)).tolist(),
        nmse_e1_trainscale=float(np.mean(zq ** 2)),
        rmse_raw_per_dim=np.sqrt(np.mean(err ** 2, axis=(0, 1))).tolist(),
        active_joint_rmse_rad=float(np.sqrt(np.mean(err[:, :, :7] ** 2))),
        first_step_joint_rmse_rad=float(np.sqrt(np.mean(err[:, 0, :7] ** 2))),
        gripper_mae_mm=float(np.mean(np.abs(err[:, :, 7])) * 1000),
        n_windows=int(err.shape[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=['ckpt', 'base'], required=True)
    ap.add_argument('--serve-dtype', choices=['fp32-amp', 'bf16'], required=True)
    ap.add_argument('--checkpoint', required=True, help='<run>/checkpoints/<step> (its config/processors are used for base too)')
    ap.add_argument('--out', type=pathlib.Path, default=EV / 'parity')
    ap.add_argument('--gpu', default='7')
    ap.add_argument('--min-free-gib', type=float, default=35.0)
    ap.add_argument('--mem-fraction', type=float, default=0.40)
    ap.add_argument('--modes', default='sample,mean8')
    ap.add_argument('--flow-loss', action='store_true')
    ap.add_argument('--server-path-chunks', type=int, default=8, help='chunk-aligned steps per episode (2 episodes)')
    ap.add_argument('--cpu-dry', action='store_true', help='data, counters and dataset-vs-server input checks only; no model, no GPU')
    args = ap.parse_args()
    tag = f'{args.model}_{args.serve_dtype}' + ('_cpudry' if args.cpu_dry else '')
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    S = load_serve()                                    # imports the frozen adapter / protocol / counter code
    A, P = S.A, S.P
    device = S.setup_environment('cpu' if args.cpu_dry else args.gpu)   # before torch is imported
    if not args.cpu_dry:
        assert device == 'cuda' and os.environ['CUDA_VISIBLE_DEVICES'] == str(args.gpu)
    import torch
    summary = dict(tag=tag, model=args.model, serve_dtype=args.serve_dtype, checkpoint=str(args.checkpoint),
                   started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host_gpu=args.gpu,
                   files={str(p): sha256(p) for p in [SERVE, pathlib.Path(__file__).resolve(), NORMS, PROTOCOL, TRACK,
                                                       VAL_MANIFEST, TRAIN_MANIFEST]})
    if not args.cpu_dry:
        free, total = torch.cuda.mem_get_info()
        summary['gpu_free_gib_at_start'] = round(free / 2**30, 2)
        if free / 2**30 < args.min_free_gib:
            raise SystemExit(f'REFUSED: GPU{args.gpu} free {free / 2**30:.1f} GiB < {args.min_free_gib} GiB')
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
        summary['gpu_name'] = torch.cuda.get_device_name(0)
    track = json.loads(TRACK.read_text())
    task = track['variants'][0]['instruction']

    # ---------------- data (validation split only for the metric) ----------------
    val_eps = split_check(VAL_MANIFEST, 'validation')
    files = episode_files(VAL_ROOT)
    assert sorted(files) == list(range(len(val_eps))) == list(range(7)), sorted(files)
    norms = dict(np.load(NORMS))
    assert norms['active'][8:16].all(), norms['active']
    std = norms['action_std'][8:16].astype(np.float64)
    st = json.loads((VAL_ROOT / 'meta/stats.json').read_text())
    qscale = (np.asarray(st['action']['q99'], np.float64) - np.asarray(st['action']['q01'], np.float64)) / 2
    summary['e1_norm'] = dict(action_std_back=std.tolist(), active_dims=np.flatnonzero(norms['active']).tolist(),
                              trainscale_back=qscale.tolist())
    windows, numeric, frame_rows = [], {}, {}
    for e in val_eps:
        k = e['episode_index']
        state, action, index = read_numeric(files[k])
        n = len(state)
        assert n == e['frames'], (e['episode'], n, e['frames'])
        cmd16 = np.zeros((n, 16), np.float32)
        cmd16[:, 8:16] = action                               # events counters read only the back gripper (dim 15)
        feats = P.episode_features(cmd16, None, 'events')[:-1]
        assert np.array_equal(feats.astype(np.float32), state[:, 8:10]), f'{e["episode"]}: stored counters differ'
        numeric[k] = (state, action, index)
        rows = set(int(i) for i in np.linspace(0, n - CHUNK, 16, dtype=int))
        for i in sorted(rows):
            windows.append(dict(ep=k, episode=e['episode'], i=i, gidx=int(index[i])))
        frame_rows[k] = set(rows)
    sp_eps = [0, 1]
    for k in sp_eps:
        frame_rows[k] |= set(range(0, CHUNK * args.server_path_chunks, CHUNK))
    assert len(windows) == 112
    frames = {}
    for k in sorted(frame_rows):
        frames[k] = read_png_frames(files[k], sorted(frame_rows[k]))
    log('DATA', dict(windows=len(windows), frames=sum(len(v) for v in frames.values()), s=round(time.time() - t_start, 1)))
    tgt = np.stack([numeric[w['ep']][1][w['i']:w['i'] + CHUNK] for w in windows]).astype(np.float32)   # [112,16,8]

    def state10(k, i):
        return numeric[k][0][i].copy()

    # ---------------- dataset (training path) vs server-path inputs ----------------
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dts = {'action': [t / 10 for t in range(CHUNK)]}
    ds_val = LeRobotDataset('local/tower_task32_e1_val', root=VAL_ROOT, delta_timestamps=dts)
    bad = []
    for wk, w in enumerate(windows):
        it = ds_val[w['gidx']]
        for cam in CAMS:
            srv = torch.from_numpy(np.array(frames[w['ep']][w['i']][f'{cam}_camera'])).permute(2, 0, 1).float().div(255)
            if not torch.equal(it[f'observation.images.{cam}'], srv):
                bad.append((w['episode'], w['i'], cam))
        if not np.array_equal(it['observation.state'].numpy(), state10(w['ep'], w['i'])):
            bad.append((w['episode'], w['i'], 'state'))
        if not np.array_equal(it['action'].numpy(), tgt[wk]) or bool(it['action_is_pad'].any()):
            bad.append((w['episode'], w['i'], 'action'))
        if it['task'] != task:
            bad.append((w['episode'], w['i'], 'task'))
    summary['dataset_vs_server_inputs'] = dict(windows=len(windows), mismatches=bad[:20], n_mismatches=len(bad),
                                               ok=not bad)
    log('DATASET_VS_SERVER_INPUTS', summary['dataset_vs_server_inputs'])
    if args.cpu_dry:
        summary['cpu_dry'] = True
        (args.out / f'{tag}.json').write_text(json.dumps(summary, indent=1))
        log('CPU_DRY_DONE', round(time.time() - t_start, 1))
        return

    # ---------------- model, exactly serve_molmo.MolmoPredictor ----------------
    from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
    if args.model == 'base':
        MolmoAct2Policy._load_as_safetensor = classmethod(lambda cls, model, model_file, map_location, strict: model)
    ns = argparse.Namespace(dryrun=False, serve_dtype=args.serve_dtype, checkpoint=str(args.checkpoint))
    t0 = time.time()
    pred = S.MolmoPredictor(ns, 'cuda', track)
    lb_n, lb_max, lb_nz = 0, 0.0, 0
    for name, p in pred.policy.named_parameters():
        if 'lora_B' in name:
            lb_n += p.numel()
            lb_max = max(lb_max, float(p.detach().abs().max()))
            lb_nz += int((p.detach() != 0).sum())
    summary['model'] = dict(load_s=round(time.time() - t0, 1), settings=pred.settings, counter_check=pred.counter_check,
                            gpu_alloc_gib=round(torch.cuda.memory_allocated() / 2**30, 2),
                            lora_B_numel=lb_n, lora_B_max_abs=lb_max, lora_B_nonzero=lb_nz,
                            param_dtypes=sorted({str(p.dtype) for p in pred.policy.parameters()}))
    if args.model == 'base':
        assert lb_n > 0 and lb_max == 0.0, 'base: LoRA B must be zero (untrained adapters)'
    else:
        assert lb_nz > 0, 'checkpoint: LoRA B is all zero'
    log('MODEL', summary['model'])

    # ---------------- replay ----------------
    out_npz = dict(targets=tgt, win_ep=np.array([w['ep'] for w in windows]), win_i=np.array([w['i'] for w in windows]))
    summary['modes'] = {}
    for mode in [m for m in args.modes.split(',') if m]:
        n = {'sample': 1, 'mean8': 8}[mode]
        preds = np.zeros((len(windows), CHUNK, 8), np.float32)
        ms = []
        for k, w in enumerate(windows):
            seed = A.sample_seed(BASE_SEED, k)
            t0 = time.perf_counter()
            s = np.asarray(pred.predict(frames[w['ep']][w['i']], state10(w['ep'], w['i']), task, seed, n), np.float64)
            ms.append((time.perf_counter() - t0) * 1000)
            assert s.shape == (n, CHUNK, 8) and np.isfinite(s).all(), s.shape
            preds[k] = (s.mean(0) if mode == 'mean8' else s[0]).astype('<f4')
        out_npz[f'pred_{mode}'] = preds
        m = metrics(preds, tgt, std, qscale)
        m['latency_ms'] = dict(median=float(np.median(ms[2:])), p90=float(np.percentile(ms[2:], 90)), first=ms[:2])
        summary['modes'][mode] = m
        log('MODE', mode, {k: v for k, v in m.items() if not isinstance(v, list)})
        np.savez(args.out / f'{tag}_preds.npz', **out_npz)            # saved after every mode

    # ---------------- server request path (MolmoCandidate.raw) vs direct predict ----------------
    try:
        left8 = np.zeros(8, np.float32)                     # wire left-arm fill; not part of the compared back dims
        cand = S.MolmoCandidate(track, dict(track_sha256='parity', camera_order=[c for _, c, _ in pred.cameras]),
                                pred, 'mean8', left8, done_hold=None, serve_dtype=args.serve_dtype)
        rows = []
        for k in sp_eps:
            state, action, _ = numeric[k]
            conn = cand.connection()
            conn.on_reset(f'parity-{k}')
            for j, s in enumerate(range(0, CHUNK * args.server_path_chunks, CHUNK)):
                imgs = frames[k][s]
                obs = dict(schema=track['observation_schema'], step_index=int(s), sim_time_s=float(s) / 10,
                           task_variant=track['variants'][0]['id'], instruction=task,
                           joint_positions=np.stack([np.zeros(7, np.float32), state[s, :7]]).astype('<f4'),
                           gripper_widths_m=np.array([0.05, state[s, 7]], dtype='<f4'),
                           images={'left_back_camera': np.ascontiguousarray(imgs['left_back_camera'][::-1, ::-1]),  # official orientation
                                   'left_wrist_camera': imgs['left_wrist_camera'], 'back_wrist_camera': imgs['back_wrist_camera'],
                                   'right_front_camera': np.zeros((480, 640, 3), np.uint8)})
                seed = A.sample_seed(7, 100 * k + j)
                raw = conn.raw(obs, seed)
                feats_srv = np.asarray(conn.last_features, np.float32)
                direct = np.asarray(pred.predict(imgs, state10(k, s), task, seed, 8), np.float64).mean(0).astype('<f4')
                cmd = np.zeros((CHUNK, 16), np.float32)
                cmd[:, 8:16] = action[s:s + CHUNK]
                conn.history.returned(cmd)                  # the recorded commands are what gets 'executed'
                rows.append(dict(ep=k, step=s, counters_server=feats_srv.tolist(), counters_dataset=state[s, 8:10].tolist(),
                                 counters_equal=bool(np.array_equal(feats_srv, state[s, 8:10])),
                                 max_abs_diff=float(np.abs(raw[:, 8:16].astype(np.float64) - direct).max()),
                                 bit_equal=bool(np.array_equal(raw[:, 8:16], direct))))
        summary['server_path'] = dict(rows=rows, all_counters_equal=all(r['counters_equal'] for r in rows),
                                      n_bit_equal=sum(r['bit_equal'] for r in rows), n=len(rows),
                                      max_abs_diff=max(r['max_abs_diff'] for r in rows),
                                      history_anomalies=None)
        log('SERVER_PATH', {k: v for k, v in summary['server_path'].items() if k != 'rows'})
    except Exception:
        summary['server_path'] = dict(error=traceback.format_exc()[-2000:])
        log('SERVER_PATH_ERROR', summary['server_path']['error'])

    # ---------------- flow-matching loss (training objective) ----------------
    if args.flow_loss:
        try:
            from torch.utils.data import default_collate
            tr_eps = split_check(TRAIN_MANIFEST, 'train')
            ds_tr = LeRobotDataset('local/tower_task32_e1', root=TRAIN_ROOT, delta_timestamps=dts)
            tr_idx = []
            for e in tr_eps:
                ep = ds_tr.meta.episodes[e['episode_index']]
                lo, hi = int(ep['dataset_from_index']), int(ep['dataset_to_index'])
                assert hi - lo == e['frames'], (e['episode'], hi - lo, e['frames'])
                tr_idx += [lo + int(i) for i in np.linspace(0, hi - lo - CHUNK, 3, dtype=int)]

            def flow(ds, idxs, seed=1234, bs=8):
                torch.manual_seed(seed)
                vals, ns = [], []
                for j in range(0, len(idxs), bs):
                    batch = default_collate([ds[g] for g in idxs[j:j + bs]])
                    assert not bool(batch['action_is_pad'].any())
                    batch = pred.pre(batch)
                    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        loss, _ = pred.policy.forward(batch)
                    vals.append(float(loss))
                    ns.append(len(idxs[j:j + bs]))
                return float(np.average(vals, weights=ns)), vals
            t0 = time.time()
            v_mean, v_list = flow(ds_val, [w['gidx'] for w in windows])
            t_mean, t_list = flow(ds_tr, tr_idx)
            summary['flow_loss'] = dict(val_112=v_mean, train_120_noaug=t_mean, val_batches=v_list, train_batches=t_list,
                                        mode='policy.eval(), torch.no_grad, bf16 autocast, manual_seed 1234, batch 8',
                                        s=round(time.time() - t0, 1))
            log('FLOW_LOSS', dict(val=v_mean, train_noaug=t_mean))
        except Exception:
            summary['flow_loss'] = dict(error=traceback.format_exc()[-2000:])
            log('FLOW_LOSS_ERROR', summary['flow_loss']['error'])

    summary['gpu_peak_alloc_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    summary['wall_s'] = round(time.time() - t_start, 1)
    summary['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (args.out / f'{tag}.json').write_text(json.dumps(summary, indent=1))
    log('DONE', tag, summary['wall_s'], 's')


if __name__ == '__main__':
    main()
