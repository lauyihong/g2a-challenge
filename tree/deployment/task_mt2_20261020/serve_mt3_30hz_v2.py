"""tower-infer-v1 server for the OFFICIAL 30 Hz TRACK with an MT3 run, v2 (2026-10-23): serve_mt3_30hz.py (not edited)
with serve_mt3_v2.py's predictor and a GPU0 guard. Composition by import only: serve_mt2.py, serve_mt2_30hz.py,
serve_mt3.py, serve_mt3_30hz.py, serve_mt3_v2.py and mt_phase.py are not edited, and nothing else is combined (no lcs-v1,
no griplatch-v1, no done-hold).

Everything is serve_mt2_30hz.py's code, imported unchanged (Interp30, interpolation, MT2I30Candidate, check_track,
warm_up, I30Tap / connection_handler, plugin version '<mode>-interp30<a|b>'), with exactly these differences (W1-W3 are
serve_mt3_30hz.py's Y1-Y4 with serve_mt3_v2.py in place of serve_mt3.py):
  W1 predictor: serve_mt3_v2.MT3Predictor (pinned runs A, A+, B; accepted mix-trainer shas 6ae80c0c / 442cf062; params
     only, aux_params ignored);
  W2 artifact_entries: serve_mt2_30hz.artifact_entries(predictor, mode, schedule, base=serve_mt3_v2.artifact_entries(...))
     (= serve_mt2's entries + mt3 loader v2 setting + serve_mt3_v2.py + interp30 setting + serve_mt2_30hz.py) plus this
     file; freeze: serve_mt2_30hz.freeze's manifest with these entries, kind 'pi05-mt3-interp30', both mix trainers,
     serve_mt3_v2.py and this file among the sources, and serve_mt3_v2's 'mt3' block;
  W3 main / name rules: serve_mt3_30hz.main with W1/W2 and W4; the key contains 'mt3' and 'i30' and is not a key of
     another server; the policy id names mt3 and interp30 (interp30b for schedule b, eval-only with an eval-* key);
  W4 GPU guard (new; replaces serve_mt2_30hz's GPU4 guard): CUDA_VISIBLE_DEVICES must be '0'; GPU0 is shared by at most
     MAX_PER_GPU = 3 servers of THIS file (recognised by /proc/<pid>/cmdline naming this file's absolute path), each with
     XLA_PYTHON_CLIENT_MEM_FRACTION <= 0.25 and PREALLOCATE=false; any other compute process on GPU0 (foreign) -> refuse;
     memory used outside our servers >= 1 GiB -> refuse; free < fraction x total + 1 GiB -> refuse. After JAX init the
     same rule is checked again (this PID on GPU0's UUID only; every other PID there one of ours, <= 2).
     Note: serve_mt2_30hz.py / serve_mt2_lcs.py / serve_mt2.py never run on GPU0 next to these (their guards: GPU4 only /
     GPU0-3 idle only).
CPU test mode (tests only): MT2_CPU_TEST=1. Tests: tests/test_mt3_v2.py.
"""
import os
import re
import sys
import json
import time
import asyncio
import argparse
import pathlib

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
THIS = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE))
import serve_mt2 as S  # noqa: E402  (unchanged)
import serve_mt2_30hz as I  # noqa: E402  (unchanged)
import serve_mt3_v2 as M3  # noqa: E402  (unchanged)
assert pathlib.Path(S.__file__).resolve() == HERE / 'serve_mt2.py', S.__file__
assert pathlib.Path(I.__file__).resolve() == HERE / 'serve_mt2_30hz.py', I.__file__
assert pathlib.Path(M3.__file__).resolve() == HERE / 'serve_mt3_v2.py', M3.__file__
assert I.S is S and M3.S is S, 'one serve_mt2 module'
np, A, mt_prompt = S.np, S.A, S.mt_prompt
B, H, MT, OUT = S.B, S.H, S.MT, S.OUT
CPU_TEST = S.CPU_TEST
REFUSED_KEYS = tuple(sorted(set(I.REFUSED_KEYS) | set(M3.REFUSED_KEYS)))
GPUS = ('0',)               # W4
MAX_PER_GPU = 3
MAX_FRACTION = 0.25


def artifact_entries(predictor, mode, schedule=I.DEFAULT_SCHEDULE):
    """W2."""
    entries = I.artifact_entries(predictor, mode, schedule, base=M3.artifact_entries(predictor, mode))
    entries.append(dict(path=str(THIS.relative_to(B)), bytes=THIS.stat().st_size, sha256=S.sha(THIS)))
    return entries


identity_of = I.identity_of


def freeze(predictor, policy_id, track_path, track, out, transforms_checked, gpu, mode, schedule):
    """W2: serve_mt3_30hz.freeze with the v2 entries, sources and block."""
    entries = artifact_entries(predictor, mode, schedule)
    identity = identity_of(entries)
    sources = [H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', B / 'comparison_pi05.py',
               MT / 'train_mt_v2.py', *M3.trainer_sources(), S.MT_PROMPT_PATH, S.MT_PHASE_PATH, S.PI0_PY,
               pathlib.Path(S.__file__).resolve(), I.THIS, M3.THIS, THIS]
    variants = [v['id'] for v in track['variants']]
    manifest = dict(
        kind='pi05-mt3-interp30', policy_id=policy_id, run=predictor.name, checkpoint=predictor.checkpoint_kind,
        checkpoint_step=predictor.step, artifact_identity=identity,
        identity_algorithm='sha256(canonical JSON sorted file manifest; UTF8; sort_keys=True; separators comma/colon)',
        artifacts=entries, sources={str(p): S.sha(p) for p in sources},
        track_path=str(track_path), track_sha256=S.sha(track_path), track_id=track.get('id'), track_official=track.get('official'),
        track_version=track.get('version'), track_action_dt_s=track['action_dt_s'],
        track_variants=variants, bounds=dict(action_lower=track['action_lower'], action_upper=track['action_upper'],
                                             source='track file (track-level, shared by all variants)'),
        plugin=S.PLUGIN, plugin_version=I.plugin_version(mode, schedule), inference_mode=mode, inference_mode_spec=S.MODES[mode],
        seed_mode=S.MODES[mode]['seed_mode'], camera_transforms=S.CAMERA_TRANSFORMS,
        camera_transforms_checked_hdf5_per_task=transforms_checked,
        phase_input='events', phase_constants=predictor.config['phase_constants'], phase_module_sha256=S.PHASE_SHA,
        state_layout=f'model state [32] = clip((s - q01q99 center) / scale, -1, 1) [18] + mt_phase counters [3] + 0 x {S.STATE_PAD}',
        prompt_rule=mt_prompt.RULE, served_prompts={v['id']: mt_prompt.prompt_for(v['id'], v['instruction']) for v in track['variants']},
        training_prompts=predictor.prompts,
        instruction_check={v['id']: mt_prompt.check_instruction(v['id'], v['instruction']) for v in track['variants']},
        state_mapping='[jp[0], g[0], jp[1], g[1], lift_L=0, lift_B=0] -> clip((s - q01q99 center) / scale, -1, 1)',
        inactive_dims={t: [int(i) for i in np.flatnonzero(~predictor.active[t])] for t in variants},
        observation_keys_read=I.OBSERVATION_KEYS_READ, own_history_read=I.OWN_HISTORY_READ,
        done_hold='not offered (serve_mt2.py offers none)',
        action_execution=dict(I.i30_setting(schedule), tag=I.TAGS[schedule], description=I.description(schedule)),
        mt3=dict(predictor.mt3, loader=M3.loader_setting()), gpu=gpu)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
        assert old['track_sha256'] == manifest['track_sha256'], 'Track changed under the same key: use a new --key'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


def check_names(key, policy_id, run, schedule):
    """W3 argument rules (serve_mt3_30hz.check_names with serve_mt3_v2)."""
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', policy_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', key)
    assert 'interp30' in policy_id, 'the policy id must name the execution layer (interp30)'
    assert 'i30' in key and 'mt3' in key and key not in REFUSED_KEYS, 'use a key of its own containing "mt3" and "i30"'
    if schedule == 'b':
        assert 'interp30b' in policy_id and key.startswith('eval-'), 'schedule b is eval-only (eval-* key, interp30b id)'
    else:
        assert 'interp30b' not in policy_id, 'interp30b names schedule b'
    return M3.check_names(key, policy_id, run)


# --------------------------------------------------------------------------------------------------------- W4 GPU0 guard
def is_ours(pid):
    """True if PID runs this file (absolute path in /proc/<pid>/cmdline). Tests may replace this function."""
    return I.is_server(pid, THIS)


def classify(rows):
    """nvidia-smi compute-app rows (pid, used MiB) -> (ours, foreign)."""
    ours, foreign = [], []
    for r in rows:
        (ours if is_ours(r[0]) else foreign).append(list(r))
    return ours, foreign


def gpu_guard(smi=None):
    """W4 before JAX starts. smi: the nvidia-smi query function (tests pass a stub)."""
    smi = smi or S.nvidia_smi
    index = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if index not in GPUS:
        raise SystemExit(f'serve_mt3_30hz_v2.py: GPU{"/".join(GPUS)} only (CUDA_VISIBLE_DEVICES={index!r})')
    frac = float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', 'nan'))
    if not 0 < frac <= MAX_FRACTION or os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') != 'false':
        raise SystemExit(f'serve_mt3_30hz_v2.py: needs XLA_PYTHON_CLIENT_MEM_FRACTION <= {MAX_FRACTION} (got {frac}) and '
                         f'XLA_PYTHON_CLIENT_PREALLOCATE=false')
    info = {r[0]: r for r in smi('--query-gpu=index,uuid,memory.used,memory.free,memory.total,name')}
    if index not in info:
        raise SystemExit(f'serve_mt3_30hz_v2.py: no GPU {index}')
    _, uuid, used, free, total, name = info[index]
    used, free, total = int(used), int(free), int(total)
    busy = [r[1:] for r in smi('--query-compute-apps=gpu_uuid,pid,used_memory') if r[0] == uuid]
    ours, foreign = classify(busy)
    if foreign:
        raise SystemExit(f'serve_mt3_30hz_v2.py: GPU{index} has compute processes that are not serve_mt3_30hz_v2.py '
                         f'servers {foreign}; refusing to start')
    if len(ours) >= MAX_PER_GPU:
        raise SystemExit(f'serve_mt3_30hz_v2.py: GPU{index} already runs {len(ours)} of these servers (max {MAX_PER_GPU})')
    unaccounted = used - sum(int(r[1]) for r in ours)
    if unaccounted >= 1024:
        raise SystemExit(f'serve_mt3_30hz_v2.py: GPU{index} has {unaccounted} MiB used outside our servers; refusing to start')
    need = int(frac * total) + 1024
    if free < need:
        raise SystemExit(f'serve_mt3_30hz_v2.py: GPU{index} has {free} MiB free, needs {need}; refusing to start')
    return {'index': index, 'uuid': uuid, 'name': name, 'memory_used_mib_at_start': used, 'memory_free_mib_at_start': free,
            'memory_total_mib': total, 'mem_fraction': frac, 'shared': bool(ours), 'max_per_gpu': MAX_PER_GPU,
            'guard': 'serve_mt3_30hz_v2 W4 (GPU0, <= 3 serve_mt3_30hz_v2.py servers, nothing else)',
            'other_mt3_i30_processes_at_start': ours}


def owner_check(gpu, timeout=60, smi=None, pid=None):
    """W4 after JAX created its client: this PID holds memory on GPU0's UUID only; every other PID there is one of ours
    (<= MAX_PER_GPU - 1)."""
    smi = smi or S.nvidia_smi
    pid, mine, others = str(pid or os.getpid()), set(), []
    end = time.monotonic() + timeout
    while True:
        apps = smi('--query-compute-apps=gpu_uuid,pid,used_memory')
        mine = {r[0] for r in apps if r[1] == pid}
        others = [list(r[1:]) for r in apps if r[0] == gpu['uuid'] and r[1] != pid]
        if mine or time.monotonic() > end:
            break
        time.sleep(2)
    ours, foreign = classify(others)
    if mine != {gpu['uuid']} or foreign or len(ours) > MAX_PER_GPU - 1:
        raise SystemExit(f'GPU check failed after JAX init: this process on {sorted(mine)} (want only GPU{gpu["index"]} '
                         f'{gpu["uuid"]}), other processes there: {others} (foreign: {foreign})')
    return {'pid': int(pid), 'gpu_uuids_of_this_process': sorted(mine), 'other_processes_on_gpu': others,
            'other_mt3_i30_servers': ours}


async def main():
    """W3: serve_mt3_30hz.main with W1, W2, W4."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True, help='name of the frozen manifest and obslog in serve/ (contains "mt3" and "i30")')
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run', required=True, help=f'one of {sorted(M3.RUNS)} (comparison_mt/runs)')
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    ap.add_argument('--inference-mode', choices=list(S.MODES), default=S.DEFAULT_MODE)
    ap.add_argument('--schedule', choices=list(I.SCHEDULES), default=I.DEFAULT_SCHEDULE,
                    help='a: plan every 48 steps, rows from the cache in between (official); b: plan at every request (eval only)')
    ap.add_argument('--track', type=pathlib.Path, default=I.TRACK_30HZ, help='the official Task1-3 30 Hz track (sha256 pinned)')
    args = ap.parse_args()
    assert not CPU_TEST, 'MT2_CPU_TEST is for tests only'
    run = check_names(args.key, args.policy_id, args.run, args.schedule)
    track_path = args.track.resolve()
    if S.sha(track_path) != I.TRACK_30HZ_SHA:
        raise SystemExit(f'serve_mt3_30hz_v2.py: {track_path} is not the pinned official 30 Hz track ({I.TRACK_30HZ_SHA[:12]})')
    gpu = gpu_guard()
    track = json.loads(track_path.read_text())
    OUT.mkdir(exist_ok=True)
    predictor = M3.MT3Predictor(run, args.checkpoint)
    transforms_checked = S.check_camera_transforms(json.loads(predictor.protocol_path.read_text()))
    owner = owner_check(gpu)
    I.check_track(track, predictor)
    manifest = freeze(predictor, args.policy_id, track_path, track, OUT / f'{args.key}_manifest.json', transforms_checked,
                      dict(gpu, owner_check=owner), args.inference_mode, args.schedule)
    A.PLUGIN, A.VERSION = S.PLUGIN, I.plugin_version(args.inference_mode, args.schedule)   # this process only
    shared = I.MT2I30Candidate.build(track, manifest, predictor, args.inference_mode, args.schedule)
    for v in track['variants']:
        r = mt_prompt.check_instruction(v['id'], v['instruction'])
        if not r['matches_official']:
            print('WARNING_INSTRUCTION_DIFFERS_FROM_TRAINING', json.dumps(r), flush=True)
    I.warm_up(shared, track)
    (OUT / 'obslog').mkdir(exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    handle = I.connection_handler(shared, log, time.strftime('%Y%m%dT%H%M%S', time.gmtime()))
    from websockets.asyncio.server import serve
    async with serve(handle, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], args.inference_mode, 'exec=' + I.TAGS[args.schedule],
              'dt=' + repr(track['action_dt_s']), manifest['artifact_identity'][:23], 'run=' + predictor.name,
              'step=' + str(predictor.step), 'variants=' + ','.join(manifest['track_variants']), flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
