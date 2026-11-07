"""GPU4 wrapper for the UNCHANGED serve_mt3_30hz_v2.py (2026-10-24 re-host of pi05-mt3ai30 / pi05-mt3a2i30).

The two MT3 official candidates were on GPU0 next to each other; serve_mt3_30hz_v2.py's W4 guard pins GPU0 and refuses
any compute process that is not one of its own servers. On 10-24 the user moved all four official candidates to GPU4.
This wrapper imports the unchanged server module and replaces ONLY its two guard functions (gpu_guard, owner_check) and
GPUS: GPU4; every other compute process there must be a serve_mt2_lcs.py / serve_mt2_30hz.py / serve_mt3_30hz_v2.py
server of this deployment directory (recognised by /proc/<pid>/cmdline, unchanged rule I.is_server); <= 2 MT3 servers;
memory used outside known servers < 1 GiB; free >= fraction x total + 1 GiB. Nothing that enters the artifact identity
is touched (same files, run, track, inference settings); the server verifies the frozen manifest
(identity + policy id + track sha) on start.

usage: python -u gpu4_mt3_wrap.py /nvme4/.../serve_mt3_30hz_v2.py <server args>   (the server path stays in argv so
the existing cmdline-based guards of the other servers recognise this process as a serve_mt3_30hz_v2.py server)
"""
import os
import sys
import time
import asyncio
import pathlib

D = pathlib.Path('/nvme4/tower-challenge-training/deployment/task_mt2_20261020')
SERVER = D / 'serve_mt3_30hz_v2.py'
GPU = '4'
MAX_MT3 = 2


def main():
    assert len(sys.argv) > 1 and sys.argv[1] == str(SERVER), f'first argument must be {SERVER}'
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(D))
    import serve_mt3_30hz_v2 as X
    assert pathlib.Path(X.__file__).resolve() == SERVER, X.__file__
    S, I = X.S, X.I

    def kind(pid):
        if I.is_server(pid, X.THIS):
            return 'mt3i30'
        if I.is_server(pid, I.LCS_SERVER):
            return 'lcs'
        if I.is_server(pid, I.THIS):
            return 'i30'
        return None

    def gpu_guard():
        index = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if index != GPU:
            raise SystemExit(f'gpu4_mt3_wrap: GPU{GPU} only (CUDA_VISIBLE_DEVICES={index!r})')
        frac = float(os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION', 'nan'))
        if not 0 < frac <= X.MAX_FRACTION or os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') != 'false':
            raise SystemExit(f'gpu4_mt3_wrap: needs XLA_PYTHON_CLIENT_MEM_FRACTION <= {X.MAX_FRACTION} (got {frac}) and '
                             f'XLA_PYTHON_CLIENT_PREALLOCATE=false')
        info = {r[0]: r for r in S.nvidia_smi('--query-gpu=index,uuid,memory.used,memory.free,memory.total,name')}
        _, uuid, used, free, total, name = info[index]
        used, free, total = int(used), int(free), int(total)
        busy = [list(r[1:]) for r in S.nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory') if r[0] == uuid]
        known = {k: [r for r in busy if kind(r[0]) == k] for k in ('mt3i30', 'lcs', 'i30')}
        foreign = [r for r in busy if kind(r[0]) is None]
        if foreign:
            raise SystemExit(f'gpu4_mt3_wrap: GPU{index} has compute processes that are not official servers {foreign}')
        if len(known['mt3i30']) >= MAX_MT3:
            raise SystemExit(f'gpu4_mt3_wrap: GPU{index} already runs {len(known["mt3i30"])} MT3 servers')
        unaccounted = used - sum(int(r[1]) for r in busy)
        if unaccounted >= 1024:
            raise SystemExit(f'gpu4_mt3_wrap: GPU{index} has {unaccounted} MiB used outside known servers')
        need = int(frac * total) + 1024
        if free < need:
            raise SystemExit(f'gpu4_mt3_wrap: GPU{index} has {free} MiB free, needs {need}; refusing to start')
        return {'index': index, 'uuid': uuid, 'name': name, 'memory_used_mib_at_start': used, 'memory_free_mib_at_start': free,
                'memory_total_mib': total, 'mem_fraction': frac, 'shared': bool(busy), 'max_mt3_per_gpu': MAX_MT3,
                'guard': 'gpu4_mt3_wrap.py (10-24 GPU4 re-host: lcs / i30 / mt3i30 official servers only)',
                'known_servers_at_start': known}

    def owner_check(gpu, timeout=60):
        pid, mine, others = str(os.getpid()), set(), []
        end = time.monotonic() + timeout
        while True:
            apps = S.nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory')
            mine = {r[0] for r in apps if r[1] == pid}
            others = [list(r[1:]) for r in apps if r[0] == gpu['uuid'] and r[1] != pid]
            if mine or time.monotonic() > end:
                break
            time.sleep(2)
        foreign = [o for o in others if kind(o[0]) is None]
        n_mt3 = sum(kind(o[0]) == 'mt3i30' for o in others)
        if mine != {gpu['uuid']} or foreign or n_mt3 > MAX_MT3 - 1:
            raise SystemExit(f'GPU check failed after JAX init: this process on {sorted(mine)} (want only GPU{gpu["index"]} '
                             f'{gpu["uuid"]}), other processes there: {others} (foreign: {foreign})')
        return {'pid': int(pid), 'gpu_uuids_of_this_process': sorted(mine), 'other_processes_on_gpu': others}

    X.GPUS = (GPU,)
    X.gpu_guard = gpu_guard
    X.owner_check = owner_check
    print('GPU4_WRAPPER serve_mt3_30hz_v2.py guard replaced (GPU4, lcs/i30/mt3 servers only)',
          time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), flush=True)
    asyncio.run(X.main())


if __name__ == '__main__':
    main()
