"""Cross-process local policy concurrency limits; protect the user's original episode."""
import contextlib,fcntl,pathlib,time
PROTECTED='replica_A_final_s0_000046'
def protected_active():
    for p in pathlib.Path('/proc').glob('[0-9]*/cmdline'):
        try:
            a=p.read_bytes().split(b'\0')
            if any(x.rsplit(b'/',1)[-1]==b'closed_loop.py' for x in a) and PROTECTED.encode() in a:return True
        except (OSError,PermissionError):pass
    return False
def protect_gpu(gpu):
    if gpu==0 and protected_active():raise RuntimeError('GPU0 reserved for '+PROTECTED)
@contextlib.contextmanager
def policy_slot(port,dummy=False):
    if dummy:yield;return
    root=pathlib.Path('/root/autodl-tmp/tower_sim/replica/results/policy_locks');root.mkdir(exist_ok=True)
    held=None
    while held is None:
        for i in range(1 if protected_active() else 2):
            f=(root/f'port{port}_slot{i}.lock').open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);held=f;break
            except BlockingIOError:f.close()
        if held is None:time.sleep(1)
    try:yield
    finally:fcntl.flock(held,fcntl.LOCK_UN);held.close()
