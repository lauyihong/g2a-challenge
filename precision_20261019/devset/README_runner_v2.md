# `run_dev_v007_v2.py`: strict front end for the dev-set runner (added 2026-10-19, attempt 3)

Local v007 replica only. Nothing here is an official score. The frozen dev set `devset_pose_v1` is unchanged (`scenes/MANIFEST.json` sha256 `e96fb204…1a07`). `README.md` and `run_dev_v007.py` (v1) are frozen (0444) and were not edited. This file supplements `README.md`.

## Why
The 2026-10-19 review of this component (workflow wf_ddc56b5f, review:devset, non-blocking item 2) found a gap in v1:

- v1 refuses `--episodes` and `--tag` in the pass-through arguments only by exact name.
- `closed_loop_v007.py` parses with argparse's default `allow_abbrev=True`.
- So a pass-through `--epi X` or `--episode X` reaches the closed loop, which expands it to `--episodes`. The later value wins, so it overrides the scene list the wrapper built, while `runs/<tag>.json` still lists the wrapper's scenes.

`test_runner_v2.py` reproduces the gap without running v1 (checks 5–6).

## What v2 adds (all before anything runs; refusal = exit 3, nothing written)
1. **Pins v1:** `run_dev_v007.py` must hash to `f8d1eb83…896e`, and is then loaded from that file.
2. **Checks the closed-loop option table:**
   - The six pinned v007 hashes are checked through v1.
   - v2 reads `closed_loop_v007.py`'s option table with `ast` and compares it to a mirror inside v2: 12 options, each with name, type, nargs, choices, action, required and default.
   - The mirror is tied to closed loop `603a4c0f…`. Any difference refuses.
3. **Parses the whole command line strictly,** with `allow_abbrev=False`. It refuses:
   - `--episodes` in any spelling;
   - any abbreviation, of both v2's own options and the pass-through options;
   - unknown options and stray tokens;
   - a repeated option;
   - wrong types, choices or nargs.

   A run (anything other than `--verify-only`) needs `--tag dev_…`, `--port` and `--expected-policy-id`.
4. **Checks the environment:**
   - Refuses if any of these are non-empty: `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `PYTHONUSERBASE`, `PYTHONPLATLIBDIR`, `PYTHONINSPECT`.
   - Also refuses an enabled, non-empty user site-packages directory on `sys.path`.
   - This gives the import isolation `python -I` would give. The launch itself stays as v007 and `isaac_run.sh` do it, without `-I`.
5. **`--dry-run` (v2 only):**
   - Runs v1's hash, manifest and scene checks, scene selection, and the "tag not used yet" check.
   - Prints `DRYRUN_OK {...}` and writes nothing.
6. **Otherwise:**
   - Hands the unchanged argv to v1's `main()`. v1 runs all its own checks again, then runs the unmodified `closed_loop_v007.py`.
   - v2 adds a `guard_wrapper` block to `runs/<tag>.json`: the v2 path and sha256, v1's sha256, the argv, and the names of any `PYTHON*` variables.

## Use (preferred over calling v1 directly)
```
cd /root/autodl-tmp/tower_sim/precision_20261019/devset
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
$PY -I -B run_dev_v007_v2.py --verify-only
$PY -I -B run_dev_v007_v2.py --dry-run --tag dev_<CAND>_<mode>_s0 --scenes all --port <PORT> --expected-policy-id <ID> --seed 0
nohup ./isaac_run.sh logs/dev_<CAND>_<mode>_s0.log 14400 run_dev_v007_v2.py --tag dev_<CAND>_<mode>_s0 --scenes all \
    --port <PORT> --expected-policy-id <ID> --seed 0 [--video] > /dev/null 2>&1 &
```
- **`--gpu`:** `isaac_run.sh` appends `--gpu N` itself. Passing `--gpu` as well is refused as a repeat.
- **Judging a run:** use `runs/<tag>.json`. Check `status` is `finished`, `closed_loop_code_matches_pinned` is true, and `guard_wrapper.sha256` equals this file's hash. Do not judge by the exit code.
- **Checking a smoke run:** `smoke_check_v2.py TAG` re-checks the record, then checks that npz frame 0 equals the dev scene poses.

## Verification (2026-10-19, AutoDL)
The logs are in `review/attempt3/`; see `review/attempt3/README.md`.
- **`test_runner_v2.py`:** all 48 checks pass on CPU, with no Isaac. Every CLI probe carries `--dry-run`, so even a broken guard could not launch Isaac.
- **Isaac smoke:** run through `isaac_run.sh` + v2 on one dev scene for 10 s, against the localhost dummy hold endpoint. Checked with `smoke_check_v2.py`.

## Files
| file | sha256 |
|---|---|
| `run_dev_v007_v2.py` | see `RUNNER_V2.sha256` |
| `test_runner_v2.py` | see `RUNNER_V2.sha256` |
| `smoke_check_v2.py` | see `RUNNER_V2.sha256` |
