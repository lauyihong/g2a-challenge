# review/attempt3/: third workflow launch of build:devset (2026-10-19, 18:16–18:35 UTC)

## Summary
- The frozen dev set `devset_pose_v1` was **not** regenerated. Regenerating would create a second, conflicting frozen set. It is unchanged.
- The one code-level gap from the review was closed with new files only (`../run_dev_v007_v2.py`, see `../README_runner_v2.md`).
- Nothing here is an official score.

## Re-verification of the frozen state
All checks are CPU-only.
- **`frozen_state.log`:**
  - `scenes/MANIFEST.json` = `e96fb204…1a07`, equal to `MANIFEST.json.sha256`.
  - `sha256sum -c SHA256SUMS`: 33/33 OK.
  - 22 files are 0444, and `scenes/` and `provenance/` are 0555.
- **`verify_only_v1.log`, `verify_only_v2.log`:** both report VERIFY_OK with rc 0, and the six pinned v007 hashes match.
- **Copies, checked from the session that launched this attempt (not logged here):**
  - The local mirror `precision_20261019/devset/` equals AutoDL on all 108 of the mirror's files. The only extra files on AutoDL are the reviewer's own `review/adversarial_20261019/`.
  - The Aliyun copy has the manifest `e96fb204`; its scenes SHA256SUMS pass 33/33 and its review SHA256SUMS 15/15.

## New: strict runner `run_dev_v007_v2.py` (fixes review non-blocking item 2, the argparse prefix gap)
- **`test_runner_v2.log`:** `python -I -B test_runner_v2.py` gives rc 0, ALL 48 CHECKS PASSED.
  - The gap is reproduced without running v1.
  - 20 malformed or abbreviated pass-through forms are refused, including `--epi`, `--episode`, `--ep=`, `--ta`, `--sc`, `--see`, `--sec`, repeats, stray tokens, a bad choice, a bad type and short nargs.
  - A full valid command is accepted, and forwarding it cannot override `--episodes`/`--tag`.
  - The environment guard and the record hook work.
  - CLI probes: verify-only (with and without `-I`), dry-run, and rc-3 refusals for `--epi`, `--episodes`, a nominal id, an existing tag, a bad tag and `PYTHONPATH`.
  - `runs/`, `results/`, `scenes/` and `shadow_v007/` are unchanged afterwards.
- **Isaac smoke through the new runner:**
  - Launched as `isaac_run.sh` → `run_dev_v007_v2.py` → v1 → the unmodified `closed_loop_v007.py`.
  - Scene `dev_000046_combined` (the first combined-case smoke; earlier smokes used shifted and irregular), 10 s sim, 1 env, seed 0.
  - Endpoint: the localhost dummy hold endpoint `../dummy_hold_policy.py` on 127.0.0.1:18991. It is not a policy.
  - Logs: `../logs/smoke_dev_v2guard.log` (START 18:26:08, END 18:26:46 UTC, rc 0, GPU0, gpu_procs_before=0) and `../logs/dummy_smoke_v2guard.log` (1 session, 10 requests, EXIT).
  - Run record: `../runs/dev_smoke_v2guard_s0.json` (copy: `dev_smoke_v2guard_s0.json`). Results: `../results/dev_smoke_v2guard_s0/`.
- **`smoke_check_v2.log`:** `smoke_check_v2.py dev_smoke_v2guard_s0` gives ALL_PASS 11/11:
  - status is `finished`;
  - `guard_wrapper.sha256` equals the live v2 (`479b7f2c`), and the v1 hash equals the live v1 (`f8d1eb83`);
  - the closed-loop code matches the pins, and v007 and the dev manifest are unchanged after the run;
  - the result hashes match the record;
  - npz frame 0 equals the dev scene poses (2.98e-5 mm, 2.41e-6 deg) and is offset 7.92 mm in xy from nominal base 000046 for both movable blocks;
  - 101 frames cover 0–10 s;
  - the movable blocks moved 0.19 and 0.66 mm and the fixed blocks 0.0 mm;
  - every metric is 0 by construction.
- **Afterwards:** 0 GPU processes, no dummy or Isaac process left, nothing under `v007/` newer than 18:00 UTC, no `dev_*` in `v007/results`, `scratch/` empty, and no new `__pycache__` entries.

## Resources
- **AutoDL:** Isaac about 38 s wall on GPU0, one process, under `isaac.lock` with a 600 s timeout. CPU tests took seconds.
- **Aliyun:** copies only, no GPU.

## Files
See `SHA256SUMS` in this directory. The new top-level files are listed in `../RUNNER_V2.sha256`.
