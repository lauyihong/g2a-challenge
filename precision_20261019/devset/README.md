# v007 pose-only dev evaluation set (Task3-2) — `devset_pose_v1`

Local replica only. Nothing here is an official score. Approval: AGENTS.md 2026-10-17 exception item 1, plus the 2026-10-19 supplement item 4. This set is for dev evaluation only. It is never used for training, normalisers, statistics or crop boxes.

- AutoDL (authoritative): `/root/autodl-tmp/tower_sim/precision_20261019/devset/`
- Aliyun copy (manifest and reports only): `/nvme4/tower-challenge-training/evaluation/precision_20261019/devset/`
- Local mirror: `precision_20261019/devset/`

## What it is
- **Size:** 21 scenes, from 7 bases × 3 cases.
- **Bases:** the 7 frozen v007 validation scenes 000021/23/32/33/40/44/46, read-only. The base list comes from `data_protocol.json` `split['validation']`, and the generator asserts it is disjoint from `split['test']`. An audit hook refuses any path that names a test episode, any `.hdf5`, and anything under `tower_sim/data/`. No demonstration HDF5 is opened.
- **Ranges:** taken only from `official_docs_20261015/text/task-prompts.md`, at the full official ranges with uniform sampling:
  - `shifted`: movable assembly XY ±15 mm per axis, yaw ±10° (l.68-69).
  - `irregular`: each supported movable layer XY ±8 mm per axis, yaw ±5° (l.71-72).
  - `combined`: pose part only, assembly XY ±10 mm, yaw ±8° (l.77-78). Mass, friction and lighting are not applied.
- **Unchanged from the base scene:** foundation blocks, destination bases, goals (`target_mapping`), and robot `qpos0` and `cmd0` (task-prompts.md:45).
- **Interpretation:** the docs leave some details open. These choices are recorded in the manifest:
  - The assembly is the two non-fixed blocks. It is rotated rigidly about the XY centroid of those blocks, then translated.
  - In `irregular`, each layer gets its own independent offset relative to its nominal pose. Consecutive layers can therefore be misaligned by up to 16 mm and 10°.
  - z follows the supporting top plane at the new XY (task-prompts.md:80).
  - Orientation is Rz(yaw) × the frame-0 orientation, so the settled frame-0 tilt of about 1° is kept.
- **Seeds:** `seed = 910000 + 100*slot + attempt`, where `slot = 3*base_index + case_index` and attempt runs 0..99. The full range is 910000..912099, sampled with `numpy.random.default_rng` (PCG64). All 21 scenes were accepted at attempt 0, with no geometry rejections and no settle rejections. Every sampled value is stored in the scene file (`dev.sampled`) and in `MANIFEST.json`.
- **Checks:**
  - Geometric (block size 150×50×30 mm, read from the official stage by `probe_block_geometry.py`):
    - The centre of mass lies inside the support hull with a margin of at least 2 mm. The observed minimum is 13.5 mm.
    - Stacking interpenetration stays within the frame-0 value + 0.3 mm. The observed maximum change is +0.12 mm.
    - OBB collision with 1 mm clearance: no hits.
  - Isaac settle check (`settle_check.py`, v007 physics, 4 envs, robot command held at `qpos0`, 2 s): every movable block's centre moves less than 1 mm.
    - Result: 21/21 pass, with a maximum of 0.778 mm.
    - The 7 nominal scenes, run alongside as a control, also pass 7/7, with a maximum of 0.643 mm. Both nominal and dev blocks relax within about 0.4 s from the frame-0 tilt, then stay still.
    - Supplementary run with the command held at `cmd0` (`settle_supplement_cmd0.py`, post-freeze diagnostic): robot drift is at most 0.0016 rad, and the block displacements are identical. Holding `qpos0` makes the back arm sag by up to 0.087 rad, but the arm does not touch the blocks.
- **Frozen 2026-10-19 06:49 UTC.** `scenes/` holds:
  - the 21 scene files;
  - `MANIFEST.json` (sha256 `e96fb204b4392bd184bb95cdc0a83139366251d9f66c437a6d7a7a4c4c2f1a07`);
  - `MANIFEST.json.sha256` and `SHA256SUMS`;
  - `provenance/`: generator, generation log, settle report, geometry probe and doc copies.

  Everything is chmod 0444/0555. The generator sha256 is `f44c613a…`; a re-run is byte-identical, which the freeze script checks.

## Run a model on it
`run_dev_v007.py` runs the **unmodified** `closed_loop_v007.py`:
- It imports `v007_env` and points `V.V` at `shadow_v007/`. In that directory, the code and config entries are symlinks to the frozen v007 files, `scenes` points to the frozen dev scenes, and `results` points to `devset/results`.
- It then executes `closed_loop_v007.py` with runpy.

It refuses with exit 3 in any of these cases:
- any of these files has changed: `closed_loop_v007.py`, `v007_env.py`, `v007_metrics.py`, `configs/v007_frozen.json`, `boot.py`, `official_config_v007.json`;
- `MANIFEST.json` differs from the pinned hash;
- a scene hash does not match, or a scene file is writable;
- the tag does not start with `dev_`, or it already exists.

```
cd /root/autodl-tmp/tower_sim/precision_20261019/devset
/root/autodl-tmp/envs/isaacsim51/bin/python -I run_dev_v007.py --verify-only          # hash checks only
nohup ./isaac_run.sh logs/dev_E1_zero1_s0.log 14400 run_dev_v007.py --tag dev_E1_zero1_s0 --scenes all \
   --port <eval port> --expected-policy-id <id> --seed 0 [--video] &
```
- **`isaac_run.sh`:** takes `flock` on `precision_20261019/isaac.lock`, refuses if 2 or more GPU compute processes are already running, picks the least-used GPU, adds a timeout and `nice 19`, and appends `--gpu N`.
- **Lock caveat:** a full 21-scene run holds that lock for its whole duration, roughly 2 h per model-seed, judged from the nominal runs (about 0.7 h per 7 scenes).
- **`--scenes` values:** `all`, `case:shifted|irregular|combined`, or a comma-separated list of ids.
- **Outputs:**
  - Results go to `results/<tag>/`, the closed-loop format (`summary.json`, `aggregate.json`, npz).
  - The run record goes to `runs/<tag>.json`. It holds the status, args, wrapper and v007 hashes, a check that the closed loop's own `code_sha256` matches the pinned values, and the result file hashes.
- **Check the status in `runs/<tag>.json`, not the process exit code.** Kit exits with 0 even after a Python exception.

## Verification done (2026-10-19)
- **`test_devset.py`:** 17 unit checks (quaternions, clipping, hull, SAT, stacking depth, ranges, audit guard), plus 2 checks per candidate directory: invariants, seed reproduction and official ranges. ALL 19 PASSED.
- **`test_runner.py`:** 10 checks, all PASSED:
  - the live v007 and manifest hashes verify;
  - a tampered scratch copy of `v007_env.py` is refused;
  - a writable, edited scene or an edited manifest is refused;
  - scene selection works.

  `--verify-only` passes. A bad tag and a nominal id are refused with rc=3.
- **Smoke test** (`results/dev_smoke_dummyhold_s0_try2`, `runs/…_try2.json` status `finished`):
  - One dev scene (`dev_000021_shifted`), 10 s sim, 1 env, run against `dummy_hold_policy.py`. This is a localhost-only dummy that holds the observed joints; it is not a policy.
  - 100 steps and 10 requests. The closed loop's `code_sha256` matches the pinned values, and v007 and the manifest are unchanged after the run.
  - Block motion over the 10 s was at most 0.545 mm.
  - The first attempt (`dev_smoke_dummyhold_s0`, status `failed`, empty results directory kept) failed because the dummy server crashed: websockets 12 has no `ping_timeout`. This exercised the failure path of the run record.
- **Isaac time** on AutoDL GPU0, one process at a time: probe 12 s, settle 32 s, smoke 13 s + 37 s, supplement 33 s. No Aliyun GPU was used.

## Caveats
- With 7 scenes per case and one seed, this set flags gross failures and shows sensitivity to pose. It cannot resolve millimetre-level differences between candidates.
- Every candidate ranked with the set must be run on all 21 scenes, with the same seed and mode.
- Never use dev results to tune training ranges; the AGENTS.md 10-17 rules apply.
