# review/: independent checks of the frozen dev set `devset_pose_v1`

Nothing in this directory changes the frozen set (`../scenes/`, MANIFEST sha256 `e96fb204…1a07`).

## review_devset.py / review_devset.log (07:02 UTC, 2026-10-19)
`review_devset.py` re-derives every dev pose with scipy, without importing the generator. Every check passes except one:

- **What failed:** all 21 scenes report `FAIL ... independent pose reconstruction`.
- **Position error:** exactly 0.
- **Quaternion error:** 1.5e-8 to 5.3e-8, against a tolerance of 1e-9.

**This is not a pose error.** `quat_norm_audit.py` (log: `quat_norm_audit.log`, rc=0, 21/21) shows the cause:

- **Generator:** writes `q_dev = qz(yaw) ⊗ q_base` without renormalizing. `qz` has unit norm, so `|q_dev| == |q_base|`; the maximum difference is 2.2e-16.
- **Reviewer:** scipy `Rotation` normalizes, so `|q_expected| = 1`.
- **The frozen nominal v007 scenes carry the same non-unit norms**, with `| |q| - 1 |` up to 7.3e-8. The dev scenes inherit them unchanged.
- **The raw difference is fully explained.** It equals `| |q_base| - 1 | * max_k |u_k|` to within 1e-12 in every scene.
- **After normalizing both sides:**
  - the maximum quaternion difference is 2.2e-16;
  - the maximum rotation-angle difference is 3.3e-16 rad.

No re-freeze is needed: the poses match the documented construction to machine precision.

## attempt2/ (retry, 17:18 UTC, 2026-10-19)
Re-run verification of the frozen set. All logs are in `attempt2/`.

- **`verify_only.log`:** `run_dev_v007.py --verify-only`. Result: VERIFY_OK. The pinned v007 hashes and the manifest hash match.
- **`test_runner.log`:** 10/10 PASS.
- **`test_devset.log`:** run on `candidates/round1`. 19/19 PASS.
- **`refuse_badtag.log`, `refuse_nominal.log`:** both rc=3, refused before any run record or results directory is created.
- **Generator re-run:** reproduces byte-for-byte, recorded in `regen.log` and `regen_sha256.txt`. The scratch copy was then removed.
  - All 21 scenes, `generation_log.json` and `CANDIDATES.sha256` are identical to `../scenes/` and `../scenes/provenance/`.
  - The 21 frozen scenes are also byte-identical to `candidates/round1`.
- **Isaac smoke:** run on one dev scene (`dev_000033_irregular`), 10 s sim, 1 env, seed 0, against the localhost dummy hold endpoint (`../dummy_hold_policy.py`).
  - Records: `../runs/dev_smoke_dummyhold_s0_attempt2.json`, `../logs/smoke_dev_attempt2.log` and `../logs/dummy_smoke_attempt2.log`. Results are in `../results/dev_smoke_dummyhold_s0_attempt2/`.
  - Launched through `isaac_run.sh`. It waited on `isaac.lock` behind the E6 replay component, then ran 17:25:42–17:26:18 UTC on GPU0 with 0 other GPU processes. rc=0.
  - Run record: status `finished`; `closed_loop_code_matches_pinned` true; `v007_unchanged_after_run` true; `dev_manifest_unchanged_after_run` true.
  - The dummy served 1 session of 10 requests (100 steps).
  - Frame 0 in the npz equals the dev scene poses exactly (0.000 mm). It differs from nominal base 000033 by 7.98 mm, so the runner loads the perturbed scene, not the nominal one.
  - Movable blocks moved at most 0.217 and 0.296 mm over the 10 s.
  - Not a policy and not a score: every metric is 0 by construction.
  - The first dummy instance (900 s timeout) was stopped unused while the run waited for the lock. It was replaced by an 8400 s-timeout instance. Its log is `../logs/dummy_smoke_attempt2_first_900s_killed.log`.
