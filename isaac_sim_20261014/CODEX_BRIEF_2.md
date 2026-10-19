# Task 2 for Codex: make the Isaac Sim replica fast enough for policy evaluation (2026-10-14)

Continue your own work from Task 1 (read `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/REPORT_codex.md`,
`PROGRESS.md` and the server code under `/root/autodl-tmp/tower_sim/replica/`). Same machine, same hard limits as in
`CODEX_BRIEF.md` (only the rented server; never touch 101.132.253.253 or any other host; no passwords; read-only inputs;
local writes only under `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/`; no git commits; calibrate only
against recorded demonstrations, never to improve a policy's score; keep NVIDIA telemetry disabled via `boot.py`).
Final report in Chinese: `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/REPORT_codex_2.md`.

## Situation
- Your `closed_loop.py` works, but with the real policy it is far too slow: a run of model A (scene 000046, seed 0,
  tag `replica_A_final_s0_000046`, started 19:56 UTC on GPU0, PathTracing, video 1 FPS) needed ~160 minutes for the
  first 160 simulated seconds. **Do not stop, modify or reuse that run or its tag; leave GPU0 to it until it finishes.
  Use GPU1 for your experiments until then.**
- A policy server for model A is reachable from the rented server at `ws://127.0.0.1:18787` (a reverse SSH tunnel to the
  training server; one model process that serializes inference, ~1 s per request). Use it for at most ONE episode at a time
  while the run above is active, and at most two concurrent episodes afterwards. Do not try to reach anything behind it.
- Physics (v005_response_filter, 120 Hz PhysX) must stay exactly as frozen.

## Goals
1. **Speed.** Target: one 210 s episode (132 policy requests, 16-step chunks, 10 Hz control) in at most ~10 minutes wall
   clock, with the four 480x640 observation images still faithful. Measure where the time goes (physics stepping vs. rendering
   per request vs. video vs. waiting for the policy). Candidate levers: RTX real-time renderer (RaytracedLighting) instead of
   PathTracing, fewer samples/subframes for PathTracing, rendering only the 4 observation cameras and only at request
   steps, cheaper or no video, GPU PhysX vs CPU PhysX (only if it keeps the expert-replay results identical within noise),
   running several episodes in parallel (processes per GPU, both GPUs). For every rendering option report the image SSIM/MAE
   against the demonstrations' frame 0 (same method as M1) and the expert replay result must stay 7/7 (< 5 mm) — physics
   must not change.
2. **Batch runner.** A script that runs a list of (scene, seed) episodes against a given policy port with N parallel workers,
   writes one result folder per episode (trajectory, requests, events, summary, optional low-FPS video) and an aggregate
   summary with success at the END of 210 s at 5/10/15 mm, both-blocks grasped, per-block final xy error, gripper closes
   after the second release, non-target blocks moved > 10 mm. Make it resumable (skip finished episodes).
3. **Robustness hooks (M4).** Command-line options for the official perturbation types: block mass scale, friction scale,
   whole-layout shift (<= 15 mm per axis, yaw <= 10 deg), per-layer misalignment (<= 8 mm, <= 5 deg) and lighting changes.
   Defaults off. Show that each option takes effect (one short demonstration each) and that with all options off the
   expert replay is unchanged.

## Deliverables
Code under `/root/autodl-tmp/tower_sim/replica/` (mirror to `isaac_sim_20261014/replica/`), progress appended to
`PROGRESS.md`, and `REPORT_codex_2.md` with the timing table, the chosen fast configuration (its SSIM numbers and the 7/7
replay check), exact commands for the batch runner, and anything still blocking. Time box: about 4 hours of work; stop
earlier when the goals are met.
