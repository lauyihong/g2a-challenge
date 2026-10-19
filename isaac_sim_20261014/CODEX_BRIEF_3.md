# Task 3 for Codex: closed-loop fidelity of the replica, then a three-model comparison (2026-10-14/15)

Continue from your Task 1 and Task 2 reports (`isaac_sim_20261014/REPORT_codex.md`, `REPORT_codex_2.md`, `PROGRESS.md`,
server code `/root/autodl-tmp/tower_sim/replica/`). Same machine and the same hard limits as `CODEX_BRIEF.md` (only the rented
server; never touch 101.132.253.253 or any other host; no passwords; read-only inputs; local writes only under
`isaac_sim_20261014/`; no git commits; calibrate the simulator ONLY against recorded demonstrations, never to improve a
policy's score; keep NVIDIA telemetry disabled). Final report in Chinese: `isaac_sim_20261014/REPORT_codex_3.md`.

## New finding (from Claude)
Expert replay matches the recordings, but closed-loop policy behaviour does not yet match the official simulator:
- Official logs of model A (6 complete episodes, sample seed 0, scenes unknown, judged by our kinematic analysis):
  release #1 at 24.0–25.4 s; release #2 at 48.1–49.5 s (5 of 6 at 49.4–49.5 s); in every episode 5 gripper close commands after
  the second release, all closing on nothing (observed width ~43.5 mm; holding a block reads 50–54 mm); first empty close at
  71.6–72.7 s; the left-arm joint 1 observation drifts linearly at 6.706e-6 rad/s.
- Replica, same model, scene 000046, seed 0 (your `task2_A_210_fast` and Claude's `replica_A_final_s0_000046`): release #1 at
  ~33.7 s with the commanded pose ~24 mm higher than the demonstrations' release pose, release #2 at ~54.5 s, 2 closes after the
  second release; success at 210 s. The policy is much slower than in the official simulator.
- Cause found: in ALL 55 demonstrations the left-arm COMMAND (`leader/qpos`) is constant, but the OBSERVED left joint 1
  (`observations/qpos`) drifts exactly linearly at 6.7056e-6 rad/s (std across episodes 1.3e-12, max residual from a line
  < 2e-7 rad). Left joint 7 drifts ~3.2e-6 ± 2.2e-6 rad/s, joint 5 ~ -3.8e-7 rad/s, others ~0. There are also static offsets
  between observed and commanded left joints (observed − commanded at t=0: j2 ≈ −0.00046, j4 ≈ +0.0027, j7 ≈ +0.0072 rad).
  The official simulator shows the same drift under model A's constant left-arm commands, so it is a property of the official
  controller. The replica's left arm does not drift (slope ~1e-9 rad/s), so a policy in the replica sees left-arm inputs it never
  saw in training. (Those dimensions have a normalisation scale of 0.001 rad, so the 0.0014 rad drift over 210 s is large for the
  policy.) Statistics: `/root/autodl-tmp/tower_sim/left_arm_creep_stats.json`.

## Goals
1. **v006: reproduce the official controller's behaviour under constant commands.** Model the left arm's drift and static
   offsets (and check whether the back arm has the same mechanism, e.g. a linear-in-time component in observed − commanded
   during holds) as a property of the replica's controller, fitted only on the demonstrations. Prefer a physically plausible
   mechanism (e.g. a constant velocity bias / torque with the drive, gravity sag with the existing gains) over a hard-coded state
   override, but the observed state must match the recordings. Acceptance: expert replay still >= 7/7 within 5 mm with left-arm
   state RMSE vs the recordings clearly lower than v005; with constant commands the left joint 1 slope is 6.7056e-6 rad/s and
   the static offsets match. Version it as `configs/v006_*.json` and keep v005.
2. **Closed-loop fidelity check against the official logs.** Policy for model A on `ws://127.0.0.1:18787` (expected policy id
   `pi05v2_A_long_s42_20261013.final`). Run the 7 validation scenes at seed 0, 210 s, judged at the end, with your fast
   configuration, once with v005 and once with v006. Report per episode: time of release #1 and #2 (back-gripper command crossing
   60 mm upwards), number of back-gripper close commands after release #2 and whether each closed on nothing (observed width),
   time of the first such close, final xy of each block at 210 s, success at 5/10/15 mm. Say which version reproduces the
   official behaviour above better and by how much.
3. **Three-model comparison (only if time remains), with the better version.** 7 scenes x seeds {0, 42, 43, 44, 45, 46}, 210 s,
   judged at the end, for: model A (port 18787, `pi05v2_A_long_s42_20261013.final`), G42 + done-hold (port 18788,
   `task32-pi05-G15000events-hold100-v1`), G42 (port 18789, `task32-pi05-G15000events-v1`). Each port is one model process that
   serialises inference; use at most 2 concurrent episodes per port and at most 4 concurrent episodes overall. Aggregate per
   model: success at 210 s at 5/10/15 mm, both blocks grasped, per-block final xy, closes after release #2, episodes where a
   successful stack was later disturbed.

Do not change the policies or anything behind the ports. Time box about 6 hours; write the report when done or blocked.
