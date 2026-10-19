# Task for Codex: build an Isaac Sim replica of the official TOWER Task3-2 simulator (2026-10-14)

You are taking over the construction of a local Isaac Sim replica of the official TOWER challenge simulator,
task "Task3-2 Vertical Stacking, 2 layers". Work autonomously; write your final report in Chinese.

## Why
Our π0.5 policy is evaluated officially in NVIDIA Isaac Sim (PhysX). Our current local proxy is MuJoCo converted
from the same USD assets and differs a lot (contacts, controller, rendering): e.g. locally model A releases blocks
~30-50 mm off, officially only 2-12 mm. We need a replica that behaves like the official simulator, to
(1) evaluate policies locally with official-like fidelity and (2) later generate correction / robustness data.

## Access (the only machine you may use)
- `ssh -i C:/Users/arche/.ssh/mit_media_tower -o IdentitiesOnly=yes -p 17157 root@connect.westd.seetacloud.com`
  (AutoDL container, Ubuntu 22.04, root, 44-core CPU quota, ~220 GB RAM, 2x RTX PRO 6000 Blackwell 96 GB, driver 580.82).
- Work directory: `/root/autodl-tmp/tower_sim` (data disk, 1.1 TB). The 30 GB system disk is small: keep caches, venvs and
  outputs on `/root/autodl-tmp` (`TMPDIR=/root/autodl-tmp/tmp`, `PIP_CACHE_DIR=/root/autodl-tmp/pip_cache`).
- PowerShell on Windows mangles quotes and adds a UTF-8 BOM/CRLF when piping; the robust pattern is to write scripts locally,
  copy them with `scp -P 17157 ...`, and run them with `ssh ... "bash /path/script.sh"`; or pipe a script whose first line is blank.

## Hard limits
- Use ONLY the rented server above. Do not connect to any other host (in particular never touch 101.132.253.253, the training
  and public-endpoint server). Never use passwords. Do not modify `~/.ssh` anywhere.
- Do not upload data, weights or logs to any third party or public place. Do not delete or modify
  `/root/autodl-tmp/tower_sim/{assets,data,reference}` (read-only inputs); write new files elsewhere under `/root/autodl-tmp/tower_sim`.
- apt/pip installs on the rented container are fine (it is a disposable rented machine), inside `/root/autodl-tmp` where possible.
- Local machine: only create/modify files under `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/`. No git commits.
- Fidelity rule: you may calibrate the replica's controller/physics ONLY against the recorded demonstrations (making the
  replica reproduce what the demonstrations recorded). Never tune the simulator to make a learned policy score better.
- The user accepted the NVIDIA Isaac Sim EULA (set `OMNI_KIT_ACCEPT_EULA=YES`).

## What already exists on the server
- Isaac Sim 6.2 (pip, Python 3.12) venv: `/root/autodl-tmp/envs/isaacsim62` (python: `/root/autodl-tmp/envs/isaacsim62/bin/python`).
- Rendering fix already applied: the container lacked libglvnd, so the NVIDIA Vulkan ICD failed (`vk_icdNegotiate...` = -3) and
  Isaac fell back to llvmpipe. `apt-get install -y libegl1 libgl1 vulkan-tools` fixed it (`vulkaninfo --summary` now lists the
  RTX PRO 6000, Vulkan 1.4.312). If the container is ever restarted, reinstall these.
- Smoke test: `/root/autodl-tmp/tower_sim/smoke_test.py`, results in `/root/autodl-tmp/tower_sim/smoke/` (report.json + PNGs).
  Findings: app starts in ~10 s; first render ~74 s (shader compile); the station stage opens (metersPerUnit 0.001 = mm, Z up,
  34 rigid bodies, articulation roots `.../StandA_Robot/NeroRobotWithWristCamera/root_joint` and `.../StandB_Robot/...`);
  external cameras render but upside-down; both wrist cameras are black; after `timeline.play()` the gripper links jump ~600 mm
  within the first frames (physics not set up correctly yet). NGX/DLSS errors in the log are harmless.
- Official public assets (CC-BY-4.0): `/root/autodl-tmp/tower_sim/assets/` — `station/station.usdz` (full station: two AgileX
  Nero 7-DoF arms with D435 wrist cameras, table, cameras), `tasks/aligned_stack_2.usda` (task descriptor; the official layout
  generator is NOT public, layouts are "generated-at-runtime"), `blocks/base/block_base.usd`, `manifest.json`, `modules/`.
- Demonstrations: `/root/autodl-tmp/tower_sim/data/task3-2_vertical_stacking_2/*.hdf5` (55 episodes, recorded in the official
  Isaac Sim generator at 30 FPS; contain observations/qpos, observations/eef, observations/images/<camera> (encoded),
  sim/block_poses, sim/time, sim/success, sim/task_progress, attrs events_json / outcome_json / config_json, ...; inspect them).
  Schema docs: `/root/autodl-tmp/tower_sim/data/README.md`, `data/schema/`. Train/validation/test split:
  `/root/autodl-tmp/tower_sim/reference/protocol/data_protocol.json`.
- Reference implementation of the MuJoCo proxy (read these first; they encode a lot of hard-won mapping knowledge):
  `/root/autodl-tmp/tower_sim/reference/simulation/` — `README.md`, `DELIVERY_REPORT.md`, `env.py` (reset/command/state/image API,
  joint and finger mapping, 8 blocks: indices 0-5 fixed bases, 6-7 the two moving blocks; external cameras rotated 180 deg),
  `mapping.json` (USD prim paths for the 14 arm joints and 4 fingers, camera prims + intrinsics K + poses + rotate flags,
  body paths), `convert_station.py`, `usd_inventory.json`, `replay_expert*.py`, `calibrate.py`, `contact_calibration.py`,
  `asset_jenga_dual_replay_scene_package_v1.json` and `asset_jenga_replay_profile_v1.json` (an older official replay profile:
  physics 120 Hz, joint gain mode "dual_arm_seed0", robot base offsets), `controller_debug_20261012/` (calibrated MuJoCo env that
  reached 7/7 expert-replay successes with a 960 Hz fitted controller).
- Closed-loop reference: `/root/autodl-tmp/tower_sim/reference/closed_loop/closed_loop_v2.py` (how a local episode talks to a
  policy server: tower-infer-v1 over WebSocket, 10 Hz, 16-step chunks, 210 s, success rule), `envs.py`, and `scenes/*.json`
  (7 frozen validation initial scenes: `qpos` = 16 values [left 7 joints, left gripper width, back 7 joints, back gripper width],
  `block_poses` = 8 x [x y z qx qy qz qw] in metres, world frame of the MuJoCo conversion).
- Official protocol: `/root/autodl-tmp/tower_sim/reference/protocol/task3-2_track_10hz.json` (observation schema, cameras,
  action bounds, 10 Hz, 210 s) and `tower_protocol.py` (pack/unpack, sample_seed).
- Mapping facts: left arm = StandA, back arm = StandB; joints `joint1..joint7`; fingers `gripper_joint1` (+) and
  `gripper_joint2` (-) driven at +/- width/2; a dummy prismatic `gripper` joint exists (stiffness 0) — the MuJoCo conversion
  excluded it. Observation cameras: `left_back_camera` = USD `low_camera` (rotate 180), `right_front_camera` = `high_camera`
  (rotate 180), `left_wrist_camera` / `back_wrist_camera` = the two `wrist_camera` prims (StandA / StandB). Policies use 480x640 RGB.

## Milestones (do them in order; keep a running log)
**M1 — Scene reset and observation fidelity.**
Load the station; configure a PhysX scene (try the official replay profile's 120 Hz first); make the articulations stable at
rest (fix the exploding grippers: check units mm vs m, drive gains, joint limits vs authored targets, the dummy gripper joint,
self/inter-arm collisions, finger mimic); reset to a frozen scene (`scenes/*.json`: set both arms' joint positions and drive
targets, finger widths, the 6 fixed bases and 2 moving blocks — check whether the blocks exist as prims in station.usdz or must be
spawned from `blocks/base/block_base.usd`, and reconcile the MuJoCo world frame with the USD frame). Render the four observation
cameras at 640x480 with the correct orientation and make the wrist cameras work. Compare against frame 0 of the matching
demonstration (`scenes/<id>.json` corresponds to the validation episode whose id appears in its name/fields): save side-by-side
PNGs and a simple numeric similarity per camera, and check joint/end-effector agreement (observations/eef).

**M2 — Expert replay acceptance (the main goal).**
Replay each validation demonstration's recorded commands/trajectory on the arms through PhysX joint drives (find what the
demonstration records as commands vs measured state; the demonstrations were generated in Isaac Sim, so their commanded joint
targets at the recorded rate should reproduce the episode if the controller matches). The blocks must move only through contact.
Report for the 7 validation episodes (and as many of the 55 as is cheap): grasp success, both blocks stacked at the end, final
xy error of each block vs the target (report < 5 / 10 / 15 mm), z error, uprightness, and per-joint tracking error between
replica state and recorded `observations/qpos`. Acceptance target: the replica reproduces the recorded episodes (expert replay
succeeds on most validation episodes with tracking error close to the recording). Calibrate controller/physics parameters only
against the recordings, version every parameter set, and keep the best one.

**M3 — Closed-loop runner (only after M2 passes or clearly plateaus).**
A script that runs a full 210 s episode in the replica against a tower-infer-v1 policy server (WebSocket; protocol as in
`closed_loop_v2.py`/`tower_protocol.py`; observations exactly as in the track json: 4 cameras 480x640 RGB, joint_positions
[2,7], gripper_widths_m [2], step_index, sim_time_s, instruction), executing returned 16-step chunks at 10 Hz, recording
trajectory, block poses, events and an mp4, and judging success at the END of 210 s. Test it with a trivial local dummy server
(e.g. hold the current pose); we will connect real policies later.

**M4 (stretch).** Hooks for the official robustness perturbations: block mass, friction, whole-layout shift (<=15 mm per axis,
yaw <=10 deg), per-layer misalignment (<=8 mm, 5 deg), lighting.

## Deliverables
- Code on the server under `/root/autodl-tmp/tower_sim/replica/` and a mirror copy under
  `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/replica/`.
- A running log `/root/autodl-tmp/tower_sim/PROGRESS.md` (append after every meaningful step: what you tried, numbers, decision),
  mirrored to `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/PROGRESS.md` at least every hour.
- Final report in Chinese: `C:/Users/arche/Documents/tower-challenge/isaac_sim_20261014/REPORT_codex.md` — what works, the
  numbers for M1/M2 (and M3 if reached), images (copy key PNGs locally next to the report), remaining gaps, exact commands to
  reproduce, and the parameter set you recommend.
- Time box: stop after M2 is accepted (or M3 if quick), or after about 8 hours of work, whichever comes first, and write the report.
  If blocked by something only the user can decide, write it in the report and stop.
