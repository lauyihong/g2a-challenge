# Multi-task π0.5 (Task1-3, six variants) — data and training contract (2026-10-15)

User decisions (2026-10-15, in chat): download Task1-3 through the existing server proxy; one multi-task model over all six
variants; train on ONE GPU, GPU7 (CUDA_VISIBLE_DEVICES=7). GPU0-6 must not be used (GPU0-2 serve the public official
endpoints, GPU3-5 serve the Isaac Task 3 matrix, GPU6 is kept free).

## Locations
- Server root: `/nvme4/tower-challenge-training`; venv `.venv/bin/python`; new work dir `comparison_mt/`.
- Raw data: `data/data/<task>/<episode>.hdf5` (download unit `tower-mt-download`, progress in
  `comparison_mt/download/progress.jsonl`, events `downloaded` / `present`; do not stop or modify it).
- Local mirror of new code: `multitask_20261015/` (this folder). Never modify existing files under `comparison/`
  (in particular `comparison/norms.npz`, `comparison/data_protocol.json`, `comparison/prepared/`, and the
  serving code), nor anything under `deployment*/` or `evaluation/`.

## Tasks
`task1-2_tower_transfer_2`, `task1-3_tower_transfer_3`, `task2-2_cross_tower_transfer_2`,
`task2-3_cross_tower_transfer_3`, `task3-2_vertical_stacking_2`, `task3-3_vertical_stacking_3`.
ASSUMPTION (partly confirmed): the official evaluation sends `task_variant` equal to these folder names, plus
`instruction` (the official text of the task family) on every request. Confirmed only for `task2-3_cross_tower_transfer_3`
(verbatim in the official docs, task-prompts / observations) and `task3-2_vertical_stacking_2` (official Task3-2 track
manifest `closed_loop_20261012/task3-2_track_10hz.json`, `variants[].id`, with the official Task3 instruction).
`task1-2`, `task1-3`, `task2-2`, `task3-3` do not appear in any official material collected so far
(official_docs_20261015 text/html/starter_kits). Because mt_prompt.py and train_mt.py validate ids strictly, a
differing official id would make every serving request of that variant raise ValueError: before the serving adapter is
written, check `mt_prompt.OFFICIAL_VARIANTS` and `OFFICIAL_INSTRUCTION` against `variants[].id` and
`variants[].instruction` of the official track manifest of the Task1-3 selection.

## Prompt rule (user decision 2026-10-15, in chat; supersedes "prompt = dataset HDF5 instruction")
Implemented once in `comparison_mt/mt_prompt.py` (local `multitask_20261015/mt_prompt.py`, standard library only),
identical in training and serving:
`prompt = <instruction> + suffix`, suffix chosen by `task_variant`: `" (two-layer variant)"` for ids ending in `_2`,
`" (three-layer variant)"` for `_3`.
- Training: `<instruction>` = `OFFICIAL_INSTRUCTION[family]`, the exact strings of the official docs page task-prompts
  (`official_docs_20261015/text/task-prompts.md`; Task1-5 kept, Task4/5 for later): `mt_prompt.training_prompt(task)`.
- Serving (later adapter): `mt_prompt.prompt_for(observation["task_variant"], observation["instruction"])` — the served
  instruction verbatim (no strip/rewrite) + the same suffix; `mt_prompt.check_instruction()` reports (never changes)
  a served text that differs from the official one. Like `prompt_for`, `check_instruction` RAISES (TypeError /
  ValueError) for a task_variant outside the ten official ids; for an official id it never raises, whatever the
  instruction is. The adapter must therefore call it after `prompt_for` or inside the same try, never as a "safe" log
  call before validation.
- Strict validation: only the ten official ids (`task1-2_tower_transfer_2` … `task5-3_tower_insertion_3`; Task4-3 /
  Task5-2 ids follow the documented pattern and simulation_asset_metadata; see the ASSUMPTION under Tasks), exact,
  case-sensitive, type str; a blank or non-str instruction is refused (the reference server's `invalid_instruction`).
  train_mt.py refuses any protocol task that is not an official id (the old pseudo-task test mode of
  make_test_protocol.py is therefore no longer usable).
- The dataset's HDF5 `instruction` stays recorded in the audits and in the protocol (field `prompt`, written by the
  unchanged prepare_mt.py; read by train_mt.py as `dataset_instruction` — a `dataset_instruction` field takes precedence
  if present) as a record only; it is never a model input. The same key `prompt` therefore means the DATASET
  instruction in `data_protocol_mt.json` but the MODEL prompt in a run's config.json (`prompts`, `tasks[t].prompt`).
  The protocol is written once and is not rewritten for this; if it is ever regenerated, the field is renamed to
  `dataset_instruction`.

## Serving adapter (later; binding rules for it and for analysis scripts)
- Prompt = `mt_prompt.prompt_for(observation["task_variant"], observation["instruction"])`, same mt_prompt.py (sha in
  the run's config.json `code_sha256['mt_prompt.py']`). NEVER read a prompt from `data_protocol_mt.json`
  (`tasks[<task>]['prompt']` is the dataset instruction); the training prompts of a run are in its config.json
  `prompts` / `prompt_rule.training_prompts`.
- `check_instruction` only after / together with `prompt_for` (it raises for a non-official id, see above).
- Before writing it: verify the Task1-3 ids and instructions against the official track manifest (see Tasks).
- Task3-2's prompt therefore differs from recipe A's `PROMPT` (A trained on the dataset instruction); train_mt.py no
  longer asserts equality and records `task3_2_prompt_equals_recipe_A_prompt: false`. Prompts must be distinct;
  max_token_len 128 must not truncate any prompt + state (asserted; max 109 tokens over the ten official prompts with
  worst-case 18-dim state strings).
- config.json records `prompt_rule` (decision text, mt_prompt.py path + sha256, official instructions, suffixes, the ten
  ids, training prompts, dataset instructions) and `code_sha256['mt_prompt.py']`.

## Prepared episodes (`comparison_mt/prepared/<task>/<stem>/`)
Identical per-episode format and alignment as `comparison/prepared/<stem>/` produced by `comparison_data.py`:
`images.npy` uint8 [T,3,224,224,3] (cameras left_back, left_wrist, back_wrist), `state.npy` float [T,18],
`actions.npy` float [T,18], `times.npy`, `source_indices.npy`, `audit.json` (adds: task, instruction,
initial_layout_rounded_mm from block_poses[0], per-dimension action ptp, gripper release count, frames10, raw sha256).
Task3-2 episodes may be symlinks to the existing `comparison/prepared/<stem>` (same code path; verify audit and sha).

## Protocol (`comparison_mt/data_protocol_mt.json`, written once; refuse to overwrite with different content)
`{revision, seed: 20261011, cameras, tasks: {<task>: {prompt, episodes, split: {train, validation, test},
layout_groups, frames10}}, audits}`. Here `prompt` is the dataset HDF5 instruction (record only, see Prompt rule).
- Task3-2 split = exactly the existing `comparison/data_protocol.json` split (40/7/8).
- Other tasks: per task, episodes sorted by path, `np.random.default_rng(20261011).permutation`, n_val=round(n*7/55),
  n_test=round(n*8/55), rest train; then episodes with the same initial layout (block_poses[0] rounded to mm) are moved
  as a group into the split of the group's earliest member in the permutation. Record the final sizes.

## Normalisation (`comparison_mt/norms_mt.npz`)
Train split only, pooled over all tasks: `state_center/state_scale/action_center/action_scale` exactly as
comparison_pi05.py Data (q01/q99, scale floor 1e-3), plus `active_<task>` bool[18] per task
(ptp over that task's train actions > 1e-4) and `active_union`.

## Training (`comparison_mt/train_mt.py`, run dir `comparison/runs/pi05mt_<name>/` is NOT allowed — use
`comparison_mt/runs/<name>/`)
- Recipe A: full fine-tune from `comparison/pi05_base/params`, batch 8, peak lr 1e-5, warmup 100, cosine decay to
  1e-6 over the run, AdamW as in openpi config, seed 42, native image augmentation, action horizon 16, 18 -> 32 padding,
  max_token_len 128 (assert no truncation over all prompts and states).
- Per-sample prompt = `mt_prompt.training_prompt(task)`; per-sample loss target for dimensions inactive in THAT
  sample's task set to 0 in normalised space (generalises `ac[:,:,~active]=0`), never a global Task3-2 mask.
- Lighting augmentation (user decision 2026-10-15), TRAINING ONLY: per training sample with probability p
  (`--lighting-aug-prob`, default 0.5) ONE global lighting change of all three camera images of that sample:
  brightness factor log-uniform in [0.25, 2.0] × colour-temperature white balance, T uniform in [3000, 8500] K,
  per-channel gains = kelvin_to_rgb(T) / kelvin_to_rgb(6500 K) (Tanner Helland black-body fit; 6500 K = (1,1,1)),
  then DIVIDED BY THEIR OWN Rec. 601 LUMA (0.299, 0.587, 0.114) — decision 2026-10-15 (Claude, option a of the
  review), following the official scene definition, in which lighting intensity (0.25–2.0×) and colour temperature
  (3000–8500 K) are separate factors: T changes chromaticity only (channel ratios B/R, G/R exactly those of the
  black-body fit), luma(gains) = 1 for every T (float deviation ≤ 6e-16; 6500 K stays exactly (1,1,1) because the
  luma is taken relative to rec601_luma(1,1,1)). Per-channel white-balance gains: 3000 K (1.3185, 0.9194, 0.5796),
  8500 K (0.9462, 0.9991, 1.1459); range 0.580 (B, 3000 K) – 1.318 (R, 3000 K); warm T raises R above 1, cool T
  raises B above 1 (R < 1 above ~6835 K). The EFFECTIVE luminance factor of an augmented sample (brightness × luma of
  the gains) therefore EQUALS the brightness factor: log-uniform on [0.25, 2.0], geometric mean √0.5 = 0.7071, mean
  1.75 / ln 8 = 0.8416, nothing below 0.25 or above 2.0 (closed form from the code, written to config.json
  `lighting_augmentation.luminance` with `white_balance_luminance_normalised: true`; the unit tests check it against
  independently computed expectations, 200k draws and the luma measured on augmented grey images).
  Clipping at 255 still applies: per-channel gains reach 2.0 × 1.318 = 2.64 (R, brightest warm draws), so any pixel
  value above 96.7 can clip there (before: max gain 2.04, above 125); a clipped pixel keeps less than the drawn
  brightness and loses the white-balance ratio, so the luminance equality holds for unclipped pixels only
  (`luminance.clipping` in config.json). Superseded (r4 and earlier): gains normalised per channel to 6500 K only,
  effective luminance factor 0.190 – 2.009, geomean 0.642, 4.64 % below 0.25.
  Applied in float32 on the uint8 host images in `MTData.batch(ids, lighting=...)`, clipped to [0,255], rounded back to
  uint8, BEFORE `Observation.from_dict` and openpi's own preprocessing / native augmentation (unchanged, as recipe A).
  Own numpy stream `default_rng([seed, 0x4C494748])`, independent of the window sampler (sampled windows do not depend
  on p; the parameters a sample gets do not depend on p either, only whether they are applied): deterministic given
  the seed. Never in validation, evaluation, the recipe-A batch-equivalence check (runs with augmentation off), the
  preflight probe loss, mask routing / prompt audit, or reload-parity checks (only the training-step `batch` calls
  pass `lighting`; asserted statically and dynamically by the unit tests, counted at run time).
  progress.jsonl rows carry `lighting_aug` {p, samples, applied, fraction_applied, brightness_min/max/geomean,
  kelvin_min/max/mean} (cumulative), TensorBoard `lighting_aug/*`, config.json `lighting_augmentation` (settings and
  gain table), complete.json `lighting_aug` + `lighting_augmented_batches` (= training steps).
- Task sampling: weight per task ∝ sqrt(train frames of the task), uniform over windows within a task. Log the weights.
- Evaluation every 1000 steps on a fixed subset of validation windows (4 per episode), per-task metrics (normalised
  action MSE, joint RMSE in rad on that task's active dims, gripper MAE in mm) and their mean; full 16-window
  validation at the end. Save params-only checkpoints: best (lowest mean over tasks of per-task normalised MSE) and
  final; keep at most these two; refuse to save if free space on /nvme4 < 20 GiB.
- Hard deadline argument; progress.jsonl + TensorBoard scalars; config.json records everything (prompts, weights,
  norms sha, protocol sha, code sha).
- `--preflight N`: run N steps with a batch that contains every task, check loss finite and decreasing on a repeated
  batch, per-sample prompts and masks, params-only save + reload gives identical eval numbers, then delete itself.
  Since 2026-10-15 the N training steps use the same windows with that step's lighting draw (as real training), the
  probe loss uses the clean batch; a forced (p=1, seed+1) lighting check on the real images of the batch must pass
  (non-image fields identical, clean images = raw frames, per-camera/per-channel gain recovered within 2 % over the
  pixels with clean value 8..120 that do not clip, i.e. clean × gain ≤ 254 — needed since the luminance-normalised
  gains exceed 2.04), and the augmented-batch counter must equal N + 1.
- `--smoke`: the real training path end to end; additionally requires one augmented batch per training step (none in
  any evaluation), `lighting_aug` in every progress row, ranges inside the settings, TensorBoard `lighting_aug/*` tags.
- CPU unit tests (server, openpi interpreter): `unit_test_train_mt.py` (existing pieces) and
  `unit_test_mt_prompt_aug.py` (prompt rule for all ten ids and bad inputs, token counts, augmentation off = byte
  identical, on = expected brightness / channel-ratio statistics, eval path never augmented, determinism by seed).
- The preflight prompt audit (`prompt_mask_table`) records the WHOLE decoded task text (`decoded_prompt_task`, the
  text before ", State:") and requires `decoded_task_equals_prompt` ('Task: ' + openpi-cleaned prompt) and
  `decoded_ends_with_layer_suffix` for every row (part of `prompt_mask_ok`), so the layer suffix is visible in the
  evidence (until r3 only the first 72 characters were recorded, which never reached the suffix).
- The real protocol `comparison_mt/data_protocol_mt.json` (sha256 45af5975…, sidecar `.sha256` matches) and
  `norms_mt.npz` (79c87a09…) were finalized by prepare_mt.py at 2026-10-15T04:12:08Z (`all_prepared`, 331 episodes).
  The r3 preflight/smoke ran on the temporary test-only `comparison_mt/test_protocol/`, which skips protocol_integrity
  and the non-test-only checks; the r4 preflight below ran on the real protocol (defaults of --protocol/--norms) and
  executed them. Formal training uses the real protocol.

## Evidence
r3 (2026-10-15, GPU7, test-only protocol, real_tasks mode; deleted afterwards as make_test_protocol.py requires):
code mt_prompt.py 64f63943…, train_mt.py 1a63ca9b…, unit_test_mt_prompt_aug.py 452ea403… (73/73), unit_test_train_mt.py
e7528faf… (27/27); `preflight_report_pf_r3_035804_20261015T035935Z.json` and
`smoke_report_smoke_r3_040946_20261015T041131Z.json` passed (copies in this folder; r3 code kept on the server in
`comparison_mt/tmp/code_r3/`).

r4 (2026-10-15, after the review fixes; GPU7; REAL protocol):
- Code (local = server, LF): mt_prompt.py 7a6b8363…, train_mt.py 8a994c47…, unit_test_mt_prompt_aug.py bdb8d152…,
  unit_test_train_mt.py e7528faf… (unchanged); prepare_mt.py 903c743d… and make_test_protocol.py 1503b2fa… unchanged.
- Unit tests (server, openpi interpreter): unit_test_mt_prompt_aug.py 80/80 (new: check_instruction never raises on
  odd instructions for official ids and raises for non-official ids; decoded task text round trip for all ten prompts;
  the real batch_table records the full task text and detects a swapped layer variant; config luminance statistics =
  200k-draw Monte Carlo = review numbers), unit_test_train_mt.py 27/27.
- `preflight_report_pf_r4_real_042831_20261015T043035Z.json` passed (copy in this folder): test_only false,
  protocol_integrity {splits disjoint and complete, 331 audits checked, audit task/episode/dataset instruction match,
  audit = protocol audit, raw sha256 unique}; six tasks; Task3-2 split = recipe A; Task3-2 metric norm = comparison/norms.npz;
  recipe-A batch parity true for all six tasks (augmentation off); DATA_READY_MAX_TOKENS 105 (per task 102-105);
  prompt audit shows the full text incl. suffix for every row; mask routing, sampler, lighting batch check (4 augmented
  batches = 3 steps + 1 check) passed; probe loss 0.1284 -> 0.1163; reload max abs diff 0.0; TensorBoard read-back ok;
  peak 53.2 GiB on GPU7; 1.19 s/step; run dir deleted; GPU7 free afterwards.

r5 (2026-10-15, luminance-normalised white balance, decision above; GPU7; REAL protocol):
- Code (local = server, LF): train_mt.py fd0561a5… (new rec601_luma; white_balance_gains divided by own luma;
  lighting_luminance / settings: white_balance_luminance_normalised true + clipping block; lighting_batch_check measures
  only pixels with clean × gain ≤ 254), unit_test_mt_prompt_aug.py 130d4959…; mt_prompt.py 7a6b8363… and
  unit_test_train_mt.py e7528faf… unchanged. r4 code kept on the server in `comparison_mt/tmp/code_r4/`.
- Unit tests (server, openpi interpreter): unit_test_mt_prompt_aug.py 87/87 (old hard-coded review constants replaced
  by expectations computed in the test from hand-evaluated Helland values and its own Rec. 601 weights: gains at
  3000/6500/8500 K, luma = 1 for every T, chromaticity = black-body fit, B/R monotone in T, gain range 0.5796–1.3185,
  config = closed-form log-uniform statistics = 200k draws, clipping note; grey-image luma = drawn brightness per row;
  new batch_check_ok_extreme_gain_with_clipping, which fails (2.3 % > 2 %) with the clip exclusion removed);
  unit_test_train_mt.py 27/27.
- `preflight_report_pf_r5_real_044233_20261015T044437Z.json` (sha256 ee7dde09…, copy in this folder) passed:
  test_only false, protocol 45af5975… / norms 79c87a09…, protocol_integrity all true (331 audits), recipe-A batch
  parity true for all six tasks, Task3-2 metric norm = comparison/norms.npz, DATA_READY_MAX_TOKENS 105, prompt audit and
  mask routing and sampler ok; config luminance: white_balance_luminance_normalised true, max |luma − 1| 5.6e-16,
  effective factor = brightness (geomean 0.70711, mean 0.84157, 0 % outside [0.25, 2.0]), max channel gain 2.637
  (no clipping below pixel value 96.7); lighting batch check 8/8 rows, 9/9 channels measured each, max rel err 0.0015;
  augmented batches 4 = 3 steps + 1 check; probe loss 0.1284 -> 0.1162; reload max abs diff 0.0; TensorBoard read-back
  ok; peak 53.2 GiB on GPU7; 1.19 s/step; run dir deleted; GPU7 free afterwards (log `comparison_mt/tmp/pf_r5_real_044233.log`).
