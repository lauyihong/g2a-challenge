# MolmoAct2 environment notes (E1 recipe with a MolmoAct2 base): 2026-10-20

Env phase of workflow wf_0ac046e8, resumed after the planned stop at 09:15 UTC.
- Server work dir: `W=/nvme4/tower-challenge-training/molmoact2_20261020`.
- Local mirror (code and reports only, no weights): `C:\Users\arche\Documents\tower-challenge\molmoact2_20261020\`.
- No services, units, gateways or tunnels were created or touched.
- GPU work ran on GPU4 only, after checking that GPU4 had no compute process. GPU4 was idle (132 MiB) again at the end.

## 0. Status

| Item | Status | Evidence |
|---|---|---|
| Python 3.12 venv | done | Python 3.12.15 (uv python-build-standalone) in `W/python`; venv `W/venv` (uv 0.13.0, `B/.venv/bin/uv`) |
| `lerobot[molmoact2,training]==0.6.1` + torch cu128 | done | install rc=0 at 09:17:28Z; `uv pip check`: all 111 packages compatible |
| Lock file | done | `W/requirements.lock.txt` (sha256 `8b3de066…`) |
| Weights + FAST tokenizer via hf-mirror | done | 21,781,803,801 bytes; every LFS blob matches its oid; `W/weights_manifest.tsv` (sha256 `f0f8a6b1…`) |
| GPU4 bf16 load + 3-camera inference | done | `W/logs/verify_infer_bf16.json` (sha256 `cf9ce791…`) |
| Dummy-batch precision pre-check (extra) | done | `W/logs/verify_grad_float32_lora.json` (`8c53baf2…`), `W/logs/verify_grad_bfloat16_lora.json` (`5511d60a…`) |
| Counter, normalization and clamp check (CPU, train split only) | done | `W/logs/counter_norm_check.json` (`c855e0a4…`) |

The precision pre-check used a random dummy batch. It does **not** replace the smoke run on real data that correction #2 requires.

## 1. Layout and environment

`source $W/scripts/env.sh` before any work. It sets:
- `HF_ENDPOINT=https://hf-mirror.com`
- `HF_HOME=$W/hf_home`, `HF_HUB_CACHE=$W/hf_home/hub`
- `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `PIP_CACHE_DIR`, `TMPDIR`, `XDG_CACHE_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, all under `$W`
- `UV=/nvme4/tower-challenge-training/.venv/bin/uv`
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`

It also unsets every `*_proxy` variable. The 127.0.0.1:7890 proxy is never used.

Root `/` free space was the same before and after (30 G). `W` totals 30 G: hf_home 21 G, venv 7.5 G, uv_cache 1.3 G, python 105 M.

Subdirectories: `venv/ python/ hf_home/ uv_cache/ pip_cache/ tmp/ data/ runs/ logs/ serve/ scripts/`. `data/`, `runs/` and `serve/` are still empty.

Snapshot paths (use these local paths, together with `HF_HUB_OFFLINE=1`, for every load):
- `CK=$W/hf_home/hub/models--allenai--MolmoAct2/snapshots/e432d85f6e039edca44afb93c262f3084ab72a9c`
- `TK=$W/hf_home/hub/models--allenai--MolmoAct2-FAST-Tokenizer/snapshots/d45593b4c863d0bc1ca064f8b352fa16b75c38e8`

Both commits equal the current `main` on hf-mirror (`x-repo-commit` checked at 09:17Z).

LeRobot loads only local vendored code. It calls `snapshot_download(..., ignore_patterns=["*.py"])`, or uses the local path directly when one is given. The checkpoint's own `*.py` files are never imported, so there is no `trust_remote_code`.

## 2. Install (what was run)

Script: `scripts/install_env.sh` (sha256 `e5706c96…`). It runs:

```
uv pip install --python $W/venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple/ \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/ \
  torch==2.11.0+cu128 torchvision==0.26.0+cu128 "lerobot[molmoact2,training]==0.6.1" h5py msgpack websockets numpy
```

Tsinghua timed out from this host, so the script uses the Aliyun PyPI index. Run times:
- 09:07:51 to 09:17:28Z: 110 packages resolved, 102 prepared in 5 m 39 s.
- An orphaned duplicate install (PID 293581, left over from the stopped attempt and pointed at the default index) was found writing to the same venv and was killed. The other process left over from that attempt, the weight download, was kept running and completed normally.

Key resolved versions:
- python 3.12.15; torch 2.11.0+cu128; torchvision 0.26.0+cu128; triton 3.6.0; cuDNN 9.19
- transformers 5.5.4 (the pin is `>=5.4,<5.6`); lerobot 0.6.1; peft 0.21.2; accelerate 1.15.0; scipy 1.18.1
- numpy 2.2.6; h5py 3.16.0; msgpack 1.2.3; websockets 17.3; huggingface-hub 1.33.0; safetensors 0.8.0; tokenizers 0.22.2
- datasets 4.8.5; torchcodec 0.11.1+cu128; av 15.1.0; draccus 0.11.6; pillow 12.3.0; opencv-python-headless 4.13.0.92

torch arch list includes sm_90 (H20) and sm_120. CUDA 12.8 runtime works on driver 580.

Wheel reference: lerobot-0.6.1-py3-none-any.whl, sha256 `1894516040c65f80…` (kept in `W/tmp/meta`).

sha256 of the installed policy files (part of the future artifact identity):

| file (site-packages/lerobot/…) | sha256 |
|---|---|
| policies/molmoact2/configuration_molmoact2.py | ec7dd3bb0cf8d87f… |
| policies/molmoact2/modeling_molmoact2.py | f5b8b5cc75cbe1bd… |
| policies/molmoact2/processor_molmoact2.py | 20f77587308b5168… |
| policies/molmoact2/__init__.py | 964eceb8042133545… |
| policies/molmoact2/molmoact2_hf_model/modeling_molmoact2.py | 4cb5c402407c932d… |
| policies/molmoact2/molmoact2_hf_model/configuration_molmoact2.py | e5684e6d336578a3… |
| policies/molmoact2/molmoact2_hf_model/processing_molmoact2.py | 36a56458e7181c13… |
| policies/molmoact2/molmoact2_hf_model/image_processing_molmoact2.py | 9e71e5482ea7c88a… |
| policies/molmoact2/molmoact2_hf_model/action_tokenizer.py | 9c770cd8d3ab89ab… |
| policies/molmoact2/molmoact2_hf_model/inference.py | 2d9e44c76985aa75… |
| policies/molmoact2/molmoact2_hf_model/video_processing_molmoact2.py | 598f03a88d4b9b13… |
| scripts/lerobot_train.py | 059bda054bbb188d… |
| processor/normalize_processor.py | f0cd88bec4c954a9… |
| optim/schedulers.py | 05d57770348fbb3f… |
| transforms/transforms.py | 3ecc5cfaf3d06dbd… |

## 3. Weights (hf-mirror, `HF_HUB_DISABLE_XET=1`)

- Script: `scripts/download_weights.sh`.
- Ran 09:01:08 to 09:19:35Z in one attempt, with several automatic resumes; about 19.7 MB/s.
- `allenai/MolmoAct2` @ `e432d85f…`:
  - 5 fp32 safetensors shards: 4,919,324,120 + 4,844,690,992 + 4,844,691,024 + 4,877,619,536 + 2,282,630,240 bytes;
  - plus tokenizer.json, config.json, processor_config.json, norm_stats.json, chat_template.jinja and the remote-code `.py` files (never imported).
- `allenai/MolmoAct2-FAST-Tokenizer` @ `d45593b4…`: 6 small files, 357 KB.
- Nothing else is needed. The Qwen tokenizer comes from the MolmoAct2 snapshot; there is no separate SigLIP or Qwen download.
- `weights_manifest.tsv` lists repo, commit, path, bytes, sha256 and lfs_oid_check. All 5 shards and tokenizer.json are `lfs_oid_match`.

## 4. GPU4 verification, bf16 (`scripts/verify_env.py --mode infer`)

Setup:
- Policy: `MolmoAct2Policy`, `model_dtype=bfloat16`, `chunk_size=16`, `n_action_steps=16`, `action_mode=both`, `inference_action_mode=continuous`.
- Inputs: 3 cameras `observation.images.{left_back,left_wrist,back_wrist}` (3x224x224); state 10-D; action 8-D.
- Dummy identity normalization stats; placeholder `setup_type`.

Results:
- **Load**: 126 s cold (fp32 safetensors to bf16 on CPU, then `.to(cuda)`); 39 s with a warm page cache in fp32.
  - Params: 5,442,196,208 bf16.
  - Trainable by default: 5,046,031,088. `freeze_embedding=True` freezes the embeddings, and the default is full fine-tuning.
- **GPU memory**: 10.26 GiB after load. Peak 13.64 GiB allocated (15.2 GB in nvidia-smi) after batch-8 inference.
- **Tokens**: 701 input tokens for 3 cameras + 10 state tokens + prompt.
  - Each 224x224 image is resized to 378x378: 729 patches, pooled to 196 tokens.
  - `pixel_values` is [3, 729, 588].
- **Prompt** as built by the processor (lower-cased, punctuation stripped):

  `The task is to use both arms cooperatively to stack the jenga blocks vertically at the designated target position. The setup is <setup_start>…<setup_end>. The current state of the robot is <state_start><state_N>×10<state_end>. The expected control mode is <control_start>absolute joint pose<control_end>. Given these, what action should the robot take to complete the task?`

- **Latency** (`torch.cuda.synchronize`, server side, preprocessing excluded):
  - Single sample: first call 4.9 s (CUDA-graph capture), then 185 ms (median of 5).
  - mean8 as 8 sequential calls: 1478 ms.
  - mean8 as one batch-8 call: 703 ms (first call 4.6 s), output [8,16,8].
  - Preprocessing: 38 ms (batch 1), 83 ms (batch 8).
  - E1 for comparison: p50 78 ms.
  - All of these are far below the 180 s official inference timeout.
- **Determinism**: same generator seed gives bit-identical output (max abs diff 0.0). Different seeds differ (max 0.57 normalized units).
- `postprocessor(actions)` returns [1,16,8] float32.

## 5. Installed `MolmoAct2Config` defaults (lerobot 0.6.1). Set every one explicitly.

```
checkpoint_path="allenai/MolmoAct2"  checkpoint_revision=None  checkpoint_force_download=False
n_obs_steps=1  chunk_size=30  n_action_steps=30
action_mode="both"  inference_action_mode=None  discrete_action_tokenizer="allenai/MolmoAct2-FAST-Tokenizer"
discrete_generation_max_steps=None  norm_tag=None  setup_type=""  control_mode=""  image_keys=[]
normalize_language=True  add_setup_tokens=True  add_control_tokens=True  normalize_gripper=False
num_state_tokens=256  max_sequence_length=None  expected_max_action_dim=32 (must stay 32)
num_flow_timesteps=8  flow_matching_cutoff=1.0  flow_matching_time_offset=0.001  flow_matching_time_scale=0.999
flow_matching_beta_alpha=1.0  flow_matching_beta_beta=1.5  num_inference_steps=None (-> checkpoint 10 Euler steps)
mask_action_dim_padding=True  enable_inference_cuda_graph=True  per_episode_seed=False  eval_seed=None  rtc_config=None
joint_signs=None  joint_offsets=None
enable_lora_vlm=False (=> FULL FT by default)  lora_rank=64  lora_alpha=16  lora_dropout=0.05  lora_bias="none"
enable_lora_action_expert=False  enable_knowledge_insulation=False  freeze_embedding=True
train_action_expert_only=False  gradient_checkpointing=False
model_dtype="bfloat16"  softmax_auxiliary_loss=True  softmax_auxiliary_loss_scale=1e-4
discrete_loss_token_weighting="root_subsegments_root_tokens"
optimizer_lr=1e-5  optimizer_vit_lr=5e-6  optimizer_connector_lr=5e-6  optimizer_action_expert_lr=5e-5
optimizer_betas=(0.9,0.95)  optimizer_eps=1e-6  optimizer_weight_decay=0.0  optimizer_grad_clip_norm=1.0
scheduler_warmup_steps=200  scheduler_decay_steps=100_000  scheduler_decay_lr=1e-6
normalization_mapping={VISUAL: IDENTITY, STATE: QUANTILES, ACTION: QUANTILES}
(base PreTrainedConfig) device=None  use_amp=False  use_peft=False  push_to_hub=True  repo_id=None  pretrained_path=None
```

There is **no** `dtype` or `train_mode_vlm` key in 0.6.1. Those names belong to lerobot main.

### 5a. Behaviour verified in the installed code

**Optimizer groups** (`get_optim_params`):
- Groups by parameter name: VLM / ViT (`vision`, `vit`, `image_encoder`) / connector (`image_pooling_2d`, `image_projector`, `connector`, …) / action expert (`action_expert`).
- **With `enable_lora_vlm=True`, the VLM, ViT and connector group lrs are hardcoded to 5e-5.** The `optimizer_*_lr` values apply only to full FT. The action expert always uses `optimizer_action_expert_lr`.
- Groups observed with LoRA:

  | group | elements | lr |
  |---|---|---|
  | VLM LoRA | 114.4 M | 5e-5 |
  | ViT LoRA | 32.3 M | 5e-5 |
  | connector LoRA | 3.0 M | 5e-5 |
  | action expert | 577.6 M | 5e-5 |

  Total trainable: 727.3 M.
- LoRA targets are linear leaves `w1|w2|w3|wq|wk|wv|wo|att_proj|attn_out|ff_proj|ff_out|patch_embedding` under `transformer` and `vision_backbone`.
- Gradient clipping in `lerobot_train` is global over `policy.parameters()`, norm 1.0. It is not per group.

**Scheduler** (`CosineDecayWithWarmupSchedulerConfig`):
- One LambdaLR multiplier for all groups.
- Peak is `optimizer_lr`. The floor factor is `alpha = scheduler_decay_lr / optimizer_lr` (default 0.1), so every group decays to 10% of its own lr.
- If `steps < scheduler_decay_steps`, the code **auto-rescales**: decay is set to `steps`, and warmup to `200*steps/decay_steps` (about 22 for 11,250 steps).
  - So the default does anneal, but warmup shrinks.
  - Set `--policy.scheduler_decay_steps=<total steps>` to keep 200 warmup steps and a cosine over the whole run (correction #3).
- The cosine is measured from step 0, not from the end of warmup.

**Training precision path** (`lerobot_train.py`):
- `Accelerator(mixed_precision=...)` is fed from `policy.dtype`. MolmoAct2Config has no such field, so the code falls back to `use_amp`.
- `--policy.use_amp=true` resolves to `torch.get_autocast_dtype("cuda")`, which is **float16** (checked). **Do not use `use_amp`.**
- With `use_amp=false`, accelerate reads `ACCELERATE_MIXED_PRECISION` (`accelerate launch --mixed_precision=bf16` sets it) and wraps forward in bf16 autocast.
- `MolmoAct2Policy.forward` has no autocast of its own. `_model_inputs` casts float inputs to `model_dtype`.

**Inference** (`predict_action_chunk`):
- Runs under autocast only when `model_dtype` is bf16 or fp16. With `model_dtype=float32` it runs fully in fp32, so latency for that case is not measured yet.
- Noise is `torch.randn(..., dtype=action_embed.weight.dtype, generator=generator)`: bf16 noise when the weights are bf16.
- Takes a `generator` kwarg (a CUDA `torch.Generator`). There is no zero-noise option.

## 6. Precision pre-check on a DUMMY batch (correction #2; not the real-data smoke)

Setup:
- `--mode grad --lora`, batch 2, chunk 16, 3 cameras, `gradient_checkpointing=True`.
- 2 AdamW steps at the **peak** group lr (5e-5, betas 0.9/0.95, eps 1e-6, wd 0, clip 1.0) under `torch.autocast(bf16)`.
- Metric: fraction of trainable elements that are bit-identical after each step.

| setting | param dtypes | group | step 1 unchanged | step 2 unchanged |
|---|---|---|---|---|
| `model_dtype=float32` + bf16 autocast | all 5.59 B fp32; trainable 727.3 M fp32 | VLM LoRA | 0.381 | 2.0e-5 |
|  |  | ViT LoRA | 0.534 | 0.085 |
|  |  | connector LoRA | 0.430 | 6.5e-5 |
|  |  | **action expert** | **6.7e-5** | **7.0e-5** |
| `model_dtype=bfloat16` (0.6.1 default) | base 5.44 B bf16; LoRA 149.7 M fp32 (peft upcasts adapters); **action expert 577.6 M bf16** | VLM LoRA | 0.381 | 2.4e-5 |
|  |  | ViT LoRA | 0.534 | 0.085 |
|  |  | connector LoRA | 0.430 | 1.9e-5 |
|  |  | **action expert** | **0.354** | **0.426** |

How to read the table:
- **Step-1 LoRA fractions.** LoRA B starts at 0, so the gradient into LoRA A is 0 on step 1. The step-1 LoRA fractions are therefore A matrices that have not moved yet, not a precision problem; step 2 is the meaningful row.
- **ViT LoRA at 8.5% on step 2, in both dtypes.** `adapter_config.vit_layers=[-3,-9]` of 27 ViT layers, so the last 2 ViT layers never receive a gradient (2/27 = 7.4%). This is structural, not rounding.
- **Action expert with bf16 weights.** 35–43% of its updates are rounded away at lr 5e-5, and it gets worse at the 5e-6 floor. With fp32 weights the fraction is about 0.
- **Recommendation.** `--policy.model_dtype=float32` plus `ACCELERATE_MIXED_PRECISION=bf16` (or `accelerate launch --mixed_precision=bf16`), with `use_amp=false`.
- **Memory** (fp32, LoRA, batch 2, 3 cams, checkpointing): peak 34.2 GiB allocated; step time about 1.0 s (dummy data).
  - With bf16 weights the peak was 18.9 GiB.
  - Batch 16 is not measured yet. Measure it in the smoke run.
- **Full FT with fp32 master weights is not feasible on one H20.** Trainable 5.05 B × (4 B weight + 4 B grad + 8 B Adam) ≈ 81 GB before activations. This is arithmetic, not measured. LoRA plus a full action expert, as in the launched plan, fits.
- **Smoke run still needed.** It must repeat this metric on real data at the real scheduled lr and report it, including a step after warmup.

## 7. State tokens, counters and normalization (correction #5)

`counter_norm_check.py` reads only the 40 `split.train` episodes of `comparison/prepared`: 23,573 rows, back-arm dims 8:16.

**Formula** (`normalize_processor.py`):
- QUANTILES: `2*(x-q01)/(q99-q01) - 1`, with eps only when q99==q01.
- Setting counter stats `q01=-1`, `q99=1` gives the identity (max err 6e-8).
- The state-token step clips to [-1,1] and maps to `rint((x+1)/2*255)`.

**Counter tokens**:
- Releases feature {-1, 0, 1} maps to tokens **{0, 128, 255}**: distinct.
- `since/300*2-1` is monotone non-decreasing over since=0..300, with 256 distinct tokens. Examples (since:token): 0:0, 1:1, 10:8, 100:85, 150:128, 300:255.

**Grippers**:
- With `normalize_gripper=False`, any dim whose feature name contains "gripper" passes through un-normalized and must already be in [-1,1].
- Use `--policy.normalize_gripper=true` so the back gripper gets q01/q99 like E1.
- Counter identity then has to come from the stats (q01=-1, q99=1), **not** from the name mask.
- `lerobot_train` takes stats from `dataset.meta.stats` (meta/stats.json), so the dataset converter must write these per-dim q01/q99 itself.

**Clamp difference from E1, a decision is needed**:
- `MolmoAct2ClampNormalizedProcessorStep` clamps the normalized state **and action targets** to [-1,1]. `MolmoAct2ClampActionProcessorStep` clamps model outputs to [-1,1] before unnormalizing.
- So MolmoAct2 can never command a joint value outside the train [q01, q99] range.
- E1 clipped only the state (`comparison_pi05.py`). Its action targets were not clipped (scale floor 1e-3).
- Measured on train data:
  - about 1.9–2.0% of values per arm-joint dim lie outside q01/q99, and 0.58% for the gripper (below q01 = 0.0436 m);
  - **9.9% of rows have at least one clamped dim**;
  - the maximum overshoot is 0.13 normalized units on dims 2, 4 and 5.
- Options for the data/train phase:
  - (a) widen the stored q01/q99 for action and arm-state dims to the train min/max, possibly with a margin;
  - (b) a versioned processor patch that removes the action clamp;
  - (c) accept the clamp.
- Whichever option is chosen enters the artifact identity.

Train-split q01/q99 for the back arm (8 dims) are in `logs/counter_norm_check.json`.

## 8. Image augmentation mapping (correction #4)

E1 / openpi (`vendor/openpi/src/openpi/models/model.py:preprocess_observation`, `train=True`):
- Non-wrist cameras: `RandomCrop(95%)` → `Resize` back → `Rotate(±5°)`.
- All cameras: `ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)`.
- Sampled per example.
- With E1's key mapping, `base_0_rgb` = left_back is non-wrist; `left_wrist_0_rgb` = left_wrist and `right_wrist_0_rgb` = back_wrist are wrist cameras.

LeRobot 0.6.1:
- `--dataset.image_transforms.enable=true` (default false).
- `ImageTransformsConfig` has `max_num_transforms` (default 3), `random_order`, and `tfs` = a dict of `{type, weight, kwargs}`. `type` can be any `torchvision.transforms.v2` class or a LeRobot custom class (SharpnessJitter, GaussianNoise, MotionBlur, …).
- It is applied in the dataset `__getitem__` to **every camera independently and identically** (there is no per-camera rule), and only to the train dataset (`factory.py`; eval gets None).

Closest mapping, to be set by the train phase:
- `max_num_transforms` = number of tfs, `random_order=false`, weights 1.0;
- `tfs`: `crop_resize` = `RandomResizedCrop(size=224, scale=(0.9025,0.9025), ratio=(1,1))` (95% side), `rotate` = `RandomRotation(degrees=5)`, `color` = `ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)`.
- Remaining mismatch: crop and rotation would also hit the two wrist cameras. A wrist exemption needs a small custom transform or dataset wrapper keyed on the camera name, which should be versioned. Note that `RandomSubsetApply` samples a subset of `max_num_transforms` transforms.

## 9. Training entrypoint (lerobot 0.6.1)

`$W/venv/bin/lerobot-train` is the same as `python -m lerobot.scripts.lerobot_train`. It is a draccus CLI with `--policy.*`, `--dataset.*` and top-level keys.

Skeleton with every relevant key explicit. Values marked `<…>` are decisions for the train phase.

```
source $W/scripts/env.sh; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=4 ACCELERATE_MIXED_PRECISION=bf16
$W/venv/bin/lerobot-train \
  --policy.type=molmoact2 --policy.device=cuda --policy.push_to_hub=false --policy.use_amp=false \
  --policy.checkpoint_path=$CK --policy.discrete_action_tokenizer=$TK \
  --policy.model_dtype=float32 \
  --policy.action_mode=<both|continuous> --policy.inference_action_mode=continuous \
  --policy.enable_lora_vlm=true --policy.lora_rank=64 --policy.lora_alpha=16 --policy.lora_dropout=0.05 --policy.lora_bias=none \
  --policy.enable_lora_action_expert=false --policy.train_action_expert_only=false \
  --policy.freeze_embedding=true --policy.enable_knowledge_insulation=false --policy.gradient_checkpointing=true \
  --policy.chunk_size=16 --policy.n_action_steps=16 --policy.num_flow_timesteps=8 \
  --policy.normalize_gripper=true --policy.num_state_tokens=256 \
  --policy.image_keys='[observation.images.left_back,observation.images.left_wrist,observation.images.back_wrist]' \
  --policy.setup_type='<text>' --policy.control_mode='absolute joint pose' \
  --policy.optimizer_lr=1e-5 --policy.optimizer_vit_lr=5e-6 --policy.optimizer_connector_lr=5e-6 \
  --policy.optimizer_action_expert_lr=5e-5 --policy.optimizer_betas='[0.9,0.95]' --policy.optimizer_eps=1e-6 \
  --policy.optimizer_weight_decay=0.0 --policy.optimizer_grad_clip_norm=1.0 \
  --policy.scheduler_warmup_steps=200 --policy.scheduler_decay_steps=<steps> --policy.scheduler_decay_lr=1e-6 \
  --dataset.repo_id=<local id> --dataset.root=<W/data/...> \
  --dataset.image_transforms.enable=true <tfs per section 8> \
  --batch_size=<16> --steps=<steps> --seed=<42> --num_workers=<n> --log_freq=<n> --save_freq=<n> \
  --output_dir=$W/runs/<name> --wandb.enable=false
```

Notes:
- The scheduler peak is `optimizer_lr` (1e-5) even in LoRA mode, where the group lrs are 5e-5. Only the ratio matters (×0.1 floor).
- `use_policy_training_preset=true` (the default) builds AdamW and the scheduler from the policy keys above.
- The preprocessor (tokenization and the 378 resize) runs in the main process on every batch: `batch = preprocessor(batch)`.
- Dataset: LeRobotDataset v3.0. It needs `observation.state` and the `observation.images.*` keys, plus `action` [16-step chunks via `action_delta_indices = range(chunk_size)`] and `task`.
- Resume uses `--policy.path=<ckpt>/pretrained_model`. Loading is strict, so the LoRA setting cannot change on resume.

## 10. Inference and serving facts (corrections #6 and #7)

- **Calling it.** Build the batch with the saved preprocessor, then call `policy.predict_action_chunk(batch, generator=torch.Generator('cuda').manual_seed(s))` and `postprocessor(actions)`.
  - CUDA graphs are enabled in eval mode (`policy.eval()`). The first call captures for about 4.6–4.9 s; warm up before reporting READY.
- **mean8.** Batch the observation 8× (images, state, task list) through the preprocessor and do one call with one generator: 703 ms on H20, bf16.
  - That generator draws noise [8,H,32] at once. The serving phase must define how to derive it from the official `sample_seed` stream, for example one generator per sample (8 sequential calls, 1.48 s) or one generator per request seeded from `sample_seed`. That choice is part of the artifact identity.
- **Possible speed-up (not implemented).** `generate_actions_from_inputs(encoder_kv_states=...)` lets one VLM prefill be reused for the 8 flow samples.
- **Single sample** (`sample` mode): 185 ms.
- **Baseline for comparison later:** E1 mean8 (v007 nominal, seeds 0/42/43): PSR5 31/42, TSR 10/21.
- **Identity.** It should include the installed lerobot molmoact2 files (§2), the processor/normalizer JSON saved with the checkpoint, any processor patch (clamp, augmentation), the snapshot manifest and the inference mode.

## 11. Open issues for the next phases

1. Action clamp to the train [q01,q99] range (§7). It differs from E1, so a decision is needed before the dataset/stats are frozen.
2. `action_mode`:
   - The default `both` adds the discrete FAST-token CE loss: 4.77 on the dummy batch, versus 0.8–1.35 for the flow loss.
   - The paper uses discrete co-training; the LeRobot docs say official fine-tuning is continuous.
   - `both` also widens the sequence (812 tokens at batch 2 with labels, versus 701).
   - Choose explicitly.
3. Wrist-camera exemption for crop/rotate is not expressible in the stock LeRobot transforms (§8).
4. Throughput and memory at batch 16 on real data, fp32 + LoRA: unknown. The dummy run peaked at 34.2 GiB at batch 2. About 30 GiB of that is static (fp32 weights about 21 GB, plus grads and Adam state for 727 M fp32 params about 8.7 GB), which leaves about 4 GiB of activations. Scaling linearly gives about 60–65 GiB at batch 16. That is my estimate, not a measurement. `lerobot_train` 0.6.1 has no gradient-accumulation option (a grep of lerobot_train.py and configs/train.py finds none). If batch 16 does not fit, use a smaller batch or a custom loop.
5. Serving with fp32 weights has no autocast in `predict_action_chunk`. Either load the trained checkpoint with `model_dtype=bfloat16` for serving (and record that in the identity), or measure fp32 latency.
6. `lerobot_train` clips the gradient norm globally (1.0) over all groups, not per group as in the original repo.
7. A transformers FutureWarning (`rope_config_validation` deprecated) appears at load. It is harmless for 5.5.4.

## 12. Files

| Server path (`W/…`) | sha256 (prefix) |
|---|---|
| scripts/env.sh | f1da675e7e608d74 |
| scripts/install_env.sh | e5706c967176510e |
| scripts/download_weights.sh | a74e28997306146 |
| scripts/make_manifest.sh | 26e1cf84c2e0ee04 |
| scripts/verify_env.py | 00670c06da8ff6c3 |
| scripts/run_grad_precheck.sh | 4b4c2cd3aefb6055 |
| scripts/counter_norm_check.py | ebebcde79ca4ac19 |
| requirements.lock.txt | 8b3de0662abc5348 |
| weights_manifest.tsv | f0f8a6b13bcbf25f |
| logs/verify_infer_bf16.json | cf9ce791fa28d7b5 |
| logs/verify_grad_float32_lora.json | 8c53baf2dc3eb642 |
| logs/verify_grad_bfloat16_lora.json | 5511d60ad0c244f5 |
| logs/counter_norm_check.json | c855e0a46f7a5248 |
| logs/install_env.log, logs/download_weights.log, logs/make_manifest.log, logs/verify_*.log | — |
