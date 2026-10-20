#!/bin/bash
# MolmoAct2 E1-recipe fine-tune on GPU4 (lerobot 0.6.1 + tower_molmo_ext). All lerobot keys explicit.
# Usage: run_molmo_e1.sh <smoke|real> <run_name> <total_steps> <batch_size> <save_freq>
#   smoke: identical config and LR schedule (decay over <total_steps>), stops after 30 steps + 2 probe steps
#          (peak lr and floor lr) and saves one checkpoint at step 30 to test saving.
set -euo pipefail
MODE=$1; RUN=$2; STEPS=$3; BATCH=$4; SAVE_FREQ=$5
case "$MODE" in smoke|real) ;; *) echo "mode must be smoke|real" >&2; exit 2;; esac

source /nvme4/tower-challenge-training/molmoact2_20261020/scripts/env.sh
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=4 ACCELERATE_MIXED_PRECISION=bf16
export TQDM_DISABLE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
CK=$W/hf_home/hub/models--allenai--MolmoAct2/snapshots/e432d85f6e039edca44afb93c262f3084ab72a9c
TK=$W/hf_home/hub/models--allenai--MolmoAct2-FAST-Tokenizer/snapshots/d45593b4c863d0bc1ca064f8b352fa16b75c38e8
OUT=$W/runs/$RUN
LOGDIR=$W/logs
GPU4_BUS=00000001:09:00.0

# GPU4 must be the visible device and must have no compute process.
[ "$(nvidia-smi -i 4 --query-gpu=pci.bus_id --format=csv,noheader)" = "$GPU4_BUS" ] || { echo "GPU index 4 bus id mismatch" >&2; exit 3; }
if nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | grep -qi "$GPU4_BUS"; then
  echo "GPU4 has a compute process; refusing" >&2; exit 3
fi
[ -e "$OUT" ] && { echo "run dir $OUT exists; refusing" >&2; exit 4; }

if [ "$MODE" = smoke ]; then
  SMOKE=30; POST='["peak","floor"]'; PROBES="[1,2,30]"
else
  SMOKE=null; POST='[]'; PROBES="[1,2,201,1000,$((STEPS/2)),$STEPS]"
fi
EXT=$LOGDIR/$RUN.ext_config.json
cat > "$EXT" <<EOF
{
 "run": "$RUN", "mode": "$MODE",
 "action_stats": "minmax",
 "drop_n_last_frames": 15,
 "expected_sampler_len": 22973,
 "aug": {"enable": true,
         "non_wrist_keys": ["observation.images.left_back"],
         "all_keys": ["observation.images.left_back", "observation.images.left_wrist", "observation.images.back_wrist"],
         "crop_frac": 0.95, "rotate_deg": 5.0, "jitter_p": 0.5, "brightness": 0.3, "contrast": 0.4, "hue": 0.1},
 "monitor": {"steps_jsonl": "$LOGDIR/$RUN.steps.jsonl", "probe_steps": $PROBES, "smoke_steps": $SMOKE,
             "post_probes": $POST, "floor_factor": 0.1}
}
EOF

ARGS=(
  --policy.type=molmoact2
  --policy.device=cuda
  --policy.use_amp=false
  --policy.push_to_hub=false
  --policy.checkpoint_path="$CK"
  --policy.checkpoint_force_download=false
  --policy.discrete_action_tokenizer="$TK"
  --policy.n_obs_steps=1
  --policy.chunk_size=16
  --policy.n_action_steps=16
  --policy.action_mode=continuous
  --policy.inference_action_mode=continuous
  "--policy.setup_type=bimanual robotic arms in tower, only the back arm moves"
  "--policy.control_mode=absolute joint pose"
  "--policy.image_keys=[observation.images.left_back,observation.images.left_wrist,observation.images.back_wrist]"
  --policy.normalize_language=true
  --policy.add_setup_tokens=true
  --policy.add_control_tokens=true
  --policy.normalize_gripper=true
  --policy.num_state_tokens=256
  --policy.expected_max_action_dim=32
  --policy.num_flow_timesteps=8
  --policy.flow_matching_cutoff=1.0
  --policy.flow_matching_time_offset=0.001
  --policy.flow_matching_time_scale=0.999
  --policy.flow_matching_beta_alpha=1.0
  --policy.flow_matching_beta_beta=1.5
  --policy.num_inference_steps=10
  --policy.mask_action_dim_padding=true
  --policy.enable_inference_cuda_graph=true
  --policy.per_episode_seed=false
  --policy.enable_lora_vlm=true
  --policy.lora_rank=64
  --policy.lora_alpha=16
  --policy.lora_dropout=0.05
  --policy.lora_bias=none
  --policy.enable_lora_action_expert=false
  --policy.enable_knowledge_insulation=false
  --policy.freeze_embedding=true
  --policy.train_action_expert_only=false
  --policy.gradient_checkpointing=true
  --policy.model_dtype=float32
  --policy.softmax_auxiliary_loss=true
  --policy.softmax_auxiliary_loss_scale=0.0001
  --policy.discrete_loss_token_weighting=root_subsegments_root_tokens
  --policy.optimizer_lr=1e-5
  --policy.optimizer_vit_lr=5e-6
  --policy.optimizer_connector_lr=5e-6
  --policy.optimizer_action_expert_lr=5e-5
  "--policy.optimizer_betas=[0.9,0.95]"
  --policy.optimizer_eps=1e-6
  --policy.optimizer_weight_decay=0.0
  --policy.optimizer_grad_clip_norm=1.0
  --policy.scheduler_warmup_steps=200
  --policy.scheduler_decay_steps=$STEPS
  --policy.scheduler_decay_lr=1e-6
  --dataset.repo_id=local/tower_task32_e1
  --dataset.root=$W/data/task32_e1
  --dataset.image_transforms.enable=false
  --dataset.eval_split=0.0
  --dataset.use_imagenet_stats=false
  --batch_size=$BATCH
  --steps=$STEPS
  --seed=42
  --num_workers=8
  --prefetch_factor=2
  --persistent_workers=true
  --dataloader_multiprocessing_context=spawn
  --log_freq=10
  --save_checkpoint=true
  --save_freq=$SAVE_FREQ
  --eval_steps=0
  --use_policy_training_preset=true
  --cudnn_deterministic=false
  --resume=false
  --wandb.enable=false
  --output_dir=$OUT
  --job_name=$RUN
)
printf '%q ' "$W/venv/bin/python" "$W/scripts/train_molmo_e1.py" --ext-config "$EXT" -- "${ARGS[@]}" > "$LOGDIR/$RUN.cmdline.txt"
echo >> "$LOGDIR/$RUN.cmdline.txt"
echo "START $(date -u +%FT%TZ) mode=$MODE run=$RUN steps=$STEPS batch=$BATCH save_freq=$SAVE_FREQ pid=$$"
cd "$W"
exec "$W/venv/bin/python" "$W/scripts/train_molmo_e1.py" --ext-config "$EXT" -- "${ARGS[@]}"
