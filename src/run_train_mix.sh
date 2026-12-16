#!/bin/bash
# pi0.5 on mix_v1 = green beans (re-timed) + our shirt folding + RTC-Anything clothes folding, all 30 Hz.
# Mirror augmentation p 0.3 (mirror_aug.py), mirror-consistent stats (data_prep/mix_stats.py).
# 50k steps (~24 epochs), checkpoint every 10k.
# usage: bash run_train_mix.sh DATASET_ROOT OUTPUT_DIR
NGPU=4
BATCH=64
STEPS=50000
SAVE_FREQ=10000
LOG_FREQ=200
WARMUP=1000
CHUNK=50
NUM_WORKERS=4
RELATIVE=true
RTC_MAX_DELAY=16
PRECISION_FLAGS=(
    --parallelism.dp_shard=$NGPU
    --accelerator.mixed_precision=bf16
    --accelerator.fsdp.wrap_modules='["GemmaMLP", "SiglipEncoderLayer"]'
    --accelerator.fsdp.mixed_precision_policy.param_dtype=bfloat16
    --accelerator.fsdp.mixed_precision_policy.reduce_dtype=float32
    --policy.gradient_checkpointing=true
)
DATASET_REPO_ID=local/mix_v1
DATASET_ROOT=$1
RENAME_MAP='{"observation.images.cam_high": "observation.images.base_0_rgb", "observation.images.cam_left_wrist": "observation.images.left_wrist_0_rgb", "observation.images.cam_right_wrist": "observation.images.right_wrist_0_rgb"}'
OUTPUT_DIR=$2

CODE=$(dirname "$0")

torchrun --nproc-per-node=$NGPU $CODE/mirror_aug.py \
    --policy.path=lerobot/pi05_base \
    --policy.push_to_hub=false \
    --policy.use_relative_actions=$RELATIVE \
    --policy.relative_exclude_joints='["gripper"]' \
    --policy.chunk_size=$CHUNK \
    --policy.n_action_steps=$CHUNK \
    --policy.rtc_training_max_delay=$RTC_MAX_DELAY \
    --policy.scheduler_warmup_steps=$WARMUP \
    --policy.scheduler_decay_steps=$STEPS \
    "${PRECISION_FLAGS[@]}" \
    --dataset.repo_id=$DATASET_REPO_ID \
    --dataset.root=$DATASET_ROOT \
    --rename_map="$RENAME_MAP" \
    --batch_size=$BATCH \
    --num_workers=$NUM_WORKERS \
    --steps=$STEPS \
    --save_freq=$SAVE_FREQ \
    --log_freq=$LOG_FREQ \
    --output_dir=$OUTPUT_DIR
