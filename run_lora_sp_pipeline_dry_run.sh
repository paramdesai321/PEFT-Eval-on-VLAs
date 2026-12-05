#!/usr/bin/env bash
set -euo pipefail

start_step() {
  echo "=== $1 ($(date)) ===" | tee -a pipeline_dry_run.log
  STEP_START=$(date +%s)
}

end_step() {
  local elapsed=$(( $(date +%s) - STEP_START ))
  echo "=== DRY RUN Done: $1 in ${elapsed}s ($(date)) ===" | tee -a run_rank_32.log
}

start_step "1. Eval rank-16"
for suite in libero_spatial; do
  MUJOCO_GL=egl pixi run -e cuda python lora_sp/eval_lora_sp.py \
    --checkpoint outputs/smolvla_lora_sp_libero_train/checkpoint_final \
    --task "$suite" \
    --episodes 1 \
    --max-videos 1 \
    --output-dir "outputs/lora_sp_evals/$suite"
done 2>&1 | tee -a eval_rank_16_run.log
end_step "1. Eval rank-16"

start_step "2. Train rank-32"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TORCHELASTIC_ERROR_FILE=./torch_rank_32_error.json \
pixi run -e cuda torchrun --nproc_per_node=2 lora_sp/train_lora_sp_updated_params.py --dry-run\
  2>&1 | tee -a run_rank_32.log
end_step "2. Train rank-32"

start_step "3. Eval rank-32"
for suite in libero_spatial; do
  MUJOCO_GL=egl pixi run -e cuda python lora_sp/eval_lora_sp.py \
    --checkpoint outputs/smolvla_lora_sp_libero_train_rank_32/checkpoint_final \
    --task "$suite" \
    --episodes 1 \
    --max-videos 1 \
    --rank 32 \
    --alpha 64 \
    --num-experts 32 \
    --target-threshold 0.9 \
    --output-dir "outputs/lora_sp_rank_32_evals/$suite"
done 2>&1 | tee -a eval_rank_32_run.log
end_step "3. Eval rank-32"