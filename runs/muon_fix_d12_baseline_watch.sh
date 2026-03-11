#!/bin/bash
set -euo pipefail

export OMP_NUM_THREADS=1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
source .venv/bin/activate

torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --seed=1 \
    --run="muon_fix_d12_baseline_watch" \
    --model-tag="muon_fix_d12_baseline_watch" \
    --wandb-project="baseline-nanogpt-watch" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
    --no-muon-shape-lr-fix
