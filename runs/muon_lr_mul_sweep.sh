#!/bin/bash

# See speedrun.sh for more comments.
# Hardcoded d12 Muon LR multiplier sweep for a single 8xH100 node.

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

LABEL="mar06"
DEPTH=12
NPROC_PER_NODE=8
WANDB_RUN="${WANDB_RUN:-muon_lr_mul_${LABEL}}"

# Setup constants
TOKENIZER_SHARDS=8
TRAIN_SHARDS=170

# Sweep configs: "config_id matrix_lr attn_qkv attn_proj mlp_fc mlp_proj"
CONFIGS=(
    "nanochat 0.020 1.0 1.0 2.0 1.0"
    "modded_nanogpt_lr020 0.020 1.0 1.0 2.0 4.0"
    "modded_nanogpt_lr023 0.023 1.0 1.0 2.0 4.0"
    "modded_nanogpt_lr017 0.017 1.0 1.0 2.0 4.0"
    "muon_standard 0.020 1.0 1.0 2.0 2.0"
    "no_scaling 0.020 1.0 1.0 1.0 1.0"
    "double_proj 0.020 1.0 2.0 2.0 4.0"
)

RESULTS_DIR="$NANOCHAT_BASE_DIR/muon_lr_mul_sweep_${LABEL}"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "config_id,depth,matrix_lr,attn_qkv_lr_mul,attn_proj_lr_mul,mlp_fc_lr_mul,mlp_proj_lr_mul,total_batch_size,num_params,num_scaling_params,num_iterations,tokens_trained,final_val_bpb,min_val_bpb,core_score,train_time_sec,log_path" > "$RESULTS_FILE"
fi

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

count_shards() {
    local data_dir="$NANOCHAT_BASE_DIR/base_data_climbmix"
    if [ ! -d "$data_dir" ]; then
        echo "0"
        return
    fi
    find "$data_dir" -maxdepth 1 -name 'shard_*.parquet' | wc -l | tr -d ' '
}

has_tokenizer() {
    local tokenizer_dir="$NANOCHAT_BASE_DIR/tokenizer"
    [ -f "$tokenizer_dir/tokenizer.pkl" ] && [ -f "$tokenizer_dir/token_bytes.pt" ]
}

run_exists() {
    local config_id="$1"
    grep -q "^${config_id}," "$RESULTS_FILE" 2>/dev/null
}

# -----------------------------------------------------------------------------
# Python venv setup with uv

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# Dataset + tokenizer setup

CURRENT_SHARDS=$(count_shards)
if [ "$CURRENT_SHARDS" -lt "$TOKENIZER_SHARDS" ]; then
    log "Downloading $TOKENIZER_SHARDS dataset shards for tokenizer training..."
    python -m nanochat.dataset -n "$TOKENIZER_SHARDS"
    CURRENT_SHARDS=$(count_shards)
fi

DATASET_DOWNLOAD_PID=""
if [ "$CURRENT_SHARDS" -lt "$TRAIN_SHARDS" ]; then
    log "Downloading dataset shards up to $TRAIN_SHARDS in the background..."
    python -m nanochat.dataset -n "$TRAIN_SHARDS" &
    DATASET_DOWNLOAD_PID=$!
fi

if has_tokenizer; then
    log "Tokenizer already present at $NANOCHAT_BASE_DIR/tokenizer"
else
    log "Training tokenizer..."
    python -m scripts.tok_train --max-chars=2000000000 --vocab-size=32768
    python -m scripts.tok_eval
fi

if [ -n "$DATASET_DOWNLOAD_PID" ]; then
    log "Waiting for dataset download to complete..."
    wait "$DATASET_DOWNLOAD_PID"
fi

# -----------------------------------------------------------------------------
# Main loop

log "=============================================="
log "Muon LR Multiplier Sweep (d${DEPTH})"
log "=============================================="

for config in "${CONFIGS[@]}"; do
    read -r CONFIG_ID MATRIX_LR ATTN_QKV_LR_MUL ATTN_PROJ_LR_MUL MLP_FC_LR_MUL MLP_PROJ_LR_MUL <<< "$config"

    if run_exists "$CONFIG_ID"; then
        log "Skipping ${CONFIG_ID} (already in results)"
        continue
    fi

    TAG="${LABEL}_${CONFIG_ID}"
    LOG_FILE="$RESULTS_DIR/${TAG}_train.log"
    START_TIME=$(date +%s)

    log "Training ${CONFIG_ID}..."

    torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
        --depth=$DEPTH \
        --run="${WANDB_RUN}_${CONFIG_ID}" \
        --model-tag="${TAG}" \
        --core-metric-every=999999 \
        --sample-every=-1 \
        --save-every=-1 \
        --matrix-lr="$MATRIX_LR" \
        --attn-qkv-lr-mul="$ATTN_QKV_LR_MUL" \
        --attn-proj-lr-mul="$ATTN_PROJ_LR_MUL" \
        --mlp-fc-lr-mul="$MLP_FC_LR_MUL" \
        --mlp-proj-lr-mul="$MLP_PROJ_LR_MUL" \
        2>&1 | tee "$LOG_FILE"

    TRAIN_EXIT=${PIPESTATUS[0]}
    if [ "$TRAIN_EXIT" -ne 0 ]; then
        log "Training failed for ${CONFIG_ID} with exit code ${TRAIN_EXIT}"
        exit "$TRAIN_EXIT"
    fi

    END_TIME=$(date +%s)
    TRAIN_TIME=$((END_TIME - START_TIME))

    NUM_PARAMS=$(grep "^total[[:space:]]*:" "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
    TRANSFORMER_PARAMS=$(grep "^transformer_matrices[[:space:]]*:" "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
    LM_HEAD_PARAMS=$(grep "^lm_head[[:space:]]*:" "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
    NUM_SCALING_PARAMS=$((TRANSFORMER_PARAMS + LM_HEAD_PARAMS))
    TOTAL_BATCH_SIZE=$(grep "Total batch size " "$LOG_FILE" | tail -1 | sed -E 's/.*Total batch size ([0-9,]+).*/\1/' | tr -d ',')
    NUM_ITERS=$(grep "Calculated number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
    TOKENS_TRAINED=$((NUM_ITERS * TOTAL_BATCH_SIZE))
    FINAL_VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')
    MIN_VAL_BPB=$(grep "Minimum validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')
    if [ -z "$MIN_VAL_BPB" ]; then
        MIN_VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | grep -oP '[\d.]+$' | awk 'NR == 1 || $1 < min { min = $1 } END { if (NR > 0) printf "%.6f", min }')
    fi
    CORE_SCORE=$(grep "CORE metric:" "$LOG_FILE" | tail -1 | awk '{print $NF}')

    if [ -z "$CORE_SCORE" ]; then
        CORE_SCORE="0.0"
    fi

    log "  ${CONFIG_ID}: matrix_lr=${MATRIX_LR}, val_bpb=${FINAL_VAL_BPB}, min_val_bpb=${MIN_VAL_BPB}, CORE=${CORE_SCORE}, time=${TRAIN_TIME}s"

    echo "${CONFIG_ID},${DEPTH},${MATRIX_LR},${ATTN_QKV_LR_MUL},${ATTN_PROJ_LR_MUL},${MLP_FC_LR_MUL},${MLP_PROJ_LR_MUL},${TOTAL_BATCH_SIZE},${NUM_PARAMS},${NUM_SCALING_PARAMS},${NUM_ITERS},${TOKENS_TRAINED},${FINAL_VAL_BPB},${MIN_VAL_BPB},${CORE_SCORE},${TRAIN_TIME},${LOG_FILE}" >> "$RESULTS_FILE"
done

log "=============================================="
log "Muon LR Multiplier Sweep Complete"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
column -t -s',' "$RESULTS_FILE"
