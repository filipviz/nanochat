#!/bin/bash
set -euo pipefail

export OMP_NUM_THREADS=1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

LABEL="muon_fix_d12"
NPROC_PER_NODE=8
WANDB_PROJECT="nanochat-muon-fix"
SEEDS=(1 2 3)
CLIMBMIX_SHARDS=30
RESULTS_DIR="$HOME/.cache/nanochat/muon_fix_d12"
SCRIPT_LOG="$RESULTS_DIR/experiment.log"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "variant,seed,muon_shape_lr_fix,val_bpb,core_score,train_time_sec,run_name,log_file" > "$RESULTS_FILE"
fi

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$SCRIPT_LOG"
}

log "=============================================="
log "d12 Muon shape LR fix experiment"
log "wandb project: ${WANDB_PROJECT}"
log "results dir: ${RESULTS_DIR}"
log "seeds: ${SEEDS[*]}"
log "=============================================="

log "Ensuring uv is installed"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh 2>&1 | tee -a "$SCRIPT_LOG"
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

log "Ensuring project virtualenv exists"
[ -d ".venv" ] || uv venv 2>&1 | tee -a "$SCRIPT_LOG"

log "Syncing GPU dependencies"
uv sync --extra gpu 2>&1 | tee -a "$SCRIPT_LOG"
source .venv/bin/activate

if [ -z "${WANDB_API_KEY:-}" ] && ! grep -q "api.wandb.ai" "$HOME/.netrc" 2>/dev/null; then
    log "wandb is not logged in; prompting for API key"
    wandb login 2>&1 | tee -a "$SCRIPT_LOG"
else
    log "wandb login already configured"
fi

log "Downloading ${CLIMBMIX_SHARDS} ClimbMix train shards (+ validation shard)"
python -m nanochat.dataset -n "$CLIMBMIX_SHARDS" 2>&1 | tee -a "$SCRIPT_LOG"

log "Training tokenizer"
python -m scripts.tok_train 2>&1 | tee -a "$SCRIPT_LOG"

run_exists() {
    local variant=$1
    local seed=$2
    grep -q "^${variant},${seed}," "$RESULTS_FILE" 2>/dev/null
}

run_one() {
    local variant=$1
    local seed=$2
    local use_fix=$3
    local run_name="${LABEL}_${variant}_s${seed}"
    local log_file="$RESULTS_DIR/${run_name}.log"
    local start_time end_time train_time val_bpb core_score

    if run_exists "$variant" "$seed"; then
        log "Skipping ${run_name} (already present in results.csv)"
        return
    fi

    log "Launching ${run_name}"
    start_time=$(date +%s)
    if [ "$use_fix" = "0" ]; then
        torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.base_train -- \
            --depth=12 \
            --seed="$seed" \
            --run="$run_name" \
            --model-tag="$run_name" \
            --wandb-project="$WANDB_PROJECT" \
            --core-metric-every=999999 \
            --sample-every=-1 \
            --save-every=-1 \
            --no-muon-shape-lr-fix \
            2>&1 | tee "$log_file"
    else
        torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.base_train -- \
            --depth=12 \
            --seed="$seed" \
            --run="$run_name" \
            --model-tag="$run_name" \
            --wandb-project="$WANDB_PROJECT" \
            --core-metric-every=999999 \
            --sample-every=-1 \
            --save-every=-1 \
            2>&1 | tee "$log_file"
    fi
    end_time=$(date +%s)
    train_time=$((end_time - start_time))

    val_bpb=$(grep "Validation bpb:" "$log_file" | tail -1 | grep -oE '[0-9.]+$' || true)
    core_score=$(grep "CORE metric:" "$log_file" | tail -1 | awk '{print $NF}' || true)
    [ -n "$val_bpb" ] || val_bpb="NA"
    [ -n "$core_score" ] || core_score="NA"

    echo "$variant,$seed,$use_fix,$val_bpb,$core_score,$train_time,$run_name,$log_file" >> "$RESULTS_FILE"
    log "Completed ${run_name} | val_bpb=${val_bpb} | core=${core_score} | time=${train_time}s"
}

for seed in "${SEEDS[@]}"; do
    run_one baseline "$seed" 0
    run_one intervention "$seed" 1
done

log "=============================================="
log "Experiment complete"
log "Results saved to: ${RESULTS_FILE}"
log "=============================================="
column -t -s',' "$RESULTS_FILE"
