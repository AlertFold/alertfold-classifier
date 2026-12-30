#!/usr/bin/env bash
# Resumable, cross-host Stage 1 pipeline runner (macOS bash 3.2 + Linux bash 5).
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# Environment defaults (overridable via env vars)
# ---------------------------------------------------------------------------
RAW_TEXTS="${RAW_TEXTS:-data/texts.jsonl}"
CAL_DIR="${CAL_DIR:-data/labels/unmatched_v3}"
POSTPROCESS_SCRIPT="${POSTPROCESS_SCRIPT:-data/labels/postprocess_unmatched_v3.py}"
SPARK_HOST="${SPARK_HOST:-spark}"
SPARK_REPO="${SPARK_REPO:-~/code/alertfold-classifier}"

# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------
FROM_STEP=1
TO_STEP=11
ONLY_STEP=""
RESUME=0
RESUME_TRAINING=0
DRY_RUN=0
LIST_STEPS=0
ARBITRATED=""
THINKING="off"
BATCH_SIZE=512
EPOCHS=4
SKIP_SYNC=0
NO_SYSTEMD=0
STATE_DIR=".stage1_state"

usage() {
  cat <<'EOF'
Usage: scripts/run_stage1.sh [options]

Options:
  --from-step <1..11>     First step to run (default: 1)
  --to-step <1..11>       Last step to run (default: 11)
  --only-step <1..11>     Run a single step (shorthand for --from-step N --to-step N)
  --resume                Start at <state-dir>/last_completed_step + 1
  --resume-training       Let Step 8 continue from its last checkpoint. --resume does it too
  --dry-run               Print commands without creating state or running them
  --list-steps            Print step table (1..11) and exit
  --arbitrated <path>     Optional arbitrated JSONL for Steps 2 and 5
  --thinking <off|low>    Qwen4 thinking mode for Step 4 issue_pairs (default: off)
  --batch-size <int>      Training batch size for Step 8 (default: 512)
  --epochs <int>          Training epochs for Step 8 (default: 4)
  --skip-sync             Skip rsync to/from spark in Steps 7 and 11 (Step 11 then
                          checks the bundle that is here, instead of the one on spark)
  --no-systemd            Run Step 8 without systemd-run cgroup wrapper
  --state-dir <dir>       State/log directory (default: .stage1_state)
  -h, --help              Show this help and exit

Environment overrides:
  PY                      Python executable (default: auto-detected)
  RAW_TEXTS               Raw texts JSONL path
  CAL_DIR                 Unmatched v3 calibration/labeling directory
  POSTPROCESS_SCRIPT      Post-processing script run in Step 1
  SPARK_HOST              SSH/rsync target host (default: spark)
  SPARK_REPO              Repo path on spark (default: ~/code/alertfold-classifier)
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

validate_step() {
  case "$1" in
    1|2|3|4|5|6|7|8|9|10|11) ;;
    *) die "Invalid step '$1' (expected integer 1..11)" ;;
  esac
}

validate_int() {
  case "$2" in
    ''|*[!0-9]*) die "Invalid $1 '$2' (expected positive integer)" ;;
  esac
  if [[ "$2" -le 0 ]]; then
    die "Invalid $1 '$2' (expected positive integer)"
  fi
}

# ---------------------------------------------------------------------------
# Parse CLI arguments
# ---------------------------------------------------------------------------
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --from-step)
      [[ "$#" -ge 2 ]] || die "Missing value for --from-step"
      FROM_STEP="$2"; validate_step "$FROM_STEP"; shift 2 ;;
    --to-step)
      [[ "$#" -ge 2 ]] || die "Missing value for --to-step"
      TO_STEP="$2"; validate_step "$TO_STEP"; shift 2 ;;
    --only-step)
      [[ "$#" -ge 2 ]] || die "Missing value for --only-step"
      ONLY_STEP="$2"; validate_step "$ONLY_STEP"; shift 2 ;;
    --resume)
      RESUME=1; RESUME_TRAINING=1; shift ;;
    --resume-training)
      RESUME_TRAINING=1; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    --list-steps)
      LIST_STEPS=1; shift ;;
    --arbitrated)
      [[ "$#" -ge 2 ]] || die "Missing value for --arbitrated"
      ARBITRATED="$2"; shift 2 ;;
    --thinking)
      [[ "$#" -ge 2 ]] || die "Missing value for --thinking"
      case "$2" in
        off|low) THINKING="$2" ;;
        *) die "Invalid --thinking '$2' (expected off|low)" ;;
      esac
      shift 2 ;;
    --batch-size)
      [[ "$#" -ge 2 ]] || die "Missing value for --batch-size"
      BATCH_SIZE="$2"; validate_int "--batch-size" "$BATCH_SIZE"; shift 2 ;;
    --epochs)
      [[ "$#" -ge 2 ]] || die "Missing value for --epochs"
      EPOCHS="$2"; validate_int "--epochs" "$EPOCHS"; shift 2 ;;
    --skip-sync)
      SKIP_SYNC=1; shift ;;
    --no-systemd)
      NO_SYSTEMD=1; shift ;;
    --state-dir)
      [[ "$#" -ge 2 ]] || die "Missing value for --state-dir"
      STATE_DIR="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      die "Unknown option: $1 (try --help)" ;;
  esac
done

# ---------------------------------------------------------------------------
# Step metadata (bash 3.2 compatible case helpers)
# ---------------------------------------------------------------------------
step_host() {
  case "$1" in
    1|2|3|4|5|6|7) printf 'local' ;;
    8|9|10) printf 'spark' ;;
    11) printf 'local/cpu' ;;
  esac
}

step_desc() {
  case "$1" in
    1) printf 'Post-process unmatched v3 cache into consensus/auto/arbitrate slices' ;;
    2) printf 'Conditional rare-8 backfill synthesis (floor=500)' ;;
    3) printf 'Synthesize dedup_pairs (count=300, thinking=off)' ;;
    4) printf 'Synthesize issue_pairs (count=260, thinking=%s)' "$THINKING" ;;
    5) printf 'Merge labeled pools into v1_templates.jsonl' ;;
    6) printf 'Leakage-free group-aware train/val/test split' ;;
    7) printf 'Pre-flight audit_splits.py gate + rsync splits to spark' ;;
    8) printf 'Train ettin-17m multi-task encoder on GB10' ;;
    9) printf 'Export FP32 + gather-i8 ONNX bundle' ;;
    10) printf 'Evaluate ONNX harness & write manifest.json thresholds' ;;
    11) printf 'Pull ONNX bundle & run Rust verify_onnx gate' ;;
  esac
}

step_output() {
  case "$1" in
    1) printf '%s/consensus_v3.jsonl' "$CAL_DIR" ;;
    2) printf 'data/labels/v1_rare_backfill.jsonl' ;;
    3) printf 'data/labels/v1_dedup_pairs.jsonl' ;;
    4) printf 'data/labels/v1_issue_pairs.jsonl' ;;
    5) printf 'data/labels/v1_templates.jsonl' ;;
    6) printf 'data/splits/v1/{train,val,test}_*.jsonl' ;;
    7) printf 'data/splits/v1/audit_report.json' ;;
    8) printf 'checkpoints/ettin17m_v1/best_model.pt' ;;
    9) printf 'onnx_artifacts/ettin17m_v1/model-gather-i8.onnx' ;;
    10) printf 'onnx_artifacts/ettin17m_v1/eval_report.json' ;;
    11) printf 'onnx_artifacts/ettin17m_v1/rust_verify_report.json' ;;
  esac
}

if [[ "$LIST_STEPS" -eq 1 ]]; then
  printf '%-4s  %-9s  %-56s  %s\n' 'STEP' 'HOST' 'DESCRIPTION' 'PRIMARY OUTPUT'
  printf '%-4s  %-9s  %-56s  %s\n' '----' '---------' '--------------------------------------------------------' '--------------'
  s=1
  while [[ "$s" -le 11 ]]; do
    printf '%-4s  %-9s  %-56s  %s\n' "$s" "$(step_host "$s")" "$(step_desc "$s")" "$(step_output "$s")"
    s=$((s + 1))
  done
  exit 0
fi

# ---------------------------------------------------------------------------
# Resolve step range (including --only-step and --resume)
# ---------------------------------------------------------------------------
if [[ -n "$ONLY_STEP" ]]; then
  FROM_STEP="$ONLY_STEP"
  TO_STEP="$ONLY_STEP"
fi

STATE_FILE="$STATE_DIR/last_completed_step"
if [[ "$RESUME" -eq 1 ]]; then
  if [[ -f "$STATE_FILE" ]]; then
    LAST_DONE="$(tr -d '[:space:]' < "$STATE_FILE")"
    case "$LAST_DONE" in
      ''|*[!0-9]*) die "Corrupt state file '$STATE_FILE': '$LAST_DONE'" ;;
    esac
    FROM_STEP=$((LAST_DONE + 1))
    if [[ "$FROM_STEP" -gt "$TO_STEP" ]]; then
      printf 'All requested steps already completed (last_completed_step=%s, to_step=%s).\n' "$LAST_DONE" "$TO_STEP"
      exit 0
    fi
  else
    FROM_STEP=1
  fi
fi

if [[ "$FROM_STEP" -gt "$TO_STEP" ]]; then
  die "--from-step ($FROM_STEP) cannot be greater than --to-step ($TO_STEP)"
fi

# ---------------------------------------------------------------------------
# Resolve Python executable across macOS and spark
# ---------------------------------------------------------------------------
# ssh and rsync start in the home directory there, and a quoted "~" is not expanded.
# shellcheck disable=SC2088 # the "~" here is the one that was not expanded
case "$SPARK_REPO" in
  "~") REMOTE_REPO="." ;;
  "~/"*) REMOTE_REPO="${SPARK_REPO#??}" ;;
  *) REMOTE_REPO="$SPARK_REPO" ;;
esac

PY_CMD=()
if [[ -n "${PY:-}" ]]; then
  PY_CMD=("$PY")
elif [[ -x ".venv/bin/python" ]]; then
  PY_CMD=("$REPO_ROOT/.venv/bin/python")
else
  PY_CMD=("uv" "run" "python")
fi

# ---------------------------------------------------------------------------
# Logging & ERR trap
# ---------------------------------------------------------------------------
CURRENT_STEP=0
LOG_FILE=""
RUN_START_TS=""

log_msg() {
  local line
  line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  if [[ "$DRY_RUN" -eq 0 ]] && [[ -n "$LOG_FILE" ]]; then
    printf '%s\n' "$line" | tee -a "$LOG_FILE"
  else
    printf '%s\n' "$line"
  fi
}

format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out="$out $(printf '%q' "$arg")"
  done
  printf '%s' "${out# }"
}

build_recovery_cmd() {
  local step="$1"
  local cmd="./scripts/run_stage1.sh --from-step $step"
  if [[ "$TO_STEP" -ne 11 ]]; then
    cmd="$cmd --to-step $TO_STEP"
  fi
  if [[ -n "$ARBITRATED" ]]; then
    cmd="$cmd --arbitrated $(printf '%q' "$ARBITRATED")"
  fi
  if [[ "$THINKING" != "off" ]]; then
    cmd="$cmd --thinking $THINKING"
  fi
  if [[ "$BATCH_SIZE" -ne 512 ]]; then
    cmd="$cmd --batch-size $BATCH_SIZE"
  fi
  if [[ "$EPOCHS" -ne 4 ]]; then
    cmd="$cmd --epochs $EPOCHS"
  fi
  if [[ "$SKIP_SYNC" -eq 1 ]]; then
    cmd="$cmd --skip-sync"
  fi
  if [[ "$NO_SYSTEMD" -eq 1 ]]; then
    cmd="$cmd --no-systemd"
  fi
  if [[ "$RESUME_TRAINING" -eq 1 || "$step" -eq 8 ]]; then
    cmd="$cmd --resume-training"
  fi
  if [[ "$STATE_DIR" != ".stage1_state" ]]; then
    cmd="$cmd --state-dir $(printf '%q' "$STATE_DIR")"
  fi
  printf '%s' "$cmd"
}

on_err() {
  local rc=$?
  trap - ERR
  if [[ "$DRY_RUN" -eq 0 ]] && [[ "$CURRENT_STEP" -gt 0 ]]; then
    log_msg "STEP $CURRENT_STEP FAILED (exit=$rc)."
    printf '\nRecover from the failed step with:\n  %s\n' "$(build_recovery_cmd "$CURRENT_STEP")" >&2
  fi
  exit "$rc"
}
trap on_err ERR

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  %s\n' "$(format_cmd "$@")"
    return 0
  fi
  "$@" 2>&1 | tee -a "$LOG_FILE"
}

run_env_cmd() {
  # Usage: run_env_cmd "KEY=VAL" ... -- cmd args...
  local env_pairs=()
  while [[ "$#" -gt 0 ]] && [[ "$1" != "--" ]]; do
    env_pairs+=("$1")
    shift
  done
  [[ "${1:-}" = "--" ]] && shift
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  %s %s\n' "${env_pairs[*]}" "$(format_cmd "$@")"
    return 0
  fi
  env "${env_pairs[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
}

# ---------------------------------------------------------------------------
# Step implementations (1..11)
# ---------------------------------------------------------------------------
exec_step() {
  local s="$1"
  local args=()

  case "$s" in
    1)
      if [[ "$DRY_RUN" -eq 0 ]] && [[ ! -f "$POSTPROCESS_SCRIPT" ]]; then
        die "Post-process script not found: $POSTPROCESS_SCRIPT"
      fi
      run_cmd "${PY_CMD[@]}" "$POSTPROCESS_SCRIPT"
      ;;
    2)
      args=(
        training/synthesize_pairs.py
        --mode backfill
        --floor 500
        --parallel 8
        --matched-counts "$CAL_DIR/matched_counts.json"
        --labeled "$CAL_DIR/consensus_v3.jsonl"
        --labeled "$CAL_DIR/auto_resolved_qwen4.jsonl"
      )
      if [[ -n "$ARBITRATED" ]]; then
        args+=(--labeled "$ARBITRATED")
      fi
      args+=(
        --cache data/labels/synth_backfill_cache.jsonl
        --out data/labels/v1_rare_backfill.jsonl
      )
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" "${args[@]}"
      ;;
    3)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/synthesize_pairs.py \
        --mode dedup \
        --count 300 \
        --parallel 8 \
        --thinking off \
        --cache data/labels/synth_dedup_cache.jsonl \
        --out data/labels/v1_dedup_pairs.jsonl
      ;;
    4)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/synthesize_pairs.py \
        --mode issue \
        --count 260 \
        --parallel 8 \
        --thinking "$THINKING" \
        --seed-templates "$CAL_DIR/consensus_v3.jsonl" \
        --cache data/labels/synth_issue_cache.jsonl \
        --out data/labels/v1_issue_pairs.jsonl
      ;;
    5)
      args=(
        training/build_v1_templates.py
        --texts "$RAW_TEXTS"
        --consensus "$CAL_DIR/consensus_v3.jsonl"
        --auto-resolved "$CAL_DIR/auto_resolved_qwen4.jsonl"
      )
      if [[ -n "$ARBITRATED" ]]; then
        args+=(--arbitrated "$ARBITRATED")
      fi
      if [[ -s "data/labels/v1_rare_backfill.jsonl" ]]; then
        args+=(--backfill data/labels/v1_rare_backfill.jsonl)
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # note: --backfill data/labels/v1_rare_backfill.jsonl added if file exists and is non-empty\n'
      fi
      args+=(--out data/labels/v1_templates.jsonl)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" "${args[@]}"
      ;;
    6)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/split_dataset.py \
        --templates data/labels/v1_templates.jsonl \
        --dedup-pairs data/labels/v1_dedup_pairs.jsonl \
        --issue-pairs data/labels/v1_issue_pairs.jsonl \
        --out-dir data/splits/v1 \
        --max-pairs-per-template 8 \
        --pin-synthetic-to-train
      ;;
    7)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/audit_splits.py \
        --splits-dir data/splits/v1 \
        --max-pairs-per-template 8 \
        --rare-min 500 \
        --out-json data/splits/v1/audit_report.json
      if [[ "$SKIP_SYNC" -eq 0 ]]; then
        run_cmd ssh -o BatchMode=yes "$SPARK_HOST" "mkdir -p -- $(printf '%q' "$REMOTE_REPO/data/splits/v1")"
        run_cmd rsync -avz --progress data/splits/v1/ "$SPARK_HOST:$REMOTE_REPO/data/splits/v1/"
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # skipped rsync (--skip-sync)\n'
      fi
      ;;
    8)
      if [[ "$DRY_RUN" -eq 0 ]] && [[ "$(uname -s)" != "Linux" ]]; then
        printf 'ERROR: Step 8 must run on Linux/spark (detected %s).\n' "$(uname -s)" >&2
        printf 'Run on %s:\n  cd %s && ./scripts/run_stage1.sh --from-step 8 --to-step 10\n' "$SPARK_HOST" "$SPARK_REPO" >&2
        return 1
      fi
      if [[ "$DRY_RUN" -eq 1 ]] && [[ "$(uname -s)" != "Linux" ]]; then
        printf '  # guard: requires Linux on spark (run --from-step 8 --to-step 10 there)\n'
      fi
      args=(
        "${PY_CMD[@]}"
        training/train_multitask.py
        --model-name jhu-clsp/ettin-encoder-17m
        --pooling mean
        --attn-impl sdpa
        --proj-dim 128
        --max-length 256
        --head-tokens 180
        --tail-tokens 74
        --epochs "$EPOCHS"
        --batch-size "$BATCH_SIZE"
        --backbone-lr 3e-5
        --head-lr 1e-4
        --train-templates data/splits/v1/train_templates.jsonl
        --train-dedup-pairs data/splits/v1/train_dedup_pairs.jsonl
        --train-issue-pairs data/splits/v1/train_issue_pairs.jsonl
        --val-templates data/splits/v1/val_templates.jsonl
        --val-dedup-pairs data/splits/v1/val_dedup_pairs.jsonl
        --val-issue-pairs data/splits/v1/val_issue_pairs.jsonl
        --output-dir checkpoints/ettin17m_v1
      )
      # Without this it trains anew. The trainer refuses a checkpoint of other data or options.
      if [[ "$RESUME_TRAINING" -eq 1 ]]; then
        args+=(--resume)
      fi
      if [[ "$NO_SYSTEMD" -eq 0 ]]; then
        run_cmd \
          systemd-run --user --wait --collect --pipe \
          --working-directory="$REPO_ROOT" \
          --setenv="PYTHONPATH=$REPO_ROOT/training" \
          --setenv="HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}" \
          -p MemoryMax=100G -p MemorySwapMax=0 -p OOMScoreAdjust=500 \
          "${args[@]}"
      else
        run_env_cmd "PYTHONPATH=training" -- "${args[@]}"
      fi
      ;;
    9)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/export_onnx_int8.py \
        --checkpoint-dir checkpoints/ettin17m_v1 \
        --val-templates data/splits/v1/val_templates.jsonl \
        --val-issue-pairs data/splits/v1/val_issue_pairs.jsonl \
        --onnx-dir onnx_artifacts/ettin17m_v1 \
        --quant-mode gather-i8 \
        --opset 17
      ;;
    10)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/eval_onnx_harness.py \
        --onnx onnx_artifacts/ettin17m_v1/model-gather-i8.onnx \
        --tokenizer-dir onnx_artifacts/ettin17m_v1 \
        --val-dedup-pairs data/splits/v1/val_dedup_pairs.jsonl \
        --val-issue-pairs data/splits/v1/val_issue_pairs.jsonl \
        --test-templates data/splits/v1/test_templates.jsonl \
        --test-dedup-pairs data/splits/v1/test_dedup_pairs.jsonl \
        --test-issue-pairs data/splits/v1/test_issue_pairs.jsonl \
        --write-manifest \
        --out onnx_artifacts/ettin17m_v1/eval_report.json
      ;;
    11)
      if [[ "$SKIP_SYNC" -eq 0 ]]; then
        run_cmd rsync -avz --progress "$SPARK_HOST:$REMOTE_REPO/onnx_artifacts/ettin17m_v1/" onnx_artifacts/ettin17m_v1/
      elif [[ "$DRY_RUN" -eq 1 ]] && [[ "$SKIP_SYNC" -eq 1 ]]; then
        printf '  # skipped rsync (--skip-sync)\n'
      fi
      run_env_cmd "OMP_NUM_THREADS=1" -- \
        cargo run --release --bin verify_onnx -- \
        --bundle onnx_artifacts/ettin17m_v1 \
        --model model-gather-i8.onnx \
        --out-json onnx_artifacts/ettin17m_v1/rust_verify_report.json
      ;;
  esac
}

# ---------------------------------------------------------------------------
# Main execution loop
# ---------------------------------------------------------------------------
if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$STATE_DIR"
  RUN_START_TS="$(date '+%Y%m%d_%H%M%S')"
  LOG_FILE="$STATE_DIR/run_${RUN_START_TS}.log"
  : > "$LOG_FILE"
  log_msg "Stage 1 runner starting: steps ${FROM_STEP}..${TO_STEP}, PY=$(format_cmd "${PY_CMD[@]}"), log=$LOG_FILE"
else
  printf 'DRY RUN: steps %s..%s (PY=%s, state_dir=%s)\n' "$FROM_STEP" "$TO_STEP" "$(format_cmd "${PY_CMD[@]}")" "$STATE_DIR"
fi

step="$FROM_STEP"
while [[ "$step" -le "$TO_STEP" ]]; do
  CURRENT_STEP="$step"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '\n[Step %s | %s] %s\n' "$step" "$(step_host "$step")" "$(step_desc "$step")"
    exec_step "$step"
  else
    step_t0="$(date +%s)"
    log_msg "=== Step $step START [$(step_host "$step")]: $(step_desc "$step") ==="
    # If a step that was done before fails now, --resume has to run it again.
    if [[ -f "$STATE_FILE" ]]; then
      done_before="$(tr -d '[:space:]' < "$STATE_FILE")"
      case "$done_before" in
        ''|*[!0-9]*) die "Corrupt state file '$STATE_FILE': '$done_before'" ;;
      esac
      if [[ "$done_before" -ge "$step" ]]; then
        printf '%s\n' "$((step - 1))" > "$STATE_FILE.tmp"
        mv "$STATE_FILE.tmp" "$STATE_FILE"
      fi
    fi
    exec_step "$step"
    step_t1="$(date +%s)"
    elapsed=$((step_t1 - step_t0))
    printf '%s\n' "$step" > "$STATE_FILE.tmp"
    mv "$STATE_FILE.tmp" "$STATE_FILE"
    log_msg "=== Step $step OK (elapsed=${elapsed}s, last_completed_step=$step) ==="
  fi
  step=$((step + 1))
done

CURRENT_STEP=0
if [[ "$DRY_RUN" -eq 0 ]]; then
  log_msg "Stage 1 steps ${FROM_STEP}..${TO_STEP} completed."
fi
