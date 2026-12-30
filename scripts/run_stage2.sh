#!/usr/bin/env bash
# Resumable, cross-host Stage 2 pipeline runner (macOS bash 3.2 + Linux bash 5).
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# Environment defaults (overridable via env vars)
# ---------------------------------------------------------------------------
SPARK_HOST="${SPARK_HOST:-spark}"
SPARK_REPO="${SPARK_REPO:-~/code/alertfold-classifier}"
PANEL_CONFIG="${PANEL_CONFIG:-configs/panel_alertfold_v3.toml}"
QWEN_SOFT_CACHE="${QWEN_SOFT_CACHE:-data/labels/unmatched_v3/cache.jsonl}"
EXTRA_TRAIN_TEMPLATES="${EXTRA_TRAIN_TEMPLATES:-data/labels/v0_train_qwen4_labeled.jsonl}"

# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------
FROM_STEP=1
TO_STEP=8
ONLY_STEP=""
RESUME=0
RESUME_TRAINING=0
DRY_RUN=0
LIST_STEPS=0
TOP_K=2500
RARE_QUOTA=400
ANNOTATORS="${PANEL_ANNOTATORS:-}"
ARBITER="${PANEL_ARBITER:-}"
PANEL_MAX_ERRORS="${PANEL_MAX_ERRORS:-0}"
REVIEWER="${USER:-human}"
REVIEW_FILTER="splits"
SKIP_REVIEW=0
DEDUP_PAIRS=""
ISSUE_PAIRS=""
MINE_BUNDLE="${MINE_BUNDLE:-}"
RESERVE_KIND="${RESERVE_KIND:-action-needed:70,redundancy:70,attack:60,deploy-failed:50,no-data:40}"
ISSUE_ANCHOR_WEIGHT="${ISSUE_ANCHOR_WEIGHT:-0.1}"
BATCH_SIZE=256
EPOCHS=7
SKIP_SYNC=0
NO_SYSTEMD=0
STATE_DIR=".stage2_state"

usage() {
  cat <<'EOF'
Usage: scripts/run_stage2.sh [options]

Options:
  --from-step <1..8>        First step to run (default: 1)
  --to-step <1..8>          Last step to run (default: 8)
  --only-step <1..8>        Run a single step (shorthand for --from-step N --to-step N)
  --resume                  Start at <state-dir>/last_completed_step + 1
  --resume-training         Let Step 5 continue from its last checkpoint. --resume does it too
  --dry-run                 Print commands without creating state or running them
  --list-steps              Print step table (1..8) and exit
  --top-k <int>             Max mined hard examples in Step 1 (default: 2500)
  --rare-quota <int>        Reserved rare-8 slots in Step 1 (default: 400)
  --annotators <csv>        Comma-separated annotator subset for Steps 1, 2, and 4
  --arbiter <name>          Arbiter for Steps 1, 2, and 4, or none (default: from the config)
  --reviewer <name>         Reviewer name for Step 3 HITL (default: $USER or human)
  --review-filter <mode>    splits|priority|low-confidence|all (default: splits)
  --skip-review             Skip interactive Step 3 cleanly
  --dedup-pairs <path>      Dedup pairs JSONL for Step 4 (default: data/labels/v2_dedup_pairs.jsonl
                            if it exists, or else v1_dedup_pairs.jsonl of Stage 1)
  --issue-pairs <path>      Issue pairs JSONL for Step 4 (default: data/labels/v2_issue_pairs.jsonl
                            if it exists, or else v1_issue_pairs.jsonl of Stage 1)
  --batch-size <int>        Training batch size for Step 5 (default: 256)
  --epochs <int>            Training epochs for Step 5 (default: 7)
  --skip-sync               Skip rsync to/from spark in Steps 4 and 8 (Step 8 then
                            checks the bundle that is here, instead of the one on spark)
  --no-systemd              Run Step 5 without systemd-run cgroup wrapper
  --state-dir <dir>         State/log directory (default: .stage2_state)
  -h, --help                Show this help and exit

Environment overrides:
  PY                        Python executable (default: auto-detected)
  SPARK_HOST                SSH/rsync target host (default: spark)
  SPARK_REPO                Repo path on spark (default: ~/code/alertfold-classifier)
  MINE_BUNDLE               ONNX bundle that mines in Step 1 (default:
                            onnx_artifacts/ettin17m_v2_prepanel if it exists, or else
                            onnx_artifacts/ettin17m_v1 of Stage 1)
  PANEL_CONFIG              panel-labeler TOML profile (default: configs/panel_alertfold_v3.toml)
  PANEL_MAX_ERRORS          Failed panel calls to accept in Steps 2 and 4 (default: 0)
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

validate_step() {
  case "$1" in
    1|2|3|4|5|6|7|8) ;;
    *) die "Invalid step '$1' (expected integer 1..8)" ;;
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

validate_nonneg_int() {
  case "$2" in
    ''|*[!0-9]*) die "Invalid $1 '$2' (expected non-negative integer)" ;;
  esac
}

abs_path() {
  case "$1" in
    /*) printf '%s' "$1" ;;
    *) printf '%s/%s' "$REPO_ROOT" "$1" ;;
  esac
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
    --top-k)
      [[ "$#" -ge 2 ]] || die "Missing value for --top-k"
      TOP_K="$2"; validate_int "--top-k" "$TOP_K"; shift 2 ;;
    --rare-quota)
      [[ "$#" -ge 2 ]] || die "Missing value for --rare-quota"
      RARE_QUOTA="$2"; validate_nonneg_int "--rare-quota" "$RARE_QUOTA"; shift 2 ;;
    --annotators)
      [[ "$#" -ge 2 ]] || die "Missing value for --annotators"
      ANNOTATORS="$2"; shift 2 ;;
    --arbiter)
      [[ "$#" -ge 2 ]] || die "Missing value for --arbiter"
      ARBITER="$2"; shift 2 ;;
    --reviewer)
      [[ "$#" -ge 2 ]] || die "Missing value for --reviewer"
      REVIEWER="$2"; shift 2 ;;
    --review-filter)
      [[ "$#" -ge 2 ]] || die "Missing value for --review-filter"
      case "$2" in
        splits|priority|low-confidence|all) REVIEW_FILTER="$2" ;;
        *) die "Invalid --review-filter '$2' (expected splits|priority|low-confidence|all)" ;;
      esac
      shift 2 ;;
    --skip-review)
      SKIP_REVIEW=1; shift ;;
    --dedup-pairs)
      [[ "$#" -ge 2 ]] || die "Missing value for --dedup-pairs"
      DEDUP_PAIRS="$2"; shift 2 ;;
    --issue-pairs)
      [[ "$#" -ge 2 ]] || die "Missing value for --issue-pairs"
      ISSUE_PAIRS="$2"; shift 2 ;;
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

# The first path that exists, or the last one.
first_existing() {
  while [[ "$#" -gt 1 && ! -e "$1" ]]; do
    shift
  done
  printf '%s' "$1"
}

DEDUP_PAIRS_ARG="$DEDUP_PAIRS"
ISSUE_PAIRS_ARG="$ISSUE_PAIRS"
DEDUP_PAIRS="${DEDUP_PAIRS:-$(first_existing data/labels/v2_dedup_pairs.jsonl data/labels/v1_dedup_pairs.jsonl)}"
ISSUE_PAIRS="${ISSUE_PAIRS:-$(first_existing data/labels/v2_issue_pairs.jsonl data/labels/v1_issue_pairs.jsonl)}"
MINE_BUNDLE="${MINE_BUNDLE:-$(first_existing onnx_artifacts/ettin17m_v2_prepanel onnx_artifacts/ettin17m_v1)}"
PANEL_CONFIG_ABS="$(abs_path "$PANEL_CONFIG")"

# ---------------------------------------------------------------------------
# Step metadata (bash 3.2 compatible case helpers)
# ---------------------------------------------------------------------------
step_host() {
  case "$1" in
    1|2|3|4) printf 'local' ;;
    5|6|7) printf 'spark' ;;
    8) printf 'local/cpu' ;;
  esac
}

step_desc() {
  case "$1" in
    1) printf 'Mine train-only hard examples (top_k=%s) & estimate cost' "$TOP_K" ;;
    2) printf 'Run panel-labeler consensus + arbiter & print stats' ;;
    3) printf 'Interactive HITL review queue (filter=%s, reviewer=%s)' "$REVIEW_FILTER" "$REVIEWER" ;;
    4) printf 'Merge panel overrides, freeze v2 splits, audit & rsync' ;;
    5) printf 'Train fresh ettin-17m v2 encoder on GB10' ;;
    6) printf 'Export FP32 + gather-i8 ONNX v2 bundle' ;;
    7) printf 'Evaluate ONNX v2 harness & write manifest.json' ;;
    8) printf 'Pull v2 bundle, Rust verify_onnx gate & v1 vs v2 diff' ;;
  esac
}

step_output() {
  case "$1" in
    1) printf 'data/labels/v2_mined.jsonl' ;;
    2) printf 'data/labels/v2_panel_consensus.jsonl' ;;
    3) printf 'data/labels/v2_panel_cache.jsonl (human rows)' ;;
    4) printf 'data/splits/v2/audit_report.json' ;;
    5) printf 'checkpoints/ettin17m_v2/best_model.pt' ;;
    6) printf 'onnx_artifacts/ettin17m_v2/model-gather-i8.onnx' ;;
    7) printf 'onnx_artifacts/ettin17m_v2/eval_report.json' ;;
    8) printf 'onnx_artifacts/ettin17m_v2/rust_verify_report.json' ;;
  esac
}

if [[ "$LIST_STEPS" -eq 1 ]]; then
  printf '%-4s  %-9s  %-56s  %s\n' 'STEP' 'HOST' 'DESCRIPTION' 'PRIMARY OUTPUT'
  printf '%-4s  %-9s  %-56s  %s\n' '----' '---------' '--------------------------------------------------------' '--------------'
  s=1
  while [[ "$s" -le 8 ]]; do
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

# split_dataset.py passes over a missing file, so find out before the panel is paid for.
if [[ "$DRY_RUN" -eq 0 && "$FROM_STEP" -le 4 && "$TO_STEP" -ge 4 ]]; then
  for pairs in "$DEDUP_PAIRS" "$ISSUE_PAIRS"; do
    [[ -s "$pairs" ]] || die "Step 4 needs pairs, and $pairs is missing or empty"
  done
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
  local cmd="./scripts/run_stage2.sh --from-step $step"
  if [[ "$TO_STEP" -ne 8 ]]; then
    cmd="$cmd --to-step $TO_STEP"
  fi
  if [[ "$TOP_K" -ne 2500 ]]; then
    cmd="$cmd --top-k $TOP_K"
  fi
  if [[ "$RARE_QUOTA" -ne 400 ]]; then
    cmd="$cmd --rare-quota $RARE_QUOTA"
  fi
  if [[ -n "$ANNOTATORS" ]]; then
    cmd="$cmd --annotators $(printf '%q' "$ANNOTATORS")"
  fi
  if [[ -n "$ARBITER" ]]; then
    cmd="$cmd --arbiter $(printf '%q' "$ARBITER")"
  fi
  if [[ "$REVIEWER" != "${USER:-human}" ]]; then
    cmd="$cmd --reviewer $(printf '%q' "$REVIEWER")"
  fi
  if [[ "$REVIEW_FILTER" != "splits" ]]; then
    cmd="$cmd --review-filter $REVIEW_FILTER"
  fi
  if [[ "$SKIP_REVIEW" -eq 1 ]]; then
    cmd="$cmd --skip-review"
  fi
  if [[ -n "$DEDUP_PAIRS_ARG" ]]; then
    cmd="$cmd --dedup-pairs $(printf '%q' "$DEDUP_PAIRS_ARG")"
  fi
  if [[ -n "$ISSUE_PAIRS_ARG" ]]; then
    cmd="$cmd --issue-pairs $(printf '%q' "$ISSUE_PAIRS_ARG")"
  fi
  if [[ "$BATCH_SIZE" -ne 256 ]]; then
    cmd="$cmd --batch-size $BATCH_SIZE"
  fi
  if [[ "$EPOCHS" -ne 7 ]]; then
    cmd="$cmd --epochs $EPOCHS"
  fi
  if [[ "$SKIP_SYNC" -eq 1 ]]; then
    cmd="$cmd --skip-sync"
  fi
  if [[ "$NO_SYSTEMD" -eq 1 ]]; then
    cmd="$cmd --no-systemd"
  fi
  if [[ "$RESUME_TRAINING" -eq 1 || "$step" -eq 5 ]]; then
    cmd="$cmd --resume-training"
  fi
  if [[ "$STATE_DIR" != ".stage2_state" ]]; then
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

run_interactive_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  %s\n' "$(format_cmd "$@")"
    return 0
  fi
  "$@"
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
# Step implementations (1..8)
# ---------------------------------------------------------------------------
exec_step() {
  local s="$1"
  local args=()

  case "$s" in
    1)
      if [[ "$DRY_RUN" -eq 0 ]]; then
        [[ -f "$MINE_BUNDLE/model-gather-i8.onnx" ]] || die "Missing ONNX model: $MINE_BUNDLE/model-gather-i8.onnx"
        [[ -f "data/splits/v1/train_templates.jsonl" ]] || die "Missing v1 train templates: data/splits/v1/train_templates.jsonl"
      fi
      args=(
        training/mine_hard_examples.py
        --bundle "$MINE_BUNDLE"
        --model model-gather-i8.onnx
        --input data/splits/v1/train_templates.jsonl
        --top-k "$TOP_K"
        --rare-quota "$RARE_QUOTA"
        --reserve-kind "$RESERVE_KIND"
      )
      if [[ -f "data/labels/v2_panel_cache.jsonl" ]]; then
        args+=(--exclude-cache data/labels/v2_panel_cache.jsonl)
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # note: --exclude-cache data/labels/v2_panel_cache.jsonl added if cache exists\n'
      fi
      args+=(--out data/labels/v2_mined.jsonl)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" "${args[@]}"
      args=(
        uv run --directory tools/panel_labeler panel-labeler estimate
        --config "$PANEL_CONFIG_ABS"
        --input "$REPO_ROOT/data/labels/v2_mined.jsonl"
      )
      if [[ -n "$ANNOTATORS" ]]; then
        args+=(--annotators "$ANNOTATORS")
      fi
      if [[ -n "$ARBITER" ]]; then
        args+=(--arbiter "$ARBITER")
      fi
      run_cmd "${args[@]}"
      ;;
    2)
      local tun_pid=""
      if [[ "$DRY_RUN" -eq 0 ]] && ! nc -z -w 1 127.0.0.1 18311 2>/dev/null; then
        case ",${ANNOTATORS:-qwen4-35b-a3b}," in
          *,qwen4-35b-a3b,*)
            log_msg "Opening SSH tunnel to $SPARK_HOST for qwen4-35b-a3b (127.0.0.1:18311)..."
            ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -N \
              -L 127.0.0.1:18311:127.0.0.1:18311 "$SPARK_HOST" &
            tun_pid=$!
            local i=0
            while [[ "$i" -lt 20 ]]; do
              if curl -sf --max-time 2 http://127.0.0.1:18311/v1/models >/dev/null 2>&1; then
                break
              fi
              sleep 0.3
              i=$((i + 1))
            done
            if ! curl -sf --max-time 2 http://127.0.0.1:18311/v1/models >/dev/null 2>&1; then
              kill "$tun_pid" 2>/dev/null || true
              wait "$tun_pid" 2>/dev/null || true
              die "Failed to reach qwen4-35b-a3b through SSH tunnel to $SPARK_HOST:18311"
            fi
            ;;
        esac
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # note: auto-opens SSH tunnel %s -> 127.0.0.1:18311 if closed and qwen4-35b-a3b active\n' "$SPARK_HOST"
      fi
      args=(
        uv run --directory tools/panel_labeler panel-labeler run
        --config "$PANEL_CONFIG_ABS"
        --input "$REPO_ROOT/data/labels/v2_mined.jsonl"
        --cache "$REPO_ROOT/data/labels/v2_panel_cache.jsonl"
        --out-consensus "$REPO_ROOT/data/labels/v2_panel_consensus.jsonl"
        --out-splits "$REPO_ROOT/data/labels/v2_panel_splits.jsonl"
        --out-all "$REPO_ROOT/data/labels/v2_panel_all.jsonl"
        --max-errors "$PANEL_MAX_ERRORS"
      )
      if [[ -n "$ANNOTATORS" ]]; then
        args+=(--annotators "$ANNOTATORS")
      fi
      if [[ -n "$ARBITER" ]]; then
        args+=(--arbiter "$ARBITER")
      fi
      local step2_rc=0
      run_cmd "${args[@]}" || step2_rc=$?
      if [[ -n "$tun_pid" ]]; then
        kill "$tun_pid" 2>/dev/null || true
        wait "$tun_pid" 2>/dev/null || true
      fi
      if [[ "$step2_rc" -ne 0 ]]; then
        return "$step2_rc"
      fi
      run_cmd uv run --directory tools/panel_labeler panel-labeler stats \
        --cache "$REPO_ROOT/data/labels/v2_panel_cache.jsonl"
      ;;
    3)
      if [[ "$SKIP_REVIEW" -eq 1 ]]; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
          printf '  # skipped interactive HITL review (--skip-review)\n'
        else
          log_msg "Skipping Step 3 interactive HITL review (--skip-review)."
        fi
        return 0
      fi
      args=(
        uv run --directory tools/panel_labeler panel-labeler review
        --config "$PANEL_CONFIG_ABS"
        --input "$REPO_ROOT/data/labels/v2_mined.jsonl"
        --cache "$REPO_ROOT/data/labels/v2_panel_cache.jsonl"
        --filter "$REVIEW_FILTER"
        --reviewer "$REVIEWER"
      )
      if [[ -n "$ANNOTATORS" ]]; then
        args+=(--annotators "$ANNOTATORS")
      fi
      if [[ -n "$ARBITER" ]]; then
        args+=(--arbiter "$ARBITER")
      fi
      run_interactive_cmd "${args[@]}"
      ;;
    4)
      if [[ "$SKIP_REVIEW" -eq 0 ]]; then
        if [[ "$DRY_RUN" -eq 1 ]] && [[ ! -f "data/labels/v2_panel_cache.jsonl" ]]; then
          printf '  # note: flush runs when v2_panel_cache.jsonl exists and only asks what is not cached (preserves --annotators)\n'
        fi
        if [[ "$DRY_RUN" -eq 1 ]] || [[ -f "data/labels/v2_panel_cache.jsonl" ]]; then
          args=(
            uv run --directory tools/panel_labeler panel-labeler run
            --config "$PANEL_CONFIG_ABS"
            --input "$REPO_ROOT/data/labels/v2_mined.jsonl"
            --cache "$REPO_ROOT/data/labels/v2_panel_cache.jsonl"
            --out-consensus "$REPO_ROOT/data/labels/v2_panel_consensus.jsonl"
            --out-splits "$REPO_ROOT/data/labels/v2_panel_splits.jsonl"
            --out-all "$REPO_ROOT/data/labels/v2_panel_all.jsonl"
            --max-errors "$PANEL_MAX_ERRORS"
          )
          if [[ -n "$ANNOTATORS" ]]; then
            args+=(--annotators "$ANNOTATORS")
          fi
          if [[ -n "$ARBITER" ]]; then
            args+=(--arbiter "$ARBITER")
          fi
          run_cmd "${args[@]}"
        fi
      fi
      args=(
        training/build_v1_templates.py
        --existing data/splits/v1/train_templates.jsonl
        --panel-overrides data/labels/v2_panel_consensus.jsonl
      )
      if [[ -f "data/labels/v2_panel_cache.jsonl" ]]; then
        args+=(--human-cache data/labels/v2_panel_cache.jsonl)
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # note: --human-cache data/labels/v2_panel_cache.jsonl added if cache exists\n'
      fi
      if [[ -f "$QWEN_SOFT_CACHE" ]]; then
        args+=(--qwen-soft-cache "$QWEN_SOFT_CACHE")
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # note: --qwen-soft-cache %s added when cache exists\n' "$QWEN_SOFT_CACHE"
      fi
      if [[ -n "$EXTRA_TRAIN_TEMPLATES" ]] && [[ -s "$EXTRA_TRAIN_TEMPLATES" ]]; then
        args+=(--extra-train-templates "$EXTRA_TRAIN_TEMPLATES")
      elif [[ "$DRY_RUN" -eq 1 ]] && [[ -n "$EXTRA_TRAIN_TEMPLATES" ]]; then
        printf '  # note: --extra-train-templates %s added when file exists and is non-empty\n' "$EXTRA_TRAIN_TEMPLATES"
      fi
      args+=(--out data/labels/v2_templates.jsonl)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" "${args[@]}"
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/split_dataset.py \
        --templates data/labels/v2_templates.jsonl \
        --dedup-pairs "$DEDUP_PAIRS" \
        --issue-pairs "$ISSUE_PAIRS" \
        --freeze-splits-from data/splits/v1 \
        --new-items-split train \
        --out-dir data/splits/v2 \
        --max-pairs-per-template 8 \
        --pin-synthetic-to-train
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/audit_splits.py \
        --splits-dir data/splits/v2 \
        --max-pairs-per-template 8 \
        --rare-min 500 \
        --out-json data/splits/v2/audit_report.json
      if [[ "$SKIP_SYNC" -eq 0 ]]; then
        run_cmd ssh -o BatchMode=yes "$SPARK_HOST" "mkdir -p -- $(printf '%q' "$REMOTE_REPO/data/splits/v2")"
        run_cmd rsync -avz --progress data/splits/v2/ "$SPARK_HOST:$REMOTE_REPO/data/splits/v2/"
      elif [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # skipped rsync (--skip-sync)\n'
      fi
      ;;
    5)
      if [[ "$DRY_RUN" -eq 0 ]] && [[ "$(uname -s)" != "Linux" ]]; then
        printf 'ERROR: Step 5 must run on Linux/spark (detected %s).\n' "$(uname -s)" >&2
        printf 'Run on %s:\n  cd %s && ./scripts/run_stage2.sh --from-step 5 --to-step 7\n' "$SPARK_HOST" "$SPARK_REPO" >&2
        return 1
      fi
      if [[ "$DRY_RUN" -eq 1 ]] && [[ "$(uname -s)" != "Linux" ]]; then
        printf '  # guard: requires Linux on spark (run --from-step 5 --to-step 7 there)\n'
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
        --issue-weight 0.8
        --dedup-weight 0.8
        --issue-anchor-weight "$ISSUE_ANCHOR_WEIGHT"
        --nature-weight 0.8
        --kind-weight 0.8
        --max-class-weight 3.5
        --train-templates data/splits/v2/train_templates.jsonl
        --train-dedup-pairs data/splits/v2/train_dedup_pairs.jsonl
        --train-issue-pairs data/splits/v2/train_issue_pairs.jsonl
        --val-templates data/splits/v2/val_templates.jsonl
        --val-dedup-pairs data/splits/v2/val_dedup_pairs.jsonl
        --val-issue-pairs data/splits/v2/val_issue_pairs.jsonl
        --output-dir checkpoints/ettin17m_v2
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
    6)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/export_onnx_int8.py \
        --checkpoint-dir checkpoints/ettin17m_v2 \
        --val-templates data/splits/v2/val_templates.jsonl \
        --val-issue-pairs data/splits/v2/val_issue_pairs.jsonl \
        --onnx-dir onnx_artifacts/ettin17m_v2 \
        --quant-mode gather-i8 \
        --opset 17 \
        --resume
      ;;
    7)
      run_env_cmd "PYTHONPATH=training" -- "${PY_CMD[@]}" \
        training/eval_onnx_harness.py \
        --onnx onnx_artifacts/ettin17m_v2/model-gather-i8.onnx \
        --tokenizer-dir onnx_artifacts/ettin17m_v2 \
        --val-templates data/splits/v2/val_templates.jsonl \
        --val-dedup-pairs data/splits/v2/val_dedup_pairs.jsonl \
        --val-issue-pairs data/splits/v2/val_issue_pairs.jsonl \
        --test-templates data/splits/v2/test_templates.jsonl \
        --test-dedup-pairs data/splits/v2/test_dedup_pairs.jsonl \
        --test-issue-pairs data/splits/v2/test_issue_pairs.jsonl \
        --write-manifest \
        --out onnx_artifacts/ettin17m_v2/eval_report.json
      ;;
    8)
      if [[ "$SKIP_SYNC" -eq 0 ]]; then
        run_cmd rsync -avz --progress "$SPARK_HOST:$REMOTE_REPO/onnx_artifacts/ettin17m_v2/" onnx_artifacts/ettin17m_v2/
      elif [[ "$DRY_RUN" -eq 1 ]] && [[ "$SKIP_SYNC" -eq 1 ]]; then
        printf '  # skipped rsync (--skip-sync)\n'
      fi
      run_env_cmd "OMP_NUM_THREADS=1" -- \
        cargo run --release --bin verify_onnx -- \
        --bundle onnx_artifacts/ettin17m_v2 \
        --model model-gather-i8.onnx \
        --out-json onnx_artifacts/ettin17m_v2/rust_verify_report.json
      if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '  # note: if v1 and v2 eval_report.json both exist, prints side-by-side metric diff\n'
      elif [[ -f "onnx_artifacts/ettin17m_v1/eval_report.json" ]] && [[ -f "onnx_artifacts/ettin17m_v2/eval_report.json" ]]; then
        run_cmd "${PY_CMD[@]}" -c '
import math
import json
v1 = json.load(open("onnx_artifacts/ettin17m_v1/eval_report.json", encoding="utf-8"))
v2 = json.load(open("onnx_artifacts/ettin17m_v2/eval_report.json", encoding="utf-8"))
print("\n=== v1 vs v2 Eval Diff ===")
for sec in ("classification", "dedup", "issue"):
    d1, d2 = v1.get(sec) or {}, v2.get(sec) or {}
    for k in sorted(set(d1) | set(d2)):
        a, b = d1.get(k), d2.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            print(f"{sec}.{k}: v1={a:.4f}  v2={b:.4f}  delta={b - a:+.4f}")
'
      fi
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
  log_msg "Stage 2 runner starting: steps ${FROM_STEP}..${TO_STEP}, PY=$(format_cmd "${PY_CMD[@]}"), log=$LOG_FILE"
  log_msg "Inputs: mine bundle=$MINE_BUNDLE, dedup pairs=$DEDUP_PAIRS, issue pairs=$ISSUE_PAIRS"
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
  log_msg "Stage 2 steps ${FROM_STEP}..${TO_STEP} completed."
fi
