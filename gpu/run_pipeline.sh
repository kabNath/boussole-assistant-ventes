#!/usr/bin/env bash
# The whole run, one step at a time, resumable.
#
#   gpu/run_pipeline.sh                 everything not already done
#   gpu/run_pipeline.sh --from sft_main start there, redo the rest
#   gpu/run_pipeline.sh --only grpo     one step
#   gpu/run_pipeline.sh --list          what the steps are and where they stand
#   gpu/run_pipeline.sh --dry-run       say what would run, run nothing
#
# Three rules the pipeline keeps:
#   it stops on a failure that makes the next step meaningless, rather than
#     carrying a broken adapter forward and evaluating it;
#   it checks free VRAM before each phase, because a shared card is normal
#     and an out-of-memory twenty minutes in costs more than a check;
#   it records what finished, so a rerun after an interruption picks up where
#     it stopped instead of starting over.
#
# A scientific failure is not hidden and is not turned into a success. If the
# pilot shows the model cannot learn the task, that is the result, and the
# pipeline says so and stops.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ONLY=""; FROM=""; DRY=0; SKIP_OPTIONAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --only) ONLY="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --skip-optional) SKIP_OPTIONAL=1; shift ;;
    --list) LIST=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done

# name | what it does | VRAM GB | critical | optional
STEPS=(
  "preflight|check the machine before anything else|0|yes|no"
  "data|build and audit the datasets|0|yes|no"
  "baseline_ollama|measure the shipped qwen2.5:7b, if Ollama is here|0|no|no"
  "smoke|ten steps on the GPU, to prove the pipeline runs|6|yes|no"
  "sft_pilot|one epoch: is this learnable, and what does it cost|10|yes|no"
  "eval_pilot|measure the pilot adapter|8|no|no"
  "sft_main|the supervised run whose adapter gets shipped|12|yes|no"
  "eval_sft|measure it|8|yes|no"
  "grpo|reinforcement learning on verifiable rewards|14|no|no"
  "eval_grpo|measure it|8|no|no"
  "agentic|multi-step agent training|16|no|yes"
  "eval_agentic|measure it|8|no|yes"
  "distil|distil the best policy into the smaller model|12|no|yes"
  "quantise|export and quantise for serving|4|no|yes"
  "eval_final|the independent test split, once, at the end|8|yes|no"
  "export|merge adapters into servable weights|4|no|no"
  "collect|pack what should travel back to Windows|0|no|no"
)

if [ "${LIST:-0}" = "1" ]; then
  printf '%-16s %-52s %5s %9s %9s %s\n' STEP WHAT VRAM CRITICAL OPTIONAL STATUS
  for s in "${STEPS[@]}"; do
    IFS='|' read -r n w v c o <<< "$s"
    STATE_PATH="$STATE" printf '%-16s %-52s %4sG %9s %9s %s\n' "$n" "$w" "$v" "$c" "$o" \
      "$( [ -x "$PY" ] && state_get "$n" || echo "?" )"
  done
  exit 0
fi

run_step() {
  local name="$1" vram="$2" critical="$3"
  local status; status=$(state_get "$name")
  if [ "$status" = "done" ] && [ -z "$ONLY" ] && [ -z "$FROM" ]; then
    info "[skip] $name (already done)"
    return 0
  fi
  if [ "$DRY" = "1" ]; then
    info "[would run] $name (needs ${vram}G)"
    return 0
  fi
  if [ "$vram" != "0" ]; then
    require_vram "$vram" "$name" || {
      state_set "$name" "blocked" "not enough free VRAM"
      [ "$critical" = "yes" ] && die "$name is critical and cannot run; stopping."
      info "[blocked] $name; continuing with the steps that can run"
      return 1
    }
  fi
  say "$name"
  state_set "$name" "running" ""
  local rc=0
  case "$name" in
    preflight)       bash "$GPU_DIR/preflight.sh"; rc=$? ; [ "$rc" = "2" ] && rc=0 ;;
    data)            (cd "$ROOT" && "$PY" training/data/build.py && "$PY" training/data/audit.py \
                        && "$PY" training/sft/prepare.py); rc=$? ;;
    baseline_ollama) if curl -sS -m 3 -o /dev/null http://127.0.0.1:11434/api/tags 2>/dev/null; then
                       bash "$GPU_DIR/evaluate.sh" baseline-ollama --split test; rc=$?
                     else
                       info "Ollama is not answering on 11434; skipping the shipped baseline"
                       state_set "$name" "skipped" "no Ollama"; return 0
                     fi ;;
    smoke)           bash "$GPU_DIR/smoke_test.sh"; rc=$? ;;
    sft_pilot)       bash "$GPU_DIR/train_sft.sh" pilot; rc=$? ;;
    eval_pilot)      bash "$GPU_DIR/evaluate.sh" sft --adapter "$RUNS/sft_pilot/adapter" --split val; rc=$? ;;
    sft_main)        bash "$GPU_DIR/train_sft.sh" main; rc=$? ;;
    eval_sft)        bash "$GPU_DIR/evaluate.sh" sft --split val; rc=$? ;;
    grpo)            bash "$GPU_DIR/train_grpo.sh"; rc=$? ;;
    eval_grpo)       bash "$GPU_DIR/evaluate.sh" grpo --split val; rc=$? ;;
    agentic)         if [ -f "$ROOT/training/agentic/train_agentic.py" ]; then
                       (cd "$ROOT" && "$PY" training/agentic/train_agentic.py \
                          --config training/configs/agentic_main.yaml); rc=$?
                     else info "not implemented yet"; state_set "$name" "skipped" "not implemented"; return 0; fi ;;
    eval_agentic)    bash "$GPU_DIR/evaluate.sh" agentic --split val; rc=$? ;;
    distil)          if [ -f "$ROOT/training/distil/on_policy.py" ]; then
                       # The supervised baseline runs first and deliberately:
                       # without it there is nothing to attribute the
                       # on-policy result to.
                       (cd "$ROOT" && "$PY" training/distil/on_policy.py \
                          --mode supervised \
                          --config training/configs/distil_main.yaml) && \
                       (cd "$ROOT" && "$PY" training/distil/on_policy.py \
                          --mode on_policy \
                          --config training/configs/distil_main.yaml); rc=$?
                     else info "not implemented yet"; state_set "$name" "skipped" "not implemented"; return 0; fi ;;
    quantise)        bash "$GPU_DIR/export_models.sh" grpo; rc=$? ;;
    eval_final)      # The independent split is touched once, at the end, on the
                     # best policy. Running it between phases turns it into a
                     # validation set and there is then nothing left to report.
                     local best="grpo"
                     [ -d "$RUNS/grpo_main/adapter" ] || best="sft"
                     bash "$GPU_DIR/evaluate.sh" "$best" --split test; rc=$? ;;
    export)          bash "$GPU_DIR/export_models.sh" grpo; rc=$? ;;
    collect)         bash "$GPU_DIR/collect_results.sh"; rc=$? ;;
    *) die "no such step: $name" ;;
  esac
  if [ "$rc" = "0" ]; then
    state_set "$name" "done" ""
    info "[done] $name"
  else
    state_set "$name" "failed" "exit $rc"
    if [ "$critical" = "yes" ]; then
      info "[failed] $name (exit $rc). It is critical, so the pipeline stops here:"
      info "  carrying a broken adapter into an evaluation produces a number that means nothing."
      info "  Look at the newest log under $LOGS, fix it, then: gpu/run_pipeline.sh"
      exit "$rc"
    fi
    info "[failed] $name (exit $rc), not critical; continuing"
  fi
  return "$rc"
}

need_venv
say "Boussole training pipeline"
info "repository $ROOT"
info "runs       $RUNS"
info "state      $STATE"
[ "$DRY" = "1" ] && info "dry run: nothing will be executed"

started=0
for s in "${STEPS[@]}"; do
  IFS='|' read -r name what vram critical optional <<< "$s"
  [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && continue
  if [ -n "$FROM" ] && [ "$started" = "0" ]; then
    [ "$FROM" = "$name" ] && started=1 || continue
  fi
  [ "$SKIP_OPTIONAL" = "1" ] && [ "$optional" = "yes" ] && { info "[skip] $name (optional)"; continue; }
  run_step "$name" "$vram" "$critical" || true
done

say "Where things stand"
bash "$0" --list
echo
info "Results: $RUNS/eval/*.json"
info "Compare two systems:"
info "  $PY training/eval/evaluate.py --compare $RUNS/eval/base-hf.json $RUNS/eval/grpo.json"
