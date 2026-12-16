#!/usr/bin/env bash
# Evaluates one system on one split, with the same harness for all of them.
#   gpu/evaluate.sh base
#   gpu/evaluate.sh sft --split test
#   gpu/evaluate.sh baseline-ollama
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
SYSTEM="${1:-base}"; shift || true
cd "$ROOT"
case "$SYSTEM" in
  base)            ARGS=(--system base-hf) ;;
  sft)             ARGS=(--system sft --adapter "$RUNS/sft_main/adapter") ;;
  grpo)            ARGS=(--system grpo --adapter "$RUNS/grpo_main/adapter") ;;
  baseline-ollama) ARGS=(--system baseline-ollama) ;;
  oracle|degenerate) ARGS=(--system "$SYSTEM") ;;
  agentic)         # A different script, not a different flag. `--system agentic`
                   # fell through to the single-shot evaluator: one prompt, one
                   # generation, no tools, no steps, and without even passing the
                   # adapter. Whatever that produced was not a measurement of an
                   # agent.
                   say "Evaluating the agentic policy over trajectories"
                   LOG="$LOGS/eval_agentic_$(date -u +%Y%m%dT%H%M%SZ).log"
                   AG=(--adapter "$RUNS/agentic_main/final/adapter")
                   [ -d "$RUNS/agentic_main/final/adapter" ] || AG=(--baselines-only)
                   (cd "$ROOT" && "$PY" training/eval/evaluate_agentic.py \
                      "${AG[@]}" --check "$@") 2>&1 | tee "$LOG"
                   exit "${PIPESTATUS[0]}" ;;
  *)               ARGS=(--system "$SYSTEM") ;;
esac
say "Evaluating $SYSTEM"
LOG="$LOGS/eval_${SYSTEM}_$(date -u +%Y%m%dT%H%M%SZ).log"
"$PY" training/eval/evaluate.py "${ARGS[@]}" "$@" 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
