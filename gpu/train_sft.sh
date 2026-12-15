#!/usr/bin/env bash
# Supervised fine-tuning. Pass a stage: pilot (default) or main.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; take_lock
STAGE="${1:-pilot}"; shift || true
case "$STAGE" in pilot|main) ;; *) die "stage must be pilot or main, not $STAGE" ;; esac
CFG="training/configs/sft_${STAGE}.yaml"
say "Supervised fine-tuning -- $STAGE"
require_vram 10 "SFT $STAGE" || exit 1
cd "$ROOT"
LOG="$LOGS/sft_${STAGE}_$(date -u +%Y%m%dT%H%M%SZ).log"
# --resume auto picks up the newest checkpoint, so an interrupted run costs
# the time since the last save and nothing else.
"$PY" training/sft/train_sft.py --config "$CFG" --resume auto "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
info "log: $LOG"
exit "$rc"
