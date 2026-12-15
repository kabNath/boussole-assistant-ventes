#!/usr/bin/env bash
# GRPO on verifiable rewards, starting from the SFT adapter.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; take_lock
say "GRPO"
ADAPTER="$RUNS/sft_main/adapter"
[ -d "$ADAPTER" ] || { info "no SFT adapter at $ADAPTER; GRPO refines a policy, so run SFT first";
                       exit 1; }
# Generation dominates: policy + reference + G sequences of KV cache.
require_vram 14 "GRPO" || exit 1
cd "$ROOT"
LOG="$LOGS/grpo_$(date -u +%Y%m%dT%H%M%SZ).log"
"$PY" training/grpo/train_grpo.py --config training/configs/grpo_main.yaml --resume auto "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
info "log: $LOG"
exit "$rc"
