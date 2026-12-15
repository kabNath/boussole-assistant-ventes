#!/usr/bin/env bash
# Ten training steps on the GPU. Minutes. Proves the pipeline runs end to end
# and nothing about quality -- never report it as a result.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv; take_lock
say "GPU smoke test"
require_vram 6 "the smoke test" || exit 1
cd "$ROOT"
set -x
"$PY" training/sft/train_sft.py --config training/configs/sft_smoke.yaml "$@" 2>&1 \
  | tee "$LOGS/smoke_$(date -u +%Y%m%dT%H%M%SZ).log"
