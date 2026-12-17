#!/usr/bin/env bash
# Step 8 of the industrialisation runbook: publish the selected adapters to
# the Hugging Face Hub.
#
# This script DRY-RUNS by default and publishes nothing. Publishing weights is
# public and effectively irreversible -- a deleted repo stays in other
# people's caches and in any fork -- so it takes `--confirm` and your own
# `hf auth login`. It is deliberately not part of run_pipeline.sh.
#
# It publishes ADAPTERS, not merged weights. An adapter is ~140 MB against a
# 3 GB merge, it names the base model and revision it belongs to, and it
# cannot be mistaken for a redistribution of Qwen's weights. The merged
# export stays local, for serving.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv

CONFIRM=0
REPO_USER="${HF_USER:-}"
for a in "$@"; do
  case "$a" in
    --confirm) CONFIRM=1 ;;
    --user=*)  REPO_USER="${a#--user=}" ;;
    *) die "unknown argument: $a" ;;
  esac
done
[ -n "$REPO_USER" ] || die "set HF_USER or pass --user=<your-hf-username>"

# What goes up, and under what name.
ADAPTERS=("sft_main:boussole-sql-1.5b-qlora" "agentic_sft_main:boussole-agentic-1.5b-qlora")

say "Publishing to Hugging Face as $REPO_USER"
[ "$CONFIRM" = 1 ] || info "DRY RUN -- nothing will be uploaded. Add --confirm to publish."

for pair in "${ADAPTERS[@]}"; do
  LOCAL="${pair%%:*}"; NAME="${pair##*:}"
  SRC="$RUNS/$LOCAL/adapter"
  info ""
  info "$LOCAL -> $REPO_USER/$NAME"
  [ -d "$SRC" ] || { info "  SKIP: no adapter at $SRC"; continue; }

  # Refuse to publish anything that is not an adapter. A directory holding
  # full weights here would mean redistributing the base model.
  if ls "$SRC"/model*.safetensors >/dev/null 2>&1; then
    die "$SRC holds full model weights, not just an adapter. Refusing: that would redistribute the base model."
  fi
  SIZE=$(du -sm "$SRC" | cut -f1)
  info "  $(ls "$SRC" | tr '\n' ' ')"
  info "  ${SIZE} MB"
  [ "$SIZE" -lt 600 ] || die "  $SIZE MB is larger than an adapter should be. Check what is in $SRC."

  # The model card is written from the measured reports, not by hand, so it
  # cannot drift from them.
  "$PY" "$ROOT/tools/make_model_card.py" --adapter "$SRC" --name "$NAME" \
      --out "$SRC/README.md" || die "the model card could not be written"
  info "  model card written to $SRC/README.md"

  if [ "$CONFIRM" = 1 ]; then
    command -v hf >/dev/null 2>&1 || die "the hf CLI is not installed: pip install -U huggingface_hub"
    hf auth whoami >/dev/null 2>&1 || die "not signed in. Run: hf auth login"
    hf upload "$REPO_USER/$NAME" "$SRC" . --repo-type model \
      || die "the upload failed"
    info "  published: https://huggingface.co/$REPO_USER/$NAME"
  fi
done

cat <<EOF

  Before --confirm, check three things:
    1. tools/privacy_check.py --all reports nothing.
    2. The model card's figures match runs/eval/. make_model_card.py reads
       them, so a mismatch means a stale report, not a typo.
    3. The test-split evaluation (step 7) has been run. Publishing a model
       whose only figures come from the split used to select it overstates it.
EOF
