#!/usr/bin/env bash
# Step 2 of the industrialisation runbook: convert an exported model to GGUF
# and register it with Ollama so it can be evaluated like any other system.
#
# Split out of export_models.sh, which used to do both and wrote a Modelfile
# pointing at `model-q4_k_m.gguf` whether or not it had produced one -- so a
# machine without llama.cpp got an export that looked complete and failed at
# `ollama create`.
#
# This produces the artefacts. It does not measure them: the comparison is a
# normal evaluation run, and step 2 of the runbook gives those commands.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
WHICH="${1:-sft}"
OUT="${BOUSSOLE_EXPORT:-$RUNS/export}/$WHICH"
[ -f "$OUT/config.json" ] || die "no export at $OUT. Run gpu/export_models.sh $WHICH first."

: "${LLAMA_CPP:?set LLAMA_CPP to a llama.cpp checkout, e.g. export LLAMA_CPP=\$HOME/src/llama.cpp}"
[ -f "$LLAMA_CPP/convert_hf_to_gguf.py" ] || die "no convert_hf_to_gguf.py under $LLAMA_CPP"
command -v llama-quantize >/dev/null 2>&1 || die "llama-quantize is not on PATH. Build llama.cpp, or add its build/bin to PATH."

say "Converting $WHICH to GGUF"
F16="$OUT/model-f16.gguf"
if [ -f "$F16" ]; then
  info "f16 GGUF already present, keeping it"
else
  "$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$OUT" --outfile "$F16" --outtype f16 \
    || die "the f16 conversion failed"
fi

# Three precisions, so the comparison has a curve rather than one point.
# q8_0 is near-lossless and is the control: if it loses accuracy, the
# conversion is wrong, not the quantisation.
for Q in q8_0 q5_k_m q4_k_m; do
  TARGET="$OUT/model-$Q.gguf"
  if [ -f "$TARGET" ]; then info "$Q already present"; continue; fi
  info "quantising to $Q"
  llama-quantize "$F16" "$TARGET" "${Q^^}" >/dev/null 2>&1 || die "llama-quantize failed for $Q"
  info "  $(du -h "$TARGET" | cut -f1)  $TARGET"
done

# One Modelfile per precision, so `ollama create` cannot silently pick up a
# different file than the tag claims.
for Q in q8_0 q5_k_m q4_k_m; do
  cat > "$OUT/Modelfile.$Q" <<EOF
FROM ./model-$Q.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
SYSTEM """$(cd "$ROOT" && "$PY" -c 'import sys;sys.path.insert(0,"training/sft");import format;print(format.SYSTEM)')"""
EOF
done
info "Modelfiles written: $OUT/Modelfile.{q8_0,q5_k_m,q4_k_m}"

if command -v ollama >/dev/null 2>&1; then
  for Q in q8_0 q5_k_m q4_k_m; do
    ollama create "boussole-$WHICH-$Q" -f "$OUT/Modelfile.$Q" >/dev/null 2>&1 \
      && info "registered boussole-$WHICH-$Q" \
      || info "ollama create failed for $Q (is the daemon running?)"
  done
else
  info "ollama is not installed, so nothing was registered. The GGUF files are there."
fi

cat <<EOF

  Measure them. Each run RECORDS its precision, so the reports are comparable:

    python training/eval/evaluate.py --system baseline-ollama \\
      --ollama-model boussole-$WHICH-q4_k_m --quantisation q4_k_m --split val
    python training/eval/evaluate.py --system baseline-ollama \\
      --ollama-model boussole-$WHICH-q5_k_m --quantisation q5_k_m --split val
    python training/eval/evaluate.py --system baseline-ollama \\
      --ollama-model boussole-$WHICH-q8_0  --quantisation q8_0  --split val

  Then compare each against the NF4 figure already measured:

    python training/eval/evaluate.py --compare runs/eval/$WHICH-main.json \\
      runs/eval/ollama-boussole-$WHICH-q4_k_m.json

  A quantisation that loses more than the paired interval can resolve has not
  been shown to lose anything. Read the interval, not the point.
EOF
