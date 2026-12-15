#!/usr/bin/env bash
# Merges an adapter into the base weights and writes something servable.
#
# The merge is what makes the result usable outside this repository: Ollama
# and most servers take weights, not an adapter. GGUF conversion is attempted
# only when llama.cpp is present, and its absence is reported rather than
# worked around.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
WHICH="${1:-grpo}"
ADAPTER="$RUNS/${WHICH}_main/adapter"
[ -d "$ADAPTER" ] || ADAPTER="$RUNS/${WHICH}/adapter"
[ -d "$ADAPTER" ] || die "no adapter for '$WHICH' under $RUNS"
OUT="$RUNS/export/$WHICH"
say "Exporting $WHICH from $ADAPTER"
mkdir -p "$OUT"
cd "$ROOT"
"$PY" - "$ADAPTER" "$OUT" <<'PY' || die "the merge failed"
import json, sys
from pathlib import Path
adapter, out = Path(sys.argv[1]), Path(sys.argv[2])
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
lock = json.loads((Path("gpu") / "models.lock.json").read_text())
model_id = next(iter(lock))
rev = lock[model_id]["revision"]
print(f"  base {model_id} @ {rev[:12]}")
model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.bfloat16,
                                             device_map="cpu")
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(model_id, revision=rev).save_pretrained(out)
print(f"  merged weights written to {out}")
PY
if command -v llama-quantize >/dev/null 2>&1 && [ -n "${LLAMA_CPP:-}" ]; then
  info "converting to GGUF with ${LLAMA_CPP}"
  "$PY" "$LLAMA_CPP/convert_hf_to_gguf.py" "$OUT" --outfile "$OUT/model-f16.gguf" --outtype f16 \
    && llama-quantize "$OUT/model-f16.gguf" "$OUT/model-q4_k_m.gguf" Q4_K_M \
    && info "GGUF at $OUT/model-q4_k_m.gguf"
else
  info "llama.cpp was not found, so no GGUF was produced."
  info "To serve this in Ollama, convert it on a machine that has llama.cpp:"
  info "  python convert_hf_to_gguf.py $OUT --outfile model-f16.gguf --outtype f16"
  info "  llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M"
  info "  ollama create boussole-$WHICH -f Modelfile"
fi
cat > "$OUT/Modelfile" <<EOF
FROM ./model-q4_k_m.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
SYSTEM """$(cd "$ROOT" && "$PY" -c 'import sys;sys.path.insert(0,"training/sft");import format;print(format.SYSTEM)')"""
EOF
info "Modelfile written to $OUT/Modelfile"
