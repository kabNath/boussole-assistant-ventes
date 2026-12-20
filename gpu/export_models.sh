#!/usr/bin/env bash
# Step 1 of the industrialisation runbook: merge a selected adapter into its
# base weights and write something servable.
#
# The merge is what makes the result usable outside this repository: Ollama,
# llama.cpp and vLLM take weights, not an adapter.
#
# Which base is NOT a choice this script makes. It used to read
# `next(iter(lock))` -- the first key of models.lock.json -- which was the
# 1.5B only by insertion order. Adding the 7B teacher put a second key behind
# it, and any reordering would have merged a 1.5B adapter into 7B weights. The
# adapter records what it was trained on, in `base_model_name_or_path`, and
# that is now the authority; the lock supplies the pinned revision and must
# agree with it, or this refuses.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
WHICH="${1:-sft}"
ADAPTER="${2:-}"
if [ -z "$ADAPTER" ]; then
  ADAPTER="$RUNS/${WHICH}_main/adapter"
  [ -d "$ADAPTER" ] || ADAPTER="$RUNS/${WHICH}/adapter"
fi
[ -d "$ADAPTER" ] || die "no adapter for '$WHICH' under $RUNS (tried ${WHICH}_main/adapter and ${WHICH}/adapter)"
[ -f "$ADAPTER/adapter_config.json" ] || die "$ADAPTER has no adapter_config.json, so its base model is unknown"
OUT="${BOUSSOLE_EXPORT:-$RUNS/export}/$WHICH"
if [ -f "$OUT/config.json" ] && [ -z "${BOUSSOLE_FORCE_EXPORT:-}" ]; then
  die "$OUT already holds an export. Remove it, or set BOUSSOLE_FORCE_EXPORT=1."
fi
say "Exporting $WHICH from $ADAPTER"
mkdir -p "$OUT"
cd "$ROOT"
"$PY" - "$ADAPTER" "$OUT" "$WHICH" <<'PY' || die "the merge failed"
import json, sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter, out, which = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cfg = json.loads((adapter / "adapter_config.json").read_text())
model_id = cfg.get("base_model_name_or_path")
if not model_id:
    raise SystemExit("the adapter does not record base_model_name_or_path")
rank = cfg.get("r")

lock_path = Path("gpu") / "models.lock.json"
lock = json.loads(lock_path.read_text())
if model_id not in lock:
    raise SystemExit(
        f"the adapter was trained on {model_id}, which {lock_path} does not pin.\n"
        f"  pinned: {', '.join(lock)}\n"
        f"  Add it to the lock with its revision rather than merging an unpinned base.")
rev = lock[model_id]["revision"]
print(f"  adapter rank {rank}, trained on {model_id}")
print(f"  base {model_id} @ {rev[:12]} (pinned)")

model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev,
                                             dtype=torch.float32, device_map="cpu")
peft_model = PeftModel.from_pretrained(model, adapter).eval()

# The merge must not change what the model computes. `merge_and_unload` folds
# BA into W; a mismatch means the export does not serve the adapter that was
# measured, and no downstream benchmark would reveal it -- it would quietly
# report a different model's numbers.
tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
probe = tok("SELECT region, SUM(sales) FROM sales GROUP BY region", return_tensors="pt")
with torch.no_grad():
    before = peft_model(**probe).logits.float()
merged = peft_model.merge_and_unload().eval()
with torch.no_grad():
    after = merged(**probe).logits.float()
delta = (before - after).abs().max().item()
scale = before.abs().max().item()
print(f"  merge check: largest logit change {delta:.3e} on a scale of {scale:.3e}")
# Verify the merge in FP32 before reducing precision.
if not torch.isfinite(before).all() or not torch.isfinite(after).all():
    raise SystemExit("Non-finite logits during FP32 merge")

if delta > max(1e-3, scale * 1e-4):
    raise SystemExit(f"FP32 merge verification failed: {delta:.6e}")

print("  FP32 merge verification: PASS")

merged = merged.to(dtype=torch.bfloat16)

with torch.no_grad():
    bf16_logits = merged(**probe).logits.float()

if not torch.isfinite(bf16_logits).all():
    raise SystemExit("Non-finite logits after BF16 conversion")

cast_delta = (after - bf16_logits).abs().max().item()
print(f"  BF16 conversion logit delta: {cast_delta:.6e}")

merged.save_pretrained(out, safe_serialization=True)
tok.save_pretrained(out)
(out / "EXPORT.json").write_text(json.dumps({
    "which": which,
    "adapter": str(adapter),
    "adapter_rank": rank,
    "base_model": model_id,
    "base_revision": rev,
    "merge_max_logit_delta": delta,
    "merge_check_dtype": "float32",
    "export_dtype": "bfloat16",
    "bf16_conversion_max_logit_delta": cast_delta,
    "note": ("Merged from the adapter named above. The base was read from the "
             "adapter's own adapter_config.json and checked against "
             "gpu/models.lock.json; it is not inferred from the lock's key order."),
}, indent=2) + "\n", encoding="utf-8")
print(f"  merged weights written to {out}")
PY

cat > "$OUT/Modelfile" <<EOF
FROM ./model-q4_k_m.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
SYSTEM """$(cd "$ROOT" && "$PY" -c 'import sys;sys.path.insert(0,"training/sft");import format;print(format.SYSTEM)')"""
EOF
info "Modelfile written to $OUT/Modelfile (it expects the GGUF from gpu/quantise_gguf.sh)"
info ""
info "Next: gpu/quantise_gguf.sh $WHICH"
