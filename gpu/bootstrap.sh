#!/usr/bin/env bash
# Builds an isolated environment and pins the model revision. Idempotent.
#
# It installs into a virtual environment under the repository and touches
# nothing system-wide: no sudo, no driver, no CUDA, no system package.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

CUDA_TAG="${CUDA_TAG:-cu124}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"

say "Virtual environment"
if [ -x "$PY" ]; then
  info "already at $VENV"
else
  "${PYTHON:-python3}" -m venv "$VENV" || die "could not create $VENV"
  info "created $VENV"
fi
"$PY" -m pip install --quiet --upgrade pip setuptools wheel || die "pip could not be upgraded"

say "PyTorch"
if "$PY" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
  info "already installed with CUDA: $("$PY" -c 'import torch;print(torch.__version__)')"
else
  info "installing torch for $CUDA_TAG (this is a large download)"
  "$PY" -m pip install --quiet torch --index-url "https://download.pytorch.org/whl/$CUDA_TAG" \
    || die "torch could not be installed for $CUDA_TAG"
fi

say "Training stack"
# accelerate 1.16 needs torch>=2.6; the bounds are here rather than discovered
# at the first run, where the error is a missing attribute on PartialState.
"$PY" -m pip install --quiet \
  "transformers>=4.46,<5" "peft>=0.13,<1" "trl>=0.12,<1" "datasets>=3,<5" \
  "accelerate>=1.0,<2" "bitsandbytes>=0.44" "sentencepiece" "safetensors" "pyyaml" \
  || die "the training stack could not be installed"
"$PY" -m pip freeze > "$ROOT/gpu/requirements.lock.txt"
info "versions frozen to gpu/requirements.lock.txt"

say "Model revision"
# A configuration that says "main" names different weights on different days.
# The commit is resolved once, written down, and used by every run after.
"$PY" - "$MODEL_ID" <<'PY' || die "the model revision could not be resolved"
import json, os, sys
from pathlib import Path
model_id = sys.argv[1]
# Not os.environ.get(..., "."): a missing ROOT wrote the lock relative to the
# current directory, where the next step could not find it. Failing loudly is
# the point.
lock = Path(os.environ["ROOT"]) / "gpu" / "models.lock.json"
try:
    from huggingface_hub import HfApi
    info = HfApi().model_info(model_id)
    rev, licence = info.sha, (info.cardData or {}).get("license", "unknown")
except Exception as e:
    print(f"  could not reach the hub: {type(e).__name__}: {e}", file=sys.stderr)
    print("  stage the weights by hand and write the revision into "
          f"{lock} yourself.", file=sys.stderr)
    sys.exit(1)
data = {}
if lock.is_file():
    data = json.loads(lock.read_text())
if data.get(model_id, {}).get("revision") == rev:
    print(f"  {model_id} already pinned at {rev[:12]}")
else:
    data[model_id] = {"revision": rev, "licence": licence, "resolved_by": "gpu/bootstrap.sh"}
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps(data, indent=2) + "\n")
    print(f"  {model_id} pinned at {rev[:12]} (licence {licence})")
PY

say "Weights"
# A failure here used to be invisible: the step printed a traceback and the
# script carried on, so the weights were fetched by the first training run
# instead -- during the run, counted against its time.
"$PY" - "$MODEL_ID" <<'PY' || say "  WARNING: the weight download step failed; the first training run will fetch them, and its timing will include that"
import json, os, sys
from pathlib import Path
model_id = sys.argv[1]
lock = json.loads((Path(os.environ["ROOT"]) / "gpu" / "models.lock.json").read_text())
rev = lock[model_id]["revision"]
try:
    from huggingface_hub import snapshot_download
    p = snapshot_download(model_id, revision=rev,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"  weights at {p}")
except Exception as e:
    print(f"  download failed: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(1)
PY
[ $? -eq 0 ] || info "the weights are not local yet; the first training run will fetch them"

say "Data"
if [ -s "$ROOT/training/datasets/core_train.jsonl" ]; then
  info "datasets already built"
else
  (cd "$ROOT" && "$PY" training/data/build.py) || die "the datasets could not be built"
fi
(cd "$ROOT" && "$PY" training/data/audit.py) || die "the dataset audit failed; do not train on this"
(cd "$ROOT" && "$PY" training/sft/prepare.py) || die "the supervised examples could not be prepared"

say "Self-checks"
(cd "$ROOT" && "$PY" training/rlvr/test_rewards.py) || die "the reward tests failed"
info "bootstrap complete"
