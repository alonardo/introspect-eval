#!/usr/bin/env bash
# One-shot bootstrap: run the gemma-2-2b-it feature-hunt on a fresh RunPod pod (any GPU >=16 GB, any region).
# The 2b model + SAE download fresh (~5 GB), so this does NOT need the region-locked EU-CZ-1 volume.
#
# Usage on the pod terminal:
#   export HF_TOKEN=hf_...            # your HuggingFace token (gemma is gated)
#   bash run_2b_hunt.sh              # after uploading the introspect-eval/ folder, OR see the git line below
set -e

# 1. deps (pip wipes on each pod migration; ~3 min)
pip -q install "sae-lens>=5.0.0" "transformer-lens>=2.0.0" 2>&1 | tail -1

# 2. HF auth (gemma is gated — token must be set)
python - <<'PY'
import os; assert os.environ.get("HF_TOKEN"), "set HF_TOKEN first (gemma is gated)"
from huggingface_hub import login; login(os.environ["HF_TOKEN"])
print("HF login OK")
PY

# 3. run the hunt  (expects to be run from the dir that CONTAINS the introspect_eval/ package)
cd "$(dirname "$0")"
python -m introspect_eval featurehunt --model gemma-2-2b-it --topk 8 2>&1 | tee gemma-2-2b-it_hunt.txt

echo
echo "=> paste the SUGGESTED feature ids into introspect_eval/registry.py (features), then:"
echo "   python -m introspect_eval calibrate --model gemma-2-2b-it   # confirm by steering, set coeffs"
