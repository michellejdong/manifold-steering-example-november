#!/usr/bin/env bash
# One command for an Apple-silicon Mac: runs the full comparison natively on the Apple GPU (MPS),
# then rebuilds the results page and serves it locally.
#   ./run_mac.sh                                   # default models, sized for 18 GB of RAM
#   ./run_mac.sh Qwen/Qwen3-4B                      # or name any Hugging Face causal LM
# Weights are downloaded once into the Hugging Face cache (~3-8 GB per model).
set -uo pipefail
cd "$(dirname "$0")"
if [ "$#" -gt 0 ]; then MODELS=("$@"); else
  MODELS=("Qwen/Qwen3-1.7B" "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" "Qwen/Qwen3-4B"); fi
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt; }
mkdir -p results/llm
ARGS=("results/toy_s0.json::Toy transformer, seed 0 (block 4 of 6)")
for M in "${MODELS[@]}"; do
  TAG="$(echo "$M" | tr '/' '_')"
  echo "=== $M ==="
  PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m manifold_steering.run --backend hf --model "$M" \
      --tasks all --layer auto --out "results/llm/$TAG.json" || echo "!! $M did not finish"
  [ -f "results/llm/$TAG.json" ] && ARGS+=("results/llm/$TAG.json")
done
.venv/bin/python build_page.py notes.json "${ARGS[@]}" --sweep results/sweep_s0.json results/sweep_s1.json
echo "Results page: http://localhost:8777  (Ctrl-C to stop)"
( sleep 1; open "http://localhost:8777" ) &
cd page && ../.venv/bin/python -m http.server 8777
