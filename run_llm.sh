#!/usr/bin/env bash
# Run the manifold-steering comparison on an open-weight LLM.
#   ./run_llm.sh Qwen/Qwen2.5-1.5B-Instruct            # all concepts, layer chosen by scan
#   ./run_llm.sh mistralai/Mistral-7B-Instruct-v0.3 weekdays,months,hours
# Uses CUDA or Apple MPS when available, otherwise CPU.  Results land in results/<model>.json;
# rebuild the page data with:  python build_page.py notes.json results/*.json
set -euo pipefail
MODEL="${1:?model name}"; TASKS="${2:-all}"
TAG="$(echo "$MODEL" | tr '/' '_')"
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }
mkdir -p results
.venv/bin/python -m manifold_steering.run --backend hf --model "$MODEL" --tasks "$TASKS" \
    --layer auto --out "results/$TAG.json" "${@:3}"
