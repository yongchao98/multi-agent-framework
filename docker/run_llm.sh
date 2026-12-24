#!/bin/bash
# The four frameworks on BoxNet1 with a free local language model in place of GPT-4.
#
#   mkdir -p models out && curl -fL -C - -o models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
#     https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf
#   docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --user "$(id -u):$(id -g)" \
#     -v "$PWD/models:/models:ro" -v "$PWD/out:/out" -e DEMO_OUT=/out \
#     osrr/yongchao98__multi-agent-framework:demo docker/run_llm.sh --trials 0,1,2 --minutes 50
#
# Arguments go to docker/run_frameworks.py. Use a new DEMO_OUT for each session.
# Without a GPU, llama.cpp uses the CPU.
set -euo pipefail
MODEL="/models/${MODEL_FILE:-qwen2.5-coder-7b-instruct-q4_k_m.gguf}"
[ -f "$MODEL" ] || { echo "Model not found: $MODEL (see the header of docker/run_llm.sh)"; exit 1; }
DEMO_OUT="${DEMO_OUT:-$(mktemp -d)}"
export DEMO_OUT
LOG="$DEMO_OUT/llama_server.log"
# 8192 tokens is the context of gpt-4-0613; the scripts set no answer limit, so the server does.
/opt/llama/llama-server -m "$MODEL" --host 127.0.0.1 --port 8081 -c 8192 -n 2048 -np 1 \
  -fa on -ctk q8_0 -ctv q8_0 -ngl "${GPU_LAYERS:-99}" --cache-ram 1024 >> "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
for _ in $(seq 300); do
  curl -fs http://127.0.0.1:8081/health > /dev/null && break
  kill -0 "$SERVER" || { tail -20 "$LOG"; exit 1; }
  sleep 1
done
echo "[demo] Stand-in model $(basename "$MODEL"), not GPT-4: these are not the paper's results."
python docker/run_frameworks.py --llm http://127.0.0.1:8081/v1 "$@"
