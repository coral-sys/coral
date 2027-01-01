#!/usr/bin/env bash
# Scenario 10 (draft-model speculative decoding) against vLLM: start vLLM serving TARGET alone (k = 0) or with DRAFT
# proposing K tokens (PAIR llama31: configs llama31-8b-h100-*; PAIR gemma3: gemma3-27b-h100-*), run run_scenario.sh greedy and with seeded sampling (temperature 0.7), and record vLLM's
# speculative-decoding counters around each run, so the acceptance rate sits next to the throughput.
#
#   draft_model/run_vllm.sh K OUTDIR
#   e.g. VLLM_PY=<venv>/bin/python TARGET=<dir>/Llama-3.1-8B-Instruct DRAFT=<dir>/Llama-3.2-1B-Instruct \
#        draft_model/run_vllm.sh 4 out/s10
#
# Environment: VLLM_PY (python with vLLM), TARGET and DRAFT (model directories), PAIR (llama31, the default, or
# gemma3), PORT (default 8001), and TRACE (a natural-text trace from natural_trace.py in place of the synthetic
# workload; the headline runs use one). Run it on one
# GPU (for example under the host's GPU lock); it stops the server it started.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,12p' "$0"; exit 2; }
k=$1 out=$2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python3 "$here/bench_openai.py" preflight >/dev/null || exit 2  # siblings staged, before any server boots
port=${PORT:-8001}
mkdir -p "$out"
case ${PAIR:-llama31} in
  llama31) base=llama31-8b-h100 draft=draft1b name=Llama-3.1-8B-Instruct ;;
  gemma3) base=gemma3-27b-h100 draft=draft4b name=gemma-3-27b-it ;;
  *) echo "PAIR is llama31 or gemma3"; exit 2 ;;
esac
cfg=$base-k0
spec=()
if [ "$k" -gt 0 ]; then
  cfg=$base-$draft-k$k
  spec=(--speculative-config "{\"method\": \"draft_model\", \"model\": \"$DRAFT\", \"num_speculative_tokens\": $k}")
fi
# Without --host vLLM listens on every address of the machine; this line sets no API key.
HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 setsid "$VLLM_PY" -m vllm.entrypoints.openai.api_server --model "$TARGET" \
  --served-model-name "$name" --host 127.0.0.1 --port "$port" --max-model-len 4096 --max-num-seqs 32 \
  --gpu-memory-utilization 0.85 "${spec[@]}" > "$out/vllm-$cfg.log" 2>&1 &
pid=$!
trap 'kill -INT -$pid 2>/dev/null; wait $pid 2>/dev/null || true' EXIT
for _ in $(seq 1 900); do
  curl -sf "http://127.0.0.1:$port/health" > /dev/null 2>&1 && break
  kill -0 $pid 2> /dev/null || { tail -30 "$out/vllm-$cfg.log"; exit 1; }
  sleep 1
done
counters() { curl -s "http://127.0.0.1:$port/metrics" | grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total' || true; }
for mode in greedy sampled; do
  extra=()
  [ $mode = sampled ] && extra=(EXTRA_JSON='{"temperature": 0.7, "seed": 1}')
  counters > "$out/spec-$cfg-$mode.before"
  env "${extra[@]}" bash "$here/run_scenario.sh" s10-draft-model "$cfg" "vllm-$mode" "http://127.0.0.1:$port" "$out/$mode"
  counters > "$out/spec-$cfg-$mode.after"
done
