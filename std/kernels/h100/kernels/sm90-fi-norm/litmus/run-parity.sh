#!/usr/bin/env bash
# Runs fi_cute_norm_parity.py on the one GPU gpuq hands out, in the vLLM v0.34.0 image:
#   WHO=<name> CLASS=parity NGPU=1 gpuq.sh run bash run-parity.sh
# The log is this run's stdout; its sha256 is the record.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
K=$(dirname "$D")
C=$(mktemp -d)  # HOME for FlashInfer's and the DSL's caches, outside the tree
docker run --rm --init --label gpuq.job=$GPUQ_JOB --user $(id -u):$(id -g) --gpus "\"device=$GPUS\"" \
  -e HOME="$C" -v "$C:$C" -v "$K:$K" -w "$D" --entrypoint python3 vllm/vllm-openai:v0.34.0 \
  "$D/fi_cute_norm_parity.py" "$K" "$@"
rc=$?
rm -rf "$C"
echo "RC=$rc"
