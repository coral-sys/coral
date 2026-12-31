#!/bin/bash
# build.sh OUT: the card program, with docker for the pinned CUDA image, without a network. No card.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1"; out=$(cd "$1" && pwd)
docker run --rm --network none --user "$(id -u):$(id -g)" --entrypoint nvcc -v "$here":/w:ro -v "$out":/o -w /w nvidia/cuda@sha256:eaded8d05ec577d25b882256d99da4270caf4787ec5c79408b0c1286c1efc0f1 \
  -O3 -std=c++20 -gencode arch=compute_90a,code=sm_90a -o /o/alike alike.cu -lcuda -lpthread
cp "$here"/{alike.cu,card.sh} "$out/"
