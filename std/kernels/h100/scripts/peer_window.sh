#!/bin/bash
# Build and run peer_window_litmus.cu on two H100s with peer access, in the pinned CUDA image. It checks that
# NCCL's collectives and a copy between the two write inside their windows alone. The queue of GPU jobs, gpuq,
# sets GPUS (two ids) and GPUQ_JOB (the container's label):
#   NCCL=<the pinned libnccl.so.2> GPUS=<two ids> GPUQ_JOB=<name> peer_window.sh
#
# Prebuilt mode, for hosts where a docker container would run outside the job's GPU allocation (a Slurm node):
#   peer_window.sh build <out>     compile the litmus with nvcc in the same pinned image on any docker host, no GPU
#                                  (writes <out> and <out>.source, the sha256 of the .cu it was built from)
#   PEERWIN_BIN=<out> NCCL=<pin> srun ... peer_window.sh
#                                  run that binary directly on the allocated GPUs, same arguments and output; refuses
#                                  (exit 2) if <out>.source is not the sha256 of the peer_window_litmus.cu beside it
# PEERWIN_DOCKER=0 without PEERWIN_BIN refuses (exit 2): there is no unpinned host nvcc path.
#
# Refuses (exit 2, nothing run) unless NCCL's sha256 is the pin of the H100 NCCL manifests (their `code-sha256` line,
# std/kernels/h100/kernels/nccl/manifests/). Exits with the litmus's status: 0 only when every arm passes and both
# controls are caught.
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
image=nvidia/cuda@sha256:eaded8d05ec577d25b882256d99da4270caf4787ec5c79408b0c1286c1efc0f1
nvcc_to() { echo "nvcc -O2 -arch=sm_90a -o $1 peer_window_litmus.cu -ldl"; }  # run in the image, cwd /w
src_sha=$(sha256sum "$dir/peer_window_litmus.cu" | cut -d' ' -f1)

if [ "${1:-}" = build ]; then
  out=${2:?usage: peer_window.sh build <out>}
  out_dir=$(mkdir -p "$(dirname "$out")" && cd "$(dirname "$out")" && pwd)
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$dir":/w:ro -v "$out_dir":/out -w /w "$image" \
    sh -c "$(nvcc_to "/out/$(basename "$out")")"
  echo "$src_sha" > "$out_dir/$(basename "$out").source"
  echo "built $out_dir/$(basename "$out") from peer_window_litmus.cu sha256 $src_sha in $image"
  exit 0
elif [ $# -gt 0 ]; then
  echo "usage: peer_window.sh [build <out>]   (run mode takes no arguments)" >&2
  exit 2
fi

: "${NCCL:?set NCCL to the pinned libnccl.so.2}"
bin=${PEERWIN_BIN:-}
if [ -z "$bin" ]; then
  if [ "${PEERWIN_DOCKER:-1}" = 0 ]; then
    echo "FAIL PEERWIN_DOCKER=0 needs PEERWIN_BIN=<binary from peer_window.sh build>"
    exit 2
  fi
  : "${GPUS:?run under gpuq (GPUS)}" "${GPUQ_JOB:?run under gpuq (GPUQ_JOB)}"
elif [ ! -x "$bin" ]; then
  echo "FAIL PEERWIN_BIN=$bin is not an executable file"
  exit 2
elif [ "$(cat "$bin.source" 2> /dev/null)" != "$src_sha" ]; then
  echo "FAIL $bin was not built from today's peer_window_litmus.cu (sha256 $src_sha); rerun peer_window.sh build"
  exit 2
fi
want=$(sed -n 's/^code-sha256 //p' "$dir/../kernels/nccl/manifests/nccl_all_reduce_sum_h2048_bf16.manifest")
got=$(sha256sum "$NCCL" | cut -d' ' -f1)
if [ "$got" != "$want" ]; then
  echo "FAIL $NCCL has sha256 $got, the pinned NCCL is $want"
  exit 2
fi
echo "witness: result libnccl.so.2 sha256 $got (the pinned NCCL)"
if [ -n "$bin" ]; then
  echo "witness: result prebuilt litmus sha256 $(sha256sum "$bin" | cut -d' ' -f1) from peer_window_litmus.cu sha256 $src_sha"
  exec "$bin" "$(cd "$(dirname "$NCCL")" && pwd)/$(basename "$NCCL")"
fi
nccl_dir=$(cd "$(dirname "$NCCL")" && pwd)
docker run --rm --gpus "\"device=$GPUS\"" --shm-size 1g --label gpuq.job="$GPUQ_JOB" --user "$(id -u):$(id -g)" \
  -v "$dir":/w:ro -v "$nccl_dir":/nccl:ro -w /w "$image" \
  sh -c "$(nvcc_to /tmp/peer_window_litmus) && /tmp/peer_window_litmus /nccl/$(basename "$NCCL")"
