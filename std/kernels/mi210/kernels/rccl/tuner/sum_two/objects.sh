#!/usr/bin/env bash
# objects.sh OUT: the two kernels of a sum of two cards from their sources, with hipcc of ROCm 7.1.0 (ROCM, else /opt/rocm-7.1.0), and their bytes against objects.sha256. No card. The source of the first is vLLM's, unedited; main's
# manifest car_1stage_bf16_w2 names an object of ROCm 6.4.1 from the same source, which is not this one: what was measured on cards is this.
set -euo pipefail
out=$(mkdir -p "${1:?usage: objects.sh OUT}" && cd "$1" && pwd); here=$(cd "$(dirname "$0")" && pwd); rocm=${ROCM:-/opt/rocm-7.1.0}
unset LD_LIBRARY_PATH LD_PRELOAD; export ROCM_PATH=$rocm PATH=$rocm/bin:$PATH
[ "$(hipcc --version | sed -n 's/^HIP version: //p')" = 7.1.25424-4179531dcd ] || { echo "another hipcc than 7.1.25424-4179531dcd" >&2; exit 2; }
make() { (cd "$(dirname "$1")" && hipcc --genco --offload-arch=gfx90a --no-gpu-bundle-output -O3 -cuid="$2" "$(basename "$1")" -o "$out/$3.hsaco"); }
make "$here/../../../gfx90a/src/car_1stage.hip" car_1stage_bf16_w2 car_1stage_bf16_w2
make "$here/copy16.hip" coral_sum_copy copy16
cd "$out" && sha256sum -c "$here/objects.sha256"
