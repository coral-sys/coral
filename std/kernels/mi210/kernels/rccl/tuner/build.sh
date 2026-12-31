#!/usr/bin/env bash
# Build coral_tuner.so, the pinned bytes, in the CI image (ci/in-image.sh: the toolchain is the image's, so the build reproduces):
#   sum_two/objects.sh <objects>; ci/in-image.sh bash coral/std/kernels/mi210/kernels/rccl/tuner/build.sh <out.so> <objects>
# <objects> holds the two kernels of our own sums (sum_two), which stand in the file; other bytes are refused. Prints the toolchain and the SHA-256 that the driver pins (`RcclTuner`, std/drivers/hip/src/tuner.rs).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh <out.so> <objects>} objects=${2:?usage: build.sh <out.so> <objects>}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$here/coral_tuner.c" "$here/sum_two/sum_two.c" "$here/sum_two/object.S" "$tmp/"
cp "$objects/car_1stage_bf16_w2.hsaco" "$objects/copy16.hsaco" "$tmp/"
(cd "$tmp" && sha256sum --quiet -c "$here/sum_two/objects.sha256")
(cd "$tmp" && gcc -O2 -Wall -Wextra -Werror -shared -fPIC -Wl,--build-id=none -Wl,-z,nodelete -Wa,-I. -o coral_tuner.so coral_tuner.c sum_two.c object.S -ldl -lpthread)
cp "$tmp/coral_tuner.so" "$out"
# The toolchain, first lines only (`|| true`: head closing the pipe is not a failure).
{ gcc --version | head -1; } || true
{ ld --version | head -1; } || true
{ ldd --version 2>&1 | head -1; } || true
{ readelf -W --version-info "$out" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1; } || true
sha256sum "$out"
