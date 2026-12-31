#!/usr/bin/env bash
# Build coral_tuner.so, the pinned bytes, in the CI image (ci/in-image.sh: the toolchain is the image's, so the build
# reproduces): `ci/in-image.sh bash coral/std/kernels/h100/kernels/nccl/tuner/build.sh <out.so>`. Prints the
# toolchain and the SHA-256 that cuda-ffi pins (`NcclTuner`).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh <out.so>}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$here/coral_tuner.c" "$tmp/coral_tuner.c"
(cd "$tmp" && gcc -O2 -shared -fPIC -Wl,--build-id=none -o coral_tuner.so coral_tuner.c)
cp "$tmp/coral_tuner.so" "$out"
# The toolchain, first lines only (`|| true`: head closing the pipe is not a failure).
{ gcc --version | head -1; } || true
{ ld --version | head -1; } || true
{ ldd --version 2>&1 | head -1; } || true
sha256sum "$out"
