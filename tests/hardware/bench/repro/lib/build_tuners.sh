#!/usr/bin/env bash
# build_tuners.sh SOURCE WORK: our RCCL plugin for an MI210 deployment, twice, out of SOURCE, a folder coral/. WORK/tuners/coral.so holds two kernels of its own besides, for
# which hipcc of ROCm 7.1 has to lie in WORK/compilers, as build_kernels.py leaves it; Coral's server takes the bytes alone that its driver names (std/drivers/hip/src/tuner.rs),
# and those come from GCC 13.3.0 with binutils 2.42, as Ubuntu 24.04 has them. WORK/tuners/vllm.so is the plugin without these kernels, which vLLM loads with a table of its own.
set -euo pipefail
SOURCE=$(cd "${1:?the folder coral/ of the source}" && pwd) WORK=$(cd "${2:?the folder of build_coral.sh}" && pwd)
TUNER=$SOURCE/std/kernels/mi210/kernels/rccl/tuner
want=$(sed -n '/const SHA256/,/];/p' "$SOURCE/std/drivers/hip/src/tuner.rs" | grep -oE '0x[0-9a-f]{2}' | cut -c3- | tr -d '\n')
[[ $want =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSED: no sum of the plugin in std/drivers/hip/src/tuner.rs"; exit 1; }
right() { [ "$(sha256sum "$WORK/tuners/coral.so" 2> /dev/null | cut -c1-64)" = "$want" ]; }

mkdir -p "$WORK/tuners"
parts=$(mktemp -d "$WORK/tuners/parts.XXXXXX")
trap 'rm -rf -- "${parts:?}"' EXIT
if ! right; then
  rocm=$(ls -d "$WORK"/compilers/hipcc-7.1.*/opt/rocm-7.1.0 2> /dev/null | head -n 1) || true  # ls fails where there is none
  [ -n "$rocm" ] || { echo "REFUSED: no hipcc of ROCm 7.1 in $WORK/compilers: remove $WORK/objects and build the kernels again"; exit 1; }
  ROCM=$rocm bash "$TUNER/sum_two/objects.sh" "$parts/objects" > "$parts/log" 2>&1 && bash "$TUNER/build.sh" "$WORK/tuners/coral.so" "$parts/objects" >> "$parts/log" 2>&1 ||
    { tail -n 5 "$parts/log"; echo "REFUSED: Coral's tuner was not built"; exit 1; }
  right || { echo "REFUSED: Coral's tuner is not the one that its server takes; it was made by $(gcc --version | head -n 1), the server's by GCC 13.3.0 of Ubuntu 24.04"; exit 1; }
fi
gcc -O2 -shared -fPIC -o "$WORK/tuners/vllm.so" "$TUNER/coral_tuner.c"
echo "both tuners are there"
