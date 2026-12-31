#!/usr/bin/env bash
# Regenerate probe/params.golden.json: build params_probe.cu with the nvcc image toolchains.json pins (the entries'
# flags and defines, from specs/fa3_fwd_hd192_vd128_bf16_causal.json), run it, and keep its JSON. Host code only: no
# GPU, no driver. Usage: probe/golden.sh [DOCKER]   (on a build host, never the orchestration host)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
kdir=$(dirname "$here")
h100=$(cd "$kdir/../.." && pwd)  # the headers that sets share stand in h100/vendor, behind links
docker=${1:-docker}
image=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["nvcc"]["image"])' "$kdir/toolchains.json")
flags=$(python3 -I -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["flags"]))' \
    "$kdir/specs/fa3_fwd_hd192_vd128_bf16_causal.json")
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
"$docker" run --rm --network none -u "$(id -u):$(id -g)" -v "$h100:/h:ro" -w /h/kernels/sm90-fa3 -v "$out:/o" --entrypoint /bin/sh "$image" \
    -c "nvcc -arch=sm_90a $flags -Iinclude -Isrc/flash-attention/hopper -Isrc/cutlass/include \
        -o /o/probe probe/params_probe.cu && /o/probe > /o/golden.json"
# One line per (call, top-level key): the file stays short and a regenerated value shows as a one-line diff.
python3 -I -c 'import json,sys
d = json.load(open(sys.argv[1]))
ent = lambda e: "{\n" + ",\n".join(json.dumps(k) + ": " + json.dumps(v, separators=(",", ":")) for k, v in e.items()) + "\n}"
open(sys.argv[2], "w").write("[\n" + ",\n".join(ent(e) for e in d) + "\n]\n")' \
    "$out/golden.json" "$here/params.golden.json"
echo "wrote $here/params.golden.json"
