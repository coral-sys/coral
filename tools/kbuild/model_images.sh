#!/usr/bin/env bash
# Rebuild the model kernel image (std/kernels/h100/images/qwen36.cu) in the pinned nvcc image
# and check, or with --write rewrite, everything that pins them: one command.
#
# Usage, from anywhere in a checkout on a build host with Docker (a developer command; it never runs in PR CI):
#   coral/tools/kbuild/model_images.sh            # rebuild and compare: exit 1 on any difference
#   coral/tools/kbuild/model_images.sh --write    # refresh and rewrite after a kernel source edit
#   coral/tools/kbuild/model_images.sh --out DIR  # also keep the built images as DIR/<image>.cubin (what a package
#                                                 # gives the importer: `--kernels cuda=DIR/qwen36.cubin`)
#
# Steps, in order (each later step reads what the earlier one wrote):
#   1. --write: each image spec's `source_sha256` is refreshed to its source's SHA-256, and its `headers` to the
#      local headers the source reads (`#include "..."`, transitively) with theirs.
#   2. The kernel table of each image, its `kernel <symbol> <block> <shared>` lines, is read from the committed image
#      manifest, the table's one home (no program holds it). Add a kernel by adding its line there; the rebuild
#      refuses a line whose kernel the source does not define.
#   3. tools/kbuild/cuda_rebuild.py builds each image once in the pinned nvcc image and compares (or writes) its
#      image-form manifest byte for byte, each kernel line followed by that kernel's `param` lines (its extern "C"
#      signature in the source as `nvcc -E` preprocesses it in the same image; tools/kbuild/image_params.py).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
coral=$(cd "$here/../.." && pwd)
kernels=$coral/std/kernels/h100/images
images=(qwen36)
write=""
keep=""
while [ $# -gt 0 ]; do
  case "$1" in
    --write) write=--write; shift ;;
    --out) keep=$2; shift 2 ;;
    *) echo "model_images.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

die() { echo "model_images.sh: $*" >&2; exit 1; }
command -v docker > /dev/null || die "needs docker (the pinned nvcc image)"

if [ -n "$write" ]; then
  for m in "${images[@]}"; do
    python3 -I - "$here" "$kernels/specs/$m.json" "$kernels/$m.cu" <<'PY'
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from cuda_rebuild import local_headers
spec, src = sys.argv[2], Path(sys.argv[3])
d = json.load(open(spec))
want = dict(d, source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), headers=local_headers(src))
if not want['headers']:
    del want['headers']
if want != d:
    open(spec, 'w').write(json.dumps(want, indent=1) + '\n')
    print(f'{spec}: source_sha256 / headers refreshed')
PY
  done
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
args=()
for m in "${images[@]}"; do
  grep '^kernel ' "$kernels/manifests/$m.manifest" > "$work/$m.kernels" ||
    die "manifests/$m.manifest has no kernel lines (the image's kernel table)"
  args+=(--image-kernels "$m=$work/$m.kernels")
done

python3 -I "$here/cuda_rebuild.py" "$work/obj" --kernels "$kernels" "${args[@]}" $write
if [ -n "$keep" ]; then
  mkdir -p "$keep"
  cp "$work"/obj/*.cubin "$keep"/
  echo "images kept in $keep"
fi
