#!/usr/bin/env bash
# build_coral.sh DEPLOYMENT WORK: builds Coral as it stands in this checkout, at HEAD: the server, the kernel objects that the deployment's served plans launch, and the
# libraries of ours or of NVIDIA's that the server opens. Writes WORK/coral.env, which names them to a run: `. WORK/coral.env`. What is there and right is not built again.
#
# The server goes through the checkout's own node-build.sh: a compiler wrapper that refuses every test switch, a check of the release tree, and a record beside the binary,
# with the commit, without which no run starts it. No GPU is used. Needs git, rustup, a C++ compiler and python3.12 with venv.
set -euo pipefail
LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$LIB/../../../../.." && pwd) # the folder coral/ of this checkout
D=${1:?which deployment?} WORK=${2:?a folder to build in}
PLATFORM=$(python3 -I "$LIB/sums.py" get "$LIB/../deployments/$D.json" gpu.platform)
C=$(git -C "$ROOT" rev-parse HEAD) || { echo "REFUSED: $ROOT is no git checkout, and the build tools hold the sources against git"; exit 1; }
[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no -- .)" ] || { echo "REFUSED: changed files that HEAD does not have; what is built has to have a name, so commit them:"; git -C "$ROOT" status --short --untracked-files=no -- . | head; exit 1; }
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
TOP=$(git -C "$ROOT" rev-parse --show-toplevel)
IN=$(git -C "$ROOT" rev-parse --show-prefix) # where coral/ lies in the repository: `coral/`, or nothing if it is all of it
NODE=$WORK/node
SERVER=$NODE/coral/$C/bin/coral-server-${C:0:12}

if ! bash "$ROOT/tools/served_build_guard.sh" binary "$SERVER" "$C" 2> /dev/null; then
  # node-build.sh unpacks a stage: the commit, its source, the benchmarks, the kernel objects and a list of sums. The server is built without the objects.
  stage=$(mktemp -d "$WORK/stage.XXXXXX")
  trap 'rm -rf -- "${stage:?}"' EXIT
  mkdir -p "$stage/stage/code" "$NODE/up"
  echo "$C" > "$stage/stage/C"
  git -C "$TOP" archive --format=tar --prefix=coral/ "$C:$IN" | gzip -n > "$stage/stage/src.tar.gz"
  git -C "$TOP" archive --format=tar --prefix=bench/ "$C:${IN}tests/hardware/bench" | tar -x -C "$stage/stage"
  (cd "$stage/stage" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
  tar -cf "$stage/stage.tar" -C "$stage" stage
  LEASE_ROOT=$NODE bash "$ROOT/tools/hardware/lease-kit/node-build.sh" "$stage/stage.tar" --jobs "${JOBS:-$(nproc)}" || { echo "REFUSED: the server was not built; the logs are in $NODE/coral/$C/logs"; exit 1; }
fi
bash "$ROOT/tools/served_build_guard.sh" binary "$SERVER" "$C"

# The kernels, from a clone at HEAD: their build tools hold the sources against git, and nothing is written into the checkout.
[ -d "$WORK/source" ] || git clone --quiet --shared --no-checkout "$TOP" "$WORK/source"
git -C "$WORK/source" checkout --quiet --force --detach "$C"
SOURCE=$WORK/source/${IN%/}
SOURCE=${SOURCE%/}
OBJECTS=$WORK/objects/$D LIST=$WORK/objects/$D.$C.txt
mkdir -p "$OBJECTS"
[ -s "$LIST" ] || bash "$LIB/served_objects.sh" "$D" "$SOURCE" "$WORK/plans" "$LIST"
python3 "$LIB/build_kernels.py" "$PLATFORM" "$SOURCE" "$LIST" "$WORK/compilers" "$OBJECTS"
{ echo "export CORAL=$SERVER"; echo "export CORAL_OBJECTS=$OBJECTS"; } > "$WORK/coral.env"
if [ "$PLATFORM" = rocm ]; then
  echo "export CORAL_KERNELS=$SOURCE/std/kernels/mi210/kernels" >> "$WORK/coral.env"
  bash "$LIB/build_tuners.sh" "$SOURCE" "$WORK"
  { echo "export CORAL_RCCL_TUNER=$WORK/tuners/coral.so"; echo "export VLLM_RCCL_TUNER=$WORK/tuners/vllm.so"; } >> "$WORK/coral.env"
else
  echo "export CORAL_KERNELS=$SOURCE/std/kernels/h100" >> "$WORK/coral.env"
  python3 "$LIB/build_h100_files.py" "$D" "$SOURCE" "$WORK" >> "$WORK/coral.env"
fi
echo "BUILT, commit $C: . $WORK/coral.env"
