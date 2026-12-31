#!/usr/bin/env bash
# On the orchestration host (no GPU): pack, deterministically, what a lease node needs for one commit C. Same inputs
# give byte-identical tars (sorted names, fixed mtime and owner), so a re-stage can be compared by digest.
#   bash stage-kit.sh --commit C --out DIR [--repo DIR] [--target cuda:sm_90] [--kit-only]
#                     --objects POOL [--objects POOL...] [--served FILE]
# Writes into DIR:
#   lease-kit-<C12>.tar  lease-kit/: this kit at C plus pins/ derived at C (the toolchain, the pinned library
#                        digests, the model lists). Enough for bootstrap-node.sh; --kit-only stops here.
#   stage-<C12>.tar      stage/: C, src.tar.gz (coral/ at C), bench/ (the whole tests/hardware/bench at C),
#                        code/<set>/ (every object the target's manifests name, kernel sets under std/kernels and
#                        the model images under std/kernels/<device>/images (sets images/ and <model>/), found by
#                        sha256 in the --objects pools: a base code set, a per-commit delta, single extra objects), MANIFEST.sha256.
#   <tar>.sha256         one line per tar.
# Refuses (exit 1) naming each manifest whose code-sha256 has no object. With --served FILE (the code digests that the
# served plans name, one SHA-256 a line; README.md says how to print them) it refuses for those alone. Every other manifest
# without an object is printed and listed in code/SERVED, which preflight-check.sh judges by.
set -euo pipefail
KITDIR=$(cd "$(dirname "$0")" && pwd)
C="" OUT="" REPO="" TARGET=cuda:sm_90 KIT_ONLY=0 POOLS=() SERVED=()
while [ $# -gt 0 ]; do
  case $1 in
    --commit) C=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    --target) TARGET=$2; shift 2 ;;
    --objects) POOLS+=("$2"); shift 2 ;;
    --served) SERVED=(--served "$2"); shift 2 ;;
    --kit-only) KIT_ONLY=1; shift ;;
    *) echo "stage-kit: unknown argument $1" >&2; exit 2 ;;
  esac
done
REPO=${REPO:-$(git -C "$KITDIR" rev-parse --show-toplevel)}
[[ $C =~ ^[0-9a-f]{40}$ ]] || { echo "stage-kit: --commit needs a 40-hex sha (got '$C')" >&2; exit 2; }
[ -n "$OUT" ] || { echo "stage-kit: --out DIR is required" >&2; exit 2; }
git -C "$REPO" cat-file -e "$C^{commit}" || { echo "stage-kit: $C is not in $REPO (fetch it first)" >&2; exit 1; }
if [ $KIT_ONLY = 0 ]; then
  [ ${#POOLS[@]} -gt 0 ] || { echo "stage-kit: no --objects pool (the code objects for C)" >&2; exit 2; }
fi
C12=${C:0:12}; KREL=coral/tools/hardware/lease-kit
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/stage-kit.XXXXXX"); trap 'rm -rf "$W"' EXIT
dtar() { # dtar OUT.tar DIR NAME: deterministic tar of DIR/NAME
  tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --format=gnu -cf "$1" -C "$2" "$3"
  (cd "$(dirname "$1")" && sha256sum "$(basename "$1")" > "$(basename "$1").sha256")
}

mkdir -p "$W/tree"
git -C "$REPO" archive --format=tar "$C" coral | tar -x -C "$W/tree"
[ -d "$W/tree/$KREL" ] || { echo "stage-kit: $C has no $KREL" >&2; exit 1; }
cp -a "$W/tree/$KREL" "$W/lease-kit"
python3 -I "$KITDIR/lease_kit.py" pins "$W/tree/coral" "$W/lease-kit/pins" --kit "$W/lease-kit" --target "$TARGET"
dtar "$OUT/lease-kit-$C12.tar" "$W" lease-kit
echo "stage-kit: $OUT/lease-kit-$C12.tar"
[ $KIT_ONLY = 1 ] && exit 0

S=$W/stage; mkdir -p "$S"
echo "$C" > "$S/C"
git -C "$REPO" archive --format=tar "$C" coral | gzip -n > "$S/src.tar.gz"
cp -a "$W/tree/coral/tests/hardware/bench" "$S/bench"
python3 -I "$KITDIR/lease_kit.py" stage-code "$W/tree/coral" "$S/code" --target "$TARGET" "${POOLS[@]/#/--objects=}" "${SERVED[@]}"
(cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
dtar "$OUT/stage-$C12.tar" "$W" stage
echo "stage-kit: $OUT/stage-$C12.tar ($(find "$S/code" -type f ! -path "$S/code/SERVED" | wc -l) code objects)"
echo "stage-kit: next: upload the tars to the node and follow coral/tools/hardware/lease-kit/README.md (bootstrap, node-build, preflight)"
