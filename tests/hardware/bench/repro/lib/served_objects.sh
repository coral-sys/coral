#!/usr/bin/env bash
# served_objects.sh DEPLOYMENT SOURCE BUILD LIST: writes LIST, the kernel objects that the served plans of SOURCE (a folder coral/) launch for this deployment, a line each:
# SHA-256 and entry. The plans' own test names them, for every target and number of GPUs; it is built with cargo in BUILD and run there, some minutes the first time.
set -euo pipefail
LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
D=${1:?which deployment?} SOURCE=${2:?the folder coral/ of the source} BUILD=${3:?a folder to build in} LIST=${4:?the file to write}
target=$(python3 -I "$LIB/sums.py" get "$LIB/../deployments/$D.json" served_target)
# One test a kind of GPU, so that a build for one does not wait for the other's plans.
case $(python3 -I "$LIB/sums.py" get "$LIB/../deployments/$D.json" gpu.platform) in rocm) test=each_served_target_names_its_objects ;; *) test=each_served_h100_target_names_its_objects ;; esac
said=$(mktemp) now=$(mktemp)
trap 'rm -f -- "${said:?}" "${now:?}"' EXIT
export CARGO_TARGET_DIR=$BUILD
echo "asking the served plans for their kernel objects"
(cd "$SOURCE" && { [ -f Cargo.lock ] || cp outside.lock Cargo.lock; } && cargo test -q -p coral-test-plans --test served_objects -- --nocapture --exact "$test") > "$said" 2>&1 ||
  { grep -E -A 4 "panicked at|^error" "$said" | cut -c1-600 | head -n 20; tail -n 5 "$said"; echo "REFUSED: the plans' test ended with a fault"; exit 1; }
sed -nE 's/^SERVED(_H100)? ([0-9a-f]{64}) (\S+)\.(hsaco|cubin) (.*)$/\2 \3 \5/p' "$said" | awk -v want="$target" '{sha = $1; entry = $2; $1 = $2 = ""; sub(/^ +/, ""); if ($0 == want) print sha, entry}' | sort -u -k2 > "$now"
[ -s "$now" ] || { echo "REFUSED: the plans' test names no target '$target'; it names: $(awk '$1 ~ /^SERVED(_H100)?$/ {$1 = $2 = $3 = ""; sub(/^ +/, ""); print}' "$said" | sort -u | paste -sd';')"; exit 1; }
cp "$now" "$LIST"
echo "$D: $(wc -l < "$LIST") kernel objects"
