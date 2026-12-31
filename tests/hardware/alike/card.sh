#!/bin/bash
# card.sh OUT CARDS: whether the kernels of V4's mixing leave the same bits on four bare H100s that are given the same numbers, as 4,5,6,7. No weights, no text, no NCCL, no network, no docker. About a minute, 4 at the most; 1 GB of a card, 2 GB of the host.
# Last line: RESULT: OK .. (exit 0) or RESULT: RED .. (1). Home: OUT whole, a few KB.
set -uo pipefail; [ $# = 2 ] || { sed -n 2,3p "$0" >&2; exit 2; }
unset LD_LIBRARY_PATH; here=$(cd "$(dirname "$0")" && pwd); [ ! -e "$1" ] || { echo "RESULT: RED: $1 is there already"; exit 1; }; mkdir -p "$1"; out=$(cd "$1" && pwd); cards=$2
say() { echo "$*" | tee -a "$out/said.log"; }; red() { say "RESULT: RED: $*"; exit 1; }
(cd "$here" && sha256sum -c --quiet --strict SHA256SUMS) || red "the pack is not whole"
[[ "$cards" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || red "CARDS has to be four numbers, as 4,5,6,7"
u=$(nvidia-smi -i "$cards" --query-gpu=index,name,memory.used --format=csv,noheader,nounits) || red "nvidia-smi has not these cards"; echo "$u" > "$out/cards.txt"
[ "$(wc -l <<< "$u")" = 4 ] && awk -F, '$3+0 > 1000 {b=1} END {exit b}' <<< "$u" || red "four bare cards are needed: $(tr '\n' ';' <<< "$u")"
go() { local n=$1 t0=$SECONDS; shift; env -i PATH="$PATH" HOME=/nonexistent CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$cards" "$@" > "$out/$n.log" 2>&1; rc=$?; say "$n: ended with $rc after $((SECONDS - t0)) s; $(tail -n 1 "$out/$n.log" | cut -c1-200)"; }
# One other number on card 3 first: it says whether the bits are asked at all.
go planted PLANT=1 timeout -k 5 60 "$here/alike" "$here/objects"; [ $rc = 1 ] && grep -q '^UNLIKE' "$out/planted.log" || red "one other number of card 3 was not seen"
go run timeout -k 5 170 "$here/alike" "$here/objects"; grep -h '^SIZE\|^UNLIKE\|^UNWRITTEN' "$out/run.log" | tee -a "$out/said.log"
[ $rc = 0 ] && grep -q '^ALIKE: YES: [0-9]* values the same bits on four cards, 12 rounds at 6 sizes; the sum in a free order parted in [1-9]' "$out/run.log" && [ "$(grep -c '^SIZE' "$out/run.log")" = 6 ] || red "what was seen stands in $out/run.log"
say "RESULT: OK: $(grep '^ALIKE' "$out/run.log")"
