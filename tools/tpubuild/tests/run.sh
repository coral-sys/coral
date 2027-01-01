#!/usr/bin/env bash
# run.sh [pins] [module..]: the tests in a copy of this folder, so that the checkout stays as it is. Without names all modules but those that follow the pinned kernels, `test_transfers_of_*`, which
# are runs of their own: it says by name that they were not run. `run.sh names` prints what it would run and what not. With `pins` the kernels' texts are
# made first, and all files of them are printed at the end as a base64 tar, by their paths below `coral/`. Without it, the texts are made again and have to be the pinned ones.
set -euo pipefail
in_tests() { (cd "$(dirname "${BASH_SOURCE[0]}")" && ls $1 2>/dev/null | sed "s/\.py\$//; s/^/tests./"); }
parts=$(in_tests "test_transfers_of_*.py")
others=$(in_tests "test_*.py" | grep -vxF -e "$parts")
if [ "${1:-}" = names ]; then printf 'RUN %s\n' $others; printf 'NOT RUN %s\n' $parts; exit 0; fi
coral=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
here=tools/tpubuild crate=std/lowerings/stablehlo
copy=$(mktemp -d)
trap 'rm -rf "$copy"' EXIT
# The texts of the served kernels stand in the emitter's crate, so the copy has that crate's files at the same place.
mkdir -p "$copy/$here" "$copy/$crate/src/calls/believed"
cp -r "$coral/$here/." "$copy/$here"
cp -r "$coral/$crate/calls" "$copy/$crate" 2>/dev/null || [ "${1:-}" = pins ]
cp "$coral/$crate/UPSTREAM.toml" "$copy/$crate"
cp "$coral/$crate/src/calls/"{served.rs,believed.rs,frozen_v5e.txt} "$copy/$crate/src/calls"
cp "$coral/$crate/src/calls/believed/"{sighted.rs,grouped.rs} "$copy/$crate/src/calls/believed"
cd "$copy/$here"
pins=0
if [ "${1:-}" = pins ]; then pins=1; shift; fi
rc=0
if [ $pins = 1 ]; then env/run.sh -m tpubuild.lower; fi
left=
[ $# -gt 0 ] || { set -- $others; left=$parts; }
logs=$(mktemp -d "$copy/logs-XXXXXX")
python3 tests/share.py "$logs" "$@"  # the texts are made again beside the modules, which read them and write none
for module in "$@"; do
  [ "$(cat "$logs/$module.rc" 2>/dev/null)" = 0 ] || rc=1
  grep -v -e '^E0000' -e 'InitGoogle' "$logs/$module.log" || true
done
if [ $pins = 0 ]; then
  if [ "$(cat "$logs/texts.rc" 2>/dev/null)" = 0 ]; then echo "the texts: made again, all as listed"; else rc=1; echo "the texts: NOT AS LISTED"; fi
  grep -v -e '^E0000' -e 'InitGoogle' "$logs/texts.log" | tail -n 40 || true
fi
if [ $pins = 1 ]; then echo CALLS-BEGIN; tar cz -C "$copy" "$here/calls" "$crate/calls" "$crate/src/calls/served.rs" | base64 -w0; echo; echo CALLS-END; fi
for part in $left; do echo "NOT RUN: $part, a run of its own: PART_PROCESSES=5 tests/run.sh $part"; done
not_run=$([ -z "$left" ] || echo ", $(wc -w <<< "$left") parts not run")
[ $rc = 0 ] && echo "tpubuild tests: $# modules passed$not_run" || echo "tpubuild tests: FAILED$not_run"
exit $rc
