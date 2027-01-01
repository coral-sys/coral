#!/usr/bin/env bash
# simulated.sh <full name of one test of the crate>: writes the cases of that test and computes each on the simulated chips of tests/simulated-programs, in plain Rust: no Python, no JAX, no vendor's compiler.
# Exit 0: every number of every case is right. Exit 1: a number is wrong, and a line `WRONG <case>` names it. Exit 2: NOT JUDGED, and a line says why: the emitter did not build, its test failed or
# there is no such test, no case was written, or the evaluator read fewer cases than were written. The negative controls of the texts (.verus-mutants.toml) ask it with a lie planted in the emitter: one that ends in 2 was not caught.
set -euo pipefail
[ $# = 1 ] || { echo "usage: simulated.sh <full name of one test>"; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../../.."
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
not_judged() { echo "NOT JUDGED: $*"; exit 2; }

mkdir "$folder/cases"
CORAL_HLO_CASES=$folder/cases cargo test --offline -p coral-lowering-stablehlo --lib -- --exact "$1" > "$folder/written.log" 2>&1 || {
  cat "$folder/written.log"
  not_judged "the emitter did not build, or $1 failed before a number was computed"
}
grep -q '^test result: ok\. 1 passed' "$folder/written.log" || not_judged "no test has the name $1"
count() { find "$1" -mindepth 2 -maxdepth 2 -name "$2" | wc -l; }
numbered=$(count "$folder/cases" io.txt)
texts=$(count "$folder/cases" module.mlir)
[ "$numbered" -gt 0 ] || not_judged "$1 wrote no case with numbers"
[ "$texts" = "$numbered" ] || not_judged "$1 wrote $texts texts and the numbers of $numbered"
own=$(count tests/simulated-programs/tests/cases io.txt)

rc=0
CORAL_HLO_CASES=$folder/cases cargo test --offline -p coral-simulated-programs --test emitted -- --exact --nocapture every_case_gives_its_numbers > "$folder/computed.log" 2>&1 || rc=$?
grep -E '^(MISS|[0-9]+ (of|cases)|test |error)' "$folder/computed.log" || true
grep -qE "^[0-9]+ of $((numbered + own)) cases give their numbers" "$folder/computed.log" || {
  tail -20 "$folder/computed.log"
  not_judged "the evaluator did not read all $numbered cases and its own $own"
}
[ $rc = 0 ] || {
  # `MISS <case>: output 0 on chip 1, number 2: 3, not 4 within 0`. Every other miss is a case that cannot be judged.
  sed -nE 's/^MISS ([^:]+): output .*: .*, not .* within .*$/WRONG \1/p' "$folder/computed.log" > "$folder/wrong.log"
  [ -s "$folder/wrong.log" ] || not_judged "red, and no number of a case is wrong"
  cat "$folder/wrong.log"
  exit 1
}
echo "$numbered cases of $1 give their numbers"
