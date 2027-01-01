#!/usr/bin/env bash
# run.sh: writes the cases of the crate's tests, then side by side runs each on simulated chips and compares its numbers (cases), and compiles each for the real chips, without one (tpu).
# Both take the pinned JAX of tools/tpubuild. The last lines say `verdict <part> <exit code>`.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT
cd "$here/../../../../.."
rc=0
CORAL_HLO_CASES=$folder/cases cargo test --offline -p coral-lowering-stablehlo || rc=$?
echo "verdict test $rc"
mkdir -p "$folder/cases"  # a red test leaves the cases of the others
python=tools/tpubuild/env/run.sh
$python -c "import jax"  # the install, once, before two ask for it
$python "$here/run_cases.py" "$folder/cases" > "$folder/cases.log" 2>&1 & cases=$!
$python "$here/compile_cases.py" "$folder/cases" > "$folder/tpu.log" 2>&1 & tpu=$!
a=0; b=0
wait $cases || a=$?
wait $tpu || b=$?
cat "$folder/cases.log"
echo "verdict cases $a"
grep -v -e '^E0000' -e InitGoogle "$folder/tpu.log" || true
echo "verdict tpu $b"
[ $rc = 0 ] && [ $a = 0 ] && [ $b = 0 ]
