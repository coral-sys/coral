#!/bin/bash
# Stands between cargo and Verus's compiler driver in a run of verify_prove.py: what each compiler run says goes into a file of its own, named by its package, so each result has its crate.
# bash, not sh: dash drops the variables with a hyphen in which cargo-verus gives each package its arguments.
#   VERIFY_AT      the folder of the run: results/, api-safety/, units
#   VERIFY_BELOW   set: the crates that are asked by name are not built, only what stands below them
#   VERIFY_STRICT  the crates that plain Rust calls: Verus gets the strict flags for their library (docs/verification.md), and api-safety/CRATE says so in the form that tools/api_safety.py reads
if [ "$(basename "$0")" = cargo ]; then  # cargo-verus calls this in place of cargo
  if [ -n "${RUSTC_WRAPPER:-}" ]; then export VERIFY_DRIVER=$RUSTC_WRAPPER RUSTC_WRAPPER=$VERIFY_AT/bin/rustc; fi
  if [ "${1:-}" != check ]; then exec "$VERIFY_CARGO" "$@"; fi
  set -o pipefail
  "$VERIFY_CARGO" "$@" --message-format=json-render-diagnostics | grep '^{"reason":' >> "$VERIFY_AT/artifacts.jsonl"
  exit "${PIPESTATUS[0]}"
fi
export RUSTC_WRAPPER=$VERIFY_DRIVER
if [ -z "${CARGO_PKG_NAME:-}" ]; then exec "$VERIFY_DRIVER" "$@"; fi
# Only what stands below the asked crates is to be built (verify_prove.py `below`): cargo names a crate that is asked by its name, and its own compiler run ends here, with no unit written.
if [ -n "${VERIFY_BELOW:-}" ] && [ -n "${CARGO_PRIMARY_PACKAGE:-}" ] && [[ "${CARGO_CRATE_NAME:-}" != build_script_* ]]; then echo "asked, and not built here: $CARGO_PKG_NAME" >&2; exit 1; fi
out=$VERIFY_AT/results/$CARGO_PKG_NAME.${CARGO_CRATE_NAME:-crate}.$$
with=() strict="" args=""
if [[ " ${VERIFY_STRICT:-} " == *" $CARGO_PKG_NAME "* && " $* " == *" --crate-type lib "* ]]; then
  strict=$VERIFY_AT/api-safety/$CARGO_PKG_NAME
  name=$(env | grep -oE "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME}-[0-9][^=]*" | head -n 1)
  if [ -z "$name" ]; then echo "verify_rustc.sh: cargo-verus gave no arguments for $CARGO_PKG_NAME, so the strict flags cannot be asked" >&2; exit 1; fi
  args=$(printenv "$name")
  for a in --log-dir "$strict.log" --log vir --no-external-by-default -V check-api-safety --no-cheating; do args+="__VERUS_DRIVER_ARGS_SEP__$a"; done
  with=(env "$name=$args")
fi
begun=$(date +%s.%N)
"${with[@]}" "$VERIFY_DRIVER" "$@" > "$out"; rc=$?
echo "$CARGO_PKG_NAME ${CARGO_CRATE_NAME:-crate} $begun $(date +%s.%N) $rc" >> "$VERIFY_AT/units"
if [ -n "$strict" ]; then printf '%s\n%s\n%s\n' "$rc" "$out" "$args" > "$strict"; fi
cat "$out"
exit "$rc"
