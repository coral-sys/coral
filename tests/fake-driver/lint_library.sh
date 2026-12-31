#!/usr/bin/env bash
# lint_library.sh RUSTC ARGS..: rustc as it is; before it, for the library of this crate, clippy with the same arguments and warnings denied. run.sh gives it to
# cargo as RUSTC_WRAPPER (pretend_build.sh). The library is empty without cfg(coral_fake_driver), so no other step's clippy sees it, and
# a `cargo clippy` with that cfg is a second build of most of the tree, which takes minutes and does not fit under the build's limit where nothing was built yet.
# This one adds a second to the build that is there. Only the library is asked: the crates under it have their clippy in the check's clippy step.
set -uo pipefail
rustc=$1; shift
if [ "${CARGO_PKG_NAME:-}" = coral-fake-driver ] && [ "${CARGO_CRATE_NAME:-}" = coral_fake_driver ] && [[ " $* " == *" --emit="* ]]; then
  out=$(mktemp -d) args=() before=""
  # The same, but it writes nothing that the build uses: metadata alone, in a directory of its own, and no incremental state. Of the messages only the findings: cargo
  # would take clippy's word of a written file for rustc's, and start what waits for the library before that is there.
  for a; do
    case "$before $a" in
      "--out-dir "*) a=$out ;;
      *" --emit="*) a=--emit=metadata ;;
      *" --json="*) a=$(tr , '\n' <<< "${a#--json=}" | grep '^diagnostic' | paste -sd ,); [ -n "$a" ] || continue; a=--json=$a ;;
      "-C incremental="*) unset 'args[-1]'; before=""; continue ;;
    esac
    args+=("$a") before=$a
  done
  clippy-driver "$rustc" "${args[@]}" -D warnings; rc=$?
  rm -rf "$out"
  [ "$rc" -eq 0 ] || exit "$rc"
fi
# The wrapper that the caller's cargo was given (CARGO_BUILD_RUSTC_WRAPPER; ci/crate_store.py is one) still has its turn: cargo leaves it out where RUSTC_WRAPPER is set.
exec ${CARGO_BUILD_RUSTC_WRAPPER:+"$CARGO_BUILD_RUSTC_WRAPPER"} "$rustc" "$@"
