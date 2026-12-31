#!/usr/bin/env bash
# What run.sh asks of a build machine, in a checkout of the commit to compare (its text is sent, as the commit may be older than this file).
#   on-pool.sh programs   builds the five test programs with `--cfg coral_graph_probe` and prints each: `PROGRAM <name>`, base64 of its gzip, `END <name>`, `SHA256 <name> <sum>`
#   on-pool.sh lines      prints `SERVER <name>` and `PLAN <line>` for each step plan of each server of runs.toml, as a start with the pages named there makes them, and `SERVED <sum> ..` for each code object that
#                         the MI210's plans launch
# First line `COMMIT <40 digits>`, last `ENDED <exit code>`.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)/coral" || exit 9
echo "COMMIT $(git rev-parse HEAD)"
export CARGO_TERM_COLOR=never
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
rc=0
case ${1:-} in
  programs)
    names="graph_order graph_order_two graph_order_gemma3 graph_order_gemma3_pictures graph_order_mi210_drafter"
    # shellcheck disable=SC2046,SC2086
    RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }--cfg coral_graph_probe" cargo test --offline --release --no-run --target-dir "${CARGO_TARGET_DIR:-$PWD/target}/graph-probe" -p coral-fake-driver $(printf -- '--test %s ' $names) > "$T/log" 2>&1 ||
      { grep -E '^error' -A12 "$T/log" | cut -c1-400 | head -60; echo "ENDED 1"; exit 1; }
    for name in $names; do
      at=$(sed -n "s/.*(\(.*\/$name-[0-9a-f]*\)).*/\1/p" "$T/log" | tail -n 1)
      [ -x "$at" ] || { echo "no $name"; rc=1; continue; }
      echo "SHA256 $name $(sha256sum < "$at" | cut -c1-64)"
      echo "PROGRAM $name"
      gzip -9 < "$at" | base64 -w 200
      echo "END $name"
    done
    ;;
  lines)
    export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
    for test in compared_plan_lines served_objects; do
      cargo test --offline -p coral-test-plans --test $test -- --nocapture > "$T/$test" 2>&1 || { rc=1; grep -E '^error|panicked' -A12 "$T/$test" | cut -c1-400 | head -40; }
      grep -E '^(SERVER|PLAN|SERVED) ' "$T/$test"
    done
    ;;
  *) echo "on-pool.sh programs|lines" >&2; rc=2 ;;
esac
echo "ENDED $rc"
exit $rc
