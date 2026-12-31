#!/usr/bin/env bash
# served_build_guard.sh: which binary may be served. A server binary has a record beside it, <file>.served, that says it was
# built through tools/served_rustc.sh, the rustc wrapper that refuses the fake driver, planted controls and Verus' ghost cfgs.
#
#   served_build_guard.sh record <file> <commit>    write the record. Only the script that has just built the file through
#                                                   that wrapper calls this (tools/hardware/lease-kit/node-build.sh), and tests
#   served_build_guard.sh binary <file> <commit>    exit 1 unless the record is there and says exactly what is so now: the
#                                                   file's SHA-256, the commit, the SHA-256 of the wrapper beside this
#                                                   script; also when the file holds the marker that `LiveHipFfi`'s
#                                                   fake-driver build compiles in (std/drivers/hip; hygiene.py's rule fake-driver-cfg)
#
# The record is needed because a planted control or a ghost cfg leaves no mark in a binary. So a binary built in another
# way, of another commit or changed since is refused, whatever is in it. A copy of the binary takes its record along. The
# record is no signature: it keeps a wrong binary from being served by mistake, not a forged one.
# Tests: tools/test_served_build_guard.py, and on real builds tools/test_served_rustc.py and
# tests/ffi-fakes/served_guard_check.sh.
set -uo pipefail
cfg="coral_""fake_driver"
marker="coral-fake-driver-build""!"
usage="usage: served_build_guard.sh record | binary <file> <commit>"
wrapper=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/served_rustc.sh
no() { echo "served_build_guard: $1" >&2; exit "${2:-1}"; }

mode=${1:-} f=${2:-} commit=${3:-}
case $mode in record | binary) [ $# -eq 3 ] || { echo "$usage" >&2; exit 2; } ;; *) echo "$usage" >&2; exit 2 ;; esac
[ -f "$f" ] || no "no file $f" 2
[[ $commit =~ ^[0-9a-f]{40}$ ]] || no "'$commit' is not a full commit" 2
[ -f "$wrapper" ] || no "no file $wrapper" 2
sum() { sha256sum < "$1" | cut -c1-64; }
# The record of the file as it is now.
record() { printf 'binary %s\ncommit %s\nwrapper %s\n' "$(sum "$f")" "$commit" "$(sum "$wrapper")"; }

if [ "$mode" = record ]; then
  record > "$f.served" || no "cannot write $f.served"
  exit 0
fi
[ -f "$f.served" ] || no "$f has no record $f.served: it was not built through served_rustc.sh; never ship it"
want=$(record; echo .) got=$(cat "$f.served"; echo .)
if [ "$got" != "$want" ]; then
  no "$f.served is not the record of this binary, commit and wrapper (diff, then the record):
$(diff <(record) "$f.served")"
fi
if LC_ALL=C grep -aqF "$marker" "$f"; then
  no "$f holds the fake-driver marker: it was built with $cfg; never ship it"
fi
exit 0
