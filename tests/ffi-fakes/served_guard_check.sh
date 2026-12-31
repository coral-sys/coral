#!/usr/bin/env bash
# served_guard_check.sh [--server] | [--no-run]: on real builds, tools/served_build_guard.sh refuses a binary compiled
# with the fake-driver cfg and passes the same source compiled without it. Each is given the record that a
# served build gets, so the cfg's marker is all that differs; tools/test_served_inputs.py shows what the record is for.
#
# tests/fake-driver/run.sh runs it, so the bar and coral-main-fake-driver do. The binary is hip-ffi's fake_driver test, built
# with the cfg as run.sh builds (../fake-driver/pretend_build.sh, so nothing is built twice) and without it in
# <target>/fake-driver/plain, never the caller's own directory, whose lock another cargo may hold.
#   --server   also the server: if the `coral` binary (coral-cli, which `coral serve` is) links the HIP runtime
#              (hip-ffi), it is built with the cfg and must be refused too. If it does not, no build of it can hold a fake
#              driver, and this says so.
#   --no-run   builds only, the server too (to warm the target directories).
# Exit 0 when every verdict holds, 1 when one does not, 2 when a build failed.
set -uo pipefail
ws=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
guard="$ws/tools/served_build_guard.sh"
cfg=coral_fake_driver hip=coral-driver-hip
. "$ws/tests/fake-driver/pretend_build.sh"  # how cargo builds with it
fake="$pretend_target/fake-driver"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# build OUT NAME CARGO..: runs this cargo command, and writes the path of the executable NAME (from cargo's JSON messages) to OUT.
build() {
  local out=$1 name=$2; shift 2
  "$@" --message-format=json 2> "$out.err" | python3 -c 'import json,sys
for l in sys.stdin:
    try: m=json.loads(l)
    except ValueError: continue
    if m.get("reason")=="compiler-artifact" and m.get("executable") and m["target"]["name"]==sys.argv[1]: print(m["executable"])' "$name" > "$out"
  [ "${PIPESTATUS[0]}" -eq 0 ] && [ -s "$out" ] && return 0
  tail -n 30 "$out.err" >&2
  echo "served-guard: the build of $name failed: $*" >&2
  return 2
}
with_cfg() { local out=$1 name=$2 sub=$3; shift 3; build "$out" "$name" "${pretend_cargo[@]}" "$sub" "${pretend[@]}" "$@"; }
# verdict FILE: the guard's exit code for the binary FILE with a record of its own (of no real commit).
verdict() {
  local none=0000000000000000000000000000000000000000 rc
  bash "$guard" record "$1" "$none" || return 2
  bash "$guard" binary "$1" "$none"; rc=$?
  rm -f "$1.served"
  return "$rc"
}
mkdir -p "$fake/plain"  # two cargos that both create a missing target directory race, and one fails
build "$tmp/plain" fake_driver cargo test --manifest-path "$ws/Cargo.toml" -p "$hip" --test fake_driver --no-run --target-dir "$fake/plain" &
plain=$!
with_cfg "$tmp/cfg" fake_driver test -p "$hip" --test fake_driver --no-run; built=$?
wait "$plain" || built=2
[ "$built" -eq 0 ] || exit 2
# server: builds the `coral` binary with the cfg, when it links the HIP runtime; `linked` says whether it does.
# In the tests' profile: it stands on what their build has compiled. In cargo's own one for `build` it would compile the workspace a second time.
linked=0
server() {
  cargo tree --manifest-path "$ws/Cargo.toml" -p coral-cli -e normal --prefix none > "$tmp/tree" 2> "$tmp/tree.err" ||
    { cat "$tmp/tree.err" >&2; echo "served-guard: cargo tree of coral-cli failed" >&2; exit 2; }
  grep -q "^$hip " "$tmp/tree" || return 0
  with_cfg "$tmp/server" coral build --profile test -p coral-cli --bin coral || exit 2
  linked=1
}
[ "${1:-}" != --no-run ] || { server; exit 0; }
verdict "$(cat "$tmp/cfg")" 2> /dev/null; w=$?
verdict "$(cat "$tmp/plain")"; o=$?
said="the build with the cfg -> exit $w (want 1), the build without it -> exit $o (want 0)" bad=0
[ "$w" -eq 1 ] && [ "$o" -eq 0 ] || bad=1
if [ "${1:-}" = --server ]; then
  server
  if [ "$linked" = 1 ]; then
    verdict "$(cat "$tmp/server")" 2> /dev/null; s=$?
    said+=", the coral binary with the cfg -> exit $s (want 1)"
    [ "$s" -eq 1 ] || bad=1
  else
    said+="; the coral binary does not link $hip yet: no build of it can hold a fake driver"
  fi
fi
[ "$bad" -eq 0 ] || { echo "served-guard: FAILED: $said" >&2; exit 1; }
echo "served-guard: ok: $said"
