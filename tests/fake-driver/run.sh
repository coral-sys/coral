#!/usr/bin/env bash
# run.sh [--part K/N] [[--most N] --edited FILE.. | --server | --no-run] | --by-hand [--edited FILE..] | --joined LOG..: builds and runs every test that exists only under the
# fake-driver cfg, and beside them the check that a binary built with that cfg is never served
# (tests/ffi-fakes/served_guard_check.sh: tools/served_build_guard.sh refuses it).
#
# No other step compiles that code, so a change of an API it calls would go unseen (a test
# that no longer compiles, say). coral-main-fake-driver runs this on every push (with
# --server, see served_guard_check.sh). The bar runs the programs that a pull request itself edits (`--most 5 --edited`,
# with all its files: which programs these select is said here alone); all else is behind the merge.
#   The tests: each file tests/*.rs of a workspace crate that names the cfg, found here, so a new one needs no edit.
#   --edited   does nothing unless one of the files (paths from the repository root) is one of the test files, is in a directory of `scope`: the
#              backend, the FFI layer under it, and the fakes, or is a file of another crate that a test compiles by `#[path = ".."]`,
#              itself or through any number of such files (an edit of such a file, also
#              one two files further in, can break the test that takes it in). A break that comes from any other crate is found on main.
#              Tests marked `#[ignore]` (over the bar's 30 s) are left to main too; every other run includes them.
#              When the edited files of `scope` are all Rust files of tests/fake-driver/tests, test files of other crates or ones taken in by path, only the test files that are one or take one in
#              run (`mod x;`, a string that ends in x.rs or x/mod.rs, through any number of files), and the check of the card's programs (tests/graph_order*, open_h100.rs, unserved.rs) only when it
#              does: most edits of tests touch nothing else, and need none of the other files. An edited file that none takes in
#              runs them all. The served-build check is left out then: no test file is in a served build.
#   --most N   with --edited: at most N test files run. When more take an edited file in, those alone that are edited themselves (the file, or one of the folder of its name); when these are more than N too, as many
#              of them, the quickest first, as take 120 s together on the lanes by `test-seconds`.
#              And for each other edited file that such a program does not take in the quickest one that does, N more at most and 120 s together: so it is compiled.
#              A file of `scope` that is none of a test runs nothing more. Lines `fake-driver: left: ..` say what did not run.
#   --by-hand  only the check of what stands behind the cfgs of runs by hand (below), as a job of its own beside a run of the tests that has FAKE_DRIVER_BY_HAND=0 in its environment and leaves it out.
#              With --edited: of every such program that takes an edited file in, itself or through others, and of nothing for an edit that none takes in. The bar's clippy step asks
#              this for every request: it runs nothing, and no other step before the merge compiles these programs. Beside them the crates that the cfgs change and whose sources are edited
#              (std/backends/gpu, tests/hardware/simt-capture, ..), with the cfgs, and every program of the pretend card that takes an edited file in, when --most 5 would leave some out.
#   --no-run   builds only (to warm a target directory).
#   --part K/N only the K-th of N parts of the test files, to be run as N jobs: every file is in exactly one part. The parts take
#              about equal seconds by `test-seconds` beside this file, and about equal memory in its large files by `test-memory`, and by nothing else, so jobs in different slots cut the same
#              parts of one commit; a file without a line there counts as an average one. The last part has the served-build check.
#              A part prints the files that it asks and a digest of the lists that dealt them: at another commit the same K/N is another part.
#              To renew the list: `run.sh --times` writes it from the last whole run's own times.
#   --joined LOG.. whether these logs of parts, each ended ok, ran every test file of this tree together, whatever commits they ran at. Red with the names of those that none ran. It runs no test.
# The test binaries run side by side, $lanes at a time and no more than hold $most_gb GB together by `test-memory` beside this file, each from its crate's directory as `cargo test` runs it. Each is a
# process of its own, so the fakes' lists never mix, and each one's output is printed whole, in the files' order.
# They start longest first, by the seconds that each took in the last run here that it passed: the script keeps them itself, in
# <target>/fake-driver/test-seconds (test-seconds-all with the ignored tests). A file without one goes by `test-seconds` beside this
# file; one that is in neither starts before the others, so a new slow one is never the last. A line that does not read is no time.
# Two limits, each named when it is hit: the build's and,
# from the first test binary on, the tests' (200 s, all files of a lot together). The files run in lots, one after the other: as many as it takes for each to be done in 60 s by the files' own
# seconds, three at most. A stop at it names the files
# that were running, with how long each had run, and those that never started. A file stopped after a few seconds started late on a
# slow host: then nothing failed and there is no answer (below). A failure all the same when a file had failed, when one that was running had printed a red
# test, or when one had run nine tenths of the time, for it may hang: on a host whose load over 5 minutes is no more than its processors. On a fuller one that says nothing of the test.
# The build's limit counts its work, not the clock (work_limit.py): the processor time of 300 s on the 16 processors of a request's check. By the clock a build was cut for the machine it was on: one of 167 crates ends in 212 s on
# eight processors, and was stopped at 300 s with six on a host whose load was 1.5 times its processors. A build that stands still is stopped after three times 300 s.
# It counts the build alone: it starts when no other cargo holds the folder (else the check of the served build, which
# builds in the same folder, and the tests' build start together, each waits for the other with its clock on, and a cold build is
# stopped). So that check comes after the build, when what it needs is there, and before the first test.
# After the tests, in the last part: what stands behind the cfgs of runs by hand on a GPU is checked, with all of them at once (`cargo clippy`, warnings denied), once with the cfg of the fake and once, for the
# programs that a card can run, without it: those of `by_hand_tests` below (among them servers whose start alone is too long for the tests' limit; coral_graph_probe), replay_cost of
# tests/hardware/simt-capture (coral_event_times), the served program's refusal of a build that records (coral_record_calls). No other step compiles it. It has its own 300 s from its start, in a folder of its
# own, <target>/fake-driver/probe, or in FAKE_DRIVER_HAND_DIR: the bar names the folder of its clippy, which holds the crates that no cfg changes. With --edited, when test files alone are edited, it is asked of the
# programs that take an edited file in and of nothing else. --no-run warms its folder beside the other's. A new such
# cfg gets its name and its target here (tools/hygiene.py, rule cfg-built, asks for it).
# The library of this crate has its clippy in each build of it here (lint_library.sh), and its own tests run in the last part and when it is edited.
# A build that its limit stopped (the tests', or the check above) has no answer, unless the compiler had found an error by then. It, and tests that were stopped with none failed, end with exit 3 and a line `fake-driver: CUT: ..` that has
# the host's load; the bar shows them apart from what failed. Red all the same: nothing here runs again by itself.
# How cargo builds with the cfg, and what it shares with the caller's own builds: pretend_build.sh. Exit 1 when a test fails,
# does not compile, or has no test left under the cfg, or the guard's check fails; 2 when no such file is found (then this
# checks nothing).
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)  # cargo names a crate by its real path, and the files' names are cut from it
ws=$(cd "$here/../.." && pwd -P)
cfg=coral_fake_driver
. "$here/pretend_build.sh"  # how cargo builds with it
build_s=${FAKE_DRIVER_BUILD_S:-300} test_s=${FAKE_DRIVER_TEST_S:-200} lanes=${FAKE_DRIVER_LANES:-5} lot_s=${FAKE_DRIVER_LOT_S:-60} most_gb=${FAKE_DRIVER_GB:-40} own_s=${FAKE_DRIVER_OWN_S:-120} long_s=${FAKE_DRIVER_LONG_S:-120}
scope="std/backends/gpu std/backends/hip std/backends/cuda std/drivers/ffi std/drivers/hip std/drivers/cuda tests/ffi-fakes tests/fake-driver"
edited=() only=0 warm=0 args=() gargs=() all=(--include-ignored) part=1 parts=1 narrowed=0 by_hand_alone=0 by_hand_some=() joined=() library_too=0 most=0 all_left=0 others=0 times="$here/test-seconds" memory="$here/test-memory"
by_hand=(coral_graph_probe coral_event_times coral_record_calls)  # the one list: a name left out here is written nowhere else, and cfg-built refuses it
# The programs that the cfgs of runs by hand change: tests/NAME.rs or tests/NAME/main.rs of this crate. One a line, in the order of the alphabet, so that two requests that add one do not clash.
by_hand_tests=(
  fake_serve_h100_deepseek4_drafts
  fake_serve_h100_deepseek4_four
  fake_serve_h100_deepseek4_own_choice
  graph_order
  graph_order_gemma3
  graph_order_gemma3_pictures
  graph_order_h100
  graph_order_h100_deepseek
  graph_order_h100_deepseek4
  graph_order_h100_deepseek4_four
  graph_order_h100_deepseek4_four_drafts
  graph_order_h100_deepseek_head
  graph_order_h100_qwen36
  graph_order_h100_qwen36_fp8
  graph_order_h100_qwen36_fp8_drafts
  graph_order_mi210_drafter
  graph_order_two
  open_h100
  struct_tables
  unserved
)
usage() { echo "usage: run.sh [--part K/N] [[--most N] --edited FILE.. | --server | --no-run] | --by-hand [--edited FILE..] | --joined LOG.. | --times" >&2; exit 2; }
if [ "${1:-}" = --by-hand ]; then
  by_hand_alone=1; shift
  [ $# = 0 ] || [ "$1" = --edited ] || usage
fi
if [ "${1:-}" = --part ]; then
  [[ ${2:-} =~ ^([1-9])/([1-9])$ ]] && [ "${BASH_REMATCH[1]}" -le "${BASH_REMATCH[2]}" ] || usage
  part=${BASH_REMATCH[1]} parts=${BASH_REMATCH[2]}; shift 2
fi
if [ "${1:-}" = --most ]; then
  [[ ${2:-} =~ ^[1-9][0-9]?$ ]] && [ "${3:-}" = --edited ] || usage
  most=$2; shift 2
fi
case "${1:-}" in
  --joined) [ $# -gt 1 ] && [ "$parts" = 1 ] || usage; shift; joined=("$@") ;;
  --edited) only=1; shift; edited=("$@") all=() ;;
  --no-run) warm=1 gargs=(--no-run) ;;
  --server) gargs=(--server) ;;
  "") ;;
  --times)
    { grep '^#' "$times"; LC_ALL=C sort "${CARGO_TARGET_DIR:-$ws/target}/fake-driver/test-seconds-all" | while IFS=$'\t' read -r f s; do
      [ ! -f "$ws/${f%/*}/tests/${f##*/}.rs" ] || printf '%s\t%s\n' "$f" "$s"
    done; } > "$times.new" && mv "$times.new" "$times"; exit ;;
  *) usage ;;
esac
out=$(mktemp -d)
trap 'wait; rm -rf "$out"' EXIT  # no cargo of ours outlives this
while IFS= read -r f; do
  dir=${f%/tests/*} t=${f##*/}
  [ ! -f "$dir/Cargo.toml" ] || printf '%s/%s\n' "${dir#"$ws/"}" "${t%.rs}"
done > "$out/all" < <(grep -rlE "cfg\(.*$cfg" --include='*.rs' "${pretend_tops[@]}" 2> /dev/null | grep -E '/tests/[^/]+\.rs$' | LC_ALL=C sort)
[ -s "$out/all" ] || { echo "fake-driver: no test file names cfg($cfg): this step checks nothing" >&2; exit 2; }
if [ "${#joined[@]}" -gt 0 ]; then
  exec python3 -c 'import re, sys
every, ran, dealt, bad = set(open(sys.argv[1]).read().split()), set(), set(), []
for log in sys.argv[2:]:
    text = open(log, errors="replace").read()
    asked = re.findall(r"(?m)^fake-driver: part (\d) of (\d) asks, dealt by (\w+): (.*)$", text)
    ok = re.findall(r"(?m)^fake-driver: ok: part (\d) of (\d), ", text)
    if len(asked) != 1 or ok != [asked[0][:2]]:
        bad.append(f"{log}: not the log of one part that ended ok")
        continue
    ran |= set(asked[0][3].split())
    dealt.add(asked[0][2])
bad += [f"in no part: {f}" for f in sorted(every - ran)]
for b in bad: print(f"fake-driver: {b}")
print(("fake-driver: FAILED: " if bad else "fake-driver: ok: ") + f"{len(every & ran)} of {len(every)} test files ran in {len(sys.argv) - 2} parts, dealt by {len(dealt)} list(s)")
sys.exit(bool(bad))' "$out/all" "${joined[@]}"
fi
# seconds_of: python, read([FILE..]): a file's number, its seconds or its GB, from the first of these files that has it; and from how many GB on a file is a large one.
seconds_of='import os, sys
large_gb = 8
def read(paths):
    took = {}
    for p in paths:
        for l in open(p, errors="replace") if os.path.exists(p) else ():
            f, _, s = l.rstrip("\n").partition("\t")
            if s.isascii() and s.replace(".", "", 1).isdigit(): took.setdefault(f, float(s))
    return took
'
# takes: python, every file that these files (from the repository root) compile, and by which: `#[path]`, `include!`, and `mod x;` with its file beside.
takes='import os, re, sys
def takes(root, todo):
  todo, seen, out = list(todo), set(), set()
  while todo:
    f = todo.pop()
    if f in seen or not os.path.isfile(os.path.join(root, f)): continue
    seen.add(f)
    text, d = re.sub(r"(?m)^\s*//.*$", "", open(os.path.join(root, f), errors="replace").read()), os.path.dirname(f)
    named = [os.path.normpath(os.path.join(d, a or b)) for a, b in re.findall(r"#\[path\s*=\s*\"([^\"]+)\"\]|\binclude!\s*\(\s*\"([^\"]+)\"", text)]
    for x in re.findall(r"(?m)^\s*(?:#\[[^\]\n]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", text):
        for near in (d, f[:-len(".rs")]):
            named += [g for g in (f"{near}/{x}.rs", f"{near}/{x}/mod.rs") if os.path.isfile(os.path.join(root, g))]
    out |= {(g, f) for g in named if g != f}
    todo += named
  return out
'
taken_by="$takes"'
out = takes(sys.argv[1], sys.stdin.read().split("\n")[:-1])
print("".join(f"{a}\t{b}\n" for a, b in sorted(out, key=lambda x: (x[0].encode(), x[1].encode()))), end="")'
# FAKE_DRIVER_SERVERS=1, for a machine without the memory for two large servers: a program that is its own server (tests/support/own_server.rs) runs its tests one behind the other, and `test-memory-one-server` says
# what the large ones take then.
if [ "${FAKE_DRIVER_SERVERS:-}" = 1 ]; then
  cat "$here/test-memory-one-server" "$memory" > "$out/memory" || { echo "fake-driver: FAILED: no list of what a file takes with one server at a time" >&2; exit 1; }
  memory=$out/memory  # of two lines for a file the first counts
fi
# FAKE_DRIVER_ROOM_GB=N, for a machine with less memory than some of the files take: those over N GB by `test-memory` are left out of the whole list, each by its name, before the parts are dealt.
if [ -n "${FAKE_DRIVER_ROOM_GB:-}" ]; then
  python3 -c "$seconds_of"'
holds, room = read([sys.argv[1]]), float(sys.argv[2])
files = open(sys.argv[3]).read().split("\n")[:-1]
left = [f for f in files if holds.get(f, 0) > room]
with open(sys.argv[3], "w") as out: out.writelines(f + "\n" for f in files if f not in left)
print(f"fake-driver: NOT RUN HERE: {len(left)} of {len(files)} test files, which take more than {room:g} GB of memory: " + " ".join(f"{f} ({holds[f]:g})" for f in left))' \
    "$memory" "$FAKE_DRIVER_ROOM_GB" "$out/all" || { echo "fake-driver: FAILED: no list of the files that fit into $FAKE_DRIVER_ROOM_GB GB" >&2; exit 1; }
fi
# FAKE_DRIVER_CALLERS=1, with --by-hand --edited: something public changes that a program of the pretend card says (tools/callers.py), so all of them are compiled, whatever they take in.
callers=0; [ "$by_hand_alone$only${FAKE_DRIVER_CALLERS:-0}" != 111 ] || callers=1
cp "$out/all" "$out/every"
names_of() { printf '%s\n' "$@" | paste -sd '|' | sed 's/|/\\|/g'; }  # these cfgs as a pattern of grep
# The crates that a cfg changes and of which a source is edited, for --by-hand: their plain build says nothing of what stands behind it. This crate has its programs.
hand_crates=()
if [ "$by_hand_alone$only" = 11 ]; then
  mapfile -t hand_crates < <(for f in "${edited[@]}"; do
    [[ $f == coral/*.rs ]] || continue
    d=${f#coral/}; while [[ $d == */* ]]; do d=${d%/*}; [ ! -f "$ws/$d/Cargo.toml" ] || { [[ $f == "coral/$d/tests/"* ]] || sed -n 's/^name = "\(.*\)"$/\1/p' "$ws/$d/Cargo.toml" | head -n 1; break; }; done
  done | LC_ALL=C sort -u | grep -vx coral-fake-driver | grep -xFf <(pretend_crates "$(names_of "${by_hand[@]}" "$cfg")"))
fi
if [ "$only" = 1 ]; then
  while IFS= read -r f; do echo "$ws/${f%/*}/tests"; done < "$out/all" | LC_ALL=C sort -u > "$out/dirs"
  # The files of other directories that a test compiles by path, as the edited files are named: from the repository root.
  grep -rHoE '#\[path = "[^"]+"\]' --include='*.rs' $(cat "$out/dirs") | while IFS= read -r l; do
    f=${l#*\"}; realpath -m --relative-to="$ws/.." "$(dirname "${l%%:*}")/${f%\"*}"
  done | LC_ALL=C sort -u > "$out/by_path"
  # And every file that such a file compiles in turn, through any number of files: "<file> <the file that takes it in>" a line.
  python3 -c "$taken_by" "$ws/.." < "$out/by_path" > "$out/deeper" || { echo "fake-driver: FAILED: what the files taken in by path compile in turn was not read" >&2; exit 1; }
  # A file of `scope` is not one of them: the backend's source runs everything, also when a test takes it in by path.
  taken_in() { local d; for d in $scope; do [[ $1 != "coral/$d/"* ]] || return 1; done; { cat "$out/by_path"; cut -f1 "$out/deeper"; } | grep -xF -- "$1" > /dev/null; }
  # A Rust file in the tests folder of a crate that has such a test file: one itself, a file of one (std/drivers/cuda/tests/opening/cases.rs), or none of theirs.
  in_tests() { local d; [[ $1 == coral/*.rs ]] || return 1; while IFS= read -r d; do [[ "$ws/${1#coral/}" != "$d/"* ]] || return 0; done < "$out/dirs"; return 1; }
  hit=""
  for d in $scope; do
    for f in ${edited[@]+"${edited[@]}"}; do case "$f" in "coral/$d/"*) hit+=" $d"; break ;; esac; done
  done
  for f in ${edited[@]+"${edited[@]}"}; do if taken_in "$f"; then hit+=" $f (a test compiles it by path)"; elif in_tests "$f"; then hit+=" $f"; fi; done
  [ -n "$hit" ] || [ $((${#hand_crates[@]} + callers)) -gt 0 ] || { echo "fake-driver: not run: no edited file is in $scope, and no test compiles one by path"; exit 0; }
  echo "fake-driver: run for$hit"
  own=coral/tests/fake-driver/tests names="" narrow=1 scoped=0
  for f in "${edited[@]}"; do
    in_scope=0; for d in $scope; do [[ $f != "coral/$d/"* ]] || in_scope=1; done
    ! { taken_in "$f" || in_tests "$f"; } || { names+="$f"$'\n'; [ "$in_scope" = 0 ] || scoped=1; continue; }
    [ "$in_scope" = 1 ] && [[ $f != "$own/"*.md ]] || continue
    [ "$most$by_hand_alone" = 00 ] || { others=1; continue; }  # under a limit the request's own test files run all the same, and --by-hand asks the programs that take an edited file in
    narrow=0; break
  done
  # An edit of this crate's library has its build, so its clippy, and its own tests, whether a test file runs or none.
  for f in "${edited[@]}"; do [[ $f != coral/tests/fake-driver/src/*.rs ]] || library_too=1; done
  no_hand="fake-driver: not run: no program that the cfgs of runs by hand change takes an edited file in"
  if [ "$by_hand_alone" = 1 ] && [ -z "$names" ]; then
    [ $((${#hand_crates[@]} + callers)) -gt 0 ] || { echo "$no_hand"; exit 0; }
    narrow=0 narrowed=1; : > "$out/all"  # the crates alone
  fi
  [ "$others" = 0 ] || [ "$by_hand_alone" = 1 ] || echo "fake-driver: left: every test file that does not run here, for an edit in $(printf '%s\n' $hit | grep -xFf <(printf '%s\n' $scope) | paste -sd ' ')"
  if [ "$narrow" = 1 ]; then
    [ -n "$names" ] || [ "$library_too" = 1 ] || { [ "$others" = 1 ] || echo "fake-driver: not run: only text beside the tests is edited"; exit 0; }
    # name_of FILE: the word that another file takes it in by.
    name_of() { local n=${1%.rs}; case "$n" in */mod | */main) n=${n%/*} ;; esac; echo "${n##*/}"; }
    sed "s|^coral/|$ws/|; /^\$/d" <<< "$names" | LC_ALL=C sort -u > "$out/reached"
    find $(cat "$out/dirs") -name '*.rs' | LC_ALL=C sort > "$out/sources"
    cut -f1 "$out/deeper" | grep -vxFf "$out/by_path" | sed "s|^coral/|$ws/|" | awk 'NR == FNR { dirs[$0]; next } { for (d in dirs) if (index($0, d "/") == 1) next; print }' "$out/dirs" - > "$out/no_name"
    before=0
    while [ "$(wc -l < "$out/reached")" -gt "$before" ]; do
      before=$(wc -l < "$out/reached")
      # A file goes by its exact takers in `deeper`, and by its name too when a test names it itself or it lies in a tests folder (a test names it, and
      # another file takes it in as well). Any other goes by its takers alone: its name may be that of another file.
      { sed "s|^$ws/|coral/|" "$out/reached" | LC_ALL=C join -t $'\t' -o 2.2 - "$out/deeper" | sed "s|^coral/|$ws/|"; } > "$out/takers"
      words=$(grep -vxFf "$out/no_name" "$out/reached" | while IFS= read -r f; do name_of "$f"; done | LC_ALL=C sort -u | paste -sd '|')
      { cat "$out/reached" "$out/takers"; [ -z "$words" ] || xargs -d '\n' grep -lE "\bmod ($words);|[\"/]($words)(\.rs|/mod\.rs|/main\.rs)\"" < "$out/sources"; } | LC_ALL=C sort -u > "$out/more"
      mv "$out/more" "$out/reached"
    done
    while IFS= read -r f; do ! grep -qxF "$ws/${f%/*}/tests/${f##*/}.rs" "$out/reached" || echo "$f"; done < "$out/all" > "$out/some"
    mapfile -t by_hand_some < <(for n in "${by_hand_tests[@]}"; do ! grep -qE "/$own/$n(\.rs$|/)" "$out/reached" || echo "$n"; done)
    [ "$by_hand_alone" = 0 ] || [ ${#by_hand_some[@]} -gt 0 ] || [ $((${#hand_crates[@]} + callers)) -gt 0 ] || [ -s "$out/some" ] || { echo "$no_hand"; exit 0; }  # also for a file that no test takes in, of which a run of the tests asks all
    if [ "$most" -gt 0 ] && [ "$(wc -l < "$out/some")" -gt "$most" ]; then
      cp "$out/some" "$out/taking"
      # Its own: the file itself, or one of the folder of its name.
      while IFS= read -r f; do at="coral/${f%/*}/tests/${f##*/}"; [[ $'\n'$names != *$'\n'"$at.rs"$'\n'* && $'\n'$names != *$'\n'"$at/"* ]] || echo "$f"; done < "$out/taking" > "$out/some"
      if [ "$(wc -l < "$out/some")" -gt "$most" ]; then
        cp "$out/some" "$out/own"
        python3 -c "$seconds_of"'
took, files = read([sys.argv[1]]), open(sys.argv[2]).read().split("\n")[:-1]
known = [took[f] for f in files if f in took]
average, have, fit = sum(known) / len(known) if known else 1.0, 0.0, set()
for f in sorted(files, key=lambda f: (took.get(f, average), f)):
    have += took.get(f, average)
    if have > int(sys.argv[3]) * int(sys.argv[4]): break
    fit.add(f)
print("".join(f + "\n" for f in files if f in fit), end="")' "$times" "$out/own" "$own_s" "$lanes" > "$out/some" || { echo "fake-driver: FAILED: no list of the edited test files that fit" >&2; exit 1; }
        [ "$(wc -l < "$out/some")" -eq "$(wc -l < "$out/own")" ] || echo "fake-driver: left: edited themselves, and over ${own_s} s with the others by their own times: $(grep -vxFf "$out/some" "$out/own" | sed 's|^tests/fake-driver/||' | paste -sd ' ')"
      fi
      # Each other edited file is compiled once all the same, by the quickest program that takes it in: else an edit of a shared file that breaks one of the programs
      # that are left here would be compiled nowhere by the check.
      python3 -c "$seconds_of$takes"'
root, times, taking, some, own, most, own_s = *sys.argv[1:6], int(sys.argv[6]), int(sys.argv[7])
lines = lambda f: open(f).read().split("\n")[:-1] if os.path.exists(f) else []
edited = {f for f in sys.stdin.read().split("\n") if f}
compiles = lambda f: {x for x, _ in takes(root, ["coral/%s/tests/%s.rs" % tuple(f.rsplit("/", 1))])} & edited
took, runs, mine = read([times]), lines(some), set(lines(own))
left = [f for f in lines(taking) if f not in mine and f not in runs]
known = [took[f] for f in lines(taking) if f in took]
average, have, out = sum(known) / len(known) if known else 1.0, 0.0, []
done = set().union(*map(compiles, runs)) if runs else set()
for f in sorted(left, key=lambda f: (took.get(f, average), f)):
    if len(out) == most or have + took.get(f, average) > own_s: break
    if new := compiles(f) - done:
        done |= new; have += took.get(f, average); out.append(f)
print("".join(f + "\n" for f in out), end="")' "$ws/.." "$times" "$out/taking" "$out/some" "$out/own" "$most" "$own_s" <<< "$names" > "$out/once" || { echo "fake-driver: FAILED: no program was found for the edited files that several take in" >&2; exit 1; }
      [ ! -s "$out/once" ] || { echo "fake-driver: over the $most, each the quickest that takes an edited file in: $(sed 's|^tests/fake-driver/||' "$out/once" | paste -sd ' ')"; LC_ALL=C sort -o "$out/some" "$out/some" "$out/once"; }
      grep -vxFf "$out/some" "$out/taking" > "$out/left" || true  # an empty list of patterns takes nothing out
      [ ! -f "$out/own" ] || { grep -vxFf "$out/own" "$out/left" > "$out/left.new"; mv "$out/left.new" "$out/left"; }
      [ ! -s "$out/left" ] || echo "fake-driver: left: $(wc -l < "$out/left") test files that take an edited file in, over the $most that run here: $(sed 's|^tests/fake-driver/||' "$out/left" | paste -sd ' ')"
      all_left=1
    fi
    # A program that is empty without the cfg needs its line in Cargo.toml. The test that compares the two runs for every edit of a program, over the limit too:
    # else the check of a request that brings a new one would ask it nowhere, and only main would see a line that is missing.
    rows=tests/fake-driver/which_run_here
    if grep -qE "^$own/[^/]+(\.rs|/main\.rs)$" <<< "$names" && grep -qxF "$rows" "$out/all"; then echo "$rows" | cat - "$out/some" | LC_ALL=C sort -u -o "$out/some"; fi
    # A file of `scope` that no test takes in runs them all, but not under a limit: then no program is the request's own.
    if [ ! -s "$out/some" ] && [ $((${#hand_crates[@]} + callers)) = 0 ] && [ "${#by_hand_some[@]}$library_too" = 00 ] && [ "$all_left" = 0 ] && { [ "$scoped" = 0 ] || [ "$most" -gt 0 ]; }; then
      [ "$others" = 1 ] || echo "fake-driver: not run: no edited file is one of the test files, and none takes one in"; exit 0
    fi
    if [ -s "$out/some" ] || [ $((${#hand_crates[@]} + callers)) -gt 0 ] || [ "${#by_hand_some[@]}$library_too" != 00 ] || [ "$all_left" = 1 ]; then
      echo "fake-driver: only test files, or files that tests compile by path, are edited: $(wc -l < "$out/some") of $(wc -l < "$out/all") are one or take one in; coral-main-fake-driver runs all"
      mv "$out/some" "$out/all"; narrowed=1
    fi
  fi
fi
# place_in FILE: where the first error of a build's output FILE is.
place_in() { awk '/^error/ { e = 1 } e && /^ *--> / { sub(/^ *--> /, ", first at "); print; exit }' "$1"; }
# On stdout, as what the programs said: from a pipe of its own the line that says why can come into the middle of a long log, far before its end.
failed() { echo "fake-driver: FAILED: $1; run it: bash coral/tests/fake-driver/run.sh$([ "$parts" = 1 ] || echo " --part $part/$parts")"; exit 1; }
overfull() { awk -v n="$(nproc --all)" '{ exit !($2 > n) }' "${FAKE_DRIVER_LOADAVG:-/proc/loadavg}"; }
no_answer() { read -r a b _ < /proc/loadavg; echo "fake-driver: CUT: $1; load $a, $b over 5 minutes, on $(nproc --all) CPUs; run it: bash coral/tests/fake-driver/run.sh$([ "$parts" = 1 ] || echo " --part $part/$parts")"; exit 3; }
# stopped WHAT FILE: a limit stopped WHAT, whose output is FILE. An error of the compiler in it is a failure all the same: cargo prints one and then waits
# for what still compiles. "could not compile" and "failed to run" alone are none: a compiler that the limit killed makes cargo say so.
stopped() {
  local e; e=$(grep -E '^error(\[E[0-9]+\])?:' "$2" | grep -vE '^error: (could not compile|failed to run|build failed)' | head -n 1)
  [ -z "$e" ] || failed "$1; before that it had: $e"
  no_answer "$1"
}
# The files of this part: first those of `large_gb` and more, each to the part that has the least memory by its seconds yet, then the others, the longest first, each to the part that has the fewest seconds yet.
python3 -c "$seconds_of"'
part, parts, times, files, memory = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], open(sys.argv[4]).read().split("\n")[:-1], sys.argv[5]
took, holds = read([times]), read([memory])
known = [took[f] for f in files if f in took]
average = sum(known) / len(known) if known else 1.0
have, held = [0.0] * parts, [0.0] * parts
weight = lambda f: holds[f] * took.get(f, average) if holds.get(f, 0) >= large_gb else 0
for f in sorted(files, key=lambda f: (-weight(f), -took.get(f, average), f)):
    least = held.index(min(held)) if weight(f) else have.index(min(have))
    have[least] += took.get(f, average)
    held[least] += weight(f)
    if least == part - 1: print(f)' "$part" "$parts" "$times" "$out/all" "$memory" | LC_ALL=C sort > "$out/files" || failed "no list of this part's test files"
[ "$parts" = 1 ] || echo "fake-driver: part $part of $parts asks, dealt by $(cat "$out/all" "$times" "$memory" 2> /dev/null | sha256sum | cut -c1-12): $(paste -sd ' ' "$out/files")"
files=$(wc -l < "$out/files")
[ "$files" -gt 0 ] || [ "$narrowed" = 1 ] || { echo "fake-driver: part $part of $parts has no test file: this step checks nothing" >&2; exit 2; }
# Of --by-hand: the programs of the pretend card that take an edited file in, when they are more than the five that a check runs whatever they take; not those that the cfgs of runs by hand change too.
pretend_some=()
[ "$by_hand_alone$narrowed" != 11 ] || mapfile -t pretend_some < <(sed -n 's|^tests/fake-driver/||p' "$out/files" | grep -vxFf <(printf '%s\n' "${by_hand_tests[@]}"))
[ ${#pretend_some[@]} -gt 5 ] || pretend_some=()
[ "$callers" = 0 ] || mapfile -t pretend_some < <(sed -n 's|^tests/fake-driver/||p' "$out/every" | grep -vxFf <(printf '%s\n' "${by_hand_tests[@]}"))
by_hand_here=0  # whether this run has the check of what the by-hand cfgs hide
[ "$part" != "$parts" ] || { [ "$narrowed" = 1 ] && [ $((${#by_hand_some[@]} + ${#hand_crates[@]} + ${#pretend_some[@]})) = 0 ]; } || by_hand_here=1
if [ "$by_hand_here$by_hand_alone${FAKE_DRIVER_BY_HAND:-1}" = 100 ]; then by_hand_here=0; echo "fake-driver: apart: what the cfgs of runs by hand hide: run.sh --by-hand, a job of its own, has it"; fi
[ "$by_hand_alone$by_hand_here" != 10 ] || { echo "$no_hand"; exit 0; }
declare -A crates=() tests=()
while IFS= read -r f; do
  crates[$(sed -n 's/^name = "\(.*\)"$/\1/p' "$ws/${f%/*}/Cargo.toml" | head -n 1)]=1
  tests[${f##*/}]=1
done < "$out/files"
for t in "${!tests[@]}"; do args+=(--test "$t"); done
for c in "${!crates[@]}"; do args+=(-p "$c"); done
[ -z "${crates[coral-fake-driver]+x}" ] || args+=("${pretend_server[@]}")
# Made here: two cargos that both create a missing target directory race, and one fails.
mkdir -p "${CARGO_TARGET_DIR:-$ws/target}/fake-driver/"{plain,probe}
over() { [ "$1" -eq 124 ] || [ "$1" -eq 137 ]; }  # what `timeout` gives for a command it stopped
# limit SECONDS COMMAND..: no limit to warm a directory, which runs on idle CPU only.
limit() { if [ "$warm" = 1 ]; then shift; "$@"; else timeout --kill-after=10 "$@"; fi; }
work_s=$((build_s * 16)) clock_s=$((build_s * 3)); build_limit="its limit of $work_s s of processor time or $clock_s s of the clock"
limit_build() { limit "$clock_s" python3 "$here/work_limit.py" "$work_s" "$@"; }
folder="$pretend_target/fake-driver"
# cargo holds these locks while it builds, the first in the folder that all builds share. They are taken in cargo's own order (1.96, layout.rs: build, then .cargo-lock, then artifact): in another one this
# and a cargo that starts each hold what the other waits for. A folder that is not free within the build's limit is a failure by its own name.
folder_is_free() {
  local d="$folder/debug"; mkdir -p "$d" "$pretend_target/debug"
  timeout --kill-after=10 "$build_s" flock "$pretend_target/debug/.cargo-build-lock" flock "$d/.cargo-lock" flock "$d/.cargo-artifact-lock" true ||
    failed "another build held $pretend_target for $build_s s"
}
guarded="" checked=(true)
[ "$part" != "$parts" ] || [ "$narrowed" = 1 ] || guarded=", the served-build guard refuses a build with the cfg" checked=(bash "$ws/tests/ffi-fakes/served_guard_check.sh" ${gargs[@]+"${gargs[@]}"})
probed=""
[ "$by_hand_here" = 0 ] || probed=", what the cfgs of runs by hand hide compiles"
# hand_flags WITH_THE_FAKE(1|0): cargo's settings that give the cfgs to the crates alone whose Rust text names one (as pretend_build.sh does), in $hand. Given to every crate (RUSTFLAGS) they compile the whole tree a
# second time, 176 crates in 250 to 290 s; so it is about 30, and all others are those that a plain clippy has checked in the same folder.
hand_flags() {
  local c p flags names
  names=$(names_of "${by_hand[@]}" $([ "$1" = 0 ] || echo "$cfg"))
  flags=$(printf '"--cfg","%s",' "${by_hand[@]}" $([ "$1" = 0 ] || echo "$cfg"))
  hand=(env __CARGO_TEST_CHANNEL_OVERRIDE_DO_NOT_USE_THIS=nightly cargo clippy -Zprofile-rustflags --manifest-path "$ws/Cargo.toml" --keep-going --target-dir "$hand_dir")
  for c in $(pretend_crates "$names"); do
    for p in dev test; do hand+=(--config "profile.$p.package.$c.rustflags=[${flags%,}]"); done
  done
}
hand_dir=${FAKE_DRIVER_HAND_DIR:-${CARGO_TARGET_DIR:-$ws/target}/fake-driver/probe}
# Up to six pieces under one limit, from the start of the first: the two crates of the cards' kernels (not when test files alone are edited), the programs on the fake, and the
# same programs as a card gets them, without the cfg of the fake: what stands behind `not(coral_fake_driver)` is compiled nowhere else. Those that cargo starts for this script alone have no such half. Then, for --by-hand, the
# edited crates that a cfg changes, on both sides, and the pretend card's programs, of which only an error counts: their findings of clippy were never asked. One that is red stops none of the others, a cut
# names the piece it hit, and what was not compiled.
if [ "$by_hand_here" = 1 ]; then
  on_fake=("${by_hand_tests[@]}") more=(-p coral-simt-capture -p coral-cli -p coral-server-command --lib --bin replay_cost --bin coral)
  if [ "$narrowed" = 1 ]; then
    on_fake=(${by_hand_some[@]+"${by_hand_some[@]}"}) more=()
    probed+=" in $(paste -sd ' ' <<< "$(printf '%s\n' ${by_hand_some[@]+"${by_hand_some[@]}"} ${hand_crates[@]+"${hand_crates[@]}"} | sed '/^$/d')")"
    [ ${#pretend_some[@]} = 0 ] || probed+=" and ${#pretend_some[@]} programs of the pretend card"
  fi
  mapfile -t on_card < <(for n in ${on_fake[@]+"${on_fake[@]}"}; do grep -A 1 -xF "name = \"$n\"" "$here/Cargo.toml" | grep -qF only-by-run-sh || echo "$n"; done)
fi
# by_hand_check: runs it; its exit code goes to $out/probe.rc.
by_hand_check() {
  local rc=0 r t0=$SECONDS left piece asks hand of_crates cut=()
  : > "$out/probe"
  [ "$by_hand_here" = 1 ] || { echo 0 > "$out/probe.rc"; return; }  # nothing of it is asked in this run
  of_crates=($(printf -- '-p %s ' ${hand_crates[@]+"${hand_crates[@]}"}))
  [[ " ${hand_crates[*]-} " != *" coral-server-command "* && " ${hand_crates[*]-} " != *" coral-cli "* ]] || of_crates+=(--features coral-server-command/unverified-test-build)
  for piece in "the cards' kernels" "the programs on the fake" "the programs on a card" "the edited crates, with the fake" "the edited crates, for a card" "the pretend card's programs"; do
    case $piece in
      "the edited"*) [ ${#hand_crates[@]} -gt 0 ] || continue; if [[ $piece == *fake ]]; then hand_flags 1; else hand_flags 0; fi; asks=("${of_crates[@]}") ;;
      *"card's programs") [ ${#pretend_some[@]} -gt 0 ] || continue; hand_flags 1; asks=("${pretend_server[@]}" -p coral-fake-driver $(printf -- '--test %s ' "${pretend_some[@]}"))
        hand=("${hand[@]//\.coral-fake-driver.rustflags=[/.coral-fake-driver.rustflags=[\"--cap-lints\",\"warn\",}") ;;
      *kernels) [ "$narrowed" = 0 ] || continue; hand_flags 1; asks=(-p coral-kernel-h100 -p coral-kernel-mi210 --lib) ;;
      *fake) [ ${#on_fake[@]} -gt 0 ] || continue; hand_flags 1; asks=("${pretend_server[@]}" -p coral-fake-driver ${more[@]+"${more[@]}"} $(printf -- '--test %s ' "${on_fake[@]}")) ;;
      *) [ ${#on_card[@]} -gt 0 ] || continue; hand_flags 0; asks=(--features coral-server-command/unverified-test-build -p coral-fake-driver $(printf -- '--test %s ' "${on_card[@]}")) ;;
    esac
    [ ${#cut[@]} -gt 0 ] || echo ", in its piece '$piece'," > "$out/probe.piece"
    left=$((build_s - (SECONDS - t0)))  # `timeout 0` would be no limit; a run that warms the folder has none
    if [ "$warm" = 0 ] && [ $((left < 1 || ${#cut[@]} > 0)) = 1 ]; then rc=124; cut+=("$piece"); continue; fi
    limit "$left" "${hand[@]}" "${asks[@]}" -- -D warnings >> "$out/probe" 2>&1; r=$?
    if over "$r"; then rc=$r; cut+=("$piece"); continue; fi
    [ "$rc" != 0 ] || rc=$r
  done
  [ ${#cut[@]} = 0 ] || echo "fake-driver: NOT COMPILED: $(paste -sd ';' <<< "$(printf '%s\n' "${cut[@]}")")" >> "$out/probe"
  echo "$rc" > "$out/probe.rc"
}
[ "$warm" = 0 ] || { by_hand_check & }
# Its end: its output, and a failure by its name. It runs here, but for a run that warms the folders: there it began beside the build.
by_hand_ends() {
  if [ "$warm" = 1 ]; then wait; else by_hand_check; fi
  cat "$out/probe"
  local rc; rc=$(cat "$out/probe.rc" 2> /dev/null)
  [[ $rc =~ ^[0-9]+$ ]] || rc=1
  if over "$rc"; then stopped "the check under the cfgs of runs by hand$(cat "$out/probe.piece") was stopped at its $build_s s limit" "$out/probe"; fi
  [ "$rc" -eq 0 ] || failed "the check under the cfgs of runs by hand (${by_hand[*]}), cargo exit $rc$(place_in "$out/probe")"
}
# The library's own tests, after the build of the others in the same folder. The line `Running` is the one that a test file has: the bar reads which files ran by it.
library_here=0 with_library=""
[ "$part" != "$parts" ] || { [ "$narrowed" = 1 ] && [ "$library_too" = 0 ]; } || library_here=1 with_library=", its library's own tests and clippy"
library_ends() {
  [ "$library_here" = 1 ] || return 0
  local rc no_run=(); [ "$warm" = 0 ] || no_run=(--no-run)
  limit "$build_s" "${pretend_cargo[@]}" test "${pretend[@]}" "${pretend_server[@]}" -p coral-fake-driver --lib ${no_run[@]+"${no_run[@]}"} > "$out/library" 2>&1
  rc=$?
  sed 's|^ *Running unittests src/lib.rs (|     Running tests/fake-driver/src/lib.rs (|' "$out/library"
  if over "$rc"; then stopped "the build and the tests of the library were stopped at $build_s s" "$out/library"; fi
  [ "$rc" -eq 0 ] || failed "the library under cfg($cfg), its clippy or its own tests, cargo exit $rc$(place_in "$out/library")"
  [ "$warm" = 1 ] || grep -q '^running [1-9]' "$out/library" || failed "the library ran no test of its own under cfg($cfg)"
}
if [ "$by_hand_alone" = 1 ]; then by_hand_ends; echo "fake-driver: ok: $files test files would run, none asked${probed}"; exit 0; fi
if [ "$files" = 0 ]; then  # no test file of this part takes an edited file in
  [ "$library_here" = 0 ] || folder_is_free
  library_ends
  by_hand_ends
  echo "fake-driver: ok: part $part of $parts, no test file to run$with_library$probed"; exit 0
fi
[ "$warm" = 1 ] || folder_is_free
# cargo's messages say where each test binary is; its errors and progress are printed as ever.
limit_build "${pretend_cargo[@]}" test "${pretend[@]}" --no-run --message-format=json-render-diagnostics "${args[@]}" 2>&1 > "$out/built" | tee "$out/said"
rc=${PIPESTATUS[0]}
# In a request's check (--most) a cut build leaves the run of its programs to main, but not whether they compile: `cargo check` of these programs, which makes no code, has to end green: else a request would pass
# with programs that nobody has compiled. An error is a failure, and so is a check that its own limit stops.
if over "$rc" && [ "$most" -gt 0 ]; then
  echo "fake-driver: the build was stopped at $build_limit; do these programs compile? cargo check of them alone, up to the same"
  limit_build "${pretend_cargo[@]}" check "${pretend[@]}" "${args[@]}" > "$out/checked" 2>&1; crc=$?
  cat "$out/checked"
  if over "$crc"; then failed "the build was stopped at $build_limit, and so was cargo check of its programs: nobody knows whether they compile"; fi
  [ "$crc" -eq 0 ] || failed "the programs do not compile under cfg($cfg), cargo check exit $crc$(place_in "$out/checked")"
  echo "fake-driver: they compile (cargo check ended green)"
fi
if over "$rc"; then stopped "the build was stopped at $build_limit (no test had started)" "$out/said"; fi
[ "$rc" -eq 0 ] || failed "the build under cfg($cfg), cargo exit $rc$(place_in "$out/said")"
library_ends
limit "$build_s" "${checked[@]}" > "$out/guard" 2>&1
grc=$?
cat "$out/guard"
if over "$grc"; then stopped "served_guard_check.sh was stopped at the build's limit of $build_s s (no test had started)" "$out/guard"; fi
[ "$grc" -eq 0 ] || failed "served_guard_check.sh exit $grc: $(grep '^served-guard: ' "$out/guard" | tail -n 1)"
[ "$warm" = 0 ] || { by_hand_ends; exit 0; }
# One line a test file of this part: its crate's directory, its name, its binary. (Cargo also builds a file of that name of another crate.)
python3 -c 'import json, os, sys
ws, mine = sys.argv[1], set(open(sys.argv[2]).read().split("\n"))
for l in sys.stdin:
    try: m = json.loads(l)
    except ValueError: continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["target"]["kind"] == ["test"]:
        d, t = os.path.dirname(m["manifest_path"]), m["target"]["name"]
        if os.path.join(os.path.relpath(d, ws), t) in mine: print(d, t, m["executable"], sep="\t")' "$ws" "$out/files" < "$out/built" | LC_ALL=C sort > "$out/bins"
[ "$(wc -l < "$out/bins")" -eq "$files" ] || failed "$files test files, but cargo named $(wc -l < "$out/bins") test binaries"
# The same lines, each after its lot and its number, in the order they start in: lot by lot, the longest first. As many lots as it takes for each to be done in
# lot_s seconds by the times above, a file without one as an average one, three at most. The longest files stand in one lot: a lot lasts as long as its longest file
# (with one of them in each of the three the lots take far longer together than the lanes need). The large files alone (`large_gb`) are spread over the lots, each to the one that has the least memory
# by its seconds yet: in one lot they would wait for each other, for no more run at once than $most_gb hold.
kept="${CARGO_TARGET_DIR:-$ws/target}/fake-driver/test-seconds${all[0]:+-all}"
python3 -c "$seconds_of"'
import math
ws, kept, times, bins, lanes, lot_s, memory = *sys.argv[1:5], *map(int, sys.argv[5:7]), sys.argv[7]
took, holds = read([kept, times]), read([memory])
def name(l): d, t, _ = l.split("\t"); return os.path.join(os.path.relpath(d, ws), t)
def seconds(l): return took.get(name(l), float("inf"))
def gb(l): return max(1, math.ceil(holds.get(name(l), 1)))
files = sorted(enumerate(open(bins), 1), key=lambda x: -seconds(x[1]))
known = [s for _, l in files if (s := seconds(l)) != float("inf")]
average = sum(known) / len(known) if known else 1.0
total = sum(known) + average * (len(files) - len(known))
lots = [[] for _ in range(min(3, len(files), max(1, math.ceil(total / lanes / lot_s))))]
lasts = lambda l: seconds(l) if seconds(l) != float("inf") else average
filled, held, share = [0.0] * len(lots), [0.0] * len(lots), total / len(lots)
for n, l in sorted(files, key=lambda x: -gb(x[1]) * lasts(x[1])):
    if gb(l) >= large_gb:
        i = held.index(min(held))
        lots[i].append((n, l)); filled[i] += lasts(l); held[i] += gb(l) * lasts(l)
i = 0
for n, l in files:
    if gb(l) >= large_gb: continue
    while i < len(lots) - 1 and filled[i] + lasts(l) / 2 > share: i += 1
    lots[i].append((n, l)); filled[i] += lasts(l)
for i, lot in enumerate(filter(None, lots), 1):
    for n, l in sorted(lot, key=lambda x: -seconds(x[1])): print(i, n, gb(l), l, sep="\t", end="")' "$ws" "$kept" "$times" "$out/bins" "$lanes" "$lot_s" "$memory" > "$out/order" ||
  failed "no order for the test files"
lots=$(tail -n 1 "$out/order" | cut -f 1) took=0
declare -A holds=()  # by the process of a lane: the GB of its file
# In each lot the first file of the order that has room starts: a lane, and $most_gb for all that run. One that is alone always has room.
for ((lot = 1; lot <= lots; lot++)); do  # each has its own time, once the one before is through
  mapfile -t todo < <(awk -F'\t' -v lot="$lot" '$1 == lot' "$out/order")
  SECONDS=0
  while [ ${#todo[@]} -gt 0 ]; do
    busy=0 used=0 next=""
    for pid in $(jobs -rp); do busy=$((busy + 1)) used=$((used + ${holds[$pid]:-0})); done
    if [ "$busy" -lt "$lanes" ]; then
      for i in "${!todo[@]}"; do
        IFS=$'\t' read -r _ n gb dir t bin <<< "${todo[$i]}"
        if [ "$busy" = 0 ] || [ $((used + gb)) -le "$most_gb" ]; then next=$i; break; fi
      done
    fi
    [ -n "$next" ] || { wait -n; continue; }
    unset "todo[$next]"
    left=$((test_s - SECONDS))
    [ "$left" -gt 0 ] || { : > "$out/$n"; echo late > "$out/$n.rc"; continue; }
    # Said at once, for the output comes at the end: a job that is stopped from outside names the programs that ran and those that had ended.
    echo "fake-driver: begins ${dir#"$ws/"}/tests/$t.rs, ${#todo[@]} wait behind it"
    ( from=$EPOCHREALTIME
      cd "$dir" && timeout --kill-after=10 "$left" "$bin" ${all[@]+"${all[@]}"} > "$out/$n" 2>&1 < /dev/null
      rc=$?
      awk -v a="$from" -v b="$EPOCHREALTIME" 'BEGIN{printf "%d", b - a}' > "$out/$n.ran"
      echo "$rc" > "$out/$n.rc"
      echo "fake-driver: ended ${dir#"$ws/"}/tests/$t.rs, exit $rc after $(cat "$out/$n.ran") s"
      [ "$rc" -ne 0 ] || awk -v a="$from" -v b="$EPOCHREALTIME" -v f="${dir#"$ws/"}/$t" 'BEGIN{printf "%s\t%.1f\n", f, b - a}' > "$out/$n.s" ) &
    holds[$!]=$gb
  done
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n; done
  took=$((took + SECONDS))
done
n=0 late="" slow="" bad="" none="" red="" passed=0
while IFS=$'\t' read -r dir t bin; do
  n=$((n + 1)) f="${dir#"$ws/"}/tests/$t.rs"
  echo "     Running $f ($bin)"
  cat "$out/$n"
  rc=$(cat "$out/$n.rc" 2> /dev/null)
  [ "$rc" != late ] || { late+=" $f"; continue; }
  [[ $rc =~ ^[0-9]+$ ]] || rc=1  # its lane died before it had an exit code: whatever it printed, it did not pass
  if over "$rc"; then
    slow+=" $f ($(cat "$out/$n.ran") s)"
    # One that had nearly all of the time may hang, and one that printed a red test is red: the limit excuses neither.
    { [ "$(cat "$out/$n.ran")" -lt $((test_s * 9 / 10)) ] || overfull; } && ! grep -qE '^test .* \.\.\. FAILED$' "$out/$n" || red=1
  elif [ "$rc" -ne 0 ]; then bad+=" $f (exit $rc)"; fi
  over "$rc" || grep -q '^running [1-9]' "$out/$n" || { none+=" $f"; rm -f "$out/$n.s"; }
  passed=$((passed + $(awk '/^test result: ok\. /{n += $4} END{print n + 0}' "$out/$n")))
done < "$out/bins"
# The files that passed have a new time, the others keep theirs. In one step: two runs may share the directory.
[ -e "$kept" ] || : > "$kept"
cat "$out"/*.s "$kept" 2> /dev/null | awk -F'\t' '!seen[$1]++' > "$out/seconds" && cp "$out/seconds" "$kept.$$" && mv "$kept.$$" "$kept"
if [ -n "$slow$late" ]; then
  ends="the tests were stopped at $test_s s, all files of a lot together (lots: $lots; the build was done).${slow:+ Still running:$slow.}${late:+ Never started:$late.} $((files - $(wc -w <<< "$late") - $(grep -o ' s)' <<< "$slow" | wc -l))) of $files files had ended${bad:+, failed:$bad}"
  [ -z "$red$bad$none" ] || failed "limit: $ends"
  by_hand_ends  # it may fail, and then this is no cut
  no_answer "$ends; none failed"
fi
[ -z "$bad" ] || failed "a test under cfg($cfg), in$bad"
[ -z "$none" ] || failed "a test file ran no test under cfg($cfg):$none"
by_hand_ends
# A word, not a red, for the seconds go with the load: a request that adds tests to a program sees here that it nears the $test_s s. A few tests more can double a program's time, and then only
# the line below says so before main cuts the program.
if [ "${#edited[@]}" -gt 0 ]; then
  cat "$out"/*.s 2> /dev/null | LC_ALL=C sort | awk -F'\t' -v over="$long_s" -v most="$test_s" 'NR == FNR { if ($0 !~ /^#/) had[$1] = $2; next }
    $2 > over && !($1 in had && $2 <= 2 * had[$1]) { all = all (all ? ", " : "") $1 " " $2 " s, " ($1 in had ? had[$1] " before" : "no time before") }
    END { if (all) print "fake-driver: longer: " all "; the tests are stopped at " most " s: cut it in two" }' "$times" -
fi
echo "fake-driver: the longest, in s: $(cat "$out"/*.s | sort -t $'\t' -k2,2nr | head -n 5 | tr '\t\n' ' ,')"
echo "fake-driver: ok: $([ "$parts" = 1 ] || echo "part $part of $parts, ")$files test files, $passed tests in $took s$guarded$with_library$probed"
