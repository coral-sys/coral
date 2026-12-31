#!/usr/bin/env bash
# On the node, CPU only, after bootstrap-node.sh: unpack one stage tar (stage-kit.sh) into LEASE_ROOT/coral/<C> and
# build Coral's server at C. The same script serves main and branch builds.
#   bash node-build.sh STAGE_TAR [--no-cargo] [--jobs N]
# Steps (STATUS lines in <build>/STATUS, logs in <build>/logs/):
#   1. check the tar's MANIFEST.sha256, then lay out C, src/coral (its TREE_COMMIT stamp), bench/, code/;
#   2. cargo (skipped with --no-cargo), seeded from the newest other build's target dir (cp -a, never hard links). First the
#      crates from outside: Cargo.lock starts as coral/outside.lock, cargo adds our own crates to it, and an outside crate that is
#      not in that file, or is another one there, is refused (tools/outside_lock.py). A node without them in its cache downloads them; the
#      lock holds their checksums. Then
#      `cargo build --release --locked -p coral-cli --bin coral` with tools/served_rustc.sh in front of rustc for every
#      crate (it refuses planted controls, Verus' ghost cfgs and the fake driver, whatever sets them), then the
#      release tree check: `cargo tree` of coral-cli's normal dependencies with their features must name no test, development or
#      planted-control feature (test-support, dev-serve, hw-smoke, mutant, or any feature starting test-), so the binary
#      links nothing a test needs; only then the binary's record (served_build_guard.sh record) and the guard on both (binary: the
#      record matches, and the binary holds no fake-driver marker), and then the binary is kept as bin/coral-server-<C12>,
#      named by the commit it was built from, with its record beside it (.served) and the whole lock that it was built with (.Cargo.lock). A refused build leaves no record;
#   3. SHA256SUMS of the binaries, their records and locks.
# Exit 1 if the stage is broken, the build fails or is refused, the guard refuses the binary, or the release tree carries
# such a feature.
. "$(dirname "$0")/lease-lib.sh"
T=${1:?usage: node-build.sh STAGE_TAR [--no-cargo] [--jobs N]}; shift
CARGO=1 J=$(nproc)
while [ $# -gt 0 ]; do
  case $1 in --no-cargo) CARGO=0; shift ;; --jobs) J=$2; shift 2 ;; *) echo "node-build: unknown argument $1" >&2; exit 2 ;; esac
done
X=$(mktemp -d "$ROOT/up/.node-build.XXXXXX") || exit 1
trap 'rm -rf "$X"' EXIT
tar -xf "$T" -C "$X" || { echo "node-build: cannot unpack $T" >&2; exit 1; }
S=$X/stage
(cd "$S" && sha256sum -c --quiet MANIFEST.sha256) || { echo "node-build: $T fails its MANIFEST.sha256" >&2; exit 1; }
C=$(cat "$S/C"); [[ $C =~ ^[0-9a-f]{40}$ ]] || { echo "node-build: bad C in $T" >&2; exit 1; }
R=$ROOT/coral/$C
mkdir -p "$R"/{bin,logs}
st() { echo "STATUS $1 $2 $(date -u +%H:%M:%SZ) ${3:-}" | tee -a "$R/STATUS"; }
echo "$C" > "$R/C"
# Always the stage's own source: an edit made here is not what commit C says. With the time of now on every file (-m), cargo
# compiles the workspace again, so no object made here from another source or through another wrapper is taken.
rm -rf "$R/src" && mkdir -p "$R/src" && tar -xzmf "$S/src.tar.gz" -C "$R/src" || { st FAIL src; exit 1; }
# The tree is a copy without git: tools that need its commit read it from this stamp.
echo "$C" > "$R/src/coral/TREE_COMMIT" || { st FAIL stamp; exit 1; }
rm -rf "$R/bench" "$R/code" && cp -a "$S/bench" "$R/bench" && cp -a "$S/code" "$R/code" || { st FAIL layout; exit 1; }
cp "$S/MANIFEST.sha256" "$R/STAGE.sha256"
st ok layout "$(find "$R/code" -type f | wc -l) code objects"

if [ $CARGO = 1 ]; then
  unset RUSTUP_TOOLCHAIN   # before the first cargo: cargo and rustc are those of the toolchain that rust-toolchain.toml pins
  have cargo || { st FAIL cargo "no cargo on PATH (bootstrap-node.sh rust)"; exit 1; }
  if [ ! -d "$R/target" ]; then
    seed=$(ls -dt "$ROOT"/coral/*/target 2> /dev/null | grep -v "/$C/" | head -n 1)
    [ -n "$seed" ] && cp -a "$seed" "$R/target" && st ok seed "$seed"
  fi
  export CARGO_TARGET_DIR=$R/target CORAL_TOOL_COMMIT=$C   # outside git, build.rs reads the commit from here
  cd "$R/src/coral" || exit 1
  rm -f Cargo.lock
  if cp outside.lock Cargo.lock 2> "$R/logs/lock.log" && cargo metadata --format-version 1 2>> "$R/logs/lock.log" > /dev/null &&
    said=$("$PY" tools/outside_lock.py judge outside.lock Cargo.lock 2>> "$R/logs/lock.log"); then st ok lock "$said"
  else
    st FAIL lock "$(grep -m1 -E '^(outside_lock|error|cp): ?.*' "$R/logs/lock.log" || echo "no lock was made")"; exit 1
  fi
  # Every crate is compiled through tools/served_rustc.sh, which refuses planted controls, Verus' ghost cfgs and the fake
  # driver. All three names are set, so none is taken from the environment or from a cargo config. The
  # target dir may be a copy of another build's: its binary goes first, so the one kept below is the one built here.
  rm -f "$R"/target/release/coral{,.served} "$R/logs/guard.log"
  wrapper=$PWD/tools/served_rustc.sh
  if RUSTC=rustc RUSTC_WRAPPER="$wrapper" RUSTC_WORKSPACE_WRAPPER="$wrapper" \
    cargo build --release --locked -j "$J" -p coral-cli --bin coral > "$R/logs/server.log" 2>&1 &&
    [ -f "$R/target/release/coral" ]; then st ok server
  else
    st FAIL server "$(grep -m1 -oE 'served_rustc: .*' "$R/logs/server.log" || grep -m1 -E '^error' "$R/logs/server.log" ||
      echo "cargo left no target/release/coral")"; exit 1
  fi
  # The release tree check: no test or development feature, and no planted control's, anywhere in what the server binary links
  # or a build script of it runs.
  if ! cargo tree --locked -p coral-cli -e normal,build,features --prefix none > "$R/logs/tree.log" 2> "$R/logs/tree.err"; then
    st FAIL tree "cargo tree failed: $(head -n 1 "$R/logs/tree.err")"; exit 1
  fi
  # What a planted control's feature is called is written once, in the wrapper; this check does not run the wrapper. Only one
  # line of plain words is taken: a broken pattern would make grep fail, and then nothing be refused.
  names=$(sed -n "s/^PLANTED_FEATURES='\([a-z][a-z0-9_* -]*\)'\$/\1/p" "$wrapper" | sed 's/ /|/g; s/\*/[^"]*/g')
  [ -n "$names" ] && [ "$(grep -c 'PLANTED_FEATURES=' "$wrapper")" = 1 ] ||
    { st FAIL tree "$wrapper has no one line of planted controls' features"; exit 1; }
  bad=$(grep -E "feature \"($names|test-support|dev-serve|hw-smoke|test-[^\"]*)\"" "$R/logs/tree.log" | sort -u | head -n 5 | tr '\n' ' ')
  [ -z "$bad" ] || { st FAIL tree "the release tree carries a test or planted-control feature: $bad"; exit 1; }
  # And no other feature of a crate of our own (one that cargo names with a path) than the wrapper's list for a served build has.
  served=$(sed -n "s/^SERVED_FEATURES='\([a-z][a-z0-9_ -]*\)'\$/\1/p" "$wrapper")
  [ -n "$served" ] && [ "$(grep -c 'SERVED_FEATURES=' "$wrapper")" = 1 ] ||
    { st FAIL tree "$wrapper has no one line of served features"; exit 1; }
  bad=$(awk -v served="$served" 'BEGIN { n = split(served, s, " "); for (i = 1; i <= n; i++) ok["\"" s[i] "\""] }
    NR == FNR { if ($2 ~ /^v[0-9]/ && /\(\//) { own[$1]; crates++ } next }
    $2 == "feature" && $1 in own && !($3 in ok) { print $1, $2, $3 }
    END { exit !crates }' "$R/logs/tree.log" "$R/logs/tree.log") ||
    { st FAIL tree "the release tree names no crate of our own"; exit 1; }
  [ -z "$bad" ] || { st FAIL tree "a crate of our own has a feature that no served build may have: $(sort -u <<< "$bad" | head -n 5 | tr '\n' ' ')"; exit 1; }
  st ok tree "$(wc -l < "$R/logs/tree.log") lines, no test or planted-control feature, none of our own but $served"
  for x in record binary; do
    bash tools/served_build_guard.sh $x "$R/target/release/coral" "$C" 2> "$R/logs/guard.log" ||
      { rm -f "$R/target/release/coral.served"; st FAIL guard "$x: $(head -n 1 "$R/logs/guard.log")"; exit 1; }
  done
  for x in "" .served; do
    cp "$R/target/release/coral$x" "$R/bin/coral-server-${C:0:12}$x" || { st FAIL server "no target/release/coral$x"; exit 1; }
  done
  cp Cargo.lock "$R/bin/coral-server-${C:0:12}.Cargo.lock" || { st FAIL lock "the lock is gone"; exit 1; }
fi
(cd "$R" && find bin -type f -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS)
st done build "$R"
