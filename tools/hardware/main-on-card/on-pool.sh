#!/usr/bin/env bash
# What run.sh asks of a build machine, in a checkout of the commit to run (its text is sent, as the commit may be older than this file).
#   on-pool.sh list    prints `SERVED <code digest> <object> <target>` for each GPU code object that the plans of a served target of the
#                      card name, of every such target (tests/plans/tests/served_objects.rs)
#   on-pool.sh build   builds the served server with that commit's own node-build.sh, in a folder that is deleted afterwards, and prints
#                      the binary, its record, its Cargo.lock and its toolchain: `FILE <name> <SHA-256>`, base64 of the gzip, `END`
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
C=$(git rev-parse HEAD)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
case ${1:-} in
  list)
    cd coral
    cargo test -q -p coral-test-plans --test served_objects each_served_target_names_its_objects -- --exact --nocapture > "$T/log" 2>&1 ||
      { tail -n 30 "$T/log"; exit 1; }
    grep -E '^SERVED [0-9a-f]{64} ' "$T/log"
    ;;
  build)
    L=$T/lease S=$T/w/stage KIT=$T/kit/coral/tools/hardware/lease-kit
    mkdir -p "$L"/{up,coral,bin} "$S/code" "$T/kit"
    # A stage as stage-kit.sh lays it out, but without code objects: no build step reads one.
    git archive --format=tar "$C" coral | gzip -n > "$S/src.tar.gz"
    git archive "$C" coral/tests/hardware/bench coral/tools/hardware/lease-kit coral/rust-toolchain.toml | tar x -C "$T/kit"
    cp -a "$T/kit/coral/tests/hardware/bench" "$S/bench"
    echo "$C" > "$S/C"
    (cd "$S" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
    tar cf "$L/up/stage.tar" -C "$T/w" stage
    # The pinned toolchain of this machine, by link.
    ln -s "$(rustup show home)" "$L/rustup"
    ln -s "${CARGO_HOME:-$HOME/.cargo}" "$L/cargo"
    env -u RUSTFLAGS -u CARGO_TARGET_DIR -u RUSTC_WRAPPER LEASE_ROOT="$L" CARGO_NET_OFFLINE=true \
      bash "$KIT/node-build.sh" "$L/up/stage.tar" --jobs 8 || { tail -n 30 "$L/coral/$C/logs/server.log"; exit 1; }
    B=$L/coral/$C/bin N=coral-server-${C:0:12}
    cp "$L/coral/$C/src/coral/Cargo.lock" "$B/$N.Cargo.lock"
    (cd "$L/coral/$C/src/coral" && rustc -Vv && cargo -V) > "$B/$N.toolchain.txt"
    for f in "$N" "$N.served" "$N.Cargo.lock" "$N.toolchain.txt"; do
      echo "FILE $f $(sha256sum < "$B/$f" | cut -c1-64)"
      gzip -c "$B/$f" | base64 -w 76
      echo END
    done
    ;;
  *) echo "usage: on-pool.sh list | build" >&2; exit 2 ;;
esac
