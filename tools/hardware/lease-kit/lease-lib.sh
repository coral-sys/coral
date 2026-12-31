# Sourced by every lease-kit script. The node layout, all under LEASE_ROOT (default /data):
#   locks/ models/ runs/ out/ up/   created by bootstrap-node.sh dirs (LEASE_LOCKS names another existing lock dir)
#   bin/                            tool links (ninja, uv); sourcing this file puts it first on PATH
#   venv/vllm/                      the vLLM venv (vllm-requirements.txt)
#   rustup/ cargo/                  the pinned Rust (rust-toolchain.toml)
#   coral/pinned/<lib>              the pinned vendor libraries (pins/libs.sha256)
#   coral/<C40>/                    one build: C, src/coral, code/<set>/, bench/, bin/, bin-tools/, STATUS
#   out/verified/<model>.ok         the weight check's stamp (sha256 of the list it checked)
# KIT is this directory. Its pins/ hold every pin: from stage-kit.sh, else derived from the checkout around the kit,
# else from the newest build's source under coral/.
# PATH: LEASE_ROOT/bin and cargo first, then LEASE_SYS_PATH (default /usr/local/bin, which a non-login shell may
# lack), then the caller's PATH, then the venv's bin (last, so python3 stays the system one). gpulock.sh sources this
# file and runs the job with this PATH, so every GPU job finds what preflight found (the venv's ninja included,
# which vLLM's FlashInfer JIT needs).
set -u
KIT=${KIT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
ROOT=${LEASE_ROOT:-/data}
# The GPU lock dir gpulock.sh takes its per-GPU flocks in: LEASE_LOCKS, an existing dir (never created here), else
# LEASE_ROOT/locks. Every job on a node must name the same dir, or the locks do not exclude each other.
LOCKS=${LEASE_LOCKS:-$ROOT/locks}
VENV=${LEASE_VENV:-$ROOT/venv/vllm}
PINNED=$ROOT/coral/pinned
export RUSTUP_HOME=$ROOT/rustup CARGO_HOME=$ROOT/cargo
SYS_PATH=${LEASE_SYS_PATH-/usr/local/bin}
export PATH=$ROOT/bin:$ROOT/cargo/bin${SYS_PATH:+:$SYS_PATH}:$PATH:$VENV/bin
PY=${LEASE_PY:-python3}

say() { echo "[lease-kit $(date -u +%H:%M:%SZ)] $*"; }

# pins_dir: the pins this kit runs with: the staged kit's pins/, else derived from the checkout around the kit, else
# from the newest build's source (LEASE_ROOT/coral/*/src/coral, any build dir name).
pins_dir() {
  if [ -f "$KIT/pins/toolchain" ]; then echo "$KIT/pins"; return 0; fi
  local coral; coral=$(cd "$KIT/../../.." 2> /dev/null && pwd)
  if [ ! -f "$coral/rust-toolchain.toml" ]; then
    coral=$(ls -dt "$ROOT"/coral/*/src/coral 2> /dev/null | head -n 1)
    [ -n "$coral" ] && [ -f "$coral/rust-toolchain.toml" ] ||
      { echo "lease-kit: no $KIT/pins, no coral checkout around the kit and no build source under $ROOT/coral" >&2; return 1; }
  fi
  local d=${TMPDIR:-/tmp}/lease-kit-pins.$$
  "$PY" "$KIT/lease_kit.py" pins "$coral" "$d" --kit "$KIT" > /dev/null || return 1
  echo "$d"
}

# have <bin>: on PATH.
have() { command -v "$1" > /dev/null 2>&1; }
