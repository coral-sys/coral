#!/usr/bin/env bash
# The two steps of .github/actions/setup. By hand, in a fresh clone on Ubuntu 24.04, `CI_HOME=DIR bash tools/public_ci/ci_setup.sh install`
# does the same and writes what later steps need to DIR/env (`set -a; . DIR/env`).
#
#   names     where the downloads and the build folder are kept, and by which names (outputs of the step); FREE_DISK=true deletes what nothing here uses, SWAP=true adds 12 GB of swap
#   install   Rust, with VERUS=true Verus, the LINT_TOOLS, Cargo.lock, the crates from outside; sets the environment of the later steps
#
# No version stands here: Rust's is in rust-toolchain.toml, Verus's in Cargo.toml, those of rustup and the checksums in
# .devcontainer/Dockerfile, those of the lint tools in tools/lint-tools.env and those of the crates in outside.lock.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
home=${CI_HOME:-$HOME/.coral-ci}
mkdir -p "$home"
env_file=${GITHUB_ENV:-$home/env} path_file=${GITHUB_PATH:-$home/path} out_file=${GITHUB_OUTPUT:-/dev/stdout}
die() { echo "ci_setup: $*" >&2; exit 2; }
# one NAME PATTERN FILE: the one value that sed's PATTERN finds in FILE.
one() {
  local v
  v=$(sed -n "$2" "$3")
  [[ -n $v && $v != *$'\n'* ]] || die "$3 has not one $1"
  echo "$v"
}
docker=.devcontainer/Dockerfile
fetch() { # URL SHA256 FILE
  curl --proto '=https' --tlsv1.2 --retry 3 -sSfL -o "$3" "$1"
  echo "$2  $3" | sha256sum --check --strict --quiet || die "$1 has another checksum"
}

names() {
  [[ ${CACHE:-} =~ ^[a-z0-9-]*$ ]] || die "cache: a-z, 0-9 and - alone"
  [[ ${LINT_TOOLS:-} =~ ^[a-z\ -]*$ ]] || die "lint-tools: names of tools/lint.sh"
  if [ "${FREE_DISK:-}" = true ]; then
    sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL /usr/share/swift
    df -h /
  fi
  if [ "${SWAP:-}" = true ]; then
    sudo fallocate -l 12G /coral-swap
    sudo chmod 600 /coral-swap
    sudo mkswap /coral-swap
    sudo swapon /coral-swap
    free -g
  fi
  local pins tools
  pins=$(cat rust-toolchain.toml Cargo.toml outside.lock "$docker" tools/lint-tools.env | sha256sum | cut -c1-16)
  tools=$(tr ' ' '\n' <<< "${LINT_TOOLS:-}" | LC_ALL=C sort -u | sha256sum | cut -c1-8)
  {
    echo "downloads<<END"
    printf '%s\n' "$home/cargo/registry/index" "$home/cargo/registry/cache" "$home/cargo/git/db" "$home/cache/coral-stack/tools"
    echo END
    echo "downloads-key=downloads-$pins-$tools"
    echo "target=$home/target"
    echo "target-key=build-${CACHE:-}-$pins-${GITHUB_SHA:-none}"
    echo "target-older=build-${CACHE:-}-$pins-"
  } >> "$out_file"
}

install() {
  local work v sha
  work=$(mktemp -d)
  # shellcheck disable=SC2064
  trap "rm -rf '$work'" EXIT
  export RUSTUP_HOME=$home/rustup CARGO_HOME=$home/cargo XDG_CACHE_HOME=$home/cache CARGO_TARGET_DIR=$home/target
  export PATH=$CARGO_HOME/bin:$PATH
  if [ ! -x "$CARGO_HOME/bin/rustup" ]; then
    v=$(one "rustup version" 's/^ARG RUSTUP_VERSION=//p' "$docker")
    sha=$(one "rustup checksum" 's/^ARG RUSTUP_SHA256=//p' "$docker")
    fetch "https://static.rust-lang.org/rustup/archive/$v/x86_64-unknown-linux-gnu/rustup-init" "$sha" "$work/rustup-init"
    chmod +x "$work/rustup-init"
    "$work/rustup-init" -y -q --no-modify-path --default-toolchain none --profile minimal
  fi
  rustup toolchain install   # what rust-toolchain.toml names, with its components
  rustup default "$(one "Rust version" 's/^channel *= *"\(.*\)"$/\1/p' rust-toolchain.toml)"   # for a tool that works in a copy without that file
  {
    echo "RUSTUP_HOME=$RUSTUP_HOME"
    echo "CARGO_HOME=$CARGO_HOME"
    echo "XDG_CACHE_HOME=$XDG_CACHE_HOME"
    echo "CARGO_TARGET_DIR=$CARGO_TARGET_DIR"
    echo "CARGO_INCREMENTAL=0"
    echo "CARGO_PROFILE_DEV_DEBUG=0"
    echo "CARGO_PROFILE_TEST_DEBUG=0"
    echo "CARGO_TERM_COLOR=never"
    echo "PYTHONDONTWRITEBYTECODE=1"
    # Cargo's own way back to the folders that Coral's tools read; the Dockerfile says why.
    echo "__CARGO_TEMPORARY_BUILD_DIR_NEW_LAYOUT_OPT_OUT=$(one "cargo layout" 's/^ENV __CARGO_TEMPORARY_BUILD_DIR_NEW_LAYOUT_OPT_OUT=//p' "$docker")"
  } >> "$env_file"
  echo "$CARGO_HOME/bin" >> "$path_file"
  if [ "${VERUS:-}" = true ]; then
    v=$(one "Verus release" '/^\[workspace\.metadata\.verus\]$/,/^$/s/^release *= *"\(.*\)"$/\1/p' Cargo.toml)
    sha=$(one "Verus checksum" 's/^ARG VERUS_X86_LINUX_SHA256=//p' "$docker")
    if [ ! -x "$home/verus-x86-linux/verus" ]; then
      fetch "https://github.com/verus-lang/verus/releases/download/release/$v/verus-$v-x86-linux.zip" "$sha" "$work/verus.zip"
      unzip -q "$work/verus.zip" -d "$home"
    fi
    grep -qF "\"version\": \"$v\"" "$home/verus-x86-linux/version.json" || die "the archive holds another Verus than $v"
    echo "VERUS_Z3_PATH=$home/verus-x86-linux/z3" >> "$env_file"
    echo "$home/verus-x86-linux" >> "$path_file"
    "$home/verus-x86-linux/verus" --version
  fi
  [ -e Cargo.lock ] || cp outside.lock Cargo.lock
  mkdir -p "$CARGO_TARGET_DIR"
  python3 tools/public_ci/ci_times.py "$CARGO_TARGET_DIR"
  if [ -n "${LINT_TOOLS:-}" ]; then
    read -ra tools <<< "$LINT_TOOLS"
    bash tools/lint.sh tools "${tools[@]}"
  fi
  cargo fetch   # adds our own crates to Cargo.lock, which outside.lock leaves out
  python3 tools/outside_lock.py judge outside.lock Cargo.lock
  git diff --exit-code -- . || die "the setup changed the checkout"
}

case ${1:-} in
  names | install) "$1" ;;
  *) die "names or install" ;;
esac
