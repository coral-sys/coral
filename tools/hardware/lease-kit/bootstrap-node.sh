#!/usr/bin/env bash
# Bring a rented GPU node from empty to ready for node-build.sh. Idempotent (each part checks before it acts, so a
# warm node costs seconds); runs as root or not (without root, system packages and ldconfig need passwordless sudo,
# else that part fails by name). Each part logs to LEASE_ROOT/out/bootstrap/<part>.log and prints one line.
#   bash bootstrap-node.sh [all|<part>...]
# Parts, in the order `all` runs them (the four slow ones run in parallel at the end):
#   dirs     LEASE_ROOT/{locks,models,runs,out,up,bin,coral/pinned,venv}
#   tools    curl jq git ninja flock (system packages) and git safe.directory for uploaded checkouts
#   ldconfig libcuda.so.1 on the loader path
#   uv       uv into LEASE_ROOT/bin
#   rust     the rust-toolchain.toml channel into LEASE_ROOT/rustup + LEASE_ROOT/cargo (python urllib if no curl)
#   venv     the vLLM venv at vllm-requirements.txt; its ninja linked onto PATH (vLLM's FlashInfer JIT needs it)
#   pinned   the pinned cuBLASLt and NCCL into LEASE_ROOT/coral/pinned, each checked against pins/libs.sha256
#   weights  every model in pins/models.tsv at its revision, then verified file by file (out/verified/<name>.ok)
# Exit 0 only when every part asked for succeeded. Then run preflight-check.sh.
. "$(dirname "$0")/lease-lib.sh"
LOG=$ROOT/out/bootstrap
SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
P=$(pins_dir) || exit 2

fetch() { # fetch URL OUT: curl when present, else python urllib (a cold node may have neither curl nor wget)
  if have curl; then curl -fsSL --retry 3 -o "$2" "$1"
  else "$PY" -c 'import sys, urllib.request, shutil
with urllib.request.urlopen(sys.argv[1], timeout=120) as r, open(sys.argv[2], "wb") as f: shutil.copyfileobj(r, f)' "$1" "$2"; fi
}

part_dirs() {
  mkdir -p "$ROOT"/{locks,models,runs,out,up,bin,venv} "$PINNED" "$ROOT/out/verified" || return 1
  touch "$ROOT/locks/.probe" && rm -f "$ROOT/locks/.probe"
}

part_tools() {
  local need=() t
  for t in curl jq git ninja flock; do have "$t" || need+=("$t"); done
  if [ ${#need[@]} -gt 0 ]; then
    have apt-get || { echo "missing ${need[*]} and no apt-get"; return 1; }
    local pkgs=()
    for t in "${need[@]}"; do case $t in ninja) pkgs+=(ninja-build) ;; flock) pkgs+=(util-linux) ;; *) pkgs+=("$t") ;; esac; done
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -q &&
      $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -q ca-certificates "${pkgs[@]}" || return 1
  fi
  for t in curl jq git ninja flock; do have "$t" || { echo "still missing $t"; return 1; }; done
  # An uploaded checkout belongs to the uploading user; git refuses it ("dubious ownership") without this. The node
  # is a single-tenant rental, so every path is trusted.
  git config --global --get-all safe.directory 2> /dev/null | grep -qxF '*' || git config --global --add safe.directory '*'
}

part_ldconfig() {
  ldconfig -p 2> /dev/null | grep -q 'libcuda\.so\.1 ' && return 0
  local d
  for d in /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/cuda/compat; do
    [ -e "$d/libcuda.so.1" ] || continue
    echo "$d" | $SUDO tee /etc/ld.so.conf.d/zz-lease-nvidia.conf > /dev/null && $SUDO ldconfig || return 1
    ldconfig -p | grep -q 'libcuda\.so\.1 ' && return 0
  done
  echo "libcuda.so.1 not found (is the NVIDIA driver mounted?)"; return 1
}

part_uv() {
  [ -x "$ROOT/bin/uv" ] && return 0
  if have uv; then ln -sf "$(command -v uv)" "$ROOT/bin/uv"; return 0; fi
  local s=$ROOT/up/uv-install.sh
  fetch https://astral.sh/uv/install.sh "$s" && env UV_INSTALL_DIR="$ROOT/bin" UV_NO_MODIFY_PATH=1 sh "$s" && [ -x "$ROOT/bin/uv" ]
}

part_rust() {
  local ch; ch=$(cat "$P/toolchain")
  if [ -x "$CARGO_HOME/bin/rustc" ] && "$CARGO_HOME/bin/rustc" --version | grep -q "^rustc $ch "; then return 0; fi
  if [ ! -x "$CARGO_HOME/bin/rustup" ]; then
    local r=$ROOT/up/rustup-init
    fetch https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init "$r" && chmod +x "$r" &&
      "$r" -y --no-modify-path --profile minimal --default-toolchain "$ch" || return 1
  fi
  rustup toolchain install "$ch" --profile minimal && rustup default "$ch" && rustc --version | grep -q "^rustc $ch "
}

part_venv() {
  local want; want=$(grep -E '^vllm==' "$KIT/vllm-requirements.txt" | cut -d= -f3)
  if ! "$VENV/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '$want')" 2> /dev/null; then
    rm -rf "$VENV" && uv venv -q -p 3.12 "$VENV" &&
      uv pip install -q -p "$VENV/bin/python" --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu130 -r "$KIT/vllm-requirements.txt" || return 1
  fi
  # vLLM's FlashInfer JIT looks for ninja on PATH, not in the venv: without this it is disabled and vLLM is slower.
  [ -x "$VENV/bin/ninja" ] || { echo "venv has no ninja"; return 1; }
  ln -sf "$VENV/bin/ninja" "$ROOT/bin/ninja"
  if [ "$(id -u)" = 0 ] && [ ! -e /usr/local/bin/ninja ]; then ln -sf "$VENV/bin/ninja" /usr/local/bin/ninja; fi
  "$VENV/bin/python" -c 'import vllm, torch, flashinfer; print("vllm", vllm.__version__, "torch", torch.__version__, "flashinfer", flashinfer.__version__)'
}

part_pinned() {
  local sha lib spec f rc=0
  while read -r sha lib; do
    [ "$(sha256sum < "$PINNED/$lib" 2> /dev/null | cut -c1-64)" = "$sha" ] && { echo "$lib ok"; continue; }
    # the venv may already hold the same bytes (NCCL comes with torch)
    f=$(find "$VENV" -name "$lib" 2> /dev/null | while read -r c; do [ "$(sha256sum < "$c" | cut -c1-64)" = "$sha" ] && { echo "$c"; break; }; done)
    if [ -n "$f" ]; then cp "$f" "$PINNED/$lib"; echo "$lib from venv"; continue; fi
    spec=$(awk -v l="$lib" '$1==l{print $2}' "$KIT/pinned-libs.tsv")
    [ -n "$spec" ] || { echo "$lib: no row in pinned-libs.tsv"; rc=1; continue; }
    "$PY" "$KIT/lease_kit.py" fetch-member "$spec" "$lib" "$PINNED/$lib" "$sha" || rc=1
  done < "$P/libs.sha256"
  return $rc
}

part_weights() {
  local hf=$ROOT/venv/hf name repo rev rc=0
  while read -r name repo rev; do
    bash "$KIT/verify-weights.sh" "$name" > /dev/null 2>&1 && { echo "$name verified"; continue; }
    if [ ! -x "$hf/bin/hf" ]; then
      rm -rf "$hf" && uv venv -q -p 3.12 "$hf" && uv pip install -q -p "$hf/bin/python" huggingface_hub hf_transfer hf_xet || return 1
    fi
    HF_HUB_ENABLE_HF_TRANSFER=1 "$hf/bin/hf" download "$repo" --revision "$rev" --local-dir "$ROOT/models/$name" ||
      { echo "$name download failed"; rc=1; continue; }
    bash "$KIT/verify-weights.sh" "$name" || rc=1
  done < "$P/models.tsv"
  return $rc
}

run_part() {
  local t=$SECONDS rc
  "part_$1" >> "$LOG/$1.log" 2>&1; rc=$?
  say "part $1: $([ $rc = 0 ] && echo ok || echo "FAILED rc $rc (see $LOG/$1.log)") $((SECONDS - t)) s"
  return $rc
}

mkdir -p "$LOG" || { echo "bootstrap: cannot create $LOG" >&2; exit 2; }
parts=("$@"); [ ${#parts[@]} -gt 0 ] && [ "${parts[0]}" != all ] || parts=(all)
fail=0
if [ "${parts[0]}" = all ]; then
  for p in dirs tools ldconfig uv; do run_part "$p" || fail=1; done
  run_part rust & r1=$!; run_part weights & r2=$!
  { run_part venv && run_part pinned; } & r3=$!   # pinned reuses the venv's NCCL when its bytes match
  for pid in $r1 $r2 $r3; do wait "$pid" || fail=1; done
else
  for p in "${parts[@]}"; do
    declare -F "part_$p" > /dev/null || { echo "bootstrap: unknown part $p" >&2; exit 2; }
    run_part "$p" || fail=1
  done
fi
say "bootstrap $([ $fail = 0 ] && echo done || echo 'FAILED: fix the parts above and rerun (idempotent)')"
exit $fail
