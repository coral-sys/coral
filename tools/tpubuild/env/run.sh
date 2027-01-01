#!/usr/bin/env bash
# run.sh <python arguments..>: Python with the pinned jax and libtpu, installed once in a folder named by the pins' digest.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pins=$(sha256sum "$here/requirements.txt" | cut -c1-16)
root=${CI_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}}/tpubuild
venv=$root/$pins
if [ ! -e "$venv/.ready" ]; then
  mkdir -p "$root"
  exec 9> "$root/$pins.lock"
  flock 9
  if [ ! -e "$venv/.ready" ]; then
    rm -rf "$venv"
    if command -v uv >/dev/null; then uv=uv; else
      python3 -m venv "$root/uv" && "$root/uv/bin/pip" install -q uv==0.10.2 && uv=$root/uv/bin/uv
    fi
    export UV_PYTHON_INSTALL_DIR=$root/python UV_CACHE_DIR=$root/uv-cache UV_LINK_MODE=copy
    "$uv" venv -q --python 3.12 "$venv"
    "$uv" pip install -q --python "$venv/bin/python" --require-hashes -r "$here/requirements.txt"
    touch "$venv/.ready"
  fi
  flock -u 9
fi
# libtpu asks a cloud metadata server and takes a lock on the chips; a compile needs neither.
export TPU_SKIP_MDS_QUERY=${TPU_SKIP_MDS_QUERY:-true} JAX_PLATFORMS=${JAX_PLATFORMS:-cpu} ALLOW_MULTIPLE_LIBTPU_LOAD=1
export TPU_WORKER_HOSTNAMES=${TPU_WORKER_HOSTNAMES:-localhost} TPU_WORKER_ID=${TPU_WORKER_ID:-0} PYTHONDONTWRITEBYTECODE=1
root_here=$(dirname "$here")
export PYTHONPATH=$root_here:$root_here/kernels/upstream${PYTHONPATH:+:$PYTHONPATH}
exec "$venv/bin/python" "$@"
