#!/usr/bin/env bash
# Readies a checkout in the development container (Dockerfile beside this file): run once when the container is made, by devcontainer.json and by
# the docker command in README.md. With arguments it then runs them as a command.
#
#   - Cargo.lock, which is not in git, from outside.lock where there is none, so that every crate from outside has its recorded version
#   - the lint tools at the versions in tools/lint-tools.env, each once, into the cache
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -w "${HOME:-/}" ] || export HOME=/tmp # a user that the image does not know
[ -e Cargo.lock ] || cp outside.lock Cargo.lock
tools/lint.sh tools
PYTHONPATH=tools PYTHONDONTWRITEBYTECODE=1 python3 -c 'import rust_form; print("VERUSFMT=" + rust_form.verusfmt())'
[ $# -eq 0 ] || exec "$@"
