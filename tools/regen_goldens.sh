#!/usr/bin/env bash
# Regenerate every generated golden file (ci/golden_tests.tsv's bless column) of the pushed HEAD in one pool run, and
# write them into this checkout: ci/regen_goldens.py (its docstring has the steps and the exit status).
set -euo pipefail
exec python3 "$(git rev-parse --show-toplevel)/ci/regen_goldens.py" "$@"
