#!/usr/bin/env bash
# open_spec_check.sh [FILE..]: the open-spec presence ratchet (config/lint-rules/no-new-open-spec.toml)
# on the given files only, for a pre-commit hook. With no FILE, the
# staged .rs files, a deleted one (or a rename's source, `--no-renames`) too, so a function moved out of it is a move. Exit 1 when one of them holds an open spec fn with a body that the merge base with origin/main does
# not have (one with no reason line); 0 when none does; 2 on
# a tool error. The base is CORAL_OPEN_SPEC_BASE when set, and the files are those of commit CORAL_OPEN_SPEC_HEAD when that is set. Each side lints only the given files (their text in the
# working tree, or at that commit, and at the base), so a run takes a few hundred milliseconds. Advisory: the pull request's ast gate
# (tools/cap_delta.py) is the check of record. Logic: cap_delta.py --changed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ws=$(dirname "$here")
top=$(git -C "$ws" rev-parse --show-toplevel)
if [ $# -eq 0 ]; then
  mapfile -t staged < <(git -C "$top" diff --cached --name-only --no-renames --diff-filter=AMD -- '*.rs')
  [ ${#staged[@]} -gt 0 ] || exit 0
  set -- "${staged[@]/#/$top/}"
fi
base=${CORAL_OPEN_SPEC_BASE:-$(git -C "$ws" merge-base HEAD origin/main)}
tools=$(bash "$here/lint.sh" tools) || exit 2
vla=$(sed -n 's/^VERUS_LINT_AST=//p' <<< "$tools")
rules=()  # each rule of the family, read from the folder: a list here would name one that is gone
for f in "$ws"/config/lint-rules/no-new-open-spec*.toml; do rules+=(--rule "$(basename "$f" .toml)"); done
exec python3 "$here/cap_delta.py" --vla "$vla" \
  --workspace "$ws" --base "$base" --head "${CORAL_OPEN_SPEC_HEAD:-}" "${rules[@]}" --changed "$@"
