#!/usr/bin/env bash
# ci_in_folder.sh COMMAND..: runs COMMAND in a checkout of this commit whose files lie in a folder `coral`. Some of Coral's tools read git's paths,
# and say coral/.. as in the repository where Coral is written. What this checkout has beside the commit, but for Cargo.lock, is not seen there.
set -euo pipefail
ws=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
work=$(mktemp -d)
trap 'git -C "$ws" worktree remove --force "$work/top" 2> /dev/null || true; rm -rf "$work"' EXIT
tree=$(printf '040000 tree %s\tcoral\n' "$(git -C "$ws" rev-parse 'HEAD^{tree}')" | git -C "$ws" mktree)
commit=$(GIT_AUTHOR_NAME=ci GIT_AUTHOR_EMAIL=ci@example.org GIT_COMMITTER_NAME=ci GIT_COMMITTER_EMAIL=ci@example.org \
  git -C "$ws" commit-tree -m "$(git -C "$ws" rev-parse HEAD) in a folder" "$tree")
git -C "$ws" worktree add --quiet --detach "$work/top" "$commit"
cp "$ws/Cargo.lock" "$work/top/coral/"
cd "$work/top/coral"
"$@"
