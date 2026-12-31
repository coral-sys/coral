#!/usr/bin/env bash
# actionlint, pinned, over .github/workflows. GitHub's machines have shellcheck, which it asks about the text of each step where it is there.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
version=1.7.12 sha=8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl --proto '=https' --tlsv1.2 --retry 3 -sSfL -o "$work/a.tar.gz" \
  "https://github.com/rhysd/actionlint/releases/download/v$version/actionlint_${version}_linux_amd64.tar.gz"
echo "$sha  $work/a.tar.gz" | sha256sum --check --strict --quiet
tar -xzf "$work/a.tar.gz" -C "$work" actionlint
files=(.github/workflows/*.yml)
"$work/actionlint" -color=false "${files[@]}"
echo "actionlint: ${#files[@]} workflows, no finding"
