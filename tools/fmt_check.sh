#!/usr/bin/env bash
# The one form of the .rs files under the coral workspace (or WS), one file at a time: those a branch changes, or all. rust_form.py says
# what it is: verusfmt's for a file with a `verus!` block, rustfmt's for any other. It counts every file under the one that judged it.
#
# `cargo fmt` formats only the modules it reaches from crate roots through plain `mod x;` items. Modules declared
# inside a macro (declare_plan!, declare_state!, verus!) are invisible to it, so they could drift unformatted while
# `cargo fmt --check` passed. rustfmt on each file reaches them all.
#
# One formatter process a file. verusfmt takes about 0.4 s a file with a `verus!` block, about 2,400 of them.
#
# Usage: coral/tools/fmt_check.sh [--all | --base REF] [-j N] [WS]
#   exit 1 and list the files on drift; fix with the command it prints.
#   With neither, in a checkout that differs from the main it comes from (merge base with origin/main): only the .rs
#                files that differ, committed or not, new ones too. main has every other file checked, and a file's
#                formatting depends on that file alone. The thousands of program starts of a whole check hold up a host
#                whose root folder is on the network. main itself, a checkout without origin/main and a WS outside git:
#                every file.
#   --all        every file
#   --base REF   only the .rs files added or changed since merge-base(REF, HEAD) (tools/bar.sh's pre-merge run; a
#                file's formatting depends on that file alone). The whole tree is checked anyway when the diff
#                changes a formatter's configuration or version (rustfmt.toml, rust-toolchain.toml, the CI image, rust_form.py,
#                verusfmt's pin in lint-tools.env).
#   -j N         at most N formatter processes at once (default: all cores it may use in CI, else 8: agents share the host)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
base="" all=0 jobs=$(nproc)
# A container may see every core of its host and use a few: 92 formatters stood in line for 8 in main's own job.
if read -r quota period < "${FMT_CPU_MAX:-/sys/fs/cgroup/cpu.max}" 2> /dev/null && [[ "$quota" =~ ^[0-9]+$ ]] && [ $((quota / period)) -lt "$jobs" ]; then
  jobs=$((quota >= period ? quota / period : 1))
fi
[ -n "${GITHUB_ACTIONS:-}" ] || [ "$jobs" -le 8 ] || jobs=8
while [ $# -gt 0 ]; do
  case "$1" in
    --base) base=${2:?--base needs a ref}; shift 2 ;;
    --all) all=1; shift ;;
    -j) jobs=${2:?-j needs a number}; shift 2 ;;
    *) break ;;
  esac
done
ws=${1:-$(dirname "$here")}
cfg="$ws/rustfmt.toml"
cmd() { find "$ws" \( -name target -o -name .git -o -name .verus-lint \) -prune -o -name '*.rs' -print0; }
work="" since=$base
if [ -z "$base" ] && [ "$all" = 0 ] && mb=$(git -C "$ws" merge-base HEAD refs/remotes/origin/main 2> /dev/null) && head=$(git -C "$ws" rev-parse HEAD); then
  # A branch has a commit of its own or an .rs file that differs; main with something else left in the checkout is main.
  # A name git cannot give plainly (quoted) is not in the lists below: such a tree is checked whole.
  if work=$(git -C "$ws" diff --no-relative --name-only --diff-filter=d "$mb" -- . && git -C "$ws" ls-files --full-name --others --exclude-standard -- .) &&
    [[ "$work" != *'"'* ]] && { [ "$head" != "$mb" ] || grep -q '\.rs$' <<< "$work"; }; then
    base=$mb since="its merge base with origin/main (${mb:0:12}); --all checks every file"
  else work=""; fi
fi
if [ -n "$base" ]; then
  top=$(git -C "$ws" rev-parse --show-toplevel)
  changed=$(git -C "$ws" diff --name-only --diff-filter=d "$base...HEAD" -- . 2> /dev/null ||
    git -C "$ws" diff --name-only --diff-filter=d "$base" HEAD -- .)
  everywhere=$(git -C "$ws" diff --name-only "$base...HEAD" -- "$top" 2> /dev/null ||
    git -C "$ws" diff --name-only "$base" HEAD -- "$top")
  if [ "$since" != "$base" ]; then   # by hand: the work tree as it is, not HEAD alone
    changed=$work everywhere=$(git -C "$ws" diff --no-relative --name-only "$base" -- "$top" && echo "$work")
  fi
  if grep -qE '(^|/)(rustfmt\.toml|rust-toolchain(\.toml)?)$|^ci/verus-oracle/|^(coral/)?tools/(rust_form\.py|lint-tools\.env)$' <<< "$everywhere"; then
    echo "fmt_check: the diff changes a formatter's configuration or version: checking every file"
  else
    # awk, not grep: no match is an empty list, not a failed pipeline
    cmd() { printf '%s\n' "$changed" | awk -v top="$top" \
      '/\.rs$/ && !/(^|\/)(target|\.verus-lint)\// { print top "/" $0 }' | tr '\n' '\0'; }
    echo "fmt_check: $(cmd | tr -cd '\0' | wc -c) .rs files added or changed since $since"
  fi
fi
s=0
mapfile -d '' -t all_files < <(cmd)
[ ${#all_files[@]} -gt 0 ] || exit 0
bad=$(python3 "$here/rust_form.py" --check -j "$jobs" --config-path "$cfg" "${all_files[@]}") || s=$?
[ -z "$bad" ] || echo "$bad" | sort -u | sed "s#^$ws/#  #"
if [ "$s" -gt 1 ] || { [ "$s" -ne 0 ] && [ -z "$bad" ]; }; then
  echo "fmt_check: not every file could be judged (named above)" >&2
  exit 2
fi
if [ -n "$bad" ]; then
  echo "fmt_check: the files above are not in their form; run: python3 coral/tools/rust_form.py --write FILE.." >&2
  exit 1
fi
