#!/usr/bin/env bash
# The lint gate's negative controls and the gate tools' own tests: ONE list, run by coral-next's gates-lint-controls
# job and by bar.sh's lint-tests step, so the pre-merge bar never checks less than CI does. Run from anywhere, inside
# the CI image (ci/in-image.sh). Runs every entry, prints one result line each, exits 1 if any failed.
#
#   lint_controls.sh                                 the full list (bar.sh --full)
#   lint_controls.sh --changed FILE [--summary OUT]  only the entries a change to FILE's paths (repo-relative, one per
#                                                    line) can affect, as test_lint.py's plan() attributes them: the
#                                                    full list when a path's effect cannot be bounded (a lint tool, a
#                                                    configuration root, a shared harness), nothing for a path no
#                                                    control reads (a doc). OUT gets one line naming what ran (bar.sh's
#                                                    tool-suites note).
#   lint_controls.sh --base REF                      --changed with the paths HEAD changes against its merge base with
#                                                    REF, and that base and LINT_CONTROLS_NO_LINT=1 set as bar.sh sets
#                                                    them: what the bar will run, for an author before arming
#   lint_controls.sh --since REV [--shard K/N]       the entries that the paths changed in REV..HEAD can affect, with the controls that
#                                                    start a lint tool, for a quick look at a range (main's push run takes the full
#                                                    list); REV `ALL`, or one git does not know, is the full list. With
#                                                    --shard the selection is dealt over N by control_shards.py --deal
#   lint_controls.sh --shard K/N                     shard K of N of the full list (coral-next's gates-lint-controls
#                                                    matrix): every suite is split by test id, and control_shards.py
#                                                    deals the tests heaviest first by their recorded seconds
#                                                    (control_shards.tsv) to the lightest shard. The N shards together
#                                                    run every test exactly once.
#   lint_controls.sh ... --dry-run                   print the entries instead of running them (unsplit)
# Without --shard (bar.sh), the entries run side by side: test_lint.py with -j LINT_CONTROLS_JOBS (default 6 for the
# whole suite, 12 when CARGO_BUILD_JOBS gives the run 12 cores or more, 4 for selected tests) and every other entry, split by test id and dealt by control_shards.py --deal over
# LINT_CONTROLS_PARTS processes beside it (default 4; 8 when CARGO_BUILD_JOBS gives the run 12 cores or more: the
# parts outlast the bar's other lanes, whose cores then stand idle). Each part's output is printed whole when the run
# ends. test_lint.py (minutes at any -j) and test_bar.py (minutes too, serial) are most of the list's time, so they run side by side, not
# one after the other.
# A shard (coral-main-tests and coral-next, one 8-thread job each) runs its entries side by side the same way, with
# test_lint.py at -j 4 (the -j control_shards.tsv's seconds are divided by) and the rest dealt over 2 parts: 4 lint
# processes plus 2 suite processes fit the job's 8 threads, and the shard takes the longer of the two, not their sum.
# CORAL_PLAN_BASE=REV (set by bar.sh): the merge base plan() reads a workspace-root Cargo.toml edit against; it goes to
# the calls that choose tests (--plan, --within, --also), never to the suites (test_bar.py runs plan() itself on its own bases).
# CORAL_CONTROLS_BASE=REV (set by bar.sh pre-merge, to the same merge base): goes to test_lint.py only. A count-cap
# finding the tree inherits from REV, over the cap there and not made worse here, is excused in its controls (Clean
# among them; lint_tests/lint_harness.py excuse_caps, cap_delta.py's rule). Unset (coral-next, coral-main-tests,
# bar.sh --full): every cap is absolute.
# LINT_CONTROLS_WITHIN_S=S (set by bar.sh pre-merge), with --changed: of the entries that the change affects, those that fit
# into S recorded seconds side by side, the change's own tests and the guards of signs and rights always
# (control_shards.py --within). The others are named and left to main, whose every run has the full list. Not for
# another version of a lint tool: every entry that the plan names for it runs. When the choice fails, all run.
# LINT_CONTROLS_ALSO=FILE (set by bar.sh pre-merge), with --changed: every path that the change edits. The tests that have one of its
# tools as the value of a constant, and the quick ones that read the real tree, are asked beside the others (control_shards.py --also).
# BAR_TOOLS_FROM_MAIN_APPLIED=1 (set by the build pool when it ran main's bar tooling on a PR that edits none of it):
# test_bar.py is skipped. It tests main's bar.sh, which main's own CI already tested, and its fixtures pair with
# main's tools, not the PR tree's older ones (it fails falsely on a tree based before a bar.sh change). coral-next's
# gates-lint-controls job runs it on the PR either way.
# Known red (lint_tests/known_red.toml, read by known_red.py): a test main fails today is listed with its reason, owner
# and expiry. It still runs and prints in full; only the suite's verdict changes. A suite run fails when a test fails
# that the list does not name, or when a listed test that ran passes (a stale entry; not judged with
# CORAL_CONTROLS_BASE, whose excused cap findings let a test main fails pass pre-merge). An entry past its expiry fails
# the full list and shard 1 (coral-main-tests, coral-next's wide runs), not a --changed run (the bar). A malformed list
# fails every run.
# LINT_CONTROLS_LIVE=DIR (set by bar.sh): the parts beside test_lint.py write there while they run, so that a red test is read in the moment it fails.
set -uo pipefail
live=${LINT_CONTROLS_LIVE:-}
unset LINT_CONTROLS_LIVE  # the suites start this script too
plan_base=${CORAL_PLAN_BASE:-}
unset CORAL_PLAN_BASE
controls_base=${CORAL_CONTROLS_BASE:-}
unset CORAL_CONTROLS_BASE
# This run's setting only: a suite here (test_bar.py's ControlSelection tests) starts lint_controls.sh itself, and an
# inherited LINT_CONTROLS_NO_LINT=1 would narrow test_lint.py in the selections those tests pin.
no_lint=${LINT_CONTROLS_NO_LINT:-0}
unset LINT_CONTROLS_NO_LINT
within=${LINT_CONTROLS_WITHIN_S:-}
unset LINT_CONTROLS_WITHIN_S
also=${LINT_CONTROLS_ALSO:-}
unset LINT_CONTROLS_ALSO
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root" || exit 2
SUITES=(coral/tools/test_lint.py coral/tools/test_cap_delta.py coral/tools/test_rule_controls.py coral/tools/test_hygiene.py coral/tools/test_replay_sources.py coral/tools/test_bar.py
  coral/tools/test_feature_check.py coral/tools/test_affected.py coral/tools/test_contract_items.py coral/tools/test_pr_size.py coral/tools/test_publish_freeze.py coral/tools/test_rust_items.py ci/test_suite_ran.py ci/test_disk_guard.py ci/test_fresh_main_check.py ci/test_pre_push_fmt.py ci/test_hooks_size_freeze.py)
changed="" summary=/dev/null dry=0 shard="" since=0
tl_jobs=${LINT_CONTROLS_JOBS:-4} parts=4 whole=6
[[ "${CARGO_BUILD_JOBS:-}" =~ ^[0-9]+$ ]] && [ "$CARGO_BUILD_JOBS" -ge 12 ] && parts=8 whole=12  # the pool's 16-core slots
parts=${LINT_CONTROLS_PARTS:-$parts}
while [ $# -gt 0 ]; do
  case "$1" in
    --changed) changed=$2; shift 2 ;;
    --summary) summary=$2; shift 2 ;;
    --base)
      plan_base=$(git merge-base "${2:-}" HEAD) || { echo "$0: --base ${2:-(none)} has no merge base with HEAD" >&2; exit 2; }
      controls_base=$plan_base no_lint=1 changed=$(mktemp) && trap 'rm -f "$changed"' EXIT || exit 2
      git diff --name-only --no-renames "$plan_base" HEAD > "$changed" || exit 2
      shift 2 ;;
    --since)
      if [ "${2:-ALL}" != ALL ] && git rev-parse -q --verify "$2^{commit}" > /dev/null; then
        plan_base=$2 changed=$(mktemp) && trap 'rm -f "$changed"' EXIT || exit 2
        git diff --name-only --no-renames "$2" HEAD > "$changed" || exit 2
      else
        echo "lint-controls: --since ${2:-(none)}: the full list"
      fi
      since=1
      [ $# -ge 2 ] && shift 2 || shift ;;
    --shard) shard=${2:-}; shift 2 ;;
    --dry-run) dry=1; shift ;;
    *) echo "usage: $0 [--changed FILE [--summary OUT] | --base REF | --since REV [--shard K/N] | --shard K/N] [--dry-run] (unknown argument $1)" >&2; exit 2 ;;
  esac
done
if [ -n "$shard" ]; then
  if ! [[ "$shard" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] || [ "${BASH_REMATCH[1]}" -gt "${BASH_REMATCH[2]}" ]; then
    echo "$0: --shard takes K/N with 1 <= K <= N, not '$shard'" >&2
    exit 2
  fi
  [ -z "$changed" ] || [ "$since" -eq 1 ] || { echo "$0: --shard runs a part of the full list or of --since's; it does not combine with --changed" >&2; exit 2; }
  tl_jobs=4
fi
[[ "$tl_jobs" =~ ^[1-9][0-9]*$ && "$parts" =~ ^[1-9][0-9]*$ ]] ||
  { echo "$0: LINT_CONTROLS_JOBS and LINT_CONTROLS_PARTS take positive counts, not '$tl_jobs' '$parts'" >&2; exit 2; }
# Another version of a lint tool can change a rule's verdict: the controls that start one run here too, all that the plan names for it.
if [ -n "$changed" ] && grep -qx 'coral/tools/lint-tools\.env' "$changed"; then
  no_lint=0 within="" pinned=1
fi
bad=0
KNOWN_RED=coral/tools/lint_tests/known_red.toml
cur_suite="" cur_ids=()
run() {  # run CMD...: the suite run of $cur_suite with ids $cur_ids, judged by the known-red list
  local t=$SECONDS rc=0 log
  echo "== lint-controls: $*"
  [ "$dry" -eq 1 ] && return 0
  log=$(mktemp) || exit 2
  "$@" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ] || grep -qF "\"$cur_suite::" "$KNOWN_RED" 2> /dev/null; then
    python3 coral/tools/known_red.py judge --suite "$cur_suite" --rc "$rc" --log "$log" ${controls_base:+--no-stale} \
      -- ${cur_ids[@]+"${cur_ids[@]}"}
    rc=$?
  fi
  # rc 0 counts only if the run ran a test (ci/suite_ran.py: a suite without unittest.main() exits 0 having run none).
  if [ "$rc" -eq 0 ] && ! python3 ci/suite_ran.py "$log"; then
    rc=1
  fi
  rm -f "$log"
  echo "lint-controls: rc $rc after $((SECONDS - t)) s: $*"
  [ "$rc" -eq 0 ] || bad=1
}
suite() {  # suite FILE [TEST_ID...]: test_lint.py runs with -j $tl_jobs (its own process pool)
  local f=$1
  shift
  cur_suite=$f cur_ids=("$@")
  if [ "$f" = coral/tools/test_bar.py ] && [ "${BAR_TOOLS_FROM_MAIN_APPLIED:-0}" = 1 ]; then
    echo "lint-controls: skip $f: this tree runs main's bar tooling (BAR_TOOLS_FROM_MAIN_APPLIED=1); coral-next runs it"
    return 0
  fi
  # The list is main's when the pool overlaid main's bar tooling; a suite added on main after this tree's base is not
  # in the tree (it tests something the tree does not have yet). Skipped only then; coral-next runs it on the PR.
  if [ ! -f "$f" ] && [ "${BAR_TOOLS_FROM_MAIN_APPLIED:-0}" = 1 ]; then
    echo "lint-controls: skip $f: not in this tree (older base, main's control list via BAR_TOOLS_FROM_MAIN_APPLIED=1); coral-next runs it"
    return 0
  fi
  # LINT_CONTROLS_NO_LINT=1 (bar.sh pre-merge): test_lint.py's controls that run a lint tool run post-merge only
  # (coral-main-tests lint-controls); its selected tests that start none (test_lint.py's lint_free(): a rule list read
  # against its witnesses, the suite's layout; seconds, no tool install) still run, as do the gate tools' own suites.
  # With --changed, so do the selected controls that plant against a file or rule the change edits (test_lint.py
  # --promote, promoted(): an exact file anchor outside tools/, an edited config/lint-rules rule's ids), with their tools.
  if [ "$f" = coral/tools/test_lint.py ] && [ "$no_lint" = 1 ]; then
    local free promote=()
    [ -z "$changed" ] || promote=(--promote "$changed")
    if ! free=$(CORAL_PLAN_BASE=$plan_base python3 "$f" --list --lint-free "${promote[@]}" "$@"); then
      echo "lint-controls: $f --list --lint-free failed" >&2
      echo "lint-controls: rc 1 after 0 s: which tests need no lint tool is not known"
      bad=1
      return 0
    fi
    if [ -z "$free" ]; then
      echo "lint-controls: skip $f: every selected test runs a lint tool; they run post-merge (coral-main-tests lint-controls)"
      return 0
    fi
    echo "lint-controls: $f: only the selected tests that start no lint tool or plant against an edited file or rule; the rest run post-merge (coral-main-tests lint-controls)"
    # shellcheck disable=SC2086  # ids: Class.test_name, no spaces
    set -- $free
    cur_ids=("$@")
    CORAL_PLAN_BASE=$plan_base CORAL_CONTROLS_BASE=$controls_base run python3 "$f" -j "$tl_jobs" --lint-free "${promote[@]}" "$@"
    return 0
  fi
  if [ "$f" = coral/tools/test_lint.py ]; then
    # The whole suite, unsplit (a bar): it outlasts every other suite and lane by minutes, so it takes 6 jobs (4 are slower; 12 and 16
    # on 8 cores are no quicker), and 12 in a slot of 16 cores: 117 of its tests, two runs each in turn, 240 and 264 s with 6, 155 and 141 with 12, for 25 GB of memory in place of 13. (All 1,107 beside the proofs of a check: 929 s and 370, none at its limit of 60 s.) A selection
    # of 150 tests or more outlasts the others too (nearly the whole suite, picked by name, takes as long as the whole).
    [ -n "$shard" ] || { [ $# -gt 0 ] && [ $# -lt 150 ]; } || tl_jobs=${LINT_CONTROLS_JOBS:-$whole}
    CORAL_CONTROLS_BASE=$controls_base run python3 "$f" -j "$tl_jobs" "$@"
  elif [ "$f" = coral/tools/test_bar.py ]; then
    # It runs on stand-ins for the lint tools, so test_lint.py's plan() leaves it out of a tool bump. Always run with no
    # lint tool to find: a test that starts to use one fails here, in the change that adds it, not unseen at the next bump.
    NO_LINT_TOOLS=1 STRATA=/no-lint-tool VERUS_LINT_AST=/no-lint-tool VERUS_MUTANTS=/no-lint-tool \
      run python3 "$f" "${durations[@]}" "$@"
  else
    run python3 "$f" "${durations[@]}" "$@"
  fi
}
LINT=coral/tools/test_lint.py
side_by_side() {  # PLAN (lines "SUITE<TAB>ID...", no ids: the whole suite): run it as the header says
  local plan=$1 tmp rest dealt k e
  if [ "$dry" -eq 1 ]; then
    while IFS=$'\t' read -r -a e; do suite "${e[@]}"; done <<< "$plan"
    return
  fi
  if [ -n "$live" ]; then tmp=$live; mkdir -p "$tmp" || exit 2; else tmp=$(mktemp -d) || exit 2; fi
  rest=$(awk -F'\t' -v l="$LINT" '$1 != l' <<< "$plan")
  if [ -n "$rest" ]; then
    # A failed deal still runs every entry, one after the other in one part.
    dealt=$(python3 coral/tools/control_shards.py --deal "$parts" <<< "$rest") || dealt=$(sed 's/^/1\t/' <<< "$rest")
    for k in $(cut -f1 <<< "$dealt" | sort -un); do
      (
        bad=0
        while IFS=$'\t' read -r -a e; do
          # At once: what a part prints is shown when it has ended, and a job that is cut before says with this where it was.
          echo "lint-controls: part $k at $SECONDS s: ${e[1]}, $((${#e[@]} - 2)) tests" >&3
          suite "${e[@]:1}"
        done < <(awk -F'\t' -v k="$k" '$1 == k' <<< "$dealt")
        echo "$bad" > "$tmp/part$k.rc"
      ) 3>&1 > "$tmp/part$k.log" 2>&1 &
    done
  fi
  e=$(awk -F'\t' -v l="$LINT" '$1 == l' <<< "$plan")
  if [ -n "$e" ]; then IFS=$'\t' read -r -a e <<< "$e"; suite "${e[@]}"; fi
  wait
  for k in $(cut -f1 <<< "${dealt:-}" | sort -un); do
    echo "lint-controls: part $k of the entries beside test_lint.py:"
    cat "$tmp/part$k.log"
    [ -e "$tmp/part$k.rc" ] || echo "lint-controls: rc 1 after 0 s: part $k ended without a result"  # a line as for a red suite, which nobody takes for a test that the clock cut
    [ "$(cat "$tmp/part$k.rc" 2> /dev/null)" = 0 ] || bad=1
  done
  rm -rf "$tmp"
}
durations=()
if [ "$dry" -eq 0 ]; then  # the list's form always; its expiry on the full list and shard 1 only
  kr=()
  if [ -n "$changed" ] || { [ -n "$shard" ] && [ "${shard%%/*}" != 1 ]; }; then kr=(--no-expiry); fi
  echo "== lint-controls: python3 coral/tools/known_red.py check ${kr[*]}"
  rc=0
  python3 coral/tools/known_red.py check ${kr[@]+"${kr[@]}"} || rc=$?
  echo "lint-controls: rc $rc after 0 s: python3 coral/tools/known_red.py check ${kr[*]}"
  [ "$rc" -eq 0 ] || bad=1
fi
plan="full	no --changed list"
if [ -n "$changed" ]; then
  plan=$(CORAL_PLAN_BASE=$plan_base python3 coral/tools/test_lint.py --plan "$changed" "${SUITES[@]}") || plan="full	test_lint.py --plan failed"
  [ -n "$plan" ] || plan="full	test_lint.py --plan printed nothing"
fi
asked=$plan
if [ -n "$within" ] && [ -n "$changed" ] && [ -n "$plan_base" ] && [ -z "$shard" ] && [ "${plan%%	*}" != none ]; then
  entries=$plan why=""
  [ "${plan%%	*}" != full ] || { entries=$(printf '%s\n' "${SUITES[@]}"); why="full list (${plan#*	}), "; }
  left=$(mktemp) || exit 2
  # test_lint.py's cases without a lint tool are chosen below, from its whole selection
  if entries=$(CORAL_PLAN_BASE=$plan_base python3 coral/tools/control_shards.py --within "$within" --parts "$parts" --changed "$changed" \
    $([ "$no_lint" = 0 ] && echo --ready 45 || echo --not "$LINT") <<< "$entries" 2> "$left") && [ -n "$entries" ]; then
    if [ -s "$left" ]; then
      plan=$entries
      echo "LEFT TO MAIN: ${why}$(cat "$left")"
    fi
  else
    echo "lint-controls: what fits into $within s is not known, so every entry runs: $(tail -n 1 "$left")"
    : > "$left"
  fi
fi
if [ -n "$also" ] && [ -n "$changed" ] && [ -z "$shard" ] && [ "${plan%%	*}" != full ]; then
  said=$(mktemp) || exit 2
  if more=$(CORAL_PLAN_BASE=$plan_base LINT_CONTROLS_NO_LINT=$no_lint python3 coral/tools/control_shards.py --also "$also" --asked <(printf '%s\n' "$asked") <<< "$plan" 2> "$said") && [ -n "$more" ]; then
    plan=$more
    cat "$said"
  else
    echo "lint-controls: which tests read an edited file by a constant, or the real tree, is not known, so they are left to main: $(tail -n 1 "$said")"
  fi
  rm -f "$said"
fi
if [ "${plan%%	*}" = full ]; then
  note="full list (${plan#*	})"
  echo "lint-controls: $note"
  echo "$note" > "$summary"
  if [ -z "$shard" ]; then
    side_by_side "$(printf '%s\n' "${SUITES[@]}")"
  else
    echo "lint-controls: shard $shard of the full list (tests dealt by coral/tools/control_shards.tsv)"
    # Per-test seconds in the shard logs (Python 3.12+, the CI image): control_shards.py --record reads them to
    # regenerate control_shards.tsv. test_lint.py prints its own.
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null && durations=(--durations 0)
    if ! lines=$(python3 coral/tools/control_shards.py --shard "$shard" "${SUITES[@]}"); then
      echo "lint-controls: control_shards.py --shard $shard failed" >&2
      exit 1
    fi
    [ -z "$lines" ] || parts=2 side_by_side "$lines"
  fi
elif [ "${plan%%	*}" = none ]; then
  note="selected: none (${plan#*	})"
  echo "lint-controls: $note"
  echo "$note" > "$summary"
else
  note="selected:"
  while IFS=$'\t' read -r f rest; do
    n=$(printf '%s' "$rest" | wc -w)
    note+=" $(basename "$f" .py)$([ "$n" -gt 0 ] && echo "[$n tests]")"
  done <<< "$plan"
  [ ! -s "${left:-/dev/null}" ] || note+=", $(sed 's/ are left to main.*/ left to main/' "$left")"
  note+=" (of ${#SUITES[@]} suites; coral-main-tests runs the full list)"
  n=$(awk -F'\t' -v lint="$LINT" '$1 == lint { print NF - 1 }' <<< "$plan")
  [ -z "${pinned:-}" ] || [ "${n:-0}" -eq 0 ] ||
    note+="; another version of a lint tool: asked $n of $(python3 "$LINT" --list | grep -c .) lint controls, those that it can change, and coral-main-tests asks the rest"
  echo "lint-controls: $note"
  echo "$note" > "$summary"
  if [ -n "$shard" ]; then
    # A failed deal fails the shard: a part that ran nothing would read as a pass.
    if ! dealt=$(python3 coral/tools/control_shards.py --deal "${shard#*/}" <<< "$plan"); then
      echo "lint-controls: control_shards.py --deal ${shard#*/} failed" >&2
      exit 1
    fi
    plan=$(awk -F'\t' -v k="${shard%%/*}" '$1 == k' <<< "$dealt" | cut -f2-)
    echo "lint-controls: shard $shard of the selection: $(wc -w <<< "$plan") names"
  fi
  [ -z "$shard" ] || parts=2
  [ -z "$plan" ] || side_by_side "$plan"
fi
exit "$bad"
