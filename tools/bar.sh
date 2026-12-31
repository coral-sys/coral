#!/usr/bin/env bash
# The pre-merge bar, in one command. Run through ci/in-image.sh, which voids a run whose checkout changed meanwhile:
#
#   ci/in-image.sh bash coral/tools/bar.sh [--base REF]   pre-merge, on the PR's exact head (~90 s warm)
#   ci/in-image.sh bash coral/tools/bar.sh --module CRATE MODULE   one module of one crate, the proof edit loop
#   ci/in-image.sh bash coral/tools/bar.sh --golden-from MAIN [--base REF]   only the golden tests that main's commits
#           since MAIN and the PR both reach (ci/golden_guard.py run): frun's bar carry across a golden landing
#
# The pre-merge bar is EXACTLY four lanes, run side by side on the crates the diff edits or adds, and nothing else
# (ci/test_premerge_minimal.py fails on a fifth lane, a whole-workspace or reverse-dependency step, or a test binary
# allowed past 30 s):
#
#   lint    fmt of the changed .rs files and the policy lints that build nothing (lint.sh --only LINT_GATES, plus kbuild,
#           sites, skills or complete when the diff can break them, see "Scoped lint gates"; the reverts guard; the plan main's vacuity
#           probes would make for a changed .rs file), all at once.
#           Target 5-15 s.
#   verus   `cargo verus focus` of the edited verified crates (their dependencies built, not verified), each passing on
#           a results line of this run or a recorded pass for the same build output; a module-scoped crate
#           (`verify_scope = "modules"`) verifies only its edited top-level modules, in the same focus run (the
#           driver wrapper appends its --verify-module flags to the per-package driver arguments cargo-verus hands
#           it). Then the rlimit check, on that run's own output: a function
#           that this change takes to 5M rlimit, a sixth of the solver's limit, fails the lane; from 1M up a note (rlimit_check). A crate whose Cargo.toml asks for
#           `check-api-safety` gets that Verus flag in the same run, then rustc's check of its public items
#           (api_safety.py). Every impl rustc sees in these crates of a trait that checked code declares must be one that Verus
#           judged (verus-lint-impls, on the files that run wrote). A checked root joins the run for those
#           checks when its own sources name an item whose contract the diff changes, for a new `requires` below it shows only in its own run, or when it stands on plain data alone and that is edited
#           (checked_roots.py). The others are coral-main-verus's, and the check says how many it left, of how many.
#           A crate with `verify = false` that main builds under Verus is built in the same run,
#           cargo's exit code its verdict, when an edited file of it holds or compiles in an impl of a trait not std's
#           (affected.py's verus_plain=): an impl without the trait's spec fn (E0046) fails only under Verus's cfg. Target 15-60 s warm.
#   clippy  `cargo clippy -p <each edited crate> --all-targets -- -D warnings` (with each crate's strata.toml
#           dev_only_features; beside an edited macro crate also the crates that use it), then the release-claim build: the edited crates that declare `release-claim` and the
#           dependents forwarding to it (feature_check.py's rule), one clippy run without default features, all in one
#           warm target directory. Then rustdoc, warnings denied, of those of them in which the edit can break a link (affected.py --doc-edited), at most
#           DOC_LINKS_S seconds; of all others it runs after merge (coral-main-quick lint-doc). Target 15-30 s warm.
#           The planted faults whose text the change edits (config/planted-faults) are compiled there too, those without an answer twice; those that say what it changes or stand in a file that it edits for PLANTED_S seconds more, the rest after merge (coral-main-quick lint-mutate).
#           The manual faults that the change edits or can break are given to their tests beside them, MANUAL_S seconds at most (coral-main-quick lint-manual asks all).
#   (after a join of main into a head that had passed, CORAL_PR_GREEN, the last three on the crates whose own lines the join changed: see select)
#   test    the tests that the diff itself adds or edits, Rust's and Python's (pm_test_scope says which; doc examples: see below), each test
#           binary capped at 30 s. The other tests of the edited crates, those of other crates and the tools' suites run after merge, on main's
#           newest commit: of 152 checks the lane that ended last was lint, with these suites, in 57 and test in 41. The fake-driver programs that
#           the diff itself edits run here too (tests/fake-driver/run.sh --most 5 --edited says how many). BAR_ALL_TESTS=1, by hand: all
#           tests of the edited crates, and the tool suites that the diff selects.
#
# Everything else runs after merge, on every push to main, where the watcher names the commit that broke main and
# reverts it within 20 minutes: the other dependents' Verus, contract dependents (coral-main-verus), planted
# controls (coral-main-probes), the solver-cost gate (coral-main-verus's cost-gate --sweep), workspace clippy, the other crates' rustdoc, mutate and the
# other lint.sh gates (coral-main-quick), feature builds (coral-main-tests features), consumer and reader suites,
# golden and named tests over the 20 s line, census, heavy and doc tests and every test of every affected crate
# (coral-main-tests test shards and heavy), the gate negative controls and tool suites (coral-main-tests
# lint-controls, tools, publish and py-suites).
#
# REF defaults to origin/main. bar.sh pins REF once, at start, to the merge base of REF and HEAD, raised to
# merge-base(origin/main, HEAD) when that main is newer and REF is an ancestor of it (the pool bar runs on the head
# merged into the current main, so main's commits in between are never the PR's); a REF off main (a stacked PR's
# parent) is kept. A REF with no merge base fails the run (exit 2). Needs CARGO_TARGET_DIR: the logs go under it.
# Every step is gated on its exit code only.
#
# Lanes: after the selection (affected.py --edited --lanes), the four lanes start at once, each in its own process
# group, and the bar's wall time is the slowest lane. Each cargo lane builds in its own target directory under
# CARGO_TARGET_DIR, so no lane waits on another's build lock: verus in verus-partial (cargo-verus focus's own), clippy
# in clippy/, test in CARGO_TARGET_DIR itself. Their builds draw jobs from one GNU make jobserver (CARGO_MAKEFLAGS) that
# holds the slot's CARGO_BUILD_JOBS less one per cargo lane (each cargo holds one implicit token), so the slot's jobs
# are never exceeded. A red lint lane ends the bar (lint_ends_bar): the lanes still running are stopped, their rows say so, and
# the author has lint's lines after a minute or two. (Without this a bar that is red by lint alone after 58 s holds a 16-core slot for 8 to 20
# minutes.) `bar-rest: yes` on a line of its own in the pull request's text, or BAR_REST=1, lets them run to their end. An error of
# the compiler in the request's own crates, or in those that use what it changes, is said at once (RED-NOW, compile_red) and stops the three cargo lanes: said at the end of its lane, it came behind up to 21 minutes of tests. Any other failure
# stops nothing: the other lanes and every selected suite and test binary still run, and the summary ends with one `FAILURES` list of all of
# them (in 68 of 477 bars that had stopped a lane, the pull request's next bar failed in that lane). Two
# exceptions: a failed selection runs no lane, and the verus lane's cargo starts no crate after a failed build (its row
# counts the crates not built). BAR_LANES=0 runs the lanes one after another.
#
# Test lane, the 30 s cap: one `cargo test --no-fail-fast --tests` per invocation builds the edited crates' test
# binaries and, through a cargo target runner (CARGO_TARGET_<HOST>_RUNNER) that records each binary's command line,
# directory and environment instead of running it, lists exactly what cargo test would run. The binaries then run up
# to BAR_TEST_PARALLEL (default 3; and more while their tests at work are no more than the slot's jobs, run_bins) at once, each under `timeout` BAR_TEST_CAP_S (default 30; the environment can only
# lower it; --foreground keeps it in the lane's process group, so a stopped lane stops it). A binary still running at
# the cap is stopped; it does not fail the bar unless it printed a FAILED test first; every other nonzero exit fails
# the lane. So that slow tests do not keep cheap ones from running, a binary of a post-merge crate
# (ci/bar_postmerge_crates.txt: census suites, a fifth of whose tests take over 3 s), named tests aside, runs WIDE_THREADS tests at
# once at nice 10, not one per CPU: every test gets a share of the CPUs and the cheap ones finish. (A crate's
# 620 tests, about 470 of them under 1 s, 30 s on a 6-CPU slot: 424 of the cheap ones left with one thread per CPU, 27
# with 256; 1.9 GB.) If tests of a stopped binary (its listing minus the tests that printed a result) never started,
# those run once more, by exact name, and the ones that started part way beside them, each set its own run under the
# same cap (cut_shards). Not run again: a test `heavy` names, and one running from the binary's start (among its first
# RUST_TEST_THREADS, which bar.sh sets when it is unset): it had the whole cap already. What is still unfinished is
# left to coral-main-tests: the row lists it per binary and says "N tests left by the cap", and the summary prints one
# `CAP-LEFT: N tests ...` line, which frun posts as the commit status `bar-cap-left`. A NEW test among them (new_tests: a
# part of its name is in no .rs file of the merge base) is not left unseen: no cost row and no run of main knows it, so
# it runs once more alone, up to NEW_TEST_S by the clock, and is judged by its processor seconds (ci/main_tests_plan.py LIGHT_S, 60 s: main's processes share their CPUs and
# take up to four times as long, and a push shard has TEST_BUDGET_S, 240 s, for its tests; BAR_NEW_TEST_S can only lower
# it). One that ends is timed in the row and not left; one that does not fails the lane, by name. (Else a new test of
# 558 s passes as "1 test left by the cap", and coral-main-tests is cut at its 10 minutes on every run.)
# A test among them that the diff EDITS (own_tests) is not left either: those of one program run once more in one process, up to
# OWN_TEST_S (BAR_OWN_TEST_S can only lower it). One that fails fails the lane. One that did not end by then has no answer: the
# row names it, `OWN TESTS NOT RUN`, apart from what failed, and the lane is red. A test that `heavy` names is
# left to main as before. Of an edited helper that stands in no test's name (tests/support/x.rs) one test
# that calls what was edited runs beside them, the quickest, in as many programs as there is room for at once; the row names it as EDITED HELPERS with how many tests were left. When own_tests itself stops, the lane is red: EDITED TESTS NOT KNOWN.
# The tests of what is edited: a test that the diff leaves as it is, and whose own file or module it edits, is asked too where the program is built: the cap leaves only the others, and a selection that names the edited tests
# alone leaves none beside them. They run last, once what has run is known (ci/unasked_tests.py --run): those of the edited file first, then those of a file that
# imports a module whose code changed, then the others of the module, of each lot the shortest first: on a small machine not all fit. A process for each that main's costs have a row for (ten seconds and more), one a crate for all others. One that fails fails the lane. One that MODULE_TEST_S or MODULE_RUN_S leaves is main's, and the summary's NOT ASKED names it.
# (29 December: two tests of coral-oracle were red on main, whose module a request had edited; the cap had left 65 of that program.)
# These limits of its own that a run has (NEW_TEST_S, OWN_TEST_S, RED_TEST_S) are seconds on a machine with free processors (tools/fair_limit.py): the clock, without the time in which the
# run's threads were ready and had none, and at the most three times as long by the clock. So a full host cuts nobody's test, and one that works or sleeps too long is cut as before.
# No answer is no pass: an edited test, a new one or a gate test that its limit cut makes the lane red, and the summary's `NOT RUN: ITEM ..` line names
# each (CRATE[features]/PROGRAM=TEST). CORAL_PR_NOT_RUN, those items joined by `+`, beside CORAL_PR_GREEN at the same head (the lander hands both) asks
# them again, and no other test (but for the tests of files that use what main has changed since that check, counted from its main, CORAL_PR_GREEN_MAIN: those run beside them): a gate test or a new one in a process of its own up to NEW_TEST_S, the others of a program together up to OWN_TEST_S.
# Each has to end `ok`; one that is cut there too is in `NOT RUN:` again, with its seconds in `CUT AGAIN`.
# What a pull request adds to main's test shard (new_cost): the new tests of each binary run once more, one process a
# binary, and the summary's `TEST-COST: N CPU s ...` line says their CPU seconds. CPU seconds, not the clock: main's shard
# is short of CPUs, and a test that waits for a shared fixture costs it nothing. (Many small tests add up: in 8 hours 31 pull requests
# brought 763 CPU s of new tests, none over 60 s, and the shard went from 134 to 326 s.) Over NEW_COST_WARN_S the summary
# names them, dearest file first. It refuses nothing. Skipped
# pre-merge, and listed:
# the tests ci/main_tests_plan.py `heavy` names (recorded over 60 s in ci/main_test_costs.tsv or ci/bar_test_costs.tsv,
# by exact name; a binary with its own post-merge job, whole), the crates of ci/bar_postmerge_crates.txt (census and
# integration suites), and a module-scoped crate's
# tests outside its edited modules (module_tests=, module_test_targets=).
#
# Test lane, what a red-fix cures (its label, or CORAL_FIX_NOW: main's red tests now, `CRATE/PROGRAM=TEST` with `+` between, which the lander hands to a red-fix): the tests that its text names, `red-test: CRATE/PROGRAM::TEST` a line,
# else those of CORAL_FIX_NOW that the diff reaches (affected.py's lists, or an edited crate). Each runs first, in a process of its own, up to RED_TEST_S (BAR_RED_TEST_S can only lower it). A named one has to end `ok`; of the reached ones
# at least one, for a red-fix that cures nothing is red. A tool test is named by its file, `red-test: ci/<suite>.py::Class.test`: the lint lane runs it (lint part red-fix), it has to pass, and main's own red does not excuse it. Of a whole file those that ran are enough, the skipped ones named; one named by itself and skipped is no pass. One that its limit cuts is no pass (NOT RUN). `red-test: none, WHY` for a red that is no test (a proof, a lint), or `check-red: CRATE, WORDS` and no red-test line: then the part of the check that says it judges the cure, and main's red tests hold nothing. The summary's `RED-FIX:` line says it, also when no such test was
# found. (Else a red-fix lands while its own test is left to main.)
#
# Test lane, what an earlier check of this request showed red (CORAL_PR_RED_BEFORE, `CRATE/PROGRAM=TEST` with `+` between, the program as the summary's `test: CRATE/PROGRAM (rc N): TESTS` names it, `::` for all of its tests; the lander hands
# what has not passed since): each of these runs first, in a process of its own (those of a program of SHARED_GATES all in one), up to RED_TEST_S, and has to end `ok`, whatever cap or clock leaves its program to main. One that fails, or that is there and cannot run, is red by its name; one that
# its limit cuts is NOT RUN. A red that main has too, with the same message, is main's, as for every test. One whose program or name is gone is passed over (a new name is a new test, and runs as one). The summary's `RED-BEFORE:` line
# says how many were taken up, also when there were none, and names each. (Else a head whose check has less time to spare passes without the test that was red a head before, and main is red by it.)
#
# Test lane, the gate tests (ci/bar_gate_tests.tsv): a test there that this bar selects, in its crate's whole suite or as
# a named test, runs first and in a process of its own, up to NEW_TEST_S, and not with the others of its file. One that
# does not end `ok` fails the lane by name: it is never left to coral-main-tests, whatever a cost table records. (Among
# the 148 tests of one process such a test, 11 to 17 s alone, was nearly the last to
# start, and 43 of 81 bars left it.)
#
# Test lane, one build: the `cargo test` commands above (the plain crates, each module-scoped crate, each named group) are
# listed first and their targets built by one command that selects all their packages; each command then gets its own
# binaries from that build, with its own filters (one_build_py). Cargo unifies features over the packages one command
# selects, so a command each compiled shared crates again and again (over 30 bars: 9 commands, 124 s; `key_views` alone
# rebuilt five crates in 21 s). The binaries run are the same; their features are the ones the whole selection turns on, as
# in coral-main-tests' shards. A command with --features, one whose targets cannot all be found, and every command
# when the one build fails, runs cargo as before, so the one build never decides the lane.
# The lane builds without debug info (CARGO_PROFILE_DEV_DEBUG=0): a panic still names its file and line, a backtrace has no
# line numbers. Over six pairs: build 52 s to 44 s, 221 to 159 CPU seconds, 3.0 to 0.9 GB of artifacts.
# test.log keeps cargo test's `Running` lines, so ci/main_tests_plan.py record-bar still reads it.
#
# Test lane, the doc examples: a crate with a changed line inside an example of a doc comment (a ``` block that rustdoc runs) has all of
# its doc examples run (`cargo test --doc`), after the build, beside the test binaries, at most DOC_S seconds; past that they are
# left to coral-main-tests, which runs every crate's. Any other diff runs none. (A compile_fail example can come to fail for another reason
# than the one it names.) Of 50 merges 3 edited an example.
#
# Test lane, the edited targets: every test target the diff adds or edits (a tests/ file, a binary, the library of an
# edited src/) must be among the binaries that ran, or named as left to coral-main-tests by a rule above (its own job, a
# feature, a crate that runs in part); any other fails the lane, by name (edited_targets_py). A named test's run counts.
# And by file: an added or edited .rs file that holds a #[test] must be compiled into a binary that ran, by the .d file
# cargo writes beside each binary (every source file in it), and at least one of its tests must be in that binary's
# listing. So a file no `mod` line names fails, and one under a cfg this build leaves off. One of the fake driver's runs under its
# cfg beside this (run.sh --most 5); one that step left out is NOT RUN, and red by its name, unless the request's text has the line
# `edited-tests-ran: FILE.. at <the head>, log NAME` for its run in the pool (a file can say ok of 0 tests).
# The row names the #[ignore] tests of the edited files: nothing here runs them.
#
# Test lane, a red-fix (CORAL_PR_REDFIX=1: the lander sets it for land.py's express() pull requests, label red-fix or
# a `red-fix:` title) with main's failed tests (CORAL_MAIN_FAILED: comma-separated `<package>::<test>`, the lander's
# tools/main_red_tests.py fetch of main's latest completed coral-main-tests run): a failed binary whose every failed
# test is in that list does not fail the lane (main_red_tests.py judge: libtest's rc 101, every FAILED line listed, the
# count matching its result line, or the cap's 124/137 after only listed FAILED lines, its rest then left to
# coral-main-tests as for any binary at the cap); the row lists each excused test. Two red-fixes that each fix one of main's failing
# tests do not fail each other's bar. No
# flag or an empty list excuses nothing; any other failure fails as always.
#
# Test lane, the named tests (affected.py lane_items): the tests of the request's own feature-gated files, grouped by crate, features, target and filter
# kind, one `cargo test -p C (--lib|--test T) -- --exact NAMES` each, run under the same cap and parallelism; an item of an edited crate whose whole suite
# runs here is covered by it. Those of other crates are named in the row as left to coral-main-tests.
# A named test that ran nothing fails the lane: --exact passes on a name that no test has.
#
# Test lane, the direct dependents: the tests of a crate that depends on an edited one are not chosen for that alone. Those that did not run
# are named, by crate, in the summary's `DEPENDENTS-LEFT:` line, the ones whose proofs ran here first. (An edit of coral-device-h100, say, has
# coral-shared-h100 proved here and its tests left to main.) It refuses nothing.
#
# Lint lane: lint.sh runs with the merge base (count caps diff-scoped, ast new findings only), the crates.io metadata
# check limited to the edited crates' findings unless the diff touches an input of other crates' (a pin file,
# LICENSE*, the root README, publish.py, a crate's [package] publish or name), and every body sign report-only:
# CORAL_LINT_TRUST_SIGN=advisory and CORAL_LINT_SIGNS=advisory print each missing trust-sign, tcb-growth, tcb-text,
# publish-new or release-claim-growth line as one `DISCLOSE: <kind> <row-or-path> <detail>` line (a pure trusted-text
# removal as tcb-shrink) and pass; the summary repeats them above its table. prsize still fails. A failed finding gate (meta, hygiene) fails only on a finding the merge base lacks
# (lint_basediff.py). A red test of a tool suite is asked once more on the merge base, alone (lint_controls_basediff.py, BASE_S seconds): one that fails there too with the same
# message is main's. It makes no request red, and the summary names it in `MAIN'S OWN: ..`. Green there, another message or no answer: red here, as ever.
#
# Setup (not timed): `lint.sh tools` installs the pinned lint tools if this host lacks them, and one whole-tree
# verus-lint run fills its result cache once per workspace path and rule config. Their seconds count in no budget.
#
# Summary: one row per lane (select, lint, verus, clippy, test: step, exit, secs, note), `time: total N s`, the
# verdict line (ci/bar_verdict.py key: tree, tools, patch; frun copies it into the `bar` status), `RESULT: PASS|FAIL`
# and the log directory. Each pre-merge run appends one line to BAR_TIME_LOG (default bar-times.log beside
# CARGO_TARGET_DIR; tools/bar_health.py reads it); a run over BAR_BUDGET_SECS (default 240) prints BUDGET EXCEEDED, a
# warning, and appends to BAR_SLOW_LOG. The time budget never fails a run. Exit 1 if a lane failed, 2 on a usage error.
#
# Verus results rule: a crate passes only if it printed "verification results:: N verified, 0 errors" in this run,
# with N > 0 when its sources hold a verus! block (affected.py's verus_code=), or cargo found it fresh and its pass
# record (CARGO_TARGET_DIR/bar-verus-pass/<crate>.json: the library unit's files with inode, size and mtime, and the
# Verus release) matches exactly: "verified (cached)". A fresh crate with no matching record is cleaned (`cargo clean
# -p` in verus-partial) and verified again. A third way: a proof of the same texts, made in any folder of any host, whose record is in $CORAL_PROOFS (ci/proof_store.py says what it holds and what it is
# compared with, by main's own rule): Verus's output of it is laid among this run's, the crate is built here through Verus with --no-verify, as every crate below the selection is, and each later step (results lines, costs, impls)
# reads it as if Verus had proved it here: "verified (by content)". A crate that asks for api-safety is always verified here. A green verus lane keeps its proofs there, whatever the other lanes say. Each results line is tied to its crate by a wrapper around the Verus
# driver (cargo-verus runs it as RUSTC_WRAPPER; CARGO points at a shim that swaps in the wrapper without changing
# cargo's fingerprints). A crate whose only edits are under tests/, benches/ or examples/ is not verified.
# Where the machine has a store of built crates (ci/types_store.py), a crate that the lane does not prove comes from there or goes there, and the proof of a crate runs beside the builds (proofs_beside): what stands on it waits for its
# build alone, so the lane takes about as long as its longest proof and not as a chain of them. The rule above is the same: no results line of its own in this run, no pass.
#
# Module mode (--module CRATE MODULE): `cargo verus focus -p CRATE --lib -- --verify-module MODULE`, after giving the
# library root a new mtime (cargo ignores Verus arguments in its fingerprint). It passes only if, in this run, the
# driver ran for CRATE's library, printed "verifying module MODULE" on its own stderr and a results line marked
# "(partial verification with `--verify-*`)" with N > 0 verified and 0 errors. A MODULE holding only `mod` lines is
# verified as the submodules Verus lists under it, in a second run whose own evidence counts.
set -uo pipefail
started=$SECONDS
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(dirname "$here")
base=origin/main
mcrate="" module="" golden_from=""
usage="usage: bar.sh [--base REF], bar.sh --module CRATE MODULE or bar.sh --golden-from MAIN [--base REF]"
while [ $# -gt 0 ]; do
  case "$1" in
    --base) base=${2:?--base needs a ref}; shift 2 ;;
    --golden-from) golden_from=${2:?--golden-from needs a main commit}; shift 2 ;;
    --module)
      if [ $# -lt 3 ] || [ -z "$2" ] || [ -z "$3" ]; then
        echo "bar.sh: --module needs CRATE MODULE ($usage)" >&2
        exit 2
      fi
      mcrate=$2 module=$3
      shift 3 ;;
    -h | --help) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "bar.sh: unknown argument $1 ($usage)" >&2; exit 2 ;;
  esac
done
if [ -n "$golden_from" ] && [ -n "$module" ]; then
  echo "bar.sh: --golden-from is a pre-merge run; it combines with --base only ($usage)" >&2
  exit 2
fi
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
  echo "bar.sh: set CARGO_TARGET_DIR; the logs go under it" >&2
  exit 2
fi
if [ -z "${VERUS_RELEASE:-}" ]; then
  echo "bar.sh: not in the CI image; run: ci/in-image.sh bash coral/tools/bar.sh" >&2
  exit 2
fi
mode=pre-merge
[ -z "$module" ] || mode=module
# Parallelism of the steps bar.sh runs itself (rustfmt): the run's job count, never every core of a shared host.
jobs=${CARGO_BUILD_JOBS:-8}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || jobs=8
head=$(git -C "$ws" rev-parse HEAD)
# The request's own head: the pool runs a request on a join with main that it makes itself (run.sh, "pool bar: .."), whose first parent is that head.
own_head=$head
[[ "$(git -C "$ws" show -s --format=%s HEAD)" != "pool bar: "* ]] || own_head=$(git -C "$ws" rev-parse -q --verify 'HEAD^1') || own_head=$head
# Pin REF to one commit (see the header): a moving name read late gives a step another base than the rest.
base_ref=$base
if [ -z "$module" ]; then
  if ! base=$(git -C "$ws" merge-base "$base_ref" HEAD 2> /dev/null) || [ -z "$base" ]; then
    echo "bar.sh: base $base_ref has no merge base with HEAD $head; fetch it (git fetch origin main) and rerun" >&2
    exit 2
  fi
  if newest=$(git -C "$ws" merge-base origin/main HEAD 2> /dev/null) && [ -n "$newest" ] && [ "$newest" != "$base" ] \
    && git -C "$ws" merge-base --is-ancestor "$base" "$newest" 2> /dev/null; then
    echo "bar.sh: base $base is older than main $newest, which HEAD already contains:" \
      "every step measures the change from $newest (main's commits in between are main's)"
    base=$newest
  fi
fi
# --golden-from FROM (frun's bar carry, ci/golden_guard.py): the PR's earlier bar passed on main FROM with the same own
# diff and tools, and main since then reached a golden test the PR also reaches. Only those golden tests run, on this
# tree; the summary says `RESULT: GOLDEN PASS|FAIL`, never bar.sh's own PASS line, so frun posts only the carried bar.
if [ -n "$golden_from" ]; then
  exec python3 "$ws/../ci/golden_guard.py" run --repo "$ws/.." --from "$golden_from" --main "$base"
fi
logs="$CARGO_TARGET_DIR/bar/${head:0:12}-$(date -u +%Y%m%dT%H%M%SZ)-$$"
built_store=${TYPES_STORE:-${CI_CACHE_DIR:+$CI_CACHE_DIR/types-store}}  # the crates that any check has built under Verus (ci/types_store.py; the lander carries them from machine to machine); without it each folder builds its own
[ -z "$built_store" ] || mkdir -p "$built_store" 2> /dev/null || built_store=""
mkdir -p "$logs"
if [ -n "$module" ]; then
  echo "bar.sh ($mode): head $head, crate $mcrate, module $module, logs in $logs"
else
  echo "bar.sh ($mode): head $head, base $base ($base_ref pinned at start), logs in $logs"
fi

# The summary's rows, in this order (the lanes run side by side; each records exactly one row). ci/
# test_premerge_minimal.py reads these two lists: the lanes are exactly lint, verus, clippy and test.
LANES=(lint verus clippy test)
# Of the tests, the request's own alone (see "test" in the header).
own_only=1
[ -z "${BAR_ALL_TESTS:-}" ] || own_only=0
# lint.sh's gates that every bar runs: they build nothing. A new one goes here and into ci/test_premerge_minimal.py's
# LINT_GATES, which refuses a gate that is not in both; the bar's own tests read this line.
LINT_GATES=strata,ast,prsize,publish,meta,ceilings,hygiene,stoplist,rights,claimhome,scan
ROWS=(select "${LANES[@]}")
steps=() codes=() secs=() notes=()
failed=""
# lane_dir: the lanes' rows and output; lane: the lane this shell runs (empty outside the lanes).
lane="" lane_dir=""
# record STEP CODE SECS NOTE: one row of the summary. Inside a lane the row goes to $lane_dir/rec.STEP (replayed in
# ROWS order when the lanes end).
record() {
  if [ "$2" != - ] && [ "$2" -ne 0 ] && [ -z "$failed" ]; then
    failed=$1
  fi
  if [ -n "$lane" ]; then
    printf '%s\n%s\n%s\n' "$2" "$3" "$4" > "$lane_dir/rec.$1.tmp" && mv "$lane_dir/rec.$1.tmp" "$lane_dir/rec.$1"
  else
    steps+=("$1"); codes+=("$2"); secs+=("$3"); notes+=("$4")
  fi
}
# gate NAME: true if step NAME runs; after a failed selection, records NAME as not run instead.
gate() {
  [ "$failed" = select ] || return 0
  echo "== $1: not run (earlier failure: select)"
  record "$1" - 0 "not run (earlier failure: select)"
  return 1
}

# lint_ends_bar RC: true if lint's exit code ends the bar (header, "Lanes"). GitHub's text has CRLF line ends.
lint_ends_bar() {
  [ "$1" != 0 ] && [ "$1" != - ] && [ "${BAR_REST:-}" != 1 ] && ! grep -qiE '^bar-rest: yes[[:space:]]*$' <<< "${CORAL_PR_BODY:-}"
}
# faults_red: `RED-NOW: clippy: ..` for each planted fault that the log calls broken since the last look, with the compiler's line where the tool gives it. It stops nothing: they come last in their lane.
faults_said=0
faults_red() {
  local all
  mapfile -t all < <(cat "$logs"/clippy-planted*.log 2> /dev/null | awk '
    /^BROKEN / { if (id) print id; id = $2; next } id { if (/^ +error/) { sub(/^ +/, ""); id = id ": " $0 } print id; id = "" } END { if (id) print id }' | awk '!seen[$1]++')
  [ "${#all[@]}" -gt "$faults_said" ] || return 0
  printf 'RED-NOW: clippy: a planted fault does not compile: %s\n' "${all[@]:$faults_said}"
  faults_said=${#all[@]}
}
# clippy_red: `RED-NOW: clippy: error: ... (PLACE)` for each finding in the request's own crates that a running clippy has printed since the last look. With -D warnings each makes this check red, whatever main has; it stops nothing.
# An error of the compiler is compile_red's, and what clippy finds in the callers' crates is not the request's.
clippy_said=0
clippy_red() {
  local all
  mapfile -t all < <(awk 'FNR == 1 { e = "" } /^(error|warning)/ { e = /^error: / && !/^error: (could not compile|aborting due to)/ ? $0 : "" }
    e != "" && /^ *--> / { sub(/^ *--> /, ""); e = e " (" $0 ")"; if (!(e in seen)) { seen[e] = 1; print e }; e = "" }' "$logs"/clippy.log "$logs"/clippy-release-claim.log 2> /dev/null)
  [ "${#all[@]}" -gt "$clippy_said" ] || return 0
  printf 'RED-NOW: clippy: %s\n' "${all[@]:$clippy_said}"
  clippy_said=${#all[@]}
}
COMPILE_ENDED="the request does not compile (\`bar-rest: yes\` in the pull request's text, or BAR_REST=1, runs every lane to its end)"
# compile_red: true, once a log, when one of the logs in which the request's crates and those that use them are compiled has an error of the compiler (`error[E..]`) that is not main's own
# (lost_names_of_main.py): sets red_lane and red_what. The log of `cargo clippy` runs, with --keep-going, counts once it has ended, with every crate's errors; cargo verus and the pretend card's
# build end by themselves at the first crate that does not compile, but not before what runs beside it has ended (a proof of 5 minutes, tests of 20), so theirs count when cargo says "could not compile".
declare -A compile_said=()
compile_red() {
  local e lane f
  for e in clippy:clippy clippy:callers clippy:clippy-by-hand verus:verus test:fake-driver; do
    lane=${e%%:*} f="$logs/${e#*:}.log"
    [ -z "${compile_said[$f]:-}" ] && [ -s "$f" ] || continue
    [ "$lane" != clippy ] || [ -e "$f.end" ] || continue
    if ! grep -q '^error: could not compile' "$f" || ! grep -qE '^error\[E[0-9]+\]' "$f"; then
      [ ! -e "$f.end" ] || compile_said[$f]=1
      continue
    fi
    compile_said[$f]=1
    ! (cd "$ws" && python3 "$here/lost_names_of_main.py" "$f" "$base") > /dev/null 2>&1 || continue
    red_lane=$lane
    red_what=$(awk '/^error\[E[0-9]+\]/ && !e { e = $0 } e && /^ *--> / { sub(/^ *--> /, ""); print e " (" $0 ")"; d = 1; exit } END { if (e && !d) print e }' "$f")
    return 0
  done
  return 1
}
LINT_ENDED="lint is red (\`bar-rest: yes\` in the pull request's text, or BAR_REST=1, runs every lane to its end)"
# stop_lanes PID...: ends each lane's whole tree, and returns when none of it runs. By every process group in the tree, not the lane's own
# alone: `timeout` without --foreground and a new session have one of their own. TERM, and KILL after 5 s.
stop_lanes() {
  local t0=$SECONDS all=" " new g sig
  while :; do
    # the groups of the lanes' descendants now, and of the groups found before, those with a process that is no zombie
    new=$(cat /proc/[0-9]*/stat 2> /dev/null | sed -nE 's/^([0-9]+) \(.*\) (.) ([0-9]+) ([0-9]+) .*/\1 \3 \4 \2/p' | awk -v roots="$*" -v known="$all" '
      { up[$1] = $2; grp[$1] = $3; if ($4 !~ /^Z/) live[$1] = 1 }
      END {
        split(roots, r, " "); for (i in r) lane[r[i]] = 1
        split(known, k, " "); for (i in k) had[k[i]] = 1
        for (p in live) {
          q = p; for (n = 0; n < 200 && q > 1 && !(q in lane); n++) q = up[q]
          if (q in lane || grp[p] in had) out[grp[p]] = 1
        }
        for (g in out) print g
      }')
    [ -n "$new" ] || return 0
    [ $((SECONDS - t0)) -lt 15 ] || { echo "bar.sh: still running after 15 s: process groups $(paste -sd' ' <<< "$new")" >&2; return 0; }
    for g in $new; do
      if [ $((SECONDS - t0)) -ge 5 ]; then sig=KILL; elif [[ "$all" != *" $g "* ]]; then sig=TERM; else continue; fi
      kill "-$sig" -- "-$g" 2> /dev/null
    done
    for g in $new; do [[ "$all" == *" $g "* ]] || all+="$g "; done
    sleep 0.2
  done
}

# What a limit stopped is not checked, so it makes the bar red like a failure (a line far below the failures would hide it).
# One line each in $logs/cuts.test, with its seconds and the host's load, above the FAILURES list; the row begins with it. Nothing runs again by itself.
# The summary's FAILURES list: a lane pipes its failures, one a line, to `fail_lines LANE` (a file: the lanes are
# subshells). name_list: stdin's names on one line, each once, the first 8 and how many more.
fail_lines() { sed '/^$/d' >> "$logs/failures.$1"; }
name_list() {
  awk 'NF && !seen[$0]++ { if (++n <= 8) printf "%s%s", (n > 1 ? ", " : ""), $0 }
    END { if (n > 8) printf " (+%d more)", n - 8; if (!n) printf "no test named"; print "" }'
}
# suite_failures LOG...: the failed Python suites of the logs of lint_controls.sh, ci/run_ci_tests.py, ci/py_suites.py or
# one bare suite run, one `SUITE: TEST, TEST` a line. A suite's result line follows its unittest FAIL:/ERROR: lines.
# test_lint.py's last line names what failed and what the clock cut twice (`failed: TEST, TEST; cut: TEST`): it stands for a test with no such line.
suite_failures() {
  local log
  for log in "$@"; do
    awk '
      function flush(suite) { printf "%s: %s\n", suite, (n ? t : "no test named") (n > 8 ? " (+" n - 8 " more)" : ""); reset() }
      function reset() { t = ""; n = 0; split("", seen) }
      /^Ran [0-9]+ tests? in .* jobs: FAILED [0-9]+: / {
        reset(); sub(/^.* jobs: FAILED [0-9]+: /, ""); sub(/; cut: /, ", cut: "); n = split($0, all, ", ")
        for (i = 1; i <= n && i <= 8; i++) t = t (i > 1 ? ", " : "") all[i]
        next
      }
      /^(FAIL|ERROR): / && $2 ~ /(^|\.)(test_|setUp|tearDown)/ {
        name = (NF > 2 ? $3 : $2); gsub(/[()]|^\(?__main__\./, "", name)
        if (!seen[name]++ && ++n <= 8) t = t (n > 1 ? ", " : "") name
      }
      /^(lint-controls|py-suites): rc -?[0-9]+ (after|in) / { ended = 1; if ($3 != 0) flush($8); else reset() }
      /^ci-tests: ci\/[^:]+: / { ended = 1; sub(/:$/, "", $2); if (/(FAILED|import failed.*)$/) flush($2); else reset() }
      /^py-suites: FAILED: / { next }
      /^py-suites: [^ ]+\.py: .*no test/ && !/: no test of it says a name / { sub(/:$/, "", $2); print $2 ": it ran no test" }
      END { if (!ended && n) flush("its tests") }' "$log" 2> /dev/null
  done
}

# A step's output goes to its log and the terminal; its code is the command's own exit code.
run_logged() {
  local log=$1
  shift
  rm -f "$log.end"
  "$@" 2>&1 | tee "$log"
  local r=${PIPESTATUS[0]}
  : > "$log.end"
  return "$r"
}

# make_shim: write the cargo shim and the driver wrapper (see the header); sets shim and results. The wrapper tees
# the driver's stdout into $results/<package>.<crate>.<pid> and its stderr into the same name plus ".err".
make_shim() {
  shim="$logs/shim" results="$logs/verus-results"
  mkdir -p "$shim/built" "$results"
  cat > "$shim/cargo" <<'EOF'
#!/bin/bash
# bash, not sh: dash drops the hyphenated per-package variables cargo-verus passes to its driver.
if [ -n "${RUSTC_WRAPPER:-}" ]; then
  export BAR_VERUS_DRIVER="$RUSTC_WRAPPER" RUSTC_WRAPPER="$BAR_SHIM/rustc-wrapper"
fi
# The verus step (BAR_ARTIFACTS set): cargo's artifact messages (one JSON object per unit, with "fresh" and the unit's
# files) go to BAR_ARTIFACTS; every other line passes through. Diagnostics are rendered as usual, on stderr.
# `cargo verus build` runs `cargo build`; `cargo verus focus` runs `cargo check`: both are captured.
if { [ "${1:-}" = build ] || [ "${1:-}" = check ]; } && [ -n "${BAR_ARTIFACTS:-}" ]; then
  set -o pipefail
  # BAR_TIMINGS (the verus step's focus run): cargo's per-unit timing report too, an option after the subcommand
  [ -z "${BAR_TIMINGS:-}" ] || set -- "$1" --timings "${@:2}"
  "$BAR_REAL_CARGO" "$@" --message-format=json-render-diagnostics | while IFS= read -r line; do
    case "$line" in '{"reason":'*) printf '%s\n' "$line" >> "$BAR_ARTIFACTS" ;; *) printf '%s\n' "$line" ;; esac
  done
  exit "${PIPESTATUS[0]}"
fi
exec "$BAR_REAL_CARGO" "$@"
EOF
  cat > "$shim/rustc-wrapper" <<'EOF'
#!/bin/bash
set -o pipefail
export RUSTC_WRAPPER="$BAR_VERUS_DRIVER"
[ -n "${CARGO_PKG_NAME:-}" ] || exec "$BAR_VERUS_DRIVER" "$@"
out="$BAR_RESULTS/$CARGO_PKG_NAME.${CARGO_CRATE_NAME:-crate}.$$"
pre=()
# A crate that asks for the checks of tools/api_safety.py (BAR_API_SAFETY: their names): its library's driver arguments get
# api_safety.py's FLAGS appended below, and $BAR_SHIM/api-safety/<package>
# records the run: its exit code, its output file and the arguments it got. api_safety.py check accepts nothing else, since
# cargo does not know the flags.
api="" val=""
if [[ " ${BAR_API_SAFETY:-} " == *" $CARGO_PKG_NAME "* && " $* " == *" --crate-type lib "* ]]; then
  api="$BAR_SHIM/api-safety/$CARGO_PKG_NAME"
  mkdir -p "${api%/*}" && rm -f "$api" && rm -rf "$api.log" || exit 1
  var=$(env | grep -oE "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME}-[0-9][^=]*" | head -n 1)
  if [ -z "$var" ]; then
    echo "bar.sh: no __VERUS_DRIVER_ARGS_FOR_$CARGO_PKG_NAME-* from cargo-verus: cannot ask for check-api-safety" >&2
    exit 1
  fi
  val=$(printenv "$var")
  # --log vir: Verus writes what the crate reaches, others' functions too, to $api.log/crate.vir, and api_safety.py reads it there.
  for a in --log-dir "$api.log" --log vir --no-external-by-default -V check-api-safety --no-cheating; do
    val+="__VERUS_DRIVER_ARGS_SEP__$a"
  done
  pre=(env "$var=$val")
fi
api_record() { [ -z "$api" ] || printf '%s\n%s\n%s\n' "$1" "$out" "$val" > "$api"; }
# A module-scoped crate in the one focus run (BAR_SCOPE: "PACKAGE<TAB>LIB<TAB>VERUS ARGS" lines): cargo-verus hands
# each package its own driver arguments in __VERUS_DRIVER_ARGS_FOR_<package>-<version>-<hash>, each argument after a
# __VERUS_DRIVER_ARGS_SEP__. The library gets its --verify-module flags appended there; the package's other targets
# (bins) get --no-verify and an output name no evidence reads, as the --lib module runs never built them.
if [ -n "${BAR_SCOPE:-}" ] && line=$(awk -F'\t' -v p="$CARGO_PKG_NAME" '$1 == p { print; exit }' "$BAR_SCOPE") &&
  [ -n "$line" ]; then
  IFS=$'\t' read -r _ slib sargs <<< "$line"
  var=$(env | grep -oE "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME}-[0-9][^=]*" | head -n 1)
  if [ -z "$var" ]; then
    echo "bar.sh: no __VERUS_DRIVER_ARGS_FOR_$CARGO_PKG_NAME-* from cargo-verus: cannot scope its modules" >&2
    exit 1
  fi
  if [[ " $* " != *" --crate-name $slib "* || " $* " != *" --crate-type lib "* ]]; then
    sargs=--no-verify out="$BAR_RESULTS/$CARGO_PKG_NAME.unscoped-${CARGO_CRATE_NAME:-crate}.$$"
  fi
  val=$(printenv "$var")
  for a in $sargs; do val+="__VERUS_DRIVER_ARGS_SEP__$a"; done
  pre=(env "$var=$val")
fi
# A crate whose very texts were proved before (BAR_TAKEN, proofs_take): built without the solver, its words where no evidence is read from.
if [[ " ${BAR_TAKEN:-} " == *" $CARGO_PKG_NAME "* && " $* " != *" --crate-name build_script_"* ]]; then
  var=$(env | grep -oE "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME}-[0-9][^=]*" | head -n 1)
  [ -n "$var" ] || { echo "bar.sh: no __VERUS_DRIVER_ARGS_FOR_$CARGO_PKG_NAME-* from cargo-verus: cannot build it without the solver" >&2; exit 1; }
  pre=(env "$var=$(printenv "$var")__VERUS_DRIVER_ARGS_SEP__--no-verify")
  mkdir -p "$BAR_SHIM/taken" && out="$BAR_SHIM/taken/${out##*/}" || exit 1
fi
# A crate of the workspace that this run builds for others and does not prove (cargo-verus hands it --no-verify): Verus's borrow check of its proof
# code is left out too, a third of such a build. The run that proves the crate makes that check, as it makes its proofs. Cargo sees neither: to it a crate
# built this way is fresh, with this flag as with --no-verify alone. So whoever proves a crate wipes it first (coral-main-verus, ci/prove_crates.sh) or
# asks for its pass record (cache_py: a fresh crate without one is wiped and proved), and counts nothing without a results line of its own.
# rustc's borrow check of the code that runs stays. A crate that the pull request edits (BAR_EDITED) keeps the check wherever it is built.
own=$(env | grep -E "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME}-[0-9]" | head -n 1)
# Such a crate comes from the machine's store of built crates (ci/types_store.py) when any check has built the same one before, in whichever folder: the base has moved since the last check of this folder in most checks, and that check had edits
# of its own, so each built 40 to 60 crates that others had. Another source, argument or crate below is another entry there. A crate that this run proves is never taken: it is only kept, for it is what the crates above it stand on. One that the
# pull request edits is taken only when it had its whole check.
kept=""
[[ -z "${VT_STORE:-}" || "$CARGO_PKG_NAME" != coral-* || " $* " != *" --crate-type lib "* ]] || kept=1
store() { [ -z "$kept" ] || python3 -I -S "$BAR_BUILT" "$1" "$BAR_VERUS_DRIVER" "${@:2}" 2>> "$VT_DIR/store.log"; }
unproved=""
if [[ "$own" == *"__VERUS_DRIVER_ARGS_SEP__--no-verify"* && "$own" != *"__VERUS_DRIVER_ARGS_SEP__--is-vstd"* && " $* " != *" --crate-name build_script_"* ]]; then unproved=1; fi
# A crate without Verus's metadata (the kernels' crates, the plans' schema: 36 of them) has no arguments of its own; nothing is proved of it either. One that this run names keeps its place: its words are read (plain_results).
[ -n "$own" ] || [ -n "${CARGO_PRIMARY_PACKAGE:-}" ] || [[ " $* " == *" --crate-name build_script_"* ]] || unproved=1
if [ -n "$unproved" ] && [ -n "$kept" ] && [ ${#pre[@]} -eq 0 ]; then
  if had=$(store get "$@") && { [ "$had" = whole ] || [[ " ${BAR_EDITED:-} " != *" $CARGO_PKG_NAME "* ]]; }; then
    echo "$CARGO_PKG_NAME" >> "$VT_DIR/taken"
    exit 0
  fi
  echo "$CARGO_PKG_NAME" >> "$VT_DIR/made"
fi
# A crate that this run proves: what stands on it needs its build, not its proof. So it is built with nothing proved (or comes from the store), and this very call, as it was, waits in a folder of its own for proofs_beside, which runs it with
# another output folder. BAR_BESIDE names the folder of the calls; without it, and for a crate whose arguments the wrapper changes or that does not end as cost_flags have it, the proof is made here and its dependents wait for it.
sep=__VERUS_DRIVER_ARGS_SEP__
proofs="${sep}--smt-option${sep}smt.random_seed=0${sep}--output-json${sep}--time-expanded"
# plain: the environment in which cargo would build the crate for others. CARGO_PRIMARY_PACKAGE goes: with it Verus's driver leaves out what it has not to prove, no .rmeta, no .vir, and what stands on the crate could not be built.
plain=(env -u CARGO_PRIMARY_PACKAGE "${own%%=*}=${sep}--no-verify$(o=${own#*=}; echo "${o%"$proofs"}")")
stored() { "${plain[@]}" python3 -I -S "$BAR_BUILT" "$1" "$BAR_VERUS_DRIVER" "${@:2}" 2>> "$VT_DIR/store.log"; }
# One whose very texts were proved before (BAR_TAKEN) is a build for others here too.
if [[ " ${BAR_TAKEN:-} " == *" $CARGO_PKG_NAME "* ]] && [ -n "$kept" ] && [[ "$own" == *"$proofs" ]] && stored get "$@" > /dev/null; then
  echo "$CARGO_PKG_NAME" >> "$VT_DIR/taken"
  exit 0
fi
if [ -n "${BAR_BESIDE:-}" ] && [ -n "$kept" ] && [ -z "$unproved" ] && [ ${#pre[@]} -eq 0 ] && [[ "$own" == *"$proofs" ]]; then
  call="$BAR_BESIDE/$CARGO_PKG_NAME.$$"
  if ! stored get "$@" > /dev/null; then
    q=$(mktemp -d "$BAR_SHIM/quick.XXXXXX") || exit 1
    # Its proof makes the borrow check of its proof code; a crate that cannot be read without it is built with it here too, and those words count.
    if "${plain[@]}" "$BAR_VERUS_DRIVER" "$@" --no-lifetime > "$q/out" 2> "$q/err"; then cat "$q/out"; cat "$q/err" >&2
    else "${plain[@]}" "$BAR_VERUS_DRIVER" "$@" || exit; fi
    rm -rf "$q"
    stored put "$@"
  fi
  mkdir -p "$call" && env -0 > "$call/env" && pwd > "$call/cwd" && printf '%s\0' "$@" > "$call/args" && : > "$call.asked" || exit 1
  exit 0
fi
if [ -n "$unproved" ] && [ -n "$own" ] && [[ " ${BAR_EDITED:-} " != *" $CARGO_PKG_NAME "* ]]; then
  # Not every crate can be read without it (a function that returns `impl Iterator`, coral-collections): what fails is built again as before, and only that build's words count.
  q=$(mktemp -d "$BAR_SHIM/quick.XXXXXX") || exit 1
  if "$BAR_VERUS_DRIVER" "$@" --no-lifetime > "$q/out" 2> "$q/err"; then
    cat "$q/out"; cat "$q/err" >&2
    mv "$q/out" "$out"; mv "$q/err" "$out.err"; rmdir "$q"
    store put "$@"
    exit 0
  fi
  rm -rf "$q"
fi
# keep RC ARGS..: a good build goes into the store; one with nothing proved had its whole check here.
# A whole build is the same whether cargo was asked for the crate by name or not, so it is kept as one that was not: under the key by which others look for it.
keep() {(
  unset CARGO_PRIMARY_PACKAGE
  if [ "$1" -eq 0 ] && store put "${@:2}" && [ -n "$unproved" ]; then store whole "${@:2}"; fi
)}
if [ -z "${BAR_COSTS:-}" ]; then
  ${pre[@]+"${pre[@]}"} "$BAR_VERUS_DRIVER" "$@" 2> >(tee "$out.err" >&2) | tee "$out"
  rc=$?
  api_record "$rc"
  keep "$rc" "$@"
  exit "$rc"
fi
# BAR_COSTS (the verus lane's focus run, given --output-json): Verus prints its results as a JSON object holding each
# function's rlimit, in place of the results line. The object stays in $out (the rlimit check reads it, never the log);
# the results line it stands for is added to $out and printed, so every reader sees the line as in a run without it.
${pre[@]+"${pre[@]}"} "$BAR_VERUS_DRIVER" "$@" 2> >(tee "$out.err" >&2) > "$out"
rc=$?
if grep -q '^{' "$out"; then
  python3 "$BAR_TOOLS/verus_results.py" lines "$out" || exit 1
else
  cat "$out"
fi
api_record "$rc"
keep "$rc" "$@"
exit $rc
EOF
  chmod +x "$shim/cargo" "$shim/rustc-wrapper"
}

# proofs_beside DIR MOST LOG: runs the calls that the rustc-wrapper laid into DIR (BAR_BESIDE), at most MOST at once, until DIR/over is there and none is left. Each is the wrapper's own call of the driver, as cargo made it, but for its output
# folder: its words go where every proof's words go. What a failed one says is printed and goes to LOG as cargo writes it. DIR/secs has the seconds of each; the exit code is 1 when a proof failed or left no exit code.
proofs_beside() {
  local dir=$1 most=$2 log=$3 j c bad=0
  while :; do
    for j in "$dir"/*.asked; do
      [ -e "$j" ] || continue
      while [ "$(jobs -rp | wc -l)" -ge "$most" ]; do wait -n 2> /dev/null || true; done
      mv "$j" "${j%.asked}.begun"
      proof_beside "${j%.asked}" "$dir" "$log" &
    done
    if [ -e "$dir/over" ] && ! compgen -G "$dir/*.asked" > /dev/null; then break; fi
    sleep 0.2
  done
  wait
  for j in "$dir"/*.begun; do
    [ -e "$j" ] || continue
    c=${j##*/} c=${c%.begun}
    [ "$(cat "${j%.begun}/rc" 2> /dev/null)" = 0 ] || { bad=1; echo "== verus: the proof of ${c%.*} beside the builds: exit $(cat "${j%.begun}/rc" 2> /dev/null || echo unknown)"; }
  done
  return $bad
}
proof_beside() {
  local j=$1 dir=$2 log=$3 c=${1##*/} at rc=0 a=() envs=() x before=""
  at=$(ms_now)
  mkdir -p "$j/lib"
  mapfile -d '' envs < "$j/env"
  while IFS= read -r -d '' x; do
    [ "$before" != --out-dir ] || x="$j/lib"
    a+=("$x")
    before=$x
  done < "$j/args"
  # nice: what others wait for, a build, goes first.
  (cd "$(cat "$j/cwd")" && exec env -i "${envs[@]}" BAR_BESIDE= VT_STORE= nice -n 5 "$shim/rustc-wrapper" "${a[@]}") > "$j/out" 2> "$j/err" || rc=$?
  if [ "$rc" -ne 0 ]; then
    { python3 -c "$rendered_py" "$j/err"; cat "$j/out"; echo "error: could not compile \`${c%.*}\` (lib), its proof beside the builds"; } | tee -a "$log"
  else
    cat "$j/out"
  fi
  rm -rf "$j/lib"
  printf '%s\t%s\n' "${c%.*}" "$((($(ms_now) - at) / 1000))" >> "$dir/secs"
  echo "$rc" > "$j/rc"
}
# rustc's words as cargo prints them: a line of JSON has them ready in `rendered`; any other line is said as it is.
rendered_py='
import json, sys
for ln in open(sys.argv[1], errors="replace"):
    try:
        m = json.loads(ln)
    except ValueError:
        m = None
    if not isinstance(m, dict):
        print(ln, end="")
    elif m.get("rendered"):
        print(m["rendered"], end="")
'

# run_verus LOG ARGS...: run cargo-verus ARGS from the workspace through the shim; returns cargo-verus's exit code.
# With BAR_ARTIFACTS set, cargo's artifact messages go to that file (see the shim).
run_verus() {
  local log=$1 real_cargo
  shift
  real_cargo=$(command -v cargo)
  (cd "$ws" && export VT_STORE="$built_store" VT_DIR="$shim/built" BAR_BUILT="$here/../../ci/types_store.py" BAR_REAL_CARGO="$real_cargo" BAR_SHIM="$shim" BAR_RESULTS="$results" BAR_TOOLS="$here" BAR_TAKEN="${!taken[*]}" BAR_EDITED="${packages[*]-}" CARGO="$shim/cargo" &&
    run_logged "$log" cargo-verus "$@")
}

# The pass records of "Cache hits" (see the header), one program with two commands. Inputs: the record directory,
# cargo's artifact messages of one build, `cargo metadata --no-deps` output (crate name -> manifest path).
#   classify DIR ARTIFACTS METADATA CRATE...   one line per crate: "CRATE<TAB>built", "CRATE<TAB>absent",
#                                              "CRATE<TAB>fresh-ok<TAB>TOTAL<TAB>HEAD" or "CRATE<TAB>fresh-new<TAB>WHY"
#   record DIR ARTIFACTS METADATA HEAD CRATE=TOTAL...   write a record for each crate cargo built in that build
# A record is written atomically (a temporary file renamed over it). Any error reading a record is a mismatch.
cache_py='
import json, os, sys, time
cmd, store, arts, meta = sys.argv[1:5]
rest = sys.argv[5:]
try:
    manifests = {p["name"]: p["manifest_path"] for p in json.load(open(meta))["packages"]}
except Exception:
    manifests = {}
units = {}  # crate -> [fresh flags], [files]
try:
    lines = open(arts).read().splitlines()
except OSError:
    lines = []
by_manifest = {m: c for c, m in manifests.items()}
for ln in lines:
    try:
        m = json.loads(ln)
    except ValueError:
        continue
    if m.get("reason") != "compiler-artifact" or "custom-build" in m.get("target", {}).get("kind", []):
        continue
    c = by_manifest.get(m.get("manifest_path"))
    if c is None:
        continue
    fresh, files = units.setdefault(c, ([], []))
    fresh.append(bool(m.get("fresh")))
    files.extend(f for f in m.get("filenames", []) if "/deps/" in f)
def stat(files):
    out = {}
    for f in sorted(set(files)):
        try:
            s = os.stat(f)
        except OSError:
            return None
        out[f] = [s.st_ino, s.st_size, s.st_mtime_ns]
    return out
release = os.environ.get("VERUS_RELEASE", "")
if cmd == "classify":
    for c in rest:
        if c not in units:
            print(f"{c}\tabsent")
            continue
        fresh, files = units[c]
        if not all(fresh):
            print(f"{c}\tbuilt")
            continue
        now = stat(files)
        try:
            rec = json.load(open(os.path.join(store, c + ".json")))
        except (OSError, ValueError):
            rec = None
        if rec is None:
            why = "no recorded pass for it in this target dir"
        elif rec.get("verus_release") != release:
            why = "its recorded pass was under another Verus release"
        elif not now or rec.get("files") != now:
            why = "its build output is not the one its recorded pass produced (rebuilt since, or other flags)"
        else:
            total, rhead = rec.get("total"), rec.get("head")
            print(f"{c}\tfresh-ok\t{total}\t{rhead}")
            continue
        print(f"{c}\tfresh-new\t{why}")
elif cmd == "record":
    head, pairs = rest[0], rest[1:]
    os.makedirs(store, exist_ok=True)
    for pair in pairs:
        c, total = pair.rsplit("=", 1)
        if c not in units or all(units[c][0]):
            continue  # not compiled in this build: nothing new to record
        now = stat(units[c][1])
        if not now:
            continue
        path = os.path.join(store, c + ".json")
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump({"crate": c, "files": now, "verus_release": release, "total": int(total), "head": head,
                       "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, fh)
        os.replace(tmp, path)
else:
    sys.exit(f"bar.sh cache: unknown command {cmd}")
'

# The verus step's time split (measurement only), from the focus run's cargo --timings report: HTML CRATE... (the
# verified crates, whole or module-scoped) -> one line: the focus run's wall, the dependency rebuild (every other unit
# cargo built: count, summed seconds, span, the slowest three) and each verified crate's compile-and-verify seconds.
timing_py='
import json, os, re, sys
html, sel = open(sys.argv[1], errors="replace").read(), set(sys.argv[2:])
# The proofs that ran beside the builds, by proofs_beside: cargo knows their plain builds alone, and those are builds for others.
beside = {}
if os.path.exists(os.environ.get("BESIDE", "")):
    beside = {c: float(s) for c, s in (ln.split("\t") for ln in open(os.environ["BESIDE"]))}
sel -= set(beside)
m = re.search(r"const UNIT_DATA = (\[.*?\]);\n", html, re.S)
units = json.loads(m.group(1)) if m else []
if not units:
    sys.exit(1)
end = lambda u: float(u["start"]) + float(u["duration"])
wall = max(end(u) for u in units)
deps = [u for u in units if u["name"] not in sel]
ver = dict(beside)
for u in units:
    if u["name"] in sel:
        ver[u["name"]] = ver.get(u["name"], 0.0) + float(u["duration"])
wall = max(wall, float(os.environ.get("BESIDE_WALL") or 0)) if beside else wall
out = [f"focus run {wall:.0f} s"]
if deps:
    by = {}
    for u in deps:
        by[u["name"]] = by.get(u["name"], 0.0) + float(u["duration"])
    span = max(end(u) for u in deps) - min(float(u["start"]) for u in deps)
    top = ", ".join(f"{k} {v:.0f} s" for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:3])
    out.append(f"dependency rebuild {len(by)} crates, {sum(by.values()):.0f} s summed, {span:.0f} s span ({top})")
else:
    out.append("dependency rebuild none (fresh)")
out.append("verify " + (", ".join(f"{k} {v:.0f} s" for k, v in sorted(ver.items(), key=lambda kv: -kv[1])) or "none (fresh)"))
print("; ".join(out))
'

results_re='^verification results:: ([0-9]+) verified, ([0-9]+) errors?$'
# results_of FILE: "VERIFIED ERRORS" for each results line of one compiler run's stdout copy.
results_of() { sed -nE "s/$results_re/\\1 \\2/p" "$1"; }
# With --verify-module, Verus marks the line; requiring the mark shows the flag reached the driver.
module_results_re='^verification results:: ([0-9]+) verified, ([0-9]+) errors? '
module_results_re+='\(partial verification with `--verify-\*`\)$'
# Verus's panic when --verify-root names a crate root that holds no Verus items of its own (rust_verify's
# user_filter.rs, filter_modules: the root is a Verus module only when it holds a Verus item). Verus checks every
# --verify-module name before (a wrong one is refused, "could not find module"), so with --verify-root it means only
# that the root holds nothing to verify. affected.py asks for the root only when its file holds verus! code
# (module_roots=); this covers a root whose verus! code holds no item (only `use` lines, or all inside inline modules).
root_panic='Some modules were not found in the krate modules'

# lib_target CRATE: "LIB ROOT", the library target of CRATE from cargo metadata (no dependency resolution needed): its
# crate name (the target name with "-" as "_", as cargo passes it to the driver in CARGO_CRATE_NAME) and its root file.
# Prints nothing when CRATE has no library.
lib_target() {
  (cd "$ws" && cargo metadata --no-deps --offline --format-version 1 2> "$logs/metadata.err" |
    python3 -c '
import json, sys
crate = sys.argv[1]
for p in json.load(sys.stdin)["packages"]:
    if p["name"] == crate:
        libs = [t for t in p["targets"] if "lib" in t["kind"] or "proc-macro" in t["kind"]]
        if libs:
            print(libs[0].get("name", crate).replace("-", "_"), libs[0]["src_path"])
' "$1")
}

# module_check CRATE MODULES TAG [SCOPE]: verify modules of CRATE's library (the checks of "Module mode" in the
# header), printing a FAIL line for each check it misses. MODULES is one module path, or with SCOPE (module scope, see
# "verus" in the header) a space-separated list of top-level modules, each passed as its own --verify-module in ONE
# Verus run (Verus repeats the flag and verifies each module with every module under it), plus --verify-root when
# SCOPE is "root". Each module needs its own "verifying module" note in this run; in module scope a note of a module
# under it counts too (Verus prints one note per module that holds functions, and a top-level module can hold only
# submodules). The root needs no note (a root of `mod` lines holds no function), and a run of the root alone may
# report 0 verified. Logs go to $logs/verus$TAG.log and the driver's copies to $logs/verus-results$TAG (a directory of
# its own, so no earlier build's files count). Sets mc_lines to the lines it relied on. Returns 0 only on fresh
# evidence from this run, 2 when CRATE has no library.
# A module with no Verus items of its own (its file holds only `mod` lines) is not one Verus accepts: Verus refuses it
# ("could not find module M specified by --verify-module") and lists the modules it does accept, M's submodules among
# them. Then module_check runs Verus once more with M replaced by the outermost listed modules under M (Verus's
# --verify-module is a path-prefix match, so they cover all of M), from that second run's own evidence only; for M a
# note of a module under it counts, in either mode, since M itself holds nothing to verify. A refused module with no
# listed submodule (a wrong name) fails, and the same second run verifies the other modules: one refusal stops Verus
# for every module of the run, so without it they would go unchecked.
# feature_args CRATE: `--features CRATE/F` for each feature affected.py's module_features= turns on for CRATE (a
# module-scoped crate whose edited test-support module is verified with that feature: module_scope), one word a line.
# cargo-verus refuses a Verus-relevant option (--features) after --lib, so callers put these first.
feature_args() {
  local f
  for f in ${mfeatures[@]+"${mfeatures[@]}"}; do [ "${f%%/*}" != "$1" ] || printf -- '--features\n%s\n' "$f"; done
}

module_check() {
  local mcrate=$1 module=$2 tag=$3 scope=${4:-}
  local -a fargs=()
  mapfile -t fargs < <(feature_args "$mcrate")
  local root lib rc=0 f n runs=0 total=0 errs=0 bad=0 mod_lines res_lines m rest hit exp_lines="" vlog
  local -a margs=() mlist=() mseen=() vlist=() sub_mods=()
  local -A expanded=() refused=()
  local second=0
  mc_lines=""
  read -r lib root < <(lib_target "$mcrate")
  if [ -z "$root" ] || [ ! -f "$root" ]; then
    cat "$logs/metadata.err" >&2
    echo "bar.sh: no library crate named $mcrate in the workspace" >&2
    return 2
  fi
  # A new mtime, same content: cargo rebuilds $mcrate (and runs Verus); ci/in-image.sh compares content only.
  touch -m "$root" || { echo "bar.sh: cannot touch $root" >&2; return 1; }
  make_shim
  results="$logs/verus-results$tag"
  mkdir -p "$results"
  read -r -a mlist <<< "$module"
  vlist=(${mlist[@]+"${mlist[@]}"})
  vlog="$logs/verus$tag.log"
  while :; do
    margs=()
    for m in ${vlist[@]+"${vlist[@]}"}; do margs+=(--verify-module "$m"); done
    [ "$scope" != root ] || margs+=(--verify-root)
    # --lib: the module is the library's. Without it cargo also builds the crate's bin targets with the same
    # --verify-module, where the module does not exist, and the run fails though the library verified.
    echo "== verus module: cargo verus focus -p $mcrate ${fargs[*]+${fargs[*]} }--lib -- ${margs[*]}"
    rc=0
    run_verus "$vlog" verus focus -p "$mcrate" ${fargs[@]+"${fargs[@]}"} --lib -- "${margs[@]}" || rc=$?
    [ "$rc" -ne 0 ] && [ "$second" -eq 0 ] || break
    second=1
    # Which modules Verus refused, and what is listed under each (expand_itemless below).
    exp_lines=$(expand_itemless "$results/$mcrate.$lib" ${mlist[@]+"${mlist[@]}"}) || break
    [ -n "$exp_lines" ] || break
    vlist=()
    while read -r m rest; do
      if [ "$rest" = - ]; then
        # Refused with nothing under it: it fails, and the other modules still run (one refusal stops Verus for all).
        refused[$m]=1
        echo "  FAIL $mcrate: Verus refused module $m and lists no module under it (a wrong name, or its verus! code" \
          "is only under a cfg the build leaves off)"
      elif [ -n "$rest" ]; then
        expanded[$m]=1
        read -r -a sub_mods <<< "$rest"
        vlist+=("${sub_mods[@]}")
        echo "  note: module $m has no Verus items of its own; verifying its submodules: $rest"
      else
        vlist+=("$m")
      fi
    done <<< "$exp_lines"
    # Nothing left to verify (every module refused, no root): the first run's failures stand.
    [ ${#vlist[@]} -gt 0 ] || [ "$scope" = root ] || break
    # A second run with its own evidence: a fresh results directory and log, and a new mtime so cargo runs Verus.
    results="$logs/verus-results$tag.submodules"
    vlog="$logs/verus$tag.submodules.log"
    mkdir -p "$results"
    touch -m "$root" || { echo "bar.sh: cannot touch $root" >&2; return 1; }
  done
  module_evidence "$mcrate" "$lib" "$results" "$scope" "${mlist[*]-}" "${!expanded[*]}" || bad=1
  [ "$rc" -eq 0 ] || { echo "  FAIL cargo verus focus exit $rc"; bad=1; }
  [ ${#refused[@]} -eq 0 ] || bad=1
  for m in ${mlist[@]+"${mlist[@]}"}; do
    [ -n "${expanded[$m]+x}" ] || continue
    mc_lines="note: module $m holds no Verus items of its own; verified as its submodules ($vlog)"$'\n'"$mc_lines"
  done
  return "$bad"
}

# module_evidence CRATE LIB RESULTS SCOPE "MODULES" "EXPANDED": the evidence checks of a module run (module_check,
# or the one focus run for a module-scoped crate) on the driver's copies in RESULTS: every compiler run of CRATE's
# library (RESULTS/CRATE.LIB.*) printed a partial-verification results line, with 0 errors and N > 0 in total (a run of
# the root alone may report 0), and each module of MODULES has its "verifying module" note (EXPANDED: the modules
# verified as their submodules, for which a note of a module under it counts). Prints a FAIL line per miss, sets
# mc_lines to the lines it relied on, returns 1 on any miss.
module_evidence() {
  local mcrate=$1 lib=$2 results=$3 scope=$4 f m n hit mod_lines="" res_lines="" runs=0 total=0 errs=0 bad=0 v e
  local -a mlist=() mseen=()
  local -A expanded=()
  read -r -a mlist <<< "$5"
  for m in $6; do expanded[$m]=1; done
  # The module line is a note on the driver's stderr (a JSON diagnostic when cargo runs it). It is read from the
  # wrapper's copy of this run's stderr, never from cargo's output: cargo re-prints a fresh crate's stored messages,
  # module notes included. A module path holds only word characters and "::", so it is its own extended regex;
  # "session::kv" does not count for "session" (module mode); in module scope it does, and so does a note naming one
  # function of the module (", function f": a function Verus checks in its own query).
  local sub="" end='("|[[:space:]]*$)'
  [ -z "$scope" ] || { sub='(::[A-Za-z0-9_]+)*'; end='(, function [^"]*)?("|[[:space:]]*$)'; }
  mod_lines="" res_lines=""
  # Only the library's compiler runs count (and every one of them must show the results line).
  for f in "$results/$mcrate.$lib".*; do
    [ -e "$f" ] || continue
    case "$f" in *.err) continue ;; esac
    for m in ${mlist[@]+"${mlist[@]}"}; do
      hit="verifying module $m"
      if [ -n "${expanded[$m]+x}" ]; then
        # The module holds nothing of its own: the first note of a module under it, named as printed.
        hit=$(grep -m1 -oE "(^note: |\"message\": *\")verifying module ${m}(::[A-Za-z0-9_]+)+(, function [^\"]*)?(\"|[[:space:]]*$)" \
          "$f.err" 2> /dev/null | grep -oE "verifying module ${m}(::[A-Za-z0-9_]+)+") || continue
      else
        grep -qE "(^note: |\"message\": *\")verifying module ${m}${sub}${end}" "$f.err" 2> /dev/null || continue
      fi
      case " ${mseen[*]-} " in *" $m "*) ;; *) mseen+=("$m") mod_lines+="note: $hit (driver stderr, ${f##*/}.err)"$'\n' ;; esac
    done
    runs=$((runs + 1))
    n=$(grep -cE "$module_results_re" "$f")
    if [ "$n" -eq 0 ]; then
      echo "  FAIL $mcrate: compiler run ${f##*/} printed no partial-verification results line"
      bad=1
    fi
    res_lines+=$(grep -E "$module_results_re" "$f")$'\n'
    while read -r v e; do
      total=$((total + v))
      errs=$((errs + e))
    done < <(sed -nE "s/$module_results_re/\\1 \\2/p" "$f")
  done
  if [ "$runs" -eq 0 ]; then
    echo "  FAIL $mcrate: the Verus driver did not run for it in this run (cached replay, or the wrapper not engaged)"
    bad=1
  else
    [ "$errs" -eq 0 ] || { echo "  FAIL $mcrate: $errs errors"; bad=1; }
    if [ "$total" -eq 0 ] && { [ ${#mlist[@]} -gt 0 ] || [ "$scope" != root ]; }; then
      echo "  FAIL $mcrate: 0 verified (nothing was checked, or Verus panicked)"
      bad=1
    fi
    for m in ${mlist[@]+"${mlist[@]}"}; do
      case " ${mseen[*]-} " in *" $m "*) continue ;; esac
      echo "  FAIL $mcrate: no \"verifying module $m\" line in this run (wrong module name?)"
      bad=1
    done
  fi
  mc_lines="$mod_lines$res_lines"
  return "$bad"
}

# expand_itemless PREFIX MODULE...: after a Verus run that refused modules, read the driver's stderr copies
# (PREFIX.*.err, plain text or cargo's JSON diagnostics) for Verus's "could not find module M specified by
# --verify-module" and its list of available modules. Prints one line per MODULE: "M SUB..." with the outermost listed
# modules under M for a refused M, "M -" for a refused M with no listed submodule (a wrong name, or verus! code only
# under a cfg the build leaves off: it fails), "M" alone for an accepted one. Prints nothing when no MODULE was refused.
expand_itemless() {
  local prefix=$1
  shift
  python3 - "$prefix" "$@" <<'PY'
import glob, json, re, sys
prefix, mods = sys.argv[1], sys.argv[2:]
text = []
for f in sorted(glob.glob(glob.escape(prefix) + ".*.err")):
    for line in open(f, encoding="utf-8", errors="replace"):
        if line.startswith("{"):
            try:
                v = json.loads(line)
            except ValueError:
                v = None
            if isinstance(v, dict):
                line = v.get("message") or ""
        text.append(line)
text = "\n".join(text)
refused = set(re.findall(r"could not find module (\S+) specified by --verify-module", text))
avail = set(re.findall(r"^\s*- ([A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)*)\s*$", text, re.M))
out = []
for m in mods:
    if m not in refused:
        out.append(m)
        continue
    under = sorted(a for a in avail if a.startswith(m + "::"))
    top = [a for a in under if not any(a.startswith(b + "::") for b in under)]
    out.append(" ".join([m] + (top or ["-"])))
if refused & set(mods):
    print("\n".join(out))
PY
}

# module_mode: the --module run (see the header). Exit 0 only on fresh evidence from this run.
module_mode() {
  local bad=0
  module_check "$mcrate" "$module" "" || bad=$?
  [ "$bad" -ne 2 ] || return 2
  echo
  echo "bar.sh module result for $mcrate::$module at $head"
  printf '%s' "$mc_lines" | sed '/^$/d; s/^/  relied on: /'
  if [ "$bad" -eq 0 ]; then echo "RESULT: PASS"; else echo "RESULT: FAIL"; fi
  echo "logs: $logs"
  return "$bad"
}
# check_results DIR CHECK CRATE...: one line per crate; exit 1 unless each crate has a results line with 0 errors in
# every compiler run of it (build scripts excepted), and N > 0 in total when it holds a verus! block. A crate with no
# compiler run is looked up in CHECK's cache classification (CHECK=first: "$logs/verus-cache.tsv"; CHECK=strict, the
# build after `cargo clean -p`: nothing counts but a results line). In the first check a fresh crate with no matching
# record is listed in "$logs/verus-recheck" instead of failing (when the build succeeded). Each crate that passed on
# this run's results lines goes to "$logs/verus-passed" as CRATE=TOTAL, and each crate that passed (a cache hit too) to
# "$logs/verus-ok", one name a line.
check_results() {
  local dir=$1 check=$2 bad=0 c f n lines total errs runs ok state why ctotal chead
  shift 2
  for c in "$@"; do
    runs=0 lines=0 total=0 errs=0 ok=1
    for f in "$dir/$c".*; do
      [ -e "$f" ] || continue
      case "${f#"$dir/$c".}" in build_script_* | *.err) continue ;; esac
      runs=$((runs + 1))
      n=$(results_of "$f" | wc -l)
      if [ "$n" -eq 0 ]; then
        echo "  FAIL $c: compiler run ${f##*/} printed no verification results line"
        ok=0
      fi
      lines=$((lines + n))
      while read -r v e; do
        total=$((total + v))
        errs=$((errs + e))
      done < <(results_of "$f")
    done
    if [ "$runs" -eq 0 ]; then
      state=$(awk -F'\t' -v c="$c" '$1 == c { print $2; exit }' "$logs/verus-cache.tsv" 2> /dev/null)
      if [ "$check" = strict ]; then
        echo "  FAIL $c: still no compiler run after cargo clean -p $c (not verified)"
      elif [ "$state" = fresh-ok ]; then
        IFS=$'\t' read -r _ _ ctotal chead < <(awk -F'\t' -v c="$c" '$1 == c { print; exit }' "$logs/verus-cache.tsv")
        echo "  ok   $c: $ctotal verified (cached): cargo found it fresh, unchanged since a passing bar run at ${chead:0:12}"
        echo "$c" >> "$logs/verus-ok"
        continue
      elif [ "$state" = fresh-new ] && [ "${v_rc:-0}" -eq 0 ]; then
        why=$(awk -F'\t' -v c="$c" '$1 == c { print $3; exit }' "$logs/verus-cache.tsv")
        echo "  re-verify $c: cargo found it fresh, but $why"
        echo "$c" >> "$logs/verus-recheck"
        continue
      elif [ "$state" = fresh-new ]; then
        echo "  FAIL $c: cargo found it fresh with no matching recorded pass; not re-verified, the build failed"
      elif [ "$state" = absent ] && [ "${v_rc:-0}" -ne 0 ]; then
        echo "  FAIL $c: not built in this run (cargo verus $vmode stopped at an earlier failure${stopped:+: $stopped})"
      else
        echo "  FAIL $c: no compiler run and no artifact message from cargo (the shim not engaged?)"
      fi
      ok=0
    elif [ "$errs" -ne 0 ]; then
      echo "  FAIL $c: $errs errors"
      ok=0
    elif [ "$ok" -eq 1 ] && [ "$total" -eq 0 ]; then
      case "$verus_code" in
        *" $c "*) echo "  FAIL $c: 0 verified, but its sources hold a verus! block (a Verus panic reads this way)"; ok=0 ;;
        *) echo "  ok   $c: 0 verified (no verus! code)" ;;
      esac
    elif [ "$ok" -eq 1 ] && [ -n "${taken[$c]:-}" ]; then
      IFS=$'\t' read -r _ chead ctotal <<< "${taken[$c]}"
      echo "  ok   $c: $total verified (by content): these very texts were proved at ${chead:0:12}, $ctotal"
      echo "$c" >> "$logs/verus-ok"
      continue
    elif [ "$ok" -eq 1 ]; then
      echo "  ok   $c: $total verified"
    fi
    if [ "$ok" -eq 1 ]; then echo "$c=$total" | tee -a "$logs/verus-kept" >> "$logs/verus-passed"; echo "$c" >> "$logs/verus-ok"; else bad=1; fi
  done
  return $bad
}

# record_passes ARTIFACTS: a pass record (see "Cache hits") for each crate in verus-passed that cargo compiled in
# the build whose messages are in ARTIFACTS. Recording is best effort: a missing record only costs a later re-verify.
record_passes() {
  [ -s "$logs/verus-passed" ] || return 0
  # shellcheck disable=SC2046
  python3 -c "$cache_py" record "$store" "$1" "$logs/metadata.json" "$head" $(cat "$logs/verus-passed") ||
    echo "bar.sh: could not write the Verus pass records (a later cache hit re-verifies instead)" >&2
  : > "$logs/verus-passed"
}

# top_modules CRATE: the top-level modules of CRATE's library, from its files (src/<m>.rs, src/<m>/), one a line.
top_modules() {
  local d="" e f
  for e in "${package_dirs[@]}"; do [ "${e%%=*}" != "$1" ] || d=$ws/${e#*=}; done
  [ -n "$d" ] && [ -d "$d/src" ] || return 0
  for f in "$d"/src/*.rs "$d"/src/*/; do
    [ -e "$f" ] || continue
    f=${f%/}
    f=${f##*/}
    f=${f%.rs}
    case "$f" in lib | main | bin) ;; *) [[ $f =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && echo "$f" ;; esac
  done | sort -u
}

# scoped_modules: the module-scoped crates (affected.py's module_scope=), pre-merge, that the one focus run did not
# check (sc_done: scope_collect noted those). For each, one module_check of its edited top-level modules that hold
# verus! code (modules=), with --verify-root when its src/lib.rs changed (module_roots=): only a crate scope_plan
# left out (no library target), which module_check then reports. The note names the modules verified and those left to coral-main-verus (the crate's other
# top-level modules: the edited modules' in-crate dependents among them). Sets sm_rc (1 if any failed) and sm_note.
scoped_modules() {
  local c m s tm mods root left
  sm_rc=0 sm_note=""
  for c in ${mscope[@]+"${mscope[@]}"}; do
    mods="" root=""
    for m in ${mmodules[@]+"${mmodules[@]}"}; do [ "${m%%::*}" != "$c" ] || mods+="${mods:+ }${m#*::}"; done
    case " ${mroots[*]-} " in *" $c "*) root=root ;; esac
    left=$(top_modules "$c" | grep -vxF -f <(tr ' ' '\n' <<< "$mods") | paste -sd' ')
    if [ -z "$mods" ] && [ -z "$root" ]; then
      sm_note+="; $c (module-scoped): no edited module holds verus! code, nothing to verify"
      continue
    fi
    [ -z "${sc_done[$c]+x}" ] || continue  # checked in the one focus run (scope_collect wrote its note)
    echo "== verus: module-scoped $c: modules ${mods:-none}${root:+ and the root}"
    tm=$SECONDS s=0
    module_check "$c" "$mods" ".scope.$c" "${root:-scope}" || s=$?
    printf '%s' "$mc_lines" | sed '/^$/d; s/^/  relied on: /'
    if [ "$s" -eq 0 ]; then
      echo "  ok   $c: modules ${mods:-none}${root:+ and the root} verified in $((SECONDS - tm)) s"
      sm_note+="; $c (module-scoped): verified ${mods:-no module}${root:+ and the root} in $((SECONDS - tm)) s"
    else
      sm_rc=1
      sm_note+="; $c (module-scoped): FAILED ${mods:-no module}${root:+ and the root} (see $logs/verus.scope.$c.log)"
    fi
    sm_note+="; left to coral-main-verus (in-crate dependents): ${left:-none}"
  done
  [ ${#mgone[@]} -eq 0 ] || sm_note+="; modules removed by the diff (nothing to verify): ${mgone[*]}"
  if [ ${#mgated[@]} -gt 0 ]; then
    echo "== verus: not selected, their verus! code is only under a cfg(feature) the default build leaves off: ${mgated[*]}"
    sm_note+="; modules whose verus! code is only under a non-default cfg(feature), not verified: ${mgated[*]}"
  fi
}

# --- module mode: one module of one crate, then exit
if [ -n "$module" ]; then
  module_mode 2>&1 | tee "$logs/summary.txt"
  exit "${PIPESTATUS[0]}"
fi

# Seconds since MS0 (milliseconds, ms_now), rounded to the nearest.
ms_now() { local u=${EPOCHREALTIME/[.,]/}; echo $((u / 1000)); }
secs_since() { echo $(( ($(ms_now) - $1 + 500) / 1000 )); }

# --- setup (not timed; see "Setup" in the header). A failure here is not the run's: the lint lane installs and parses
# again and fails with the reason.
setup_install=0 setup_warm=0
t=$(ms_now)
setup_tools=$(bash "$here/lint.sh" tools 2> "$logs/setup.log") || setup_tools=""
impls_tool=$(bash "$here/lint.sh" tools verus-lint-impls 2>> "$logs/setup.log" | sed -n 's/^VERUS_LINT_IMPLS=//p') || impls_tool=""
setup_install=$(secs_since "$t")
setup_vla=$(sed -n 's/^VLA_CACHE=//p' <<< "$setup_tools")
if [ -n "$setup_vla" ] && [ "$setup_vla" != off ] && [ -d "$setup_vla" ]; then
  # The stamp: a warm-up with this workspace path and rule config finished. Never touched again, so lint.sh's pruner
  # (files under the cache not written for 2 days) drops it with the entries that warm-up wrote.
  setup_rules=$(sed -n '/^\[/q; s/^include = \["\([^"]*\)"\]$/\1/p' "$ws/verus-lint.toml")  # the folder of the rules, where the config names it
  setup_key=$({ echo "$ws"; git -C "$ws" ls-tree -r HEAD -- verus-lint.toml ${setup_rules:+"$setup_rules"}; } | sha256sum | cut -c1-16)
  if [ -z "$setup_rules" ] || [ ! -e "$setup_vla/.bar-warm/$setup_key" ]; then  # a config that names no one folder: no stamp says that its rules are the same
    t=$(ms_now) s=0
    bash "$here/lint.sh" --format json > /dev/null 2>> "$logs/setup.log" || s=$?
    setup_warm=$(secs_since "$t")
    # 0 clean, 1 findings: the cache is filled either way; 2 is a tool error, so no stamp.
    [ "$s" -gt 1 ] || [ -z "$setup_rules" ] || { mkdir -p "$setup_vla/.bar-warm" && touch "$setup_vla/.bar-warm/$setup_key"; } || true
  fi
fi
started=$((started + setup_install + setup_warm))
[ $((setup_install + setup_warm)) -eq 0 ] ||
  echo "== setup (not timed): tools install ${setup_install} s, verus-lint cache warm-up ${setup_warm} s"

# --- select: the edited crates (affected.py --edited --lanes), from one `cargo metadata --no-deps`, which affected.py, the
# verus and test lanes and main_tests_plan.py record-bar all read. Every bar reads it anew (0.1 s): cargo finds test, bin,
# example and bench targets by their files, so no key over the manifests covers its target list. The one build runs exactly the
# targets listed there: with a copy kept per manifest set, a new tests/*.rs file was neither built nor run, and the bar passed.
t=$(ms_now)
sel_rc=0
# After a join: CORAL_PR_GREEN names an earlier head of this pull request that passed (the lander hands it, when only joins of main came since). The
# cargo lanes then prove, compile and test the crates of the files whose own lines the join changed (ci/joined_files.py), and no other; the lint
# lane, which measures what is trusted, reads the whole change. (Else a large request that clashed in one line proves all its crates again.)
#
# An exact revert: CORAL_REVERT_OF names the landing that the request takes back (the lander hands it). When ci/exact_revert.py finds that the request is main without that landing and nothing else, what it leaves was proved
# and tested before. Then the lint lane runs whole, clippy compiles the edited crates and those that use them with all their tests, the tests of CORAL_RED_TESTS (what main's red run showed, `<crate>/<program>=<test>`, a
# library's `<crate>=<test>`, with commas between) run, and Verus and the other tests are main's. A line of its own: the whole check. (A whole check of a revert takes some 16 minutes while main stands red, and main moves on meanwhile.)
#
# A repair of a main that does not compile: CORAL_MAIN_BROKEN names the crates that main's own newest run could not build (the lander hands it, with commas between). When the request edits no crate but these, no proof of them stands on
# main, and every other request's check fails until it lands. Then the lint lane runs whole, clippy compiles the edited crates and those that use them with all their tests, the test lane runs as ever, and Verus is main's, right behind
# the landing. An edit of any other crate, or of a crate that is proved by modules: the whole check.
only_files=() join_note="" reverts=0 repairs=0 repair_note="" ask_again=""
if [ -n "${CORAL_REVERT_OF:-}" ]; then
  if (cd "$ws/.." && python3 ci/exact_revert.py "$CORAL_REVERT_OF" "$base" HEAD) > "$logs/revert.txt" 2>&1; then
    reverts=1
    : > "$logs/joined.txt"
    only_files=(--only-files "$logs/joined.txt")
    join_note="the exact inverse of ${CORAL_REVERT_OF:0:12} ($(tail -n 1 "$logs/revert.txt")): Verus and all tests but main's red ones are left to main, which had both before that landing"
    echo "== select: $join_note"
  else
    echo "== select: the whole change, for it is no exact revert of ${CORAL_REVERT_OF:0:12}: $(tail -n 1 "$logs/revert.txt")"
  fi
fi
if [ "$reverts" = 0 ] && [ -n "${CORAL_PR_GREEN:-}" ]; then
  # CORAL_PR_GREEN_MAIN: the main that the head was joined with in that check; without it, what main changed since the request left it counts.
  if { [ -z "${CORAL_PR_NOT_RUN:-}" ] || [ "$(git -C "$ws" rev-parse "$CORAL_PR_GREEN^{commit}" 2> /dev/null)" = "$(git -C "$ws" rev-parse "$own_head^{commit}")" ] ||
    { echo "the tests to ask again are of another head" > "$logs/joined.err"; false; }; } &&
    (cd "$ws/.." && python3 ci/joined_files.py "$CORAL_PR_GREEN" "$own_head" "$base" ${CORAL_PR_GREEN_MAIN:+"$CORAL_PR_GREEN_MAIN"}) > "$logs/joined.txt" 2> "$logs/joined.err"; then
    only_files=(--only-files "$logs/joined.txt")
    join_note="joined main since ${CORAL_PR_GREEN:0:12}, which passed: Verus, clippy and tests of the $(grep -c . "$logs/joined.txt") files whose own lines the join changed"
    # The same head once more, and it has not passed. What is asked now decides it: the tests that were cut and, when main changed since a name that the request uses, those files too.
    if [ -n "${CORAL_PR_NOT_RUN:-}" ]; then
      join_note="this very head has NOT passed: nothing was red in its last check, but a limit cut $(tr '+' '\n' <<< "$CORAL_PR_NOT_RUN" | grep -c .) tests that have to end; those are asked now, beside the lint lane, and each has to end ok"
      [ ! -s "$logs/joined.txt" ] || join_note+="; and Verus, clippy and tests of $(grep -c . "$logs/joined.txt") files, for main has changed since what they use"
    fi
    echo "== select: $join_note"
    sed 's/^/   /' "$logs/joined.txt"
    ask_again=${CORAL_PR_NOT_RUN:-}  # else the whole check runs, and they are in it
  else
    echo "== select: the whole change, for what the join changed is not known: $(tail -n 1 "$logs/joined.err")"
  fi
fi
#
# Prose alone: when ci/prose_only.py finds, file by file, that the checked tree is main but for comments and prose, the lint lane runs its fmt, reverts and lint.sh gates (the one that finds every planted fault among them), and no
# suite, and Verus, Clippy and the tests do not run. The comparison alone says so, never the request's text; when it says no, cannot read something or takes over a minute, all of the check runs.
# A request that edits the program or this file gets all of it, for it would judge itself; -I: nothing that it lays beside the program is imported.
prose_note=""
if [ "$reverts" = 0 ] && [ "$own_only" = 1 ] && [ -z "${CORAL_PR_NOT_RUN:-}" ] && [ -f "$ws/../ci/prose_only.py" ] &&
  git -C "$ws/.." diff --quiet "$base" HEAD -- ci/prose_only.py coral/tools/bar.sh; then
  if (cd "$ws/.." && timeout 60 python3 -I ci/prose_only.py "$base" HEAD) > "$logs/prose.txt" 2> "$logs/prose.err"; then
    prose_note="prose only: Verus, Clippy, tests not run ($(tail -n 1 "$logs/prose.txt"))"
    only_files=() join_note=""
    echo "== select: $prose_note"
  else
    echo "== select: not prose alone, so the whole check: $(cat "$logs/prose.txt" "$logs/prose.err" | head -n 1 | cut -c1-300)"
  fi
fi
# red_tests KIND: what the `red-test:` lines of a request's text name (tools/red_tests.py, the one reader of them): `rust`, `tool`, `none` or `unread`, one a line without that word.
red_tests() {
  [ -n "${CORAL_PR_BODY:-}" ] || return 0
  python3 "$here/red_tests.py" "$(git -C "$ws" rev-parse --show-toplevel)" <<< "$CORAL_PR_BODY" | sed -n "s/^$1 //p"
}
# A test that a red-fix names and that no program has, or a red-test line that nobody can read: said at once, with the names that there are or the forms, and not behind the build. (A red-fix whose line was not read passed
# without its own test.)
RED_FORMS='write `red-test: <crate>/<program>::<test>`, for a tool test `red-test: ci/<suite>.py::<Class.test>` or `red-test: coral/tools/<suite>.py::<Class.test>`, for one in a folder of a suite its own file, as `red-test: coral/tools/lint_tests/<file>.py::<Class.test>`, or `red-test: none, <why>`'
red_refused=""
if [[ ",${CORAL_PR_LABELS:-}," == *,red-fix,* ]]; then
  red_refused=$(red_tests refused | paste -sd'|' | sed 's/|/; /g')
  red_unread=$(red_tests unread | paste -sd'|' | sed 's/|/; /g')
  [ -z "$red_unread" ] || red_refused+="${red_refused:+; }this check cannot read: $red_unread: $RED_FORMS"
fi
if [ -n "$red_refused" ]; then
  sel_rc=1
elif [ -n "$prose_note" ]; then
  echo "verus_code=" > "$logs/select.log"  # no crate is selected
elif ! (cd "$ws" && cargo metadata --no-deps --offline --format-version 1 > "$logs/metadata.json" 2> "$logs/metadata.err"); then
  cat "$logs/metadata.err" >&2
  sel_rc=1
fi
if [ "$sel_rc" -eq 0 ] && [ -z "$prose_note" ]; then
  run_logged "$logs/select.log" python3 "$here/affected.py" --workspace "$ws" --base "$base" --edited --lanes \
    --metadata "$logs/metadata.json" ${only_files[@]+"${only_files[@]}"} || sel_rc=$?
fi
field() { sed -n "s/^$1=//p" "$logs/select.log" 2> /dev/null | head -n 1; }
read -r -a verus_dirs <<< "$(field verus_dirs)"
read -r -a packages <<< "$(field packages)"
read -r -a package_dirs <<< "$(field package_dirs)"
# Pre-merge: the crates the diff edits, not the ones that only read a changed file at run time (affected.py's readers=,
# a declared `[package.metadata.coral] reads`): their code is unchanged, so no Verus or clippy, and coral-main-tests runs
# their tests.
read -r -a readers <<< "$(field readers)"
if [ ${#readers[@]} -gt 0 ]; then
  own=()
  for c in "${packages[@]}"; do case " ${readers[*]} " in *" $c "*) ;; *) own+=("$c") ;; esac; done
  packages=(${own[@]+"${own[@]}"})
fi
verus_code=" $(field verus_code) "
verus=()
for d in "${verus_dirs[@]}"; do
  case " ${readers[*]} " in *" ${d%%=*} "*) continue ;; esac
  verus+=("${d%%=*}")
done
# A verified crate whose only edits are its tests, benches or examples: Verus checks the library, nothing it checks
# changed (affected.py's verus_test_only=).
read -r -a test_only <<< "$(field verus_test_only)"
kept=()
for c in ${verus[@]+"${verus[@]}"}; do case " ${test_only[*]} " in *" $c "*) ;; *) kept+=("$c") ;; esac; done
verus=(${kept[@]+"${kept[@]}"})
# Module-scoped crates (affected.py's module_scope=): verified per edited top-level module, in the one focus run
# (scope_plan), tested per edited module (the test lane), never whole.
read -r -a mscope <<< "$(field module_scope)"
read -r -a mmodules <<< "$(field modules)"
read -r -a mroots <<< "$(field module_roots)"
read -r -a mgone <<< "$(field modules_gone)"
read -r -a mgated <<< "$(field modules_gated)"
read -r -a mfeatures <<< "$(field module_features)"
declare -A mscoped=()
for c in ${mscope[@]+"${mscope[@]}"}; do mscoped[$c]=1; done
kept=()
for c in ${verus[@]+"${verus[@]}"}; do [ -n "${mscoped[$c]+x}" ] || kept+=("$c"); done
verus=(${kept[@]+"${kept[@]}"})
n_edited_verus=$((${#verus[@]} + ${#mscope[@]}))
# The crates with `verify = false` that coral-main-verus builds under Verus and whose edit only that build can refuse
# (affected.py's verus_plain=): built in the same focus run, cargo's exit code their whole verdict (plain_results). Not
# every edit of one: their dependencies are the whole workspace, and building those can end a bar up to two minutes later.
read -r -a vplain <<< "$(field verus_plain)"
if [ "$sel_rc" -eq 0 ] && ! grep -q '^verus_code=' "$logs/select.log"; then
  echo "bar.sh: affected.py printed no verus_code= line" >&2
  sel_rc=1
fi
# The changed files (repository-relative, as affected.py reads them; a moved file at both paths) and the workspace's
# prefix in the repository.
changed=$(git -C "$ws" diff --name-only --no-renames "$base...HEAD" 2> /dev/null) || sel_rc=1
# The same list in a file, for the Python steps: Linux takes no single argument or variable over 128 KiB, and a move of 880
# receipts has 180 KB of paths. It is the cargo lanes' list: after a join, of what the join changed.
# And of these the ones that the request still edits: a file whose own lines are gone, for main has them by now, is none of its edits (else crates of pieces that have landed are red as edited tests that did not run).
if [ -n "$join_note" ]; then grep -xF -f <(printf '%s\n' "$changed") "$logs/joined.txt" > "$logs/changed.txt" || [ $? = 1 ] || sel_rc=1; else printf '%s\n' "$changed" > "$logs/changed.txt" || sel_rc=1; fi
wsp=$(git -C "$ws" rev-parse --show-prefix)
# The checked roots (hygiene.py --roots finds them and says where they stand), not edited, that name an item whose contract has changed or stand on edited plain data alone (checked_roots.py). They join the crates verified whole; each asks for check-api-safety, so api_plan gives it the flag and
# api_check judges it. The others are main's (coral-main-verus owes each root for any change below it), and the lines behind "== select" say which. Where
# checked_roots.py gives no answer, every root is proved here.
if [ "$sel_rc" -eq 0 ] && [ -z "$prose_note" ] && [ -d "$ws/engines/shared" ]; then
  edited=""
  for c in ${packages[@]+"${packages[@]}"}; do case " ${test_only[*]-} " in *" $c "*) ;; *) edited+=" $c" ;; esac; done
  if roots=$(python3 "$here/hygiene.py" --workspace "$ws" --roots); then
    if python3 "$here/checked_roots.py" "$logs/metadata.json" "$ws" "$(git -C "$ws" merge-base "$base" HEAD)" "$roots" "$edited" "$logs/changed.txt" > "$logs/checked-roots.txt" 2> "$logs/checked-roots.err"; then
      roots=$(sed -n 1p "$logs/checked-roots.txt")
      sed 1d "$logs/checked-roots.txt"
    else
      echo "checked roots: all are proved here, checked_roots.py gave no answer: $(tail -n 1 "$logs/checked-roots.err")"
    fi
    for c in $roots; do case " ${verus[*]-} ${mscope[*]-} " in *" $c "*) ;; *) verus+=("$c") ;; esac; done
  else
    sel_rc=1
  fi
fi
# A crate that Verus judges from this change on: its verified users join it, for impls_check refuses an impl only where the crate that asks the trait is judged in the same run (affected.py newly_verified_users=).
newly=$(field newly_verified_users)
if [ -n "$newly" ] && [ -z "$prose_note" ]; then
  echo "== select: a crate is verified from this change on, so its users are verified with it: $newly"
  for c in $newly; do case " ${verus[*]-} ${mscope[*]-} " in *" $c "*) ;; *) verus+=("$c") ;; esac; done
fi
if [ -n "${CORAL_MAIN_BROKEN:-}" ] && [ "$reverts" = 0 ] && [ "$sel_rc" -eq 0 ] && [ ${#packages[@]} -gt 0 ]; then
  other=""
  for c in "${packages[@]}"; do case ",$CORAL_MAIN_BROKEN," in *",$c,"*) ;; *) other+=" $c" ;; esac; done
  if [ -n "$other" ] || [ ${#mscope[@]} -gt 0 ]; then
    echo "== select: the whole change, though main does not compile $CORAL_MAIN_BROKEN: ${other:+it edits$other too}${mscope[*]:+ ${mscope[*]} is proved by modules}"
  else
    repairs=1
    repair_note="main does not compile $CORAL_MAIN_BROKEN, and the request edits nothing else: Verus of ${#verus[@]} crates is left to main, right behind the landing"
    verus=() vplain=() n_edited_verus=0
    echo "== select: $repair_note"
  fi
fi
# Scoped lint gates: four more lint.sh gates that build nothing join the lint lane only when the diff can break them
# (coral-main-quick runs them on every push to main):
#   kbuild  tools/kbuild's stdlib tests (about 11 s on 4 jobs): every committed kernel spec and manifest is derivable
#           from the sources it names. When the diff adds, edits or deletes a file under a
#           std/kernels/**/{src,specs,manifests,scripts,tuner}/ directory (tuner: the RCCL tuner plugin's CPU and race
#           checks, test_coral_tuner.py), deletes or moves any file under std/kernels/, or
#           edits tools/kbuild/ (specs and manifests of other kernels can name a deleted file).
#   sites   verus-mutants list (about 6 s, beside the other gates): every planted and manual control finds its site, every
#           planted control has its expect entry (require_sites), and every entry of vacuity_before_reveals its function. For
#           every diff that is not documents alone: a listed lemma that moves out of a file that stays empties each vacuity run on
#           main, and no deleted file, edited list or `coral_mut` line shows it. Main's plan of the planted controls runs the same list and fails on the same faults.
#   skills  the agent skills' two lints (under 1 s). When the diff touches a Markdown file (a skill, or a document a skill
#           requires: its words count too, so a skill can pass its limit through a document) or a lint.
#   complete  affected.py over every crate (4 to 7 s, beside the other gates). The select step's --lanes run skips these checks. For
#           every diff that is not documents alone: a tree they refuse makes coral-main-quick red, and the sweeps of
#           coral-main-verus and coral-main-tests check every crate until it is fixed (ci/select_crates.py): a Rust
#           test that reads a .sh file at build time, say, ends main's plan jobs.
# A failed git diff selects all four. ci/test_premerge_minimal.py holds lint_scoped to these names.
lint_scoped="" lint_scoped_note=""
if ! name_status=$(git -C "$ws" diff --relative --name-status --find-renames "$base...HEAD" 2> /dev/null); then
  lint_scoped+=",kbuild" lint_scoped_note="kbuild (git diff failed)"
  lint_scoped+=",sites" lint_scoped_note+=", sites (git diff failed)"
  lint_scoped+=",skills" lint_scoped_note+=", skills (git diff failed)"
  lint_scoped+=",complete" lint_scoped_note+=", complete (git diff failed)"
else
  kbuild_why=$(awk -F'\t' '{
      st = substr($1, 1, 1)
      if ((st == "D" || st == "R") && $2 ~ /^std\/kernels\//) { print $2 " deleted or moved"; exit }
      for (i = 2; i <= NF; i++)
        if ($i ~ /^tools\/kbuild\// || $i ~ /^std\/kernels\/(.*\/)?(src|specs|manifests|scripts|tuner)\//) { print $i; exit }
    }' <<< "$name_status")
  # sites and complete: every diff but one of documents alone. A list of the mutants' files can name any function or file, also
  # one that was moved while its old file stayed, and two pull requests can each be right alone.
  code_why=$(grep -m1 -vE '\.md$' <<< "$changed")
  [ -z "$kbuild_why" ] || { lint_scoped+=",kbuild"; lint_scoped_note="kbuild ($kbuild_why)"; }
  [ -z "$code_why" ] || { lint_scoped+=",sites"; lint_scoped_note+="${lint_scoped_note:+, }sites ($code_why)"; }
  skills_why=$(grep -m1 -E '\.md$|^tools/skill_' <<< "$changed")
  [ -z "$skills_why" ] || { lint_scoped+=",skills"; lint_scoped_note+="${lint_scoped_note:+, }skills ($skills_why)"; }
  [ -z "$code_why" ] || { lint_scoped+=",complete"; lint_scoped_note+="${lint_scoped_note:+, }complete ($code_why)"; }
fi
reader_note="${join_note:+; $join_note}${repair_note:+; $repair_note}"
[ ${#readers[@]} -eq 0 ] || reader_note+="; reading changed files at run time (coral-main-tests runs their tests): ${readers[*]}"
if [ "$sel_rc" -ne 0 ]; then
  record select "$sel_rc" "$(secs_since "$t")" "$([ -n "$red_refused" ] && echo "a red-test line names no test: $red_refused" || echo "affected.py, cargo metadata, hygiene.py --roots or git diff failed"); the lanes do not run"
elif [ -n "$prose_note" ]; then
  record select 0 "$(secs_since "$t")" "$prose_note"
elif [ ${#packages[@]} -eq 0 ]; then
  record select 0 "$(secs_since "$t")" "NOTHING SELECTED: the diff edits no crate$reader_note"
else
  record select 0 "$(secs_since "$t")" "${#packages[@]} edited crates, $n_edited_verus of them verified$reader_note"
fi

# Shared build inputs that change every gate's result (toolchain, image, workspace manifest).
shared_re="^(${wsp}Cargo\.(toml|lock)|${wsp}rust-toolchain(\.toml)?|rust-toolchain(\.toml)?|ci/verus-oracle/.*)$"
# meta (lint.sh's metadata check, publish.py): pre-merge it fails only on the edited crates' findings
# (CORAL_LINT_META_CRATES, maybe empty); a finding of an unedited crate, or a workspace-wide one, is main's and
# coral-main-quick's (else main's own findings fail each bar, after about 6 minutes
# of lanes). Every crate (CORAL_LINT_META_CRATES unset) when the diff can change another crate's findings: a shared
# input (the pin files: the toolchain, the root manifest, lint-tools.env, the CI image), LICENSE*, the root README,
# publish.py, a crate's `[package] publish` or `name` (its dependents' "not publishable" finding), or a failed selection.
meta_env=() meta_note="" meta_hit=""
meta_re="^${wsp}(LICENSE|README\.md$|tools/(publish\.py|lint-tools\.env)$)|$shared_re"
if [ "$sel_rc" -ne 0 ]; then
  meta_hit="the selection failed"
elif ! meta_hit=$(grep -m 1 -E "$meta_re" <<< "$changed"); then
  meta_hit=$({ grep -E "^${wsp}.+/Cargo\.toml$" <<< "$changed" || true; } | python3 -c '
import subprocess, sys, tomllib
ws, base, wsp = sys.argv[1:4]
def pkg(text):
  try:
      p = tomllib.loads(text).get("package", {})
  except tomllib.TOMLDecodeError:
      return "unparsed"
  return (p.get("publish"), p.get("name"))
for f in sys.stdin.read().split():
  old = subprocess.run(["git", "-C", ws, "show", f"{base}:{f}"], capture_output=True, text=True)
  try:
      new = open(f"{ws}/{f[len(wsp):]}", encoding="utf-8").read()
  except OSError:
      new = ""
  if old.returncode != 0 or not new or pkg(old.stdout) != pkg(new) or pkg(new) == "unparsed":
      print(f"{f} (its [package] publish or name, or a crate added or removed)")
      break
' "$ws" "$(git -C "$ws" merge-base "$base" HEAD 2> /dev/null || echo "$base")" "$wsp" 2> "$logs/meta-scope.err") ||
    meta_hit="the manifest read failed (see $logs/meta-scope.err)"
fi
if [ -n "$meta_hit" ]; then
  meta_note="meta: every crate ($meta_hit changed)"
else
  meta_env=("CORAL_LINT_META_CRATES=${packages[*]}")
  meta_note="meta: findings of the edited crates only (${packages[*]:-none}; coral-main-quick checks every crate)"
fi

# --- lint lane: fmt and the policy lints that build nothing, all at once (see the header). One row; the note names
# each part's seconds and every part that failed.
# lint_part NAME CMD...: run CMD in the background, its output in $logs/NAME.log and its exit code and seconds in
# $logs/NAME.rc ("RC SECS"); a red one also in $logs/NAME.red, which the bar says at once (reds_now).
lint_parts=() lint_pids=()
lint_part() {
  local name=$1
  shift
  lint_parts+=("$name")
  rm -f "$logs/$name.rc"
  ( t0=$(ms_now); r=0; "$@" > "$logs/$name.log" 2>&1 < /dev/null || r=$?; echo "$r $(secs_since "$t0")" > "$logs/$name.rc"
    [ "$r" -eq 0 ] || echo "$(secs_since "$t0")" > "$logs/$name.red" ) &
  lint_pids+=("$!")
}
# What a red lint part names, one a line.
part_failures() {
  local f
  f=$(suite_failures "$logs/$1.log")
  [ -n "$f" ] || f=$(sed -n 's/^lint\.sh: FAILED steps: //p' "$logs/$1.log" | tail -n 1)
  [ "$1" != red-fix ] || f="not green, and its text says it cures them: $(sed 's/.*not green: //' "$logs/red-fix-tools.txt")"
  [ "$1" != lost-names ] || f=$(grep -E ': (imports|names the field|leaves out the field) ' "$logs/$1.log")
  [ "$1" != old-quotes ] || f=$(grep ': waits for "' "$logs/$1.log")
  [ "$1" != try-rules ] || f=$(grep ' would be refused: ' "$logs/$1.log")
  echo "${f:-see $logs/$1.log}"
}
# only_cut LOG: the tests of test_lint.py that the clock stopped twice, when nothing else is red in this log of tool suites; else nothing. Such a test has said nothing of the tree.
only_cut() {
  awk '/^lint-controls: rc [1-9]/ { r++; if ($0 !~ /python3 [^ ]*test_lint\.py( |$)/) o = 1 }
    /^Ran [0-9]+ tests in .* jobs: FAILED/ { v++; if ($0 ~ /failed: / || $0 !~ /cut: /) o = 1; sub(/.*cut: /, ""); ids = ids ", " $0 }
    END { if (r && r == v && !o) print ids }' "$1" 2> /dev/null | tr ',' '\n' | sed 's/^ *//; s/ \[case .*//; /^$/d' | sort -u
}
# cut_last: asks the tests of $logs/cut-last.txt their last time, one after another, each up to CUT_LAST_S, when all lanes have ended: the second try of test_lint.py is alone in its suite, but beside the proofs
# of the Verus lane, and there a test of 10 s was cut at 60 twice. What it says counts, red is red, main's own apart. One that has no answer now either is named (NOT ANSWERED) and is no red; main's run asks it.
CUT_LAST_S=120
cut_last() {
  local ids i r=0 t said failed open=""
  mapfile -t ids < <(sort -u "$logs/cut-last.txt")
  for i in "${!codes[@]}"; do
    [ "${codes[$i]}" = - ] || [ "${codes[$i]}" -eq 0 ] || { echo "== lint: cut by the clock, and not asked again, for the check is red without them: ${ids[*]}"; return 0; }
  done
  t=$(ms_now)
  echo "== lint: cut by the clock beside the other lanes, asked once more now that these have ended: ${ids[*]}"
  CORAL_PLAN_BASE="$base" CORAL_CONTROLS_BASE="$base" as_suite coral/tools/test_lint.py timeout --kill-after=5 600 python3 "$here/test_lint.py" -j 1 --last "$CUT_LAST_S" "${ids[@]}" > "$logs/cut-last.log" 2>&1 < /dev/null || r=$?
  cat "$logs/cut-last.log"
  said=$(grep -E '^Ran [0-9]+ tests in .* jobs: ' "$logs/cut-last.log" | tail -n 1)
  failed=$(sed -n 's/.*failed: \([^;]*\).*/\1/p' <<< "$said")
  if [ "$r" -ne 0 ] && [ -z "$failed" ]; then
    # Its limit is up: 124, or the suite's own word that every one still open was cut. Any other end is a red.
    if [ "$r" -eq 124 ] || [ "$r" -eq 137 ]; then open=${ids[*]}; else open=$(only_cut "$logs/cut-last.log" | paste -sd' '); fi
  fi
  for i in "${!steps[@]}"; do
    [ "${steps[$i]}" = lint ] || continue
    if [ "$r" -eq 0 ]; then
      notes[$i]+="; cut beside the other lanes, green when asked last: $(printf '%s\n' "${ids[@]}" | name_list) in $(secs_since "$t") s"
    elif [ -n "$open" ]; then
      notes[$i]+="; NOT ANSWERED: $open"
      echo "TOOL TESTS NOT ANSWERED, stopped after $CUT_LAST_S s with no other lane beside them, main's run asks them: $open" > "$logs/cut-unsaid.txt"
    elif mains_own cut-last; then
      cat "$logs/cut-last.base"
      notes[$i]+="; MAIN'S OWN: ${failed:-${ids[*]}}"
    else
      cat "$logs/cut-last.base"
      codes[$i]=1 notes[$i]+="; FAILED: cut-last (see $logs/cut-last.log)"
      echo "cut-last: coral/tools/test_lint.py: ${failed:-no result, see $logs/cut-last.log}" | fail_lines lint
    fi
  done
}
# tests_now: `SEEN-NOW: lint: PART: red tests: NAMES` for each test of the tool suites that has failed since the last look, while its suite and the others run on. unittest and test_lint.py print a test's name and its word at once;
# what the test printed itself may stand between the two. Nobody has judged it: main may have it too. It stops nothing and changes no verdict.
tests_now() {
  local p f said new
  for p in tool-suites rule-controls; do
    said=$logs/$p.tests-said
    [ ! -e "$logs/$p.rc" ] || [ ! -e "$said.end" ] || continue
    [ ! -e "$logs/$p.rc" ] || : > "$said.end"
    new=$(for f in "$logs/$p.log" "$([ "$p" = rule-controls ] || echo "$logs/suites-live")"/part*.log; do
      [ -s "$f" ] || continue
      awk '/^ *test_[A-Za-z0-9_]+ \([A-Za-z0-9_.]+\)/ { id = $2; gsub(/[()]/, "", id); n = split(id, p, "."); id = p[n - 1] "." p[n] }
        /^[A-Z][A-Za-z0-9_]*\.test_[A-Za-z0-9_]+ / { id = $1 }
        / \.\.\. (FAIL|ERROR)( \([0-9.]+ s\))?$/ || /^(FAIL|ERROR)$/ { if (id != "") print id }' "$f" 2> /dev/null
    done | sort -u | { grep -vxF -f <(cat "$said" 2> /dev/null) || true; })
    [ -n "$new" ] || continue
    echo "$new" >> "$said"
    echo "SEEN-NOW: lint: $p: red tests: $(paste -sd' ' <<< "$new"); not judged yet: whether main has them too is still asked"
  done
  # The Python suites of the test lane, whose output is printed when that lane has ended: py_suites.py says a red one as soon as it has ended, run_ci_tests.py each one.
  said=$logs/py-suites.tests-said
  new=$({ sed -nE 's/^py-suites: RED: ([^ ]+): (.*)/\1 \2/p' "$logs/py-suites.log"; sed -nE 's/^ci-tests: (ci\/[^:]+): (.* FAILED|import failed.*)$/\1/p' "$logs/ci-tests.log"; } 2> /dev/null | { grep -vxF -f <(cat "$said" 2> /dev/null) || true; })
  [ -n "$new" ] || return 0
  echo "$new" >> "$said"
  echo "SEEN-NOW: test: python-suites: red tests: $(paste -sd';' <<< "$new"); not judged yet: whether main has them too is still asked"
}
# `RED-NOW: lint: PART (SECS s): NAMES` for each part that has ended red, while the others run on: its author reads it from the running log (else the word of a red test of 2 s comes behind many minutes of other suites).
# `RED-NOW: clippy: rustdoc: ERROR (PLACE);..` for the documents of the edited crates, some seconds behind clippy's own run.
# `SEEN-NOW: lint: GATE: FINDINGS; ..` before it, for each gate of lint.sh that has ended red on the head: nobody has judged it. The part says red only behind all gates and a run of this one on the merge base, 70 to 130 s
# later, for main may have the same. It stops nothing and changes no verdict; who reads it can mend at once.
reds_now() {
  local f p cut say
  tests_now
  if [ -s "$logs/text-now.txt" ]; then
    echo "TEXT-NOW: the request's text lacks: $(cat "$logs/text-now.txt")"
    mv "$logs/text-now.txt" "$logs/text-now.said"
  fi
  if [ -s "$logs/docs-now.txt" ]; then
    echo "RED-NOW: clippy: rustdoc: $(cat "$logs/docs-now.txt")"
    mv "$logs/docs-now.txt" "$logs/docs-now.said"
  fi
  for f in "$logs"/seen/*.seen; do
    [ -s "$f" ] || continue
    p=$(basename "$f" .seen)
    say=$(python3 "$here/lint_basediff.py" --log "$f" --seen "$p" --changed "$logs/changed.txt" 2> /dev/null || echo "red")
    mv "$f" "$f.said"
    [ "$say" != "$(cat "$f.words" 2> /dev/null)" ] || continue  # `ast` says its findings on changed lines first, and at its end the same or more
    echo "$say" > "$f.words"
    echo "SEEN-NOW: lint: $p: $say; not judged yet: whether main has it too is still asked"
  done
  for f in "$logs"/*.red; do
    [ -s "$f" ] || continue
    p=$(basename "$f" .red)
    cut=$(only_cut "$logs/$p.log" | paste -sd' ')
    if [ -n "$cut" ]; then
      echo "CUT-NOW: lint: $p ($(cat "$f") s): stopped by the clock, asked once more when all lanes have ended: $cut"
      mv "$f" "$f.said"
      continue
    fi
    echo "RED-NOW: lint: $p ($(cat "$f") s): $(part_failures "$p" | head -n 8 | paste -sd ';')"
    mv "$f" "$f.said"
  done
}
# text_lines_now: what the request's text lacks, all of it in the first seconds (tools/text_lines.py): reds_now says it in one line, TEXT-NOW, and nothing is judged by it: the gates ask the same rules.
text_lines_now() {
  [ -f "$here/text_lines.py" ] || return 0
  python3 "$here/text_lines.py" --workspace "$ws" --base "$base" > "$logs/text-now.part" && mv "$logs/text-now.part" "$logs/text-now.txt" || true
}
lint_reverts() {
  local rargs=(--base "$base" --head HEAD)
  if [ -n "${CORAL_PR_TITLE:-}" ]; then
    rargs+=(--title "$CORAL_PR_TITLE")
  elif [ -n "${CORAL_PR:-}" ] && [ -n "${GH_TOKEN:-}" ]; then
    rargs+=(--pr "$CORAL_PR")
  fi
  cd "$ws" && python3 "$(git rev-parse --show-toplevel)/ci/revert_guard.py" "${rargs[@]}"
}
# lint.sh's no-build gates, judged against the merge base on failure: a failed finding gate (meta, hygiene)
# fails only on a finding the merge base lacks (tools/lint_basediff.py); strata, ast (new
# findings only), prsize, ceilings, stoplist (what the change adds) and rights are judged as they are. ceilings compares with the
# merge base, so main's own run says nothing: the bar is the one that asks.
lint_gates() {
  local s=0 lbd=0 answers=${CORAL_CAP_DELTA_CACHE:-${CI_CACHE_DIR:-$(dirname "$CARGO_TARGET_DIR")/ci-cache}/cap-delta}
  mkdir -p "$logs/seen"
  # cap_delta.py's base side (the base commit's trusted size and findings) is kept by content in a cache the host's
  # slots share (CORAL_CAP_DELTA_CACHE): bars on the same main re-lint only their head. What a failed gate says of that commit is kept there too (lint_basediff.py, answer_key).
  CORAL_CAP_DELTA_CACHE=$answers \
    RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4} env ${meta_env[@]+"${meta_env[@]}"} CORAL_LINT_NEW_FINDINGS_ONLY=1 \
    CORAL_LINT_SEEN="$logs/seen" CORAL_LINT_TRUST_SIGN=advisory CORAL_LINT_SIGNS=advisory CORAL_REVERTS="$([ "$reverts" = 0 ] || echo "$CORAL_REVERT_OF")" \
    bash "$here/lint.sh" --base "$base" --only "$LINT_GATES${lint_scoped}" || s=$?
  [ "$s" -ne 0 ] || return 0
  echo "== lint: judging the failed gates against the merge base (tools/lint_basediff.py)"
  CORAL_CAP_DELTA_CACHE=$answers env ${meta_env[@]+"${meta_env[@]}"} python3 "$here/lint_basediff.py" --log "$logs/lint-gates.log" --workspace "$ws" \
    --base-rev "$base" || lbd=$?
  return "$lbd"
}
# The tests that ask what the request did to the files of the list $1 (test_lint.py asked_by), their lint tool included: a rule that it edits, a file that it removes or moves, a crate that lost its name.
lint_rules() {
  local asked f ids s=0
  asked=$(cd "$here" && python3 -c '
import sys, test_lint
got = test_lint.asked_by(open(sys.argv[1]).read().split())
if isinstance(got, str):
    sys.exit(f"rule-controls: which controls ask an edited rule or a removed file is not known: {got}")
for suite, ids in got.items():
    print(suite, *ids)' "$1") || return 1
  [ -n "$asked" ] || { echo "rule-controls: no control says the name of an edited rule or of a removed file"; return 0; }
  while read -r f ids; do
    # shellcheck disable=SC2046,SC2086
    as_suite "$f" python3 "$f" $([ "$f" != coral/tools/test_lint.py ] || echo -j 4) $ids < /dev/null || s=1
  done <<< "$asked"
  return "$s"
}
# red_fix_fake: the tests of $logs/fix-by-run-sh.tsv in the fake-driver step's log, each by the part of its own program (`Running FILE (..`): a red-fix is green only when each ended `ok` there. One that the request's text says ran in the
# pool at this head (`edited-tests-ran`) has its file left out of that step, and its word is that line.
red_fix_fake() {
  local p t f said ok=() bad=()
  while IFS=$'\t' read -r p t f; do
    if grep -qE "^edited-tests-ran: (.* )?$f( .*)? at $own_head, log " <<< "${CORAL_PR_BODY:-}"; then ok+=("$p::$t (by its text it ran in the pool at this head)"); continue; fi
    said=$(awk -v f="${f#coral/}" -v t="$t" '
      /^ +Running / { mine = $2 == f }
      mine && index($0, "test " t " ... ") == 1 { print substr($0, length("test " t " ... ") + 1); exit }
      mine && index($0, "test " t " - should panic ... ") == 1 { print substr($0, length("test " t " - should panic ... ") + 1); exit }' "$logs/fake-driver.log" 2> /dev/null)
    case $said in
      ok*) ok+=("$p::$t") ;;
      ignored*) bad+=("$p::$t (it is ignored there: main alone runs it)") ;;
      '') bad+=("$p::$t (the fake-driver step did not run it)") ;;
      *) bad+=("$p::$t") ;;
    esac
  done < "$logs/fix-by-run-sh.tsv"
  echo "RED-FIX: tests of the fake driver: cured: $(IFS=,; echo "${ok[*]:-none}"); not green: $(IFS=,; echo "${bad[*]:-none}")" > "$logs/red-fix-fake.txt"
  [ ${#bad[@]} -gt 0 ] || return 0
  printf 'red-fix: %s, which its text says it cures, is not green\n' "${bad[@]}" | fail_lines test
  return 1
}
# red_fix_tools 'SUITE ID..'..: the named tool tests, those of a line together, up to RED_TEST_S. No base run is asked: that main has the same red is why the request exists.
red_fix_tools() {
  local v a f s=0 cured=() still=() more skipped ran
  for v in "$@"; do
    read -r -a a <<< "$v"
    f=${a[0]}
    v=$([ ${#a[@]} -eq 1 ] && echo "$f" || printf "$f::%s\n" "${a[@]:1}" | paste -sd' ')
    # -v names each test that is skipped (a suite with a runner of its own does not know the word)
    more=()
    ! grep -q '^ *unittest\.main(' "$(git -C "$ws" rev-parse --show-toplevel)/$f" 2> /dev/null || more=(-v)
    if as_suite "$f" timeout --kill-after=5 "$RED_TEST_S" python3 "${a[@]}" ${more[@]+"${more[@]}"} > "$logs/red-fix.one" 2>&1; then
      skipped=$(awk '/^[A-Za-z_][A-Za-z0-9_]* \(/ { id = $1 } /\.\.\. skipped / { print id }' "$logs/red-fix.one" | sort -u | paste -sd' ')
      ran=$(sed -nE 's/^Ran ([0-9]+) tests?.*/\1/p' "$logs/red-fix.one" | tail -n 1)
      ran=$((${ran:-0} - $(sed -nE 's/^(OK|NO TESTS RAN) .*skipped=([0-9]+).*/\2/p' "$logs/red-fix.one" | tail -n 1 | grep . || echo 0)))
    else
      skipped="" ran=0
    fi
    # Of a whole file those that ran are enough, and the skipped ones are named. One that the text names by itself has to run: skipped, it shows nothing.
    if [ "$ran" -gt 0 ] && { [ -z "$skipped" ] || [ ${#a[@]} -eq 1 ]; }; then
      cured+=("$v${skipped:+ (skipped: $skipped)}")
    else
      still+=("$v${skipped:+ (skipped: $skipped)}") s=1
    fi
    cat "$logs/red-fix.one" 2> /dev/null || true
    : > "$logs/red-fix.one"
  done
  echo "RED-FIX: tool tests: cured: ${cured[*]:-none}; not green: ${still[*]:-none}" > "$logs/red-fix-tools.txt"
  return "$s"
}
# as_suite SUITE CMD..: a run of tests of SUITE from the repository's root, between the two lines by which lint_controls_basediff.py reads a log.
as_suite() {
  local suite=$1 r=0 t=$SECONDS
  shift
  echo "== lint-controls: python3 $suite"
  (cd "$(git -C "$ws" rev-parse --show-toplevel)" && "$@") || r=$?
  echo "lint-controls: rc $r after $((SECONDS - t)) s: python3 $suite"
  return "$r"
}
# mains_own PART: whether each red test of this part fails on the merge base in the same way. $logs/PART.base has the answer, test by test. BASE_S: no base run holds a check for longer; without an answer the red stands.
BASE_S=120
mains_own() {
  timeout --kill-after=5 "$BASE_S" python3 "$here/lint_controls_basediff.py" --log "$logs/$1.log" --repo "$(git -C "$ws" rev-parse --show-toplevel)" --base-rev "$base" > "$logs/$1.base" 2>&1 < /dev/null
}
# An import, anywhere in the workspace, of a public name that the change takes away, a place in another crate that writes a struct with the fields it had, or an impl, outside crates too, that a changed trait no longer fits (ci/type_users.py --lost). Red for one that it names; without an answer it says so, and main finds it.
lint_lost() {
  local r=0
  python3 "$(git -C "$ws" rev-parse --show-toplevel)/ci/type_users.py" --lost "$logs/metadata.json" "$ws" "$(git -C "$ws" merge-base "$base" HEAD)" || r=$?
  [ "$r" -ne 1 ] || ! grep -qE ': (imports|names the field|leaves out the field|(gives|lacks|writes) the method) ' "$logs/lost-names.log" || return 1
  [ "$r" -eq 0 ] || echo "lost-names: no answer (exit $r); an import of a name that is gone is left to main"
}
# A test, anywhere in the repository, that waits for words which the change takes out of the sources (ci/old_quotes.py): red for one that it names, else no answer and left to main.
lint_quotes() {
  local r=0
  (cd "$(git -C "$ws" rev-parse --show-toplevel)" && python3 ci/old_quotes.py "$(git merge-base "$base" HEAD)") || r=$?
  [ "$r" -ne 1 ] || ! grep -q ': waits for "' "$logs/old-quotes.log" || return 1
  [ "$r" -eq 0 ] || echo "old-quotes: no answer (exit $r); a test that waits for old words is left to main"
}
# The open requests that have passed or are signed (CORAL_TRY_ON: N:SHA with commas between, the lander's) under the lint rules that this one brings or makes stricter (try_rules.py): red for a place that a rule would refuse there, else no answer.
lint_try() {
  local r=0 vla
  vla=$(bash "$here/lint.sh" tools | sed -n 's/^VERUS_LINT_AST=//p')
  python3 "$here/try_rules.py" --vla "$vla" --workspace "$ws" --base "$base" --on "$CORAL_TRY_ON" || r=$?
  [ "$r" -ne 1 ] || ! grep -q ' would be refused: ' "$logs/try-rules.log" || return 1
  [ "$r" -eq 0 ] || echo "try-rules: no answer (exit $r); whom the rule meets is seen on main"
}
step_lint() {
  local t0 s=0 p r ps bad=() times=()
  gate lint || return 0
  t0=$(ms_now)
  # An ignored test without its line in ci/ignored_tests.tsv, which says who runs it: asked first (1 s) and red at once, so the bar ends here (lint_ends_bar). Only a line
  # about a changed file counts, or any when the list is edited: what main has already is main's. A suite of the test lane says it too, a whole bar later.
  local igt ign=""
  igt=$(git -C "$ws" rev-parse --show-toplevel)/ci/main_tests_daily.py
  if [ -f "$igt" ] && grep -qE '\.rs$|^ci/ignored_tests\.tsv$' <<< "$changed" && ! python3 "$igt" --check > "$logs/ignored-tests.log" 2>&1; then
    if grep -qxF ci/ignored_tests.tsv <<< "$changed" || ! grep -q '^ignored-tests: ' "$logs/ignored-tests.log"; then
      ign=$(sed '/^ignored-tests: FAILED: /d' "$logs/ignored-tests.log")
    else
      ign=$(sed -n 's/^ignored-tests: //p' "$logs/ignored-tests.log" | while IFS= read -r p; do
        f=$(sed -nE 's/^(ci\/ignored_tests\.tsv: )?(coral\/[^: ]+).*/\2/p' <<< "$p"); [ -z "$f" ] || ! grep -qxF -- "$f" <<< "$changed" || echo "$p"
      done)
    fi
    if [ -n "$ign" ]; then
      fail_lines lint <<< "$ign"
      s=1 bad+=("ignored-tests")
      if lint_ends_bar 1; then
        record lint 1 "$(secs_since "$t0")" "an ignored test and ci/ignored_tests.tsv do not agree; no other gate ran"
        return 0
      fi
    fi
  fi
  echo "== lint: fmt, reverts, lint.sh (${LINT_GATES//,/, })"
  [ -z "$meta_note" ] || echo "   $meta_note"
  [ -z "$lint_scoped_note" ] || echo "   scoped lint gates this diff can break: $lint_scoped_note"
  lint_parts=() lint_pids=()
  lint_part text-lines text_lines_now
  lint_part fmt bash "$here/fmt_check.sh" -j "$jobs" --base "$base" "$ws"
  lint_part reverts lint_reverts
  lint_part lint-gates lint_gates
  local changed=$changed
  [ -z "$prose_note" ] || changed=""  # prose alone: none of the parts below, which ask what a changed file does
  # The anti-creep gate over coral/tools/*.py (lint_tests' NoRustInPython: no lint script names Rust source; under
  # 1 s, no build), when the diff edits one of those scripts: else only
  # coral-main-tests' lint-controls runs this class, after the merge.
  if grep -qE "^${wsp}tools/[^/]+\.py$" <<< "$changed"; then
    lint_part rust-in-python as_suite coral/tools/test_lint.py bash -c 'cd "$1/tools/lint_tests" && python3 -m unittest -q test_no_rust_in_python' _ "$ws"
  fi
  # The tool suites' lint-free controls that read the diff's paths (lint_controls.sh --changed, LINT_CONTROLS_NO_LINT=1:
  # the selected tests that start no lint tool, the promoted ones, and test_lint.py's suite scans such as PlantedNames),
  # for every diff. A Python-only diff selects no crate, so no other lane runs a tool suite:
  # an edit of control files that PlantedNames (0.1 s) refuses would be found by coral-main-tests alone, after the merge.
  # Measured on a wide pool slot: 4-8 s for most tools edits; 69-77 s for a bar.sh or affected.py edit, which selects
  # test_bar.py whole (child bars). Such a diff edits no crate, so that time runs alone in the lint lane.
  # A diff that removes Rust code (a .rs file, a `mod`, a feature, a mutant name) that tool data still names (affected.py
  # removed_data=: config/consumers, golden_tests.tsv, known_red, test_affected's fixtures) runs the suites
  # reading that data too, the data files joining the changed list (a diff can delete code that data entries
  # and a case of test_affected name, and edit no tool file).
  # Every diff asks, with no path gate: test_lint.py's plan() selects from what each control reads, and selects nothing
  # (about 1-2 s) when none reads a changed path. A gate on coral/tools/ and ci/ would skip an edit of
  # the lint rule mint-callsite alone, for which plan() selects a control.
  local rdata
  rdata=$(field removed_data)
  { printf '%s\n' "$changed"; tr ' ' '\n' <<< "$rdata"; } | sed '/^$/d' | sort -u > "$logs/tool-suites.changed"
  # The request's own controls alone: those of the tools, their suites and their data that it adds or edits (all under tools/). That a control merely
  # reads a crate, a page or a rule that the diff edits is main's to ask (coral-main-tests lint-controls).
  # Beside them, for all that the diff edits, the tests that read an edited tool by a constant, up to 20 recorded seconds, the suites that read an edited list or page, up to 20 more, and those that read the real tree and take under 2 s (control_shards.py --also).
  : > "$logs/tool-suites.also"
  if [ "$own_only" = 1 ]; then
    cp "$logs/tool-suites.changed" "$logs/tool-suites.also"
    grep -E "^${wsp}tools/.*\.(py|sh|toml|tsv|env)$" "$logs/tool-suites.changed" > "$logs/tool-suites.own"
    # And a crate's manifest that comes or goes below a folder that a control reads (tests/external): no control names the new crate, so main would be the first to read it.
    if ! diff <(git -C "$ws" ls-tree -r --name-only "$base" -- ':/' | grep -E '(^|/)Cargo\.toml$') <(git -C "$ws" ls-files -- ':/' | grep -E '(^|/)Cargo\.toml$') > /dev/null; then
      CORAL_PLAN_BASE="$base" python3 "$here/test_lint.py" --folder-manifests "$logs/tool-suites.changed" >> "$logs/tool-suites.own" ||
        echo "tool-suites: which controls read a folder with a new crate is not known: they are left to main"
    fi
    # And the tools that still say a name which the diff takes out of another tool: a list of texts in one (`hygiene.py:SOME_TABLE`) is seen by no choice that follows a test to the files it reads.
    if grep -qE "^${wsp}tools/[^/]+\.py$" "$logs/tool-suites.changed" && [ -f "$here/control_shards.py" ]; then
      CORAL_PLAN_BASE="$base" python3 "$here/control_shards.py" --says-gone "$logs/tool-suites.changed" >> "$logs/tool-suites.own" ||
        echo "tool-suites: which tools still say a name that is gone is not known: their tests are left to main"
    fi
    mv "$logs/tool-suites.own" "$logs/tool-suites.changed"
  fi
  # Behind a join (CORAL_PR_GREEN) of these too the ones alone whose own lines the join changed: the suites of the others ran at the head that passed, and what main changed in a tool is main's to ask. The gates of lint.sh,
  # which read the tree, run whole as ever. (A move of the lints' folders selects suites of some 1,000 s, and each landing in the old folders would ask them anew.)
  if [ "$own_only" = 1 ] && [ -n "$join_note" ]; then
    grep -xF -f "$logs/changed.txt" "$logs/tool-suites.changed" > "$logs/tool-suites.own" || [ $? = 1 ] || s=1
    mv "$logs/tool-suites.own" "$logs/tool-suites.changed"
    grep -xF -f "$logs/changed.txt" "$logs/tool-suites.also" > "$logs/tool-suites.own" || [ $? = 1 ] || s=1
    mv "$logs/tool-suites.own" "$logs/tool-suites.also"
  fi
  # A diff that edits what a lint tool reads (a rule, a layer, a control, lint.sh or a script that it runs) also runs the selected controls that start one (no_lint=0):
  # lint.sh lints the tree with the edit but runs no control, so one that goes red would reach main. Any other tool or configuration (this script, a row of config/consumers) runs
  # the lint-free ones: making the tools, the parsed tree and cargo-coral ready takes 45 to 100 s before the first case. lint_controls.sh picks which; the pool installs the tools.
  local no_lint=1 f
  # A planted fault is no rule: its file in config/planted-faults starts no lint tool.
  if grep -qE "^${wsp}(tools/lint\.sh|tools/lint-tools\.env|tools/test_lint\.py|tools/lint_tests/|config/(lint-rules|layers)/|[^/]*verus-lint|strata)" <<< "$changed"; then no_lint=0; fi
  while IFS= read -r f; do
    [ -z "$f" ] || ! grep -v '^ *#' "$here/lint.sh" | grep -E "(\\\$here|\\\$ws/tools)/${f##*/}([^a-z_]|\$)" > /dev/null || no_lint=0
  done < <(grep -E "^${wsp}tools/[a-z_]+\.(py|sh)$" <<< "$changed" || true)
  if [ -s "$logs/tool-suites.changed" ] || [ -s "$logs/tool-suites.also" ] || [ "$own_only" = 0 ]; then
    # Before the merge: what fits into 70 recorded seconds side by side, the request's own tests and the guards of signs first (control_shards.py --within); main's runs have them all.
    rm -rf "$logs/suites-live"
    lint_part tool-suites env LINT_CONTROLS_LIVE="$logs/suites-live" LINT_CONTROLS_NO_LINT=$no_lint LINT_CONTROLS_WITHIN_S="$([ "$own_only" = 0 ] || echo 70)" LINT_CONTROLS_ALSO="$([ ! -s "$logs/tool-suites.also" ] || echo "$logs/tool-suites.also")" CORAL_PLAN_BASE="$base" CORAL_CONTROLS_BASE="$base" \
      bash "$here/lint_controls.sh" \
      --changed "$logs/tool-suites.changed" --summary "$logs/tool-suites.summary"
  fi
  # A lint rule that the request edits asks the controls that say its name or plant in the files it names, their lint tool included (test_lint.py asked_by): 2 s in the middle, 78 s one after another at the most. Else an allowed
  # line too many is refused by the rule's own control on main alone, after the merge. A file that the request removes or moves, and a crate whose name goes, ask the controls and the tool tests that name them, behind a join too:
  # main may have brought one of these since. The most removals ask none, and to know it takes about 2 s.
  if [ "$own_only" = 1 ]; then
    grep -E "^${wsp}config/lint-rules/.*\.toml$" <<< "$changed" > "$logs/rule-controls.changed" || true
    [ -z "$join_note" ] || { grep -xF -f "$logs/changed.txt" "$logs/rule-controls.changed" > "$logs/rule-controls.own" || true; mv "$logs/rule-controls.own" "$logs/rule-controls.changed"; }
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      if [ ! -e "$ws/../$f" ] || { [ "${f##*/}" = Cargo.toml ] && grep -qE '^-name *=' <<< "$(git -C "$ws" diff "$base...HEAD" -- ":/$f")"; }; then echo "$f"; fi
    done <<< "$changed" >> "$logs/rule-controls.changed"
    [ ! -s "$logs/rule-controls.changed" ] || CORAL_PLAN_BASE="$base" CORAL_CONTROLS_BASE="$base" lint_part rule-controls lint_rules "$logs/rule-controls.changed"
  fi
  if [ -n "${CORAL_TRY_ON:-}" ] && grep -qE "^${wsp}config/lint-rules/.*\.toml$" <<< "$changed"; then
    lint_part try-rules lint_try
  fi
  # A public name or field that the request takes away and that a crate still uses, whether this check builds that crate or not (else main alone sees it): names alone, about 1 s.
  if grep -qE "^${wsp}.*\.rs$" <<< "$changed" && [ -f "$(git -C "$ws" rev-parse --show-toplevel)/ci/type_users.py" ]; then
    lint_part lost-names lint_lost
  fi
  # A piece of a message that the request words anew, which a test in another crate or script still waits for: texts alone, about 1 s.
  if grep -qE "^${wsp}.*\.rs$" <<< "$changed" && [ -f "$(git -C "$ws" rev-parse --show-toplevel)/ci/old_quotes.py" ]; then
    lint_part old-quotes lint_quotes
  fi
  # The tool tests that a red-fix says it cures (red_fix_tools).
  local cures
  mapfile -t cures < <(red_tests tool)
  [ ${#cures[@]} -eq 0 ] || lint_part red-fix red_fix_tools "${cures[@]}"
  # This bar's own shape (four lanes on the edited crates, the test cap): its structural test, when the diff edits it.
  if grep -qE "^(${wsp}tools/bar\.sh|ci/main_tests_plan\.py|ci/(main|bar)_test_costs\.tsv|ci/test_premerge_minimal\.py)$" <<< "$changed"; then
    lint_part premerge-shape python3 "$(git -C "$ws" rev-parse --show-toplevel)/ci/test_premerge_minimal.py"
  fi
  # coral-main-probes's vacuity plan for the changed files (ci/vacuity_verdict.py preview; about 2 s, no build), when the
  # diff changes a .rs file: a landing that brings the planner a state it reads as broken turns main red.
  local probes_py
  probes_py=$(git -C "$ws" rev-parse --show-toplevel)/ci/vacuity_verdict.py
  if [ -f "$probes_py" ] && grep -qE "^${wsp}.*\.rs$" <<< "$changed"; then
    lint_part probes-plan python3 "$probes_py" preview \
      --base "$(git -C "$ws" merge-base "$base" HEAD 2> /dev/null || echo "$base")"
  fi
  # The golden registry's table test (ci/test_golden_guard.py Table: every listed test is a fn of its crate, every
  # bless glob matches committed files, every bless variable a file names has a row; about 5 s, no cargo), when the diff edits the
  # table, the select step selected a registry row (affected.py lane_items: a row's golden file or input changed), or
  # the diff adds or removes a line naming a bless variable or a generated file's header (golden_guard.py's bless
  # convention; a census and its variable with no row select no row, and the
  # next pull request that reaches a registry row would fail on them). A failed git diff runs it too. The pattern is spelled in two pieces so this file names no bless variable
  # itself (the table test reads every committed file that does as a golden file).
  # A listed test that is deleted while its row stays turns main red.
  golden_bless=1
  if bless_diff=$(git -C "$ws" diff -U0 --no-color "$base...HEAD" -- . 2> /dev/null); then
    grep -qE "^[+-].*(CORAL_""BLESS_[A-Z0-9_]|Regenerated, ""never edited)" <<< "$bless_diff" || golden_bless=0
  fi
  if grep -qx "ci/golden_tests.tsv" <<< "$changed" || grep -q 'ci/golden_tests.tsv row ' "$logs/select.log" 2> /dev/null \
    || [ "$golden_bless" -eq 1 ]; then
    # Judged against the merge base (--new-since): a gap main's merge base already has is main's, printed, never this
    # PR's failure (one missing row on main would fail every unrelated bar); only a gap the PR adds fails.
    golden_mb=$(git -C "$ws" merge-base "$base" HEAD 2> /dev/null) || golden_mb=$base
    lint_part golden-table python3 "$(git -C "$ws" rev-parse --show-toplevel)/ci/test_golden_guard.py" --new-since "$golden_mb"
  fi
  wait "${lint_pids[@]}"
  for p in "${lint_parts[@]}"; do
    read -r r ps < "$logs/$p.rc" 2> /dev/null || { r=1 ps=0; }
    echo "== lint: $p (rc $r, $ps s)"
    cat "$logs/$p.log"
    # Of a new rule: on how many of the requests that are about to land it was tried. 0 of 5 looked like 5 of 5 for twelve hours.
    r_of=""; [ "$p" != try-rules ] || r_of=$(sed -nE 's/^try-rules: .* on ([0-9]+ of [0-9]+) requests .*/ (\1 asked)/p' "$logs/$p.log" | tail -n 1)
    times+=("$p $ps s$r_of")
    [ "$r" -eq 0 ] && continue
    if [[ "$p" =~ ^(tool-suites|rule-controls|rust-in-python)$ ]]; then
      if only_cut "$logs/$p.log" | grep . >> "$logs/cut-last.txt"; then continue; fi  # no red yet: cut_last
      r=0
      mains_own "$p" || r=1
      echo "== lint: $p: its red tests on the merge base ${base:0:12}, alone"
      cat "$logs/$p.base"
      sed -nE "s/^NOTE: (\S+::[^ ]+) .*fails identically on the merge base .*/\1/p" "$logs/$p.base" >> "$logs/mains-own.txt"
      [ "$r" -ne 0 ] || continue
    fi
    bad+=("$p") s=1
    part_failures "$p" | sed "s/^/$p: /" | fail_lines lint
  done
  local ts_note="" own_red=""
  [ ! -s "$logs/mains-own.txt" ] || own_red="; MAIN'S OWN: $(sort -u "$logs/mains-own.txt" | name_list)"
  [ ! -s "$logs/tool-suites.summary" ] || ts_note="; tool suites$([ "$no_lint" = 0 ] || echo " (lint-free)") $(head -n 1 "$logs/tool-suites.summary")"
  record lint "$s" "$(secs_since "$t0")" \
    "$(IFS=,; echo "${times[*]}" | sed 's/,/, /g')${own_red}${ts_note}${meta_note:+; $meta_note}${bad[*]:+; FAILED: ${bad[*]} (see $logs/<part>.log)}"
}

# --- verus lane: the edited verified crates (see "Verus results rule" in the header), then the module-scoped crates'
# edited modules.
verus_record() {
  local code=$1 note=$2
  note="$note$sc_note"
  if [ "$code" -eq 0 ]; then
    scoped_modules
    [ "$sm_rc" -eq 0 ] || code=1
    note="$note$sm_note"
  fi
  record verus "$code" "$(secs_since "$t")" "$note"
}

# The one focus run (see "verus" in the header): the module-scoped crates verify in the same `cargo verus focus` as the
# crates verified whole, one cargo invocation and one front end per crate (a cargo-verus run per scoped crate after the
# focus run would rebuild each crate's front end and what its touched root invalidated, one run after another).
# scope_plan: for each module-scoped crate with an edited module holding verus! code or an edited root, a line
# "CRATE<TAB>LIB<TAB>--verify-module M ... [--verify-root]" in $logs/verus-scope.tsv (the driver wrapper's BAR_SCOPE),
# its library root a new mtime (cargo ignores Verus arguments in its fingerprint) and its name in sc_one.
declare -A sc_done=() sc_mods=() sc_root=() sc_lib=()
sc_one=() sc_note="" sc_fail=0
scope_plan() {
  local c m mods root lib lroot sargs
  : > "$logs/verus-scope.tsv"
  for c in ${mscope[@]+"${mscope[@]}"}; do
    mods="" root=""
    for m in ${mmodules[@]+"${mmodules[@]}"}; do [ "${m%%::*}" != "$c" ] || mods+="${mods:+ }${m#*::}"; done
    case " ${mroots[*]-} " in *" $c "*) root=root ;; esac
    [ -n "$mods$root" ] || continue
    read -r lib lroot < <(lib_target "$c")
    [ -n "$lroot" ] && [ -f "$lroot" ] && touch -m "$lroot" || continue  # module_check reports a crate with no library
    sargs=""
    for m in $mods; do sargs+="${sargs:+ }--verify-module $m"; done
    [ -z "$root" ] || sargs+="${sargs:+ }--verify-root"
    printf '%s\t%s\t%s\n' "$c" "$lib" "$sargs" >> "$logs/verus-scope.tsv"
    sc_one+=("$c") sc_mods[$c]=$mods sc_root[$c]=$root sc_lib[$c]=$lib
  done
}
# scope_collect FINAL: module_evidence for each scoped crate of the run just done (sc_one), from its driver copies. A
# crate Verus refused a module of ("could not find module M specified by --verify-module": M holds no Verus items of
# its own), or one the run never built because a refused crate stopped the build, goes to sc_retry unless FINAL is 1;
# for a refused crate, sc_exp gets the modules Verus verifies instead (expand_itemless: M's outermost listed modules)
# and sc_expanded the refused modules, and a refused module with nothing listed under it fails (sc_bad). Every other
# crate is marked in sc_done, its note added to sc_note; sc_fail is set to 1 on a miss.
declare -A sc_exp=() sc_expanded=() sc_bad=()
sc_retry=() sc_rootless=0
scope_collect() {
  local final=$1 c s left m rest exp_lines vm fixable=0
  local -a todo=(${sc_one[@]+"${sc_one[@]}"})
  sc_retry=()
  # A crate the build never reached is retried only when this run holds a failure the second run changes (a refused
  # module or a root panic, below); a build stopped by a real error stops the second run the same way.
  for c in ${todo[@]+"${todo[@]}"}; do
    grep -qsE "could not find module .* specified by --verify-module|$root_panic" "$results/$c.${sc_lib[$c]}".*.err &&
      fixable=1
  done
  for c in ${todo[@]+"${todo[@]}"}; do
    # Verus's panic on --verify-root (root_panic): the root holds no Verus items. Its modules go to the second run
    # without the root; with no module there is nothing to verify (the panic comes after the front end passed).
    if [ "$final" != 1 ] && [ -n "${sc_root[$c]}" ] && grep -qsF "$root_panic" "$results/$c.${sc_lib[$c]}".*.err; then
      sc_root[$c]=""
      echo "  note: $c's root holds no Verus items (Verus panics on --verify-root); verifying without it:" \
        "${sc_mods[$c]:-no module}"
      if [ -n "${sc_mods[$c]}" ]; then
        sc_exp[$c]=${sc_mods[$c]}
        sc_retry+=("$c")
      else
        sc_done[$c]=1 sc_rootless=1 im_unread+=" $c"
        echo "  relied on: note: the root holds no Verus items (driver stderr: \"$root_panic\")"
        sc_note+="; $c (module-scoped): the edited root holds no Verus items, nothing to verify"
      fi
      continue
    fi
    if [ "$final" != 1 ] && grep -qs "could not find module .* specified by --verify-module" "$results/$c.${sc_lib[$c]}".*.err; then
      exp_lines=$(expand_itemless "$results/$c.${sc_lib[$c]}" ${sc_mods[$c]}) || exp_lines=""
      vm="" sc_expanded[$c]=""
      while read -r m rest; do
        [ -n "$m" ] || continue
        if [ "$rest" = - ]; then
          sc_bad[$c]+="${sc_bad[$c]:+ }$m"
          echo "  FAIL $c: Verus refused module $m and lists no module under it (a wrong name, or its verus! code is" \
            "only under a cfg the build leaves off)"
        elif [ -n "$rest" ]; then
          sc_expanded[$c]+="${sc_expanded[$c]:+ }$m" vm+="${vm:+ }$rest"
          echo "  note: $c module $m has no Verus items of its own; verifying its submodules: $rest"
        else
          vm+="${vm:+ }$m"
        fi
      done <<< "$exp_lines"
      sc_exp[$c]=$vm
      sc_retry+=("$c")
      continue
    fi
    if [ "${v_rc:-0}" -ne 0 ] && ! compgen -G "$results/$c.${sc_lib[$c]}.*" > /dev/null; then
      if [ "$final" != 1 ] && [ "$fixable" -eq 1 ]; then
        sc_retry+=("$c")  # not built: a refused crate it depends on stopped the build
        continue
      fi
      # Not built because cargo stopped at another crate's error (focus_run's stopped), and no second run would
      # reach it: unchecked, not failed by its own modules. Anything else is module_evidence's to report.
      if [ -n "${stopped:-}" ] && [[ " $stopped " != *" $c "* ]]; then
        sc_done[$c]=1 sc_fail=1
        echo "  FAIL $c (module-scoped): not built in this run (the build stopped at an earlier failure: $stopped)"
        sc_note+="; $c (module-scoped): NOT CHECKED ${sc_mods[$c]:-no module}${sc_root[$c]:+ and the root}: the build"
        sc_note+=" stopped at an earlier failure in $stopped"
        continue
      fi
    fi
    sc_done[$c]=1 s=0
    module_evidence "$c" "${sc_lib[$c]}" "$results" "${sc_root[$c]:-scope}" "${sc_mods[$c]}" "${sc_expanded[$c]:-}" || s=1
    [ -z "${sc_bad[$c]:-}" ] || s=1
    printf '%s' "$mc_lines" | sed '/^$/d; s/^/  relied on: /'
    left=$(top_modules "$c" | grep -vxF -f <(tr ' ' '\n' <<< "${sc_mods[$c]}") | paste -sd' ')
    if [ "$s" -eq 0 ]; then
      echo "  ok   $c (module-scoped): modules ${sc_mods[$c]:-none}${sc_root[$c]:+ and the root} verified in the one focus run"
      sc_note+="; $c (module-scoped): verified ${sc_mods[$c]:-no module}${sc_root[$c]:+ and the root} in the one focus run"
      [ -z "${sc_expanded[$c]:-}" ] || sc_note+=" (${sc_expanded[$c]} as their submodules)"
    else
      sc_fail=1
      sc_note+="; $c (module-scoped): FAILED ${sc_mods[$c]:-no module}${sc_root[$c]:+ and the root} (see $logs/verus*.log)"
    fi
    sc_note+="; left to coral-main-verus (in-crate dependents): ${left:-none}"
  done
}
# scope_retry: the scoped crates of sc_retry into a second one focus run: a refused crate with the modules Verus listed
# (sc_exp) in its BAR_SCOPE line and its root a new mtime, the others as they were. Returns 1 when none is left to run.
scope_retry() {
  local c line sargs m
  [ ${#sc_retry[@]} -gt 0 ] || [ "$sc_rootless" -eq 1 ] || return 1
  : > "$logs/verus-scope.2.tsv"
  for c in "${sc_retry[@]}"; do
    if [ -n "${sc_exp[$c]+x}" ]; then
      sargs=""
      for m in ${sc_exp[$c]}; do sargs+="${sargs:+ }--verify-module $m"; done
      [ -z "${sc_root[$c]}" ] || sargs+="${sargs:+ }--verify-root"
      [ -n "$sargs" ] || continue  # every module refused with nothing under it: it already failed
      touch -m "$(lib_target "$c" | cut -d' ' -f2)"
      printf '%s\t%s\t%s\n' "$c" "${sc_lib[$c]}" "$sargs" >> "$logs/verus-scope.2.tsv"
    else
      awk -F'\t' -v p="$c" '$1 == p' "$logs/verus-scope.tsv" >> "$logs/verus-scope.2.tsv"
    fi
  done
  sc_one=($(cut -f1 "$logs/verus-scope.2.tsv"))
  for c in "${sc_retry[@]}"; do
    case " ${sc_one[*]-} " in *" $c "*) ;; *) sc_done[$c]=1 sc_fail=1
      sc_note+="; $c (module-scoped): FAILED ${sc_mods[$c]} (Verus refused every module, nothing listed under it)" ;; esac
  done
  [ ${#sc_one[@]} -eq 0 ] || return 0
  # A root with no Verus items and no edited module (scope_collect, sc_rootless) stopped the build: the crates verified
  # whole and the plain ones (vplain) still get their run; with none and nothing else to retry, Verus's panic was the run's only cargo failure.
  if [ "$sc_rootless" -eq 1 ]; then
    [ $((${#verus[@]} + ${#vplain[@]})) -eq 0 ] || return 0
    [ ${#sc_retry[@]} -gt 0 ] || v_rc=0
  fi
  return 1
}
# api_plan: api_asks, the crates of this run that ask for `check-api-safety` (tools/api_safety.py), handed to the driver
# wrapper in BAR_API_SAFETY; each one's library root gets a new mtime, because cargo does not know the flag and leaves a
# crate it already built alone. A crate that asks in a form nothing would check sets api_rc.
# api_check: after a passing run, that Verus ran with the flag on each of them, and rustc's lint on what their public items
# name. A tree with no such crate runs nothing. Sets api_rc and api_note.
# api_warm: what rustc needs below these crates for that lint, in a folder of the lint's own, is built beside Verus, which leaves most processors idle, as coral-main-verus does (api_safety.py warm). It judges
# nothing. Behind the proofs that build takes 2 to 7 minutes of a check's 8 to 30. api_check waits for it; when Verus is red it is stopped.
api_asks=() api_rc=0 api_note="" api_warm=""
api_plan() {
  local c lroot asks
  asks=$(python3 "$here/api_safety.py" asks --workspace "$ws" --metadata "$logs/metadata.json" ${verus[@]+"${verus[@]}"} \
    ${sc_one[@]+"${sc_one[@]}"}) || { api_rc=1 api_note="; api-safety: a crate asks in a form nothing checks (above)"; }
  read -r -a api_asks <<< "$asks"
  export BAR_API_SAFETY="${api_asks[*]-}"
  for c in ${api_asks[@]+"${api_asks[@]}"}; do
    read -r _ lroot < <(lib_target "$c")
    [ -z "$lroot" ] || touch -m "$lroot"
  done
}
api_warm_start() {
  [ "$api_rc" -eq 0 ] && [ ${#api_asks[@]} -gt 0 ] && [ -z "$api_warm" ] || return 0
  timeout --kill-after=5 1200 nice python3 "$here/api_safety.py" warm --workspace "$ws" --metadata "$logs/metadata.json" "${api_asks[@]}" > "$logs/api-warm.log" 2>&1 < /dev/null &
  api_warm=$!
}
api_warm_stop() {  # timeout is the first of a group of its own, and hands the signal on to it
  [ -z "$api_warm" ] || { kill "$api_warm" 2> /dev/null; wait "$api_warm" 2> /dev/null; }
}
api_check() {
  [ "$api_rc" -eq 0 ] && [ ${#api_asks[@]} -gt 0 ] || return 0
  local at
  at=$(ms_now)
  [ -z "$api_warm" ] || wait "$api_warm" || echo "== verus: the build beside Verus ended with $?: the check behind it builds the rest ($logs/api-warm.log)"
  run_logged "$logs/api-safety.log" python3 "$here/api_safety.py" check --workspace "$ws" --metadata "$logs/metadata.json" \
    --shim "$shim" "${api_asks[@]}" || api_rc=$?
  api_note="; api-safety of ${api_asks[*]}: exit $api_rc in $(secs_since "$at") s"
}

# proofs_take: the crates of `verus` that have a kept proof of these very texts (`taken`: crate -> functions, tab, head, tab, time), its output laid in RESULTS. They stay in `verus`, so each check behind the run asks them too; the wrapper
# builds them without the solver (BAR_TAKEN).
# proofs_keep: behind a green lane, the proofs of this run's own. CORAL_PROOFS is the store; without the folder nothing is taken nor kept, and a store that fails costs a proof made again, never a verdict.
declare -A taken=()
proofs_take() {
  local c n head at left=() top
  top=$(git -C "$ws" rev-parse --show-toplevel)
  [ -d "${CORAL_PROOFS:-}" ] && [ ${#verus[@]} -gt 0 ] && [ ${#vfeat[@]} -eq 0 ] || return 0
  for c in "${verus[@]}"; do [[ " ${api_asks[*]-} " == *" $c "* ]] || left+=("$c"); done
  [ ${#left[@]} -gt 0 ] || return 0
  while IFS=$'\t' read -r c n head at; do [ -z "$at" ] || taken[$c]="$n"$'\t'"$head"$'\t'"$at"; done < <(
    python3 "$top/ci/proof_store.py" take --store "$CORAL_PROOFS" --workspace "$ws" --results "$results" "${left[@]}" 2> "$logs/proofs-take.err")
  [ ${#taken[@]} -eq 0 ] || echo "== verus: ${#taken[@]} crates with a proof of these very texts, not proved again: ${!taken[*]}"
}
proofs_keep() {
  local built kept=() top
  top=$(git -C "$ws" rev-parse --show-toplevel)
  [ -d "${CORAL_PROOFS:-}" ] && [ ${#verus[@]} -gt 0 ] || return 0
  built="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["target_directory"])' "$logs/metadata.json" 2> /dev/null || echo "$CARGO_TARGET_DIR")/verus-partial/debug/deps"
  mapfile -t kept < <(printf '%s\n' "${verus[@]}" | grep -xFf <(sed 's/=.*//' "$logs/verus-kept" 2> /dev/null))
  [ ${#kept[@]} -gt 0 ] || return 0
  python3 "$top/ci/proof_store.py" keep --store "$CORAL_PROOFS" --workspace "$ws" --results "$results" --built "$built" $(printf -- '--artifacts %q ' "$logs"/verus-artifacts*.jsonl) \
    "${kept[@]}" 2> "$logs/proofs-keep.err" || echo "bar.sh: the proofs were not kept ($logs/proofs-keep.err): the next check makes them again"
}

# impls_check: after a passing run, every impl that rustc sees in the crates of this run, of a trait that checked code declares, is
# one that Verus judged. Verus skips an impl without a word when no `verus!` stands around it in the text that wrote it, a macro's
# included, and checked code still believes the trait's `ensures` of it. verus-lint-impls (pinned in lint-tools.env) reads the
# .rmeta and .vir files the run wrote, named by cargo's artifact messages; it builds nothing. Its `refused:` lines name crate, trait,
# type, file and line. A crate built under Verus with `verify = false` has no judged impl. No tool or no verdict fails the lane.
# Sets im_rc and im_note.
# A module-scoped crate whose edited root alone was asked for and holds no Verus items was not built at all (scope_collect): im_unread names
# it, and coral-main-verus reads it after the merge.
im_rc=0 im_note="" im_unread=""
impls_check() {
  local at f files=()
  local c names=(${verus[@]+"${verus[@]}"} ${vplain[@]+"${vplain[@]}"})
  for c in ${!sc_lib[@]}; do [[ " $im_unread " == *" $c "* ]] || names+=("$c"); done
  [ -z "$im_unread" ] || im_note="; impls not read, left to coral-main-verus (the edited root was not built):$im_unread"
  [ ${#names[@]} -gt 0 ] || return 0
  at=$(ms_now)
  for f in "$logs"/verus-artifacts*.jsonl; do files+=(--artifacts "$f"); done
  mkdir -p "$logs/impls"
  if [ -x "$impls_tool" ]; then
    # The plain crates under the checked ones are looked at too, and those of coral-server-command that this run did not see are named.
    (cd "$ws" && cargo metadata --filter-platform x86_64-unknown-linux-gnu --format-version 1) > "$logs/impls/metadata.json" 2> "$logs/metadata.err" &&
      run_logged "$logs/impls.log" "$impls_tool" --out "$logs/impls" "${files[@]}" --program coral-server-command --metadata "$logs/impls/metadata.json" "${names[@]}" || im_rc=$?
  else
    im_rc=2
    echo "verus-lint-impls: not checked: lint.sh tools verus-lint-impls gave no program ($logs/setup.log)" | tee "$logs/impls.log"
  fi
  im_note+="; impls judged by Verus: $(cat "$logs/impls.log" 2> /dev/null | grep -c '^impls of ') crates, exit $im_rc$(sed -n 's/^refused: crate \([^:]*\): impl \(.*\) at .*/, refused \1: \2/p' "$logs/impls.log" 2> /dev/null | head -n 3 | tr -d '\n') in $(secs_since "$at") s"
}

# focus_run [SUFFIX]: the verus lane's cargo-verus run (see "Verus results rule" and "verus" in the header): the crates
# verified whole (verus) and, through the driver wrapper, the scoped crates' edited modules (sc_one), then the checks of
# the whole crates and the re-verify of a fresh crate with no matching pass record. Logs and driver copies get SUFFIX.
# Sets v_rc, c_rc and note.
# cost_flags: the driver flags that make this run print each function's rlimit (coral-main-verus's, so the numbers
# compare; not in cargo's fingerprint), read by rlimit_check.
cost_flags=(-- --smt-option smt.random_seed=0 --output-json --time-expanded)
focus_run() {
  local sfx=${1:-}
  make_shim
  api_plan
  api_warm_start
  results="$logs/verus-results$sfx"
  mkdir -p "$results"
  vfeat=()
  for c in ${sc_one[@]+"${sc_one[@]}"}; do mapfile -t cf < <(feature_args "$c"); vfeat+=(${cf[@]+"${cf[@]}"}); done
  [ -n "$sfx" ] || proofs_take
  pargs=()
  for c in ${verus[@]+"${verus[@]}"}; do pargs+=(-p "$c"); done
  for c in ${sc_one[@]+"${sc_one[@]}"}; do pargs+=(-p "$c"); done
  for c in ${vplain[@]+"${vplain[@]}"}; do pargs+=(-p "$c"); done
  # The features the scoped crates' focus run turns on (feature_args: a test-support module selected), after the -p
  # list: every word here is a Verus-relevant cargo option, so cargo-verus accepts them before its own arguments. (vfeat, above.)
  v_rc=0
  : > "$logs/verus-passed"
  : > "$logs/verus-recheck"
  : > "$logs/verus-ok"
  # focus: the selection verified, its dependencies built unverified, in CARGO_TARGET_DIR/verus-partial. A
  # dependency built this way has no pass record, so a later bar that selects it re-verifies it.
  vmode=focus
  echo "== verus: ${#verus[@]} crates whole: ${verus[*]-}${sc_one[*]:+; module-scoped, in the same run: ${sc_one[*]}}${mfeatures[*]:+; features: ${mfeatures[*]}}${vplain[*]:+; built under Verus, nothing to verify: ${vplain[*]}}"
  # BAR_TIMINGS: the cargo shim adds --timings to the focus run's cargo (measurement only: not in cargo's fingerprint),
  # cargo's per-unit wall times, split below into the dependency rebuild and the verified crates' compile-and-verify.
  local vt_html built_note
  vt_html="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["target_directory"])' \
    "$logs/metadata.json" 2> /dev/null || echo "$CARGO_TARGET_DIR")/verus-partial/cargo-timings/cargo-timing.html"
  rm -f "$vt_html"
  # The store of built crates (the rustc-wrapper of make_shim): a library that lies in this folder without its id is one that nothing above it could be found by, so cargo asks for it again.
  if [ -n "$built_store" ]; then
    VT_STORE=$built_store VT_DIR="$shim/built" python3 -I -S "$here/../../ci/types_store.py" unknown "${vt_html%/cargo-timings/*}/debug" > "$logs/built-unknown" 2>&1 || cat "$logs/built-unknown"
  fi
  # With the store, each proof is made beside the builds (the rustc-wrapper, proofs_beside): a quarter of the slot's jobs at once, two at the least.
  local beside="" beside_pid="" run_at
  run_at=$(ms_now)
  if [ -n "$built_store" ]; then
    beside="$logs/beside$sfx"
    mkdir -p "$beside"
    proofs_beside "$beside" $((jobs / 4 > 2 ? jobs / 4 : 2)) "$logs/verus$sfx.beside" &
    beside_pid=$!
  fi
  BAR_SCOPE=$([ ${#sc_one[@]} -eq 0 ] || echo "$logs/verus-scope$sfx.tsv") BAR_ARTIFACTS="$logs/verus-artifacts$sfx.jsonl" BAR_BESIDE=$beside \
    BAR_TIMINGS=1 BAR_COSTS=1 run_verus "$logs/verus$sfx.log" verus "$vmode" "${pargs[@]}" ${vfeat[@]+"${vfeat[@]}"} \
    "${cost_flags[@]}" || v_rc=$?
  if [ -n "$beside" ]; then
    : > "$beside/over"
    wait "$beside_pid" || v_rc=1
    [ ! -s "$logs/verus$sfx.beside" ] || cat "$logs/verus$sfx.beside" >> "$logs/verus$sfx.log"
  fi
  vt_note=""
  if [ -f "$vt_html" ]; then
    vt_note=$(BESIDE="${beside:+$beside/secs}" BESIDE_WALL=$((($(ms_now) - run_at) / 1000)) python3 -c "$timing_py" "$vt_html" ${verus[@]+"${verus[@]}"} ${sc_one[@]+"${sc_one[@]}"} 2> /dev/null) || vt_note=""
    [ -z "$vt_note" ] || echo "== verus timing: $vt_note"
  fi
  if [ -n "$built_store" ]; then
    built_note="$(sort -u "$shim/built/taken" 2> /dev/null | wc -l) crates from the machine's store of built crates, $(sort -u "$shim/built/made" 2> /dev/null | wc -l) built that nothing is proved of"
    echo "== verus: $built_note"
    [ ! -s "$shim/built/store.log" ] || sort "$shim/built/store.log" | uniq -c | head -5
    vt_note+="${vt_note:+; }$built_note"
    (flock -n 9 || exit 0; VT_STORE=$built_store VT_DIR="$shim/built" python3 -I -S "$here/../../ci/types_store.py" trim 8000000000) 9> "${built_store%/}.lock"
  fi
  # The crates cargo failed to compile (a dependency outside the selection can be one): named in the not-built lines.
  stopped=$(sed -nE 's/^error: could not compile `([^`]+)`.*/\1/p' "$logs/verus$sfx.log" 2> /dev/null | sort -u | paste -sd ' ')
  python3 -c "$cache_py" classify "$store" "$logs/verus-artifacts$sfx.jsonl" "$logs/metadata.json" ${verus[@]+"${verus[@]}"} \
    > "$logs/verus-cache.tsv" 2> "$logs/verus-cache.err" || : > "$logs/verus-cache.tsv"
  check_results "$results" first ${verus[@]+"${verus[@]}"} | tee "$logs/verus-check.log"
  c_rc=${PIPESTATUS[0]}
  plain_results | tee -a "$logs/verus-check.log"
  record_passes "$logs/verus-artifacts$sfx.jsonl"
  # Re-verify the fresh crates whose cache hit matched no recorded pass: clean just them in verus-partial (where
  # focus builds; a plain `cargo clean -p` misses the unit), build them again with what stands on them.
  mapfile -t again < "$logs/verus-recheck"
  if [ ${#again[@]} -gt 0 ]; then
    rargs=()
    for c in "${again[@]}"; do rargs+=(-p "$c"); done
    vtarget=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["target_directory"])' \
      "$logs/metadata.json" 2> /dev/null) || vtarget=""
    [ -n "$vtarget" ] || vtarget=$CARGO_TARGET_DIR
    vtarget="$vtarget/verus-partial"
    echo "== verus: re-verifying ${#again[@]} cached crates with no matching recorded pass: ${again[*]}"
    r_rc=0
    # Not by --target-dir: cargo 1.100 refuses to clean such a folder when it holds no CACHEDIR.TAG, as some of the pool's folders do not.
    (cd "$ws" && CARGO_TARGET_DIR=$vtarget cargo clean "${rargs[@]}") > "$logs/clean.log" 2>&1 || r_rc=$?
    [ "$r_rc" -eq 0 ] || { cat "$logs/clean.log"; echo "bar.sh: cargo clean failed" >&2; }
    if [ "$r_rc" -eq 0 ]; then
      # The whole selection again, not these crates alone: what stands on one of them has to be built on its new output, or
      # impls_check cannot read the crates together (E0460: a red bar with every proof green). What is fresh stays fresh.
      BAR_SCOPE=$([ ${#sc_one[@]} -eq 0 ] || echo "$logs/verus-scope$sfx.tsv") BAR_ARTIFACTS="$logs/verus-artifacts$sfx-2.jsonl" \
        BAR_COSTS=1 run_verus "$logs/verus$sfx-2.log" verus "$vmode" "${pargs[@]}" ${vfeat[@]+"${vfeat[@]}"} \
        "${cost_flags[@]}" || r_rc=$?
    fi
    check_results "$results" strict "${again[@]}" | tee -a "$logs/verus-check.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || c_rc=1
    record_passes "$logs/verus-artifacts$sfx-2.jsonl"
    [ "$r_rc" -eq 0 ] || v_rc=$r_rc
  fi
  seen=0
  for f in "$results"/*; do
    [ -e "$f" ] && [ "${f%.err}" = "$f" ] && seen=$((seen + $(results_of "$f" | wc -l)))
  done
  missing=$(sed -n 's/^  FAIL \([^:]*\):.*/\1/p' "$logs/verus-check.log" | sort -u | paste -sd ' ')
  if [ ${#verus[@]} -gt 0 ]; then
    note="crates expected ${#verus[@]}, results lines seen $seen"
  else
    note="no crate verified whole${mscope[*]:+; module-scoped: ${mscope[*]}}"
  fi
  [ ${#vplain[@]} -gt 0 ] && note="$note; built under Verus, nothing to verify: ${vplain[*]}"
  cached=$(grep -c ' verified (cached)' "$logs/verus-check.log")
  [ "$cached" -gt 0 ] && note="$note; $cached verified (cached)"
  [ ${#taken[@]} -gt 0 ] && note="$note; ${#taken[@]} verified (by content)"
  [ ${#again[@]} -gt 0 ] && note="$note; ${#again[@]} re-verified after cargo clean -p (cached, no matching recorded pass)"
  notbuilt=$(grep -c ': not built in this run' "$logs/verus-check.log")
  [ "$notbuilt" -gt 0 ] && note="$note; $notbuilt not built (the build stopped at an earlier failure${stopped:+ in $stopped})"
  [ "$v_rc" -ne 0 ] && note="$note; cargo verus $vmode exit $v_rc"
  [ -n "$missing" ] && note="$note; failing: $missing"
  [ ${#test_only[@]} -gt 0 ] && note="$note; tests, benches or examples only, not verified: ${test_only[*]}"
  [ -z "$vt_note" ] || note="$note; timing: $vt_note"
  if [ "$v_rc" -eq 0 ] && [ "$c_rc" -ne 0 ]; then v_rc=1; fi
}

# plain_results: one line per crate of vplain. Such a crate prints no results line; it passes when cargo built it under
# Verus's cfg, as in coral-main-verus. A plain build cannot show this: it does not ask an impl for a trait's spec fns.
plain_results() {
  local c
  for c in ${vplain[@]+"${vplain[@]}"}; do
    if [ "$v_rc" -eq 0 ]; then
      echo "  ok   $c: built under Verus (verify = false: nothing to verify)"
    elif [[ " $stopped " == *" $c "* ]]; then
      echo "  FAIL $c: does not compile under Verus, though a plain build passes (verify = false; run cargo verus focus -p $c)"
    else
      echo "  FAIL $c: not built in this run (cargo verus $vmode stopped at an earlier failure${stopped:+: $stopped})"
    fi
  done
}

# rlimit_check: what each accepted proof of the verus lane's own run costs (cost-gate --line, tools/cli/src/cost_line.rs);
# no Verus run of its own. A function that this change takes to 5M rlimit, a sixth of what the solver gives any
# function, or adds there, fails the lane, edited or not. Every other one from 1M up is named with its cost on main (a
# note) and passes. Main's costs are the ones coral-main-verus recorded, mirrored into
# $CI_CACHE_DIR/main-costs of each build host; the row counts the crates with none there. Sets rl_rc and rl_note.
rlimit_check() {
  local c dir f cache=${CI_CACHE_DIR:-$(dirname "$CARGO_TARGET_DIR")/ci-cache}/main-costs
  local -a gargs=()
  local at
  at=$(ms_now)
  rl_rc=0 rl_note=""
  for c in ${verus[@]+"${verus[@]}"}; do case "$verus_code" in *" $c "*) gargs+=(-p "$c") ;; esac; done
  for c in ${!sc_lib[@]}; do gargs+=(-p "$c"); done
  [ ${#gargs[@]} -gt 0 ] || return 0
  # One directory of evidence: a crate the second focus run rebuilt is read from that run alone.
  dir="$logs/verus-costs"
  rm -rf "$dir" && mkdir -p "$dir"
  for f in "$logs/verus-results"/* "$logs/verus-results.2"/*; do
    [ -f "$f" ] || continue
    c=${f##*/} c=${c%.err} c=${c%.*}
    case "$f" in *.err) continue ;; "$logs/verus-results"/*) ! compgen -G "$logs/verus-results.2/$c.*" > /dev/null || continue ;; esac
    ln -s "$f" "$dir/"
  done
  gargs+=(--results "$dir" --cache "$cache" --verus "$VERUS_RELEASE" --base "$base")
  (cd "$ws" && export CARGO_TARGET_DIR="$CARGO_TARGET_DIR/cargo-coral" &&
    run_logged "$logs/rlimit.log" cargo run --quiet -p cargo-coral -- coral cost-gate --line "${gargs[@]}") || rl_rc=$?
  rl_note="; $(sed -n 's/^\(rlimit line [0-9]*: .*\)/\1/p' "$logs/rlimit.log" | tail -n 1)"
  [ "$rl_note" != "; " ] || rl_note="; rlimit check gave no verdict (exit $rl_rc, $logs/rlimit.log)"
  f=$(sed -n 's/^refused: *\([0-9]*\)  \([^ ]*::[^ ]*\): .*/\2 (\1)/p' "$logs/rlimit.log" | paste -sd ' ')
  [ -z "$f" ] || rl_note+="; over the line: $f"
  rl_note+="; rlimit check $(secs_since "$at") s"
}

# names_gates CRATE..: what the lane asks beside the proofs, for a change of names alone too. A crate of the selection that asks for the checks of its interface (tools/api_safety.py: the roots) has them in the run that proves
# it, so those few are proved here as ever, with the cost gate. Of all the crates the look for an impl that Verus passed over reads what was built. Sets names_note. The cost gate has no number of a proof that did not run.
names_gates() {
  local asks=() ask=0 all=("$@") pargs=() c
  read -r -a asks < <(python3 "$here/api_safety.py" asks --workspace "$ws" --metadata "$logs/metadata.json" ${verus[@]+"${verus[@]}"} 2> "$logs/names-asks.err") || true
  [ ! -s "$logs/names-asks.err" ] || { cat "$logs/names-asks.err"; names_note="; api-safety: which crates ask is not known"; return 1; }
  sc_one=() vplain=() mscope=() vfeat=() rl_note="" im_note="" im_unread=""
  if [ ${#asks[@]} -gt 0 ]; then
    verus=("${asks[@]}")
    echo "== verus: of these the crates that ask for the checks of their interface are proved: ${asks[*]}"
    focus_run
    [ "$v_rc" -ne 0 ] || api_check
    [ "$v_rc" -ne 0 ] || [ "$api_rc" -ne 0 ] || rlimit_check
    names_note="; PROVED here: ${asks[*]}: $note$api_note$rl_note"
    if [ "$v_rc" -ne 0 ] || [ "$api_rc" -ne 0 ] || [ "${rl_rc:-0}" -ne 0 ]; then ask=1; else proofs_keep; fi
  else
    make_shim
  fi
  results="$logs/names-results" && mkdir -p "$results"
  pargs=()  # focus_run's own list was made in it
  for c in "${all[@]}"; do pargs+=(-p "$c"); done
  taken=()
  # The build counts each of them as edited (run_verus hands this list on): one that it did not would be built without Verus's borrow check, and then the driver writes no library of a crate that no other of them uses.
  local packages=("$@")
  BAR_API_SAFETY="" BAR_ARTIFACTS="$logs/verus-artifacts.names.jsonl" run_verus "$logs/verus-names.log" verus focus "${pargs[@]}" --lib --keep-going -- --no-verify || ask=1
  verus=("${all[@]}") im_rc=0
  impls_check
  [ "$im_rc" -eq 0 ] || ask=1
  names_note+="$im_note; cost gate: NOT RUN for the crates that are not proved here"
  return "$ask"
}

# The most that Verus may take to read the planted faults that a request can break (ghost_begin): so long in all, behind the proofs, and for a change of names alone, which has no proof to stand beside, so long from the moment
# when no other lane runs. On 29 December coral-runtime-execution was read in 101 to 127 s, 62 of them Verus's own passes over the crate. The line GHOST-LOOK at the end of the check says what it took, and how long the check waited for it.
GHOST_S=150 GHOST_ALONE_S=60
# ghost_begin [CRATE..]: the planted faults that this request edits, and those that it can break (callers.py --ghost) in these crates, which this lane builds: Verus reads each with the fault planted and proves nothing
# (verus-mutants compile --ghost), all of a crate in one build; the crates below it are the ones that this lane has built (ghost_cargo.sh). The clippy lane's look (planted_faults) is by plain cargo, which leaves ghost code
# out: a fault whose proof block says a name that a request takes away passes it, and main's whole run says so hours later. This chooses them and starts ghost_work beside the lane; ghost_end waits for it and judges, and
# ghost_drop ends it without a word, for a red proof is the answer then.
ghost_begin() {
  local f c built=" $* " seen=" " left=0
  gf_rc=0 gf_note="" g_pid="" g_own=" $(ghost_own | paste -sd' ') " g_order=() g_cold=() g_all=0 g_log="$logs/verus-planted.log" g_said="$logs/verus-planted.answered"
  unset g_ids && declare -gA g_ids=()
  g_vm=$(sed -n 's/^VERUS_MUTANTS=//p' <<< "$setup_tools")
  [ -x "$g_vm" ] && [ -f "$here/ghost_cargo.sh" ] || return 0
  rm -f "$logs"/ghost-{proofs-over,stop,at-work,secs}
  if ! python3 "$here/callers.py" "$logs/metadata.json" "$ws" "$base" --ghost > "$logs/verus-planted.txt" 2> "$logs/verus-planted.err" < /dev/null; then
    gf_note=" (which others it can break is not known: $(tail -n 1 "$logs/verus-planted.err" | cut -c1-120))"
  fi
  while read -r f; do
    [ -n "$f" ] && [[ "$seen" != *" $f "* ]] || continue
    seen+="$f " c=${f#PF-} c=${c%.*}
    if [[ "$built" == *" $c "* ]]; then
      [ -n "${g_ids[$c]:-}" ] || g_order+=("$c")
      g_ids[$c]+=" --mutant $f"
    elif [[ "$g_own" == *" $f "* ]]; then g_cold+=(--mutant "$f")  # its crate may stand below nothing that this lane builds: it comes last
    else left=$((left + 1)); continue; fi
    g_all=$((g_all + 1))
  done < <(tr ' ' '\n' <<< "$g_own"; sed -n 's/^fault //p;s/^beside //p' "$logs/verus-planted.txt")
  [ "$left" -eq 0 ] || gf_note+=" ($left more in crates that this check does not build, main's)"
  if [ "$g_all" -eq 0 ]; then gf_note=${gf_note:+"; planted faults, ghost code: none asked$gf_note"}; return 0; fi
  echo "== verus: the planted faults that this change edits or can break, ghost code too, nothing proved, beside the proofs: $g_all$gf_note"
  : > "$g_said" && : > "$g_log"
  # Made anew for each look: cargo tells a build with a fault from a clean one by times alone.
  rm -rf -- "${CARGO_TARGET_DIR:?}/ghost"
  ghost_work > "$logs/ghost-work.out" 2>&1 < /dev/null &
  g_pid=$!
}
# ghost_own: the faults whose own file this request edits, a line each.
ghost_own() {
  local f
  while read -r f; do ! grep -qs '\.edit\]\]' "$ws/$f" || basename "$f" .toml; done < <(git -C "$ws" diff --name-only --no-renames --diff-filter=AM --relative "$base...HEAD" -- config/planted-faults)
}
# ghost_work: asks the crates one after another, each when what stands below it is whole: when its own proof has begun (the driver's wrapper makes a file of its words then), or, for one that is not built in this run, when the
# proofs are over. So nothing is read that the lane still writes, and no fault is asked against an older build.
ghost_work() {
  local c left at
  while [ ${#g_order[@]} -gt 0 ]; do
    left=()
    for c in "${g_order[@]}"; do
      if [ -e "$logs/ghost-proofs-over" ] || compgen -G "$logs/verus-results*/$c.*" > /dev/null; then ghost_ask ${g_ids[$c]}; else left+=("$c"); fi
    done
    [ ${#left[@]} -lt ${#g_order[@]} ] || sleep 0.5
    g_order=(${left[@]+"${left[@]}"})
  done
  [ ${#g_cold[@]} -gt 0 ] || return 0
  until [ -e "$logs/ghost-proofs-over" ]; do sleep 0.5; done
  ghost_ask "${g_cold[@]}"
}
# ghost_ask --mutant ID..: one run, on one processor and behind all else on the machine.
ghost_ask() {
  local r=0 to="$CARGO_TARGET_DIR/ghost" at
  [ ! -e "$logs/ghost-stop" ] || return 0
  mkdir -p "$to/bin" && ln -sfn "$here/ghost_cargo.sh" "$to/bin/cargo"
  at=$(ms_now) && echo "$at" > "$logs/ghost-at-work"
  set -m  # a process group of its own, so that ghost_stop ends all of it and nothing else
  # Its own clocks end it (GHOST_S behind the proofs, GHOST_ALONE_S), so a build in it has no other limit: 300 s, the tool's own, was under what coral-runtime-execution takes beside its proof on a full machine,
  # and 7 of the first 17 looks read no fault.
  env -u CARGO_MAKEFLAGS -u MAKEFLAGS CARGO_BUILD_JOBS=1 CARGO_TARGET_DIR="$to" GHOST_CARGO="$(command -v cargo)" GHOST_FROM="$CARGO_TARGET_DIR" GHOST_WS="$ws" GHOST_TO="$to" PATH="$to/bin:$(dirname "$g_vm"):$PATH" \
    nice -n 19 timeout -k 5 1800 "$g_vm" verus-mutants compile --ghost --build-seconds 1800 --manifest-path "$ws" --answered "$g_said.part" "$@" > "$g_log.part" 2>&1 &
  echo "$!" > "$logs/ghost.pid"
  set +m
  wait "$!" || r=$?
  cat "$g_log.part" >> "$g_log"
  [ ! -f "$g_said.part" ] || cat "$g_said.part" >> "$g_said"
  rm -f "$g_said.part" "$logs/ghost-at-work"
  echo "$(($(ms_now) - at)) $r" >> "$logs/ghost-secs"
}
# ghost_worked: its seconds of work so far.
ghost_worked() {
  local ms now
  ms=$(awk '{ s += $1 } END { print s + 0 }' "$logs/ghost-secs" 2> /dev/null) || ms=0
  now=$(cat "$logs/ghost-at-work" 2> /dev/null) || now=""
  [ -z "$now" ] || ms=$((ms + $(ms_now) - now))
  echo $((ms / 1000))
}
# ghost_stop: ends what is at work, with all that it has started (a signal to `timeout` alone left Verus running); what it has said so far stands.
ghost_stop() {
  : > "$logs/ghost-stop" && : > "$logs/ghost-proofs-over"
  [ ! -s "$logs/ghost.pid" ] || stop_lanes "$(cat "$logs/ghost.pid")"
  wait "$g_pid" 2> /dev/null
}
ghost_drop() {
  [ -n "${g_pid:-}" ] || return 0
  ghost_stop
  rm -rf -- "${CARGO_TARGET_DIR:?}/ghost"
  g_pid="" gf_note="; planted faults, ghost code: not judged, the proofs are red"
}
# alone: no other lane of this check runs.
alone() {
  local n
  [ -d "${lane_dir:-}" ] || return 0
  for n in "${LANES[@]}"; do [ "$n" = verus ] || [ -e "$lane_dir/$n.done" ] || return 1; done
}
# ghost_end [names]: the proofs are over, or, with `names`, there were none. Waits for the look and judges it. One that is broken is red by its name, with a compiler's error beside it; but one that the request does not edit,
# and whose errors are main's own (lost_names_of_main.py), is main's. What has no answer when the time is over, or for another reason than its text, is named NOT READ, neither red nor green: main's run asks it.
# Sets gf_rc and gf_note.
ghost_end() {
  local f at bad="" mains="" unread=() by=0 worked
  [ -n "${g_pid:-}" ] || return 0
  : > "$logs/ghost-proofs-over"
  at=$SECONDS
  while kill -0 "$g_pid" 2> /dev/null; do
    if [ "${1:-}" = names ] && alone; then [ "$by" -gt 0 ] || by=$SECONDS; fi
    if [ "$(ghost_worked)" -ge "$GHOST_S" ] || { [ "$by" -gt 0 ] && [ $((SECONDS - by)) -ge "$GHOST_ALONE_S" ]; }; then ghost_stop; break; fi
    sleep 0.5
  done
  wait "$g_pid" 2> /dev/null
  g_pid="" worked=$(ghost_worked)
  cat "$logs/ghost-work.out" "$g_log"
  echo "ghost-look: $worked s of work, $((SECONDS - at)) s of them or less behind the proofs; its build folder took $(du -sm "$CARGO_TARGET_DIR/ghost" 2> /dev/null | cut -f1) MB"
  rm -rf -- "${CARGO_TARGET_DIR:?}/ghost"
  # A broken one has the compiler's error in the line below its name; one without could not be asked (killed, no room on the disk), or Verus takes what the compiler has to refuse, and then its own text says that.
  while read -r f; do
    if [[ "$g_own" != *" $f "* ]]; then
      awk -v id="$f: " 'index($0, id) == 1 { on = 1; next } /^PF-[A-Za-z0-9_.-]+: / { on = 0 } on' "$g_log" > "$logs/verus-planted.one"
      # The clock can stop the run before it prints that: then the line below the name has the first error and its place.
      [ -s "$logs/verus-planted.one" ] || sed -nE "/^BROKEN +${f//./\\.}\$/{n;s/^ +(error.*) \\(([^()]+:[0-9]+:[0-9]+)\\)\$/\\1\\n  --> \\2/p}" "$g_log" > "$logs/verus-planted.one"
      if (cd "$ws" && python3 "$here/lost_names_of_main.py" "$logs/verus-planted.one" "$base") > /dev/null 2>&1; then mains+="$f " && continue; fi
    fi
    bad+="$f "
  done < <({ awk '/^BROKEN / { id = $2; next } id { if (/^ +error/) print id; id = "" }' "$g_log"; sed -n 's/^\(PF-[A-Za-z0-9_.-]*\): it compiles in .*/\1/p' "$g_log"; } | sort -u)
  mapfile -t unread < <(printf '%s\n' ${g_ids[@]+"${g_ids[@]}"} ${g_cold[@]+"${g_cold[@]}"} | tr ' ' '\n' | grep '^PF-' |
    grep -vxFf <(sort -u "$g_said" | grep -vxFf <(sed -n 's/^BROKEN  *//p' "$g_log"; echo .); tr ' ' '\n' <<< "$bad$mains" | sed '/^$/d'))
  [ -z "$mains" ] || gf_note+=" (MAIN'S OWN, broken there already: ${mains% })"
  echo "$worked $g_all ${#unread[@]} $((SECONDS - at))" > "$logs/ghost-look"
  if [ -n "$bad" ]; then
    gf_rc=1 gf_note="; planted faults, ghost code: FAILED in $worked s"
    echo "planted faults that Verus does not take: ${bad% }" | fail_lines verus
  elif [ ${#unread[@]} -gt 0 ]; then
    gf_note="; planted faults, ghost code: $((g_all - ${#unread[@]})) of $g_all compile, ${#unread[@]} NOT READ in $worked s, main asks them: $(printf '%s\n' "${unread[@]}" | name_list)$gf_note"
  else
    gf_note="; planted faults, ghost code: $g_all compile in $worked s$gf_note"
  fi
}

# names_types: true when the change gives things other names and does nothing else, which ci/names_only.py decides from the two trees alone, never a line of the request's text. Then the lane is this: the crates that it
# names are built under Verus with nothing proved (ci/types_focus.sh), so a name that is not there, in proof code too, is red. Their proofs are the next sweep's on main (coral-main-verus owes each crate whose text changed). Whatever else differs, by one
# token, is proved here as ever; the lane's log says which place that was. Such a build has no pass record, so a later check proves these crates anew.
names_types() {
  local top rc=0 at took names=()
  top=$(git -C "$ws" rev-parse --show-toplevel)
  [ -f "$top/ci/names_only.py" ] || return 1
  timeout 60 python3 "$top/ci/names_only.py" "$top" "$base" HEAD "$logs/metadata.json" > "$logs/names-only.txt" 2> "$logs/names-only.err" < /dev/null || rc=$?
  echo "== verus: names alone? $(head -n 1 "$logs/names-only.txt" | grep . || echo "no word (exit $rc)") ($(secs_since "$t") s)"
  [ "$rc" -eq 0 ] || return 1
  read -r -a names < <(sed -n 's/^crates\t//p' "$logs/names-only.txt")
  [ ${#names[@]} -gt 0 ] || return 1
  echo "== verus: only names change: ${#names[@]} crates under Verus with nothing proved: ${names[*]}"
  at=$(ms_now)
  (cd "$ws" && run_logged "$logs/verus.log" bash "$top/ci/types_focus.sh" "${names[@]}") || rc=$?
  took=$(secs_since "$at")
  [ "$rc" -eq 0 ] || sed -nE 's/^error: could not compile `([^`]+)`.*/does not compile under Verus: \1/p' "$logs/verus.log" | sort -u | fail_lines verus
  names_note=""
  if [ "$rc" -eq 0 ]; then names_gates "${names[@]}" || rc=1; fi
  if [ "$rc" -eq 0 ]; then
    ghost_begin "${names[@]}"
    ghost_end names
    rc=$gf_rc names_note+=$gf_note
  fi
  record verus "$rc" "$(secs_since "$t")" "only names change (ci/names_only.py): ${#names[@]} crates built under Verus in $took s ($(sed -n 's/^types_focus.sh: .*; \([0-9]* crates from the store, [0-9]* built\).*/\1/p' "$logs/verus.log")), NOT PROVED here, main's next sweep proves them: ${names[*]}$names_note"
}

step_verus() {
  t=$(ms_now)
  store="$CARGO_TARGET_DIR/bar-verus-pass"
  if ! gate verus; then
    :
  elif [ "$sel_rc" -ne 0 ]; then
    record verus 1 0 "not run: selection failed"
  elif names_types; then
    :
  else
    scope_plan
    if [ $((${#verus[@]} + ${#sc_one[@]} + ${#vplain[@]})) -eq 0 ] && [ ${#mscope[@]} -gt 0 ]; then
      verus_record 0 "no crate verified whole; module-scoped: ${mscope[*]}"
    elif [ $((${#verus[@]} + ${#sc_one[@]} + ${#vplain[@]})) -eq 0 ]; then
      ghost_begin
      ghost_end names
      if [ ${#test_only[@]} -gt 0 ]; then
        verus_record "$gf_rc" "no library edit in a verified crate (tests, benches or examples only: ${test_only[*]})$gf_note"
      else
        verus_record "$gf_rc" "${repair_note:-no verified crate selected}$gf_note"
      fi
    else
      ghost_begin ${verus[@]+"${verus[@]}"} ${sc_one[@]+"${sc_one[@]}"}
      focus_run
      scope_collect 0
      if scope_retry; then
        # A module Verus refused (no Verus items of its own) stops that crate's build and its dependents': one more
        # focus run, the refused crate with the modules Verus listed under it; crates that passed are fresh now (cache
        # hits on this run's pass records), the scoped ones keep this run's evidence.
        echo "== verus: second focus run: ${sc_one[*]-no module-scoped crate} (a module Verus refused, verified as its" \
          "submodules, or a root with no Verus items, verified without it)"
        local again1=${sc_one[*]}
        focus_run .2
        scope_collect 1
        note="$note; second focus run for ${again1:-the crates verified whole} (a refused module verified as its"
        note+=" submodules, or a root with no Verus items verified without it)"
      fi
      [ "$sc_fail" -eq 0 ] || v_rc=1
      [ "$v_rc" -eq 0 ] || api_warm_stop
      [ "$v_rc" -ne 0 ] || api_check
      [ "$api_rc" -eq 0 ] || v_rc=1
      note="$note$api_note"
      [ "$v_rc" -ne 0 ] || impls_check
      [ "$im_rc" -eq 0 ] || v_rc=1
      note="$note$im_note"
      if [ "$v_rc" -eq 0 ]; then
        rlimit_check
        [ "$rl_rc" -eq 0 ] || v_rc=1
        note="$note$rl_note"
      fi
      [ "$v_rc" -ne 0 ] || proofs_keep
      if [ "$v_rc" -eq 0 ]; then
        ghost_end
        v_rc=$gf_rc note+=$gf_note
      else
        ghost_drop
        note+=$gf_note
      fi
      verus_record "$v_rc" "$note"
    fi
  fi
}

DOC_LINKS_S=60
# The most that the compile of the callers of what the request changes for others may take, in the clippy step; what it cuts is main's. 25 s in the middle of 39 landings on a warm folder, 60 at nine of ten.
CALLERS_S=180
# So long the planted faults that a change does not edit but can break may be compiled (step_clippy): those that say what it changes, then those in files that it edits, all in one run, whose crates are built
# side by side first (verus-mutants 0.20.4; before, one crate behind the other, the clock left five to main and one of them did not compile).
PLANTED_S=120
# And those whose own text the change edits, before them and apart from them, the crate with the fewest first. What has no answer by then, of these and of the others, is asked once more, those alone, for PLANTED_AGAIN_S. What has none then
# either is said by its name (NOT ANSWERED) and is no red, for a slow machine would refuse a good request: the message of its landing names them, and main's run asks these first (lint.sh mutate_first).
PLANTED_OWN_S=300 PLANTED_AGAIN_S=150
# planted_faults: the planted faults whose text this change edits, each planted in its crate and compiled with plain cargo, by the rules of lint.sh's gate `mutate`. One that does not compile proves
# nothing when Verus refuses it, and no other step of a check reads that text as code: a rename can write a call there that no type has, and main is red. Sets fault_rc, fault_note, fault_bad.
planted_faults() {
  local own=() named=() beside=() open=() unsaid=() t0 vm f what="it edits" asked rc n="" more=""
  fault_rc=0 fault_note="" fault_bad=""
  vm=$(sed -n 's/^VERUS_MUTANTS=//p' <<< "$setup_tools")
  while read -r f; do
    ! grep -qs '\.edit\]\]' "$ws/$f" || own+=("$(basename "$f" .toml)")  # one that stands in the source is compiled by main's run alone
  done < <(git -C "$ws" diff --name-only --no-renames --diff-filter=AM --relative "$base...HEAD" -- config/planted-faults)
  # And those that say a name or a field that the request takes away or changes the form of, and those that are planted in a file that it edits (callers.py): it edits no word of them, and they may compile no more.
  while read -r f; do
    [[ " ${own[*]-} ${named[*]-} " == *" $f "* ]] || named+=("$f")
  done < <(sed -n 's/^fault //p' "$logs/callers.txt" 2> /dev/null)
  while read -r f; do
    [[ " ${own[*]-} ${named[*]-} " == *" $f "* ]] || beside+=("$f")
  done < <(sed -n 's/^beside //p' "$logs/callers.txt" 2> /dev/null)
  asked=$((${#own[@]} + ${#named[@]} + ${#beside[@]}))
  [ -x "$vm" ] && [ "$asked" -gt 0 ] || return 0
  t0=$(ms_now)
  [ ${#named[@]} -eq 0 ] || what="it edits, or that say what it changes (${#named[@]})"
  echo "== clippy: the planted faults whose text this change edits, or that say what it changes (${#named[@]}), compile: $((${#own[@]} + ${#named[@]})); then ${#beside[@]} in files that it edits"
  : > "$logs/clippy-planted.log"
  # ask_faults LOG SECONDS ID..: compiles these; `unsaid`: those that had no answer when the clock stopped the run.
  ask_faults() {
    local log=$1 most=$2 faults=() id said="$logs/planted-answered.txt"
    shift 2
    for id in "$@"; do faults+=(--mutant "$id"); done
    : > "$said"
    unsaid=() rc=0
    run_logged "$log" env CARGO_TARGET_DIR="$CARGO_TARGET_DIR/clippy" PATH="$(dirname "$vm"):$PATH" timeout -k 5 "$most" \
      "$vm" verus-mutants compile --manifest-path "$ws" --answered "$said" "${faults[@]}" || rc=$?
    cat "$log" >> "$logs/clippy-planted.log"
    if [ "$rc" -ne 124 ] && [ "$rc" -ne 137 ]; then [ "$rc" -eq 0 ] || fault_rc=$rc; return 0; fi
    mapfile -t unsaid < <(printf '%s\n' "$@" | grep -vxFf "$said")
  }
  # ask_twice WHAT LOG SECONDS ID..: those without an answer once more, these alone: what the first run has built is there. `open` gets those that have none then either.
  ask_twice() {
    local which=$1 log=$2 most=$3
    shift 3
    ask_faults "$log" "$most" "$@"
    if [ ${#unsaid[@]} -gt 0 ]; then
      echo "== clippy: ${#unsaid[@]} planted faults that $which have no answer after $most s: once more, these alone"
      ask_faults "$log" "$PLANTED_AGAIN_S" "${unsaid[@]}"
    fi
    open+=("${unsaid[@]}")
  }
  # The request's own by themselves: 38 of them stood in one build with 68 others, which failed together, and the clock left all 106 to main, two broken ones that the request had edited among them.
  if [ ${#own[@]} -gt 0 ]; then
    mapfile -t own < <(printf '%s\n' "${own[@]}" | awk '{ c = $0; sub(/\.mut-.*/, "", c); all[NR] = $0; of[NR] = c; n[c]++ } END { for (i = 1; i <= NR; i++) print n[of[i]], of[i], all[i] }' | sort -k1,1n -k2,2 -s | cut -d' ' -f3)
    ask_twice "the request edits" "$logs/clippy-planted-own.log" "$PLANTED_OWN_S" "${own[@]}"
  fi
  if [ $((${#named[@]} + ${#beside[@]})) -gt 0 ]; then
    ask_twice "the request can break" "$logs/clippy-planted-others.log" "$PLANTED_S" "${named[@]}" "${beside[@]}"
  fi
  fault_bad=$(sed -n 's/^BROKEN  *//p' "$logs/clippy-planted.log" | sort -u | paste -sd' ')
  [ -z "$fault_bad" ] || fault_rc=1  # also where the clock stopped the rest: 124 reads as a cut, and nobody looks for the name
  if [ ${#open[@]} -gt 0 ]; then
    echo "PLANTED FAULTS NOT ANSWERED, ${#open[@]} of $asked that the request edits or can break, main asks them first: ${open[*]}" > "$logs/planted-unsaid.txt"
    more=" (${#open[@]} NOT ANSWERED, main asks them first: $(printf '%s\n' "${open[@]}" | name_list))"
  fi
  if [ "$fault_rc" -ne 0 ]; then
    fault_note="; planted faults $what: FAILED in $(secs_since "$t0") s" fault_bad="planted faults that do not compile: ${fault_bad:-none named, see $logs/clippy-planted.log}"
  else
    [ ${#beside[@]} -eq 0 ] || n=" with ${#beside[@]} in files that it edits"
    fault_note="; planted faults $what: $((asked - ${#open[@]})) compile$n in $(secs_since "$t0") s"
  fi
  fault_note+=$more
}

# So long the manual faults that a change can break may take, once they have begun.
MANUAL_S=90
# manual_begin: the manual faults ([[manual_mutant]] of .verus-mutants.toml) that this change edits or can break (callers.py --manual), each planted and given to its test as lint.sh's gate `manual` does it for main.
# Their text is no planted fault's and no crate's, so nothing else before main reads it: a field that went left two of them that did not compile. They are asked beside this lane, from the moment when the test lane is over:
# their copy of the sources builds in that lane's folder, where what comes from crates.io is there already (all of it anew took 122 s). The copy stays, so the next check there builds what changed. manual_end judges.
manual_begin() {
  local f vm
  m_ids=() m_pid="" m_note="" m_log="$logs/manual.log"
  local args=() at="$CARGO_TARGET_DIR/manual/worker-0"
  vm=$(sed -n 's/^VERUS_MUTANTS=//p' <<< "$setup_tools")
  [ "$own_only" = 1 ] && [ -x "$vm" ] && [ -f "$here/callers.py" ] || return 0
  if ! timeout 30 python3 "$here/callers.py" "$logs/metadata.json" "$ws" "$base" --manual > "$logs/manual.txt" 2> "$logs/manual.err"; then
    m_note="; manual faults: which it can break is not known after 30 s, or for an error (see $logs/manual.err): left to coral-main-quick"
    return 0
  fi
  mapfile -t m_ids < <(sed -n 's/^manual //p' "$logs/manual.txt")
  [ ${#m_ids[@]} -gt 0 ] || return 0
  for f in "${m_ids[@]}"; do args+=(--mutant "$f"); done
  mkdir -p "$at"
  [ -L "$at/target" ] || { rm -rf -- "$at/target"; ln -s ../.. "$at/target"; }
  rm -f "$logs/manual-go" "$logs/manual-secs"
  (
    until [ -e "$logs/manual-go" ] || [ -e "${lane_dir:-/nowhere}/test.done" ]; do sleep 0.5; done
    t0=$(ms_now) rc=0
    env CARGO_INCREMENTAL=1 PATH="$(dirname "$vm"):$PATH" timeout -k 5 "$MANUAL_S" \
      "$vm" verus-mutants run --manual-only --manifest-path "$ws" --worker-root "$CARGO_TARGET_DIR/manual" "${args[@]}" > "$m_log" 2>&1 || rc=$?
    secs_since "$t0" > "$logs/manual-secs"
    exit "$rc"
  ) < /dev/null &
  m_pid=$!
}
# manual_end: waits for them and adds to fault_rc, fault_note and fault_bad. A red that is main's own by the compiler's words (lost_names_of_main.py) is said and is no red; what the clock cuts is main's.
manual_end() {
  local f rc=0 at=$SECONDS why says="; manual faults it edits or can break" red=()
  fault_note+=$m_note
  [ -n "$m_pid" ] || return 0
  : > "$logs/manual-go"
  wait "$m_pid" || rc=$?
  m_pid=""
  echo "== clippy: the manual faults that this change edits or can break, each given to its test: ${#m_ids[@]}"
  cat "$m_log"
  if [ "$rc" -eq 0 ]; then
    fault_note+="$says: ${#m_ids[@]} caught by their tests"
  elif [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    fault_note+="$says: CUT AT THEIR LIMIT of $MANUAL_S s, left to coral-main-quick: $(printf '%s\n' "${m_ids[@]}" | name_list)"
  else
    # The sections of what failed name each by its id in brackets; the compiler's own words are in a log for each.
    mapfile -t red < <(grep -oE '\[M-[A-Za-z0-9_-]+\]' "$m_log" | tr -d '[]' | sort -u)
    for f in ${red[@]+"${red[@]}"}; do cat "$ws/target/verus-mutants/logs/$f.log"; done > "$logs/manual-red.log" 2> /dev/null
    if [ ${#red[@]} -gt 0 ] && (cd "$ws" && python3 "$here/lost_names_of_main.py" "$logs/manual-red.log" "$base") > /dev/null 2>&1; then
      fault_note+="$says: MAIN'S OWN, broken there already: ${red[*]}"
    else
      fault_rc=1 fault_note+="$says: FAILED"
      why=$(grep -m1 -E '^error(\[E[0-9]+\])?: ' "$logs/manual-red.log" || grep -m1 '^Error: ' "$m_log")
      fault_bad+="${fault_bad:+$'\n'}manual faults that do not compile, or that no test catches: ${red[*]:-none named, see $m_log} ($why)"
    fi
  fi
  fault_note+=" in $(cat "$logs/manual-secs" 2> /dev/null) s, $((SECONDS - at)) s of them behind the rest of the lane"
}

# --- clippy lane: the edited crates, -D warnings, in their own target directory (CARGO_TARGET_DIR/clippy: clippy's
# check-mode output shares nothing with the test lane's build, and a shared directory made each wait on the other's
# build lock). Workspace clippy and the rest of the workspace's lints run after merge (coral-main-quick, hourly
# rust-clippy).
step_clippy() {
  t=$(ms_now)
  if [ "$reverts" = 1 ] || [ "$repairs" = 1 ]; then  # the crates of the whole change, and those that name one of them
    local -a packages=()
    mapfile -t packages < <(git -C "$ws" diff --name-only --no-renames "$base...HEAD" | python3 -c '
import json, os, sys
pk = [p for p in json.load(open(sys.argv[1]))["packages"] if p.get("source") is None]
top = os.path.realpath(sys.argv[2])
at = {os.path.relpath(os.path.dirname(os.path.realpath(p["manifest_path"])), top): p["name"] for p in pk}
hit = {at[max(ds, key=len)] for f in sys.stdin.read().split("\n") if (ds := [d for d in at if f.startswith(d + "/")])}
print("\n".join(sorted(p["name"] for p in pk if p["name"] in hit or hit & {d["name"] for d in p.get("dependencies", [])})))
' "$logs/metadata.json" "$(git -C "$ws" rev-parse --show-toplevel)" 2>> "$logs/clippy-features.err" | sed '/^$/d')
  fi
  if ! gate clippy; then
    :
  elif [ "$sel_rc" -ne 0 ]; then
    record clippy 1 0 "not run: selection failed"
  elif [ ${#packages[@]} -eq 0 ]; then
    echo "== clippy: skipped, the diff edits no crate"
    manual_begin
    planted_faults
    manual_end
    [ -z "$fault_bad" ] || echo "$fault_bad" | fail_lines clippy
    record clippy "$fault_rc" "$(secs_since "$t")" "skipped: no crate edited$fault_note"
  else
    # What a macro crate writes is compiled in the crates that use it, and its own clippy says nothing of that: it can be green alone and give errors in a user. So the crates that name an edited one among
    # their dependencies are asked beside it, in the same cargo run.
    cargs=() users=() macro_users=()
    mapfile -t macro_users < <(python3 -c '
import json, sys
pk, edited = json.load(open(sys.argv[1]))["packages"], set(sys.argv[2:])
macros = {p["name"] for p in pk if p["name"] in edited and any("proc-macro" in t.get("kind", []) for t in p.get("targets", []))}
print("\n".join(sorted(p["name"] for p in pk if p["name"] not in edited and p.get("source") is None and macros & {d["name"] for d in p.get("dependencies", [])})))
' "$logs/metadata.json" "${packages[@]}" 2>> "$logs/clippy-features.err")
    for c in ${macro_users[@]+"${macro_users[@]}"}; do [ -z "$c" ] || users+=("$c"); done
    for c in "${packages[@]}" ${users[@]+"${users[@]}"}; do cargs+=(-p "$c"); done
    # Each asked crate's dev-only features on (strata.toml dev_only_features, e.g. coral-spec-falsify-fixture/
    # test-support), in the same invocation: main's workspace clippy turns them on by feature unification (another
    # member's [dev-dependencies] requests them), while `-p C` alone builds C with its defaults, and a crate whose code
    # is all behind such a feature (`#![cfg(feature = "test-support")]`) then compiles empty: clippy 0 0 and nothing
    # linted. A crate whose
    # library root is still cfg'd off by a feature none of those sets turns on fails closed, naming the feature.
    fargs=() fnote="" empty=""
    if [ -f "$ws/strata.toml" ]; then
      fout=$(python3 -c '
import json, re, sys, tomllib
edited = sys.argv[3:]
dev = tomllib.load(open(sys.argv[1] + "/strata.toml", "rb")).get("dev_only_features", [])
pk = {p["name"]: p for p in json.load(open(sys.argv[2]))["packages"]}
for c in edited:
    p = pk.get(c)
    if p is None:
        continue
    add = [f.split("/", 1)[1] for f in dev if f.startswith(c + "/")]
    for f in add:
        print(f"F {c}/{f}")
    feats = p.get("features") or {}
    on, todo = set(), list(feats.get("default", [])) + add
    while todo:
        f = todo.pop()
        if f in on or "/" in f or f.startswith("dep:"):
            continue
        on.add(f)
        todo += feats.get(f, [])
    lib = next((t["src_path"] for t in p.get("targets", []) if "lib" in t.get("kind", [])), None)
    if lib:
        try:
            head = open(lib, encoding="utf-8").read()
        except OSError:
            continue
        for m in re.finditer(r"^\s*#!\[cfg\(\s*feature\s*=\s*\"([^\"]+)\"\s*\)\]", head, re.M):
            if m.group(1) not in on:
                print(f"E {c} {m.group(1)}")
' "$ws" "$logs/metadata.json" "${packages[@]}" ${users[@]+"${users[@]}"} 2>> "$logs/clippy-features.err") || fout=""
      while read -r kind a b; do
        case "$kind" in
          F) fargs+=(--features "$a") fnote+="${fnote:+ }$a" ;;
          E) empty+="${empty:+; }$a (its library is #![cfg(feature = \"$b\")], on in no feature set the bar builds)" ;;
        esac
      done <<< "$fout"
    fi
    echo "== clippy: the edited crates: ${packages[*]}${users[*]:+; and what uses the macros of an edited one: ${users[*]}}${fnote:+ (dev-only features on: $fnote)}"
    manual_begin
    s=0
    run_logged "$logs/clippy.log" env CARGO_TARGET_DIR="$CARGO_TARGET_DIR/clippy" cargo clippy \
      --manifest-path "$ws/Cargo.toml" "${cargs[@]}" ${fargs[@]+"${fargs[@]}"} --all-targets --keep-going -- -D warnings || s=$?
    # The documents, in the same warm target directory: a link that names nothing is refused on main.
    # What is not done in its time is main's, as for the crates that are not asked; what it has refused by then counts.
    # First behind clippy's own run, which builds what it reads: it takes some seconds, and at the end of this lane its red stood behind minutes of callers, programs of runs by hand and planted faults.
    local docs=() dt0 ds=0 docnote="" dargs=() dbad=""
    if [ ! -f "$here/publish.py" ]; then : > "$logs/doc-edited"  # a tree without the tool that documents
    elif ! python3 "$here/affected.py" --workspace "$ws" --base "$base" --metadata "$logs/metadata.json" ${only_files[@]+"${only_files[@]}"} --doc-edited "${packages[@]/#/--doc-seed=}" > "$logs/doc-edited" 2> "$logs/doc-edited.err"; then
      docnote="; rustdoc: affected.py --doc-edited gave no answer (see $logs/doc-edited.err)"
      [ "$s" -ne 0 ] || s=1
      dbad="affected.py --doc-edited gave no answer"
    fi
    read -r -a docs < <(sed -n 's/^doc_packages=//p' "$logs/doc-edited")
    if [ ${#docs[@]} -gt 0 ]; then
      for c in "${docs[@]}"; do dargs+=(--doc-package "$c"); done
      echo "== clippy: rustdoc of the crates in which the edit can break a link: ${docs[*]}"
      dt0=$(ms_now)
      # With the wrapper and the arguments that `cargo clippy` gave cargo above: cargo keeps by them what it built of our crates. Without them it finds only what an earlier rustdoc has left, and checks anew each crate that main has moved since.
      local as_clippy=() driver
      driver=$(cd "$ws" && rustup which clippy-driver 2> /dev/null) && [ -x "$driver" ] && as_clippy=(RUSTC_WORKSPACE_WRAPPER="$driver" CLIPPY_ARGS="-D__CLIPPY_HACKERY__warnings__CLIPPY_HACKERY__")
      run_logged "$logs/rustdoc.log" env ${as_clippy[@]+"${as_clippy[@]}"} CARGO_TARGET_DIR="$CARGO_TARGET_DIR/clippy" timeout -k 5 "$DOC_LINKS_S" python3 "$here/publish.py" --workspace "$ws" --no-metadata "${dargs[@]}" || ds=$?
      dbad=$(sed -nE 's/^error: could not document (`[^`]+`).*/rustdoc of \1/p' "$logs/rustdoc.log" | sort -u)
      docnote="; rustdoc of ${docs[*]}: exit $ds in $(secs_since "$dt0") s"
      if { [ "$ds" -eq 124 ] || [ "$ds" -eq 137 ]; } && [ -z "$dbad" ]; then  # 137: it did not end at its limit and was killed 5 s later
        docnote="; rustdoc of ${docs[*]}: left to coral-main-quick, not done after $DOC_LINKS_S s"
      elif [ "$ds" -ne 0 ]; then
        [ "$s" -ne 0 ] || s=$ds
        docnote+=" (FAILED, see $logs/rustdoc.log)"
        dbad=${dbad:-rustdoc of the edited crates}
        # said at once (reds_now), each with its place
        awk '/^error: could not document/ { next } /^error/ { if (e) print e; sub(/^error[^:]*: /, ""); e = $0; next } e && /^ *--> / { sub(/^ *--> /, ""); print e " (" $0 ")"; e = "" } END { if (e) print e }' "$logs/rustdoc.log" |
          head -n 8 | paste -sd ';' > "$logs/docs-now.tmp"
        [ -s "$logs/docs-now.tmp" ] || echo "$dbad" > "$logs/docs-now.tmp"
        mv "$logs/docs-now.tmp" "$logs/docs-now.txt"
      fi
    fi
    # The programs that only a run by hand on a card starts: those that take an edited file in are compiled, on the fake and as a card gets them, and nothing of them runs. No other step compiles what their
    # cfgs hide, so an edit of their files, or of one that they share with the tests, could land without having been compiled once. Here, for all but some 30 crates are those that this folder holds.
    # Before them the crates that say a public name whose form the request changes, and that it does not edit (callers.py): else main is the first to compile a caller. Nothing when nothing public changes.
    local cs=0 ct0 cnote="" cbad="" callers=() pretend_calls=0 mains
    if [ "$own_only" = 1 ] && [ -f "$here/callers.py" ]; then
      ct0=$(ms_now)
      if python3 "$here/callers.py" "$logs/metadata.json" "$ws" "$base" > "$logs/callers.txt" 2> "$logs/callers.err"; then
        mapfile -t callers < <(sed -n 's/^crate /-p\n/p' "$logs/callers.txt")
        ! grep -qx pretend "$logs/callers.txt" || pretend_calls=1
      else
        cnote="; callers: which crates say what changes is not known (see $logs/callers.err): left to main"
      fi
      if [ ${#callers[@]} -gt 0 ]; then
        echo "== clippy: do the callers of what the request changes for others compile: $(sed -n 's/^names //p' "$logs/callers.txt" | cut -c1-300)"
        run_logged "$logs/callers.log" env CARGO_TARGET_DIR="$CARGO_TARGET_DIR/clippy" timeout -k 5 "$CALLERS_S" cargo clippy --manifest-path "$ws/Cargo.toml" "${callers[@]}" --tests --keep-going -- -D warnings || cs=$?
        cnote="; callers: $((${#callers[@]} / 2)) crates"
        # Only an error of the compiler counts: these crates are not the request's, and neither is what clippy finds in them.
        if grep -qE '^error\[E[0-9]+\]' "$logs/callers.log"; then
          if mains=$(cd "$ws" && python3 "$here/lost_names_of_main.py" "$logs/callers.log" "$base"); then
            cnote+=" MAIN'S OWN: $(paste -sd, <<< "$mains" | cut -c1-300), which this request neither says nor edits"
          else
            cnote+=" FAILED"
            cbad="callers: $(grep -m1 -E '^error\[E[0-9]+\]' "$logs/callers.log")$(awk '/^error\[E/ { e = 1 } e && /^ *--> / { sub(/^ *--> /, ""); print " (" $0 ")"; exit }' "$logs/callers.log")"
            [ "$s" -ne 0 ] || s=1
          fi
        elif [ "$cs" -eq 124 ] || [ "$cs" -eq 137 ]; then
          cnote+=" CUT AT THEIR LIMIT of $CALLERS_S s, left to coral-main-tests"
        elif [ "$cs" -ne 0 ]; then
          cnote+=" NOT COMPILED to the end, exit $cs without an error of the compiler (a finding of clippy in a crate that is not the request's?), left to coral-main-tests; see $logs/callers.log"
        else
          cnote+=" compile"
        fi
        cnote+=" in $(secs_since "$ct0") s"
      fi
    fi
    local hand="$ws/tests/fake-driver/run.sh" hs=0 ht0 hnote="" hbad="" edits=()
    mapfile -t edits < <(sed '/^$/d' "$logs/changed.txt")
    if [ -f "$hand" ] && [ ${#edits[@]} -gt 0 ]; then
      ht0=$(ms_now)
      run_logged "$logs/clippy-by-hand.log" env FAKE_DRIVER_CALLERS="$pretend_calls" FAKE_DRIVER_HAND_DIR="$CARGO_TARGET_DIR/clippy" bash "$hand" --by-hand --edited "${edits[@]}" || hs=$?
      case $hs in
        0) hnote=$(sed -n 's/^fake-driver: ok: .* hide compiles in /; programs of runs by hand: compile, /p' "$logs/clippy-by-hand.log") ;;
        3)  # a limit stopped it, and it had no error by then
          hnote="; programs of runs by hand: CUT AT THEIR LIMIT$(sed -n 's/^fake-driver: NOT COMPILED: /, NOT COMPILED: /p' "$logs/clippy-by-hand.log")" hs=0
          if [ "$own_only" = 1 ]; then hnote+=", left to coral-main-fake-driver"; else hs=1 hbad="programs of runs by hand: stopped at their limit"; fi ;;
        *) if mains=$(cd "$ws" && python3 "$here/lost_names_of_main.py" "$logs/clippy-by-hand.log" "$base"); then  # else each request that has them compiled is red for what main lost
            hs=0 hnote="; programs of runs by hand: MAIN'S OWN: $(paste -sd, <<< "$mains" | cut -c1-300), which this request neither says nor edits"
          else
            hnote="; programs of runs by hand: FAILED"
            hbad="programs of runs by hand: $(grep -m1 -E '^(error|fake-driver: FAILED)' "$logs/clippy-by-hand.log" || echo "exit $hs, see $logs/clippy-by-hand.log")$(
              awk '/^error/ { e = 1 } e && /^ *--> / { sub(/^ *--> /, ""); print " (" $0 ")"; exit }' "$logs/clippy-by-hand.log")"
          fi ;;
      esac
      [ -z "$hnote" ] || hnote+=" in $(secs_since "$ht0") s"
      [ "$hs" -eq 0 ] || [ "$s" -ne 0 ] || s=$hs
    fi
    planted_faults
    manual_end
    [ "$fault_rc" -eq 0 ] || [ "$s" -ne 0 ] || s=$fault_rc
    # The release-claim build (the release configuration; clippy's default features never compile its cfg'd code):
    # the edited crates that declare a `release-claim` feature plus the dependents whose release-claim forwards to one
    # of them (coral/tools/feature_check.py's rule, the set coral-main-tests' features job builds for it), in one more
    # clippy run in the same warm target directory, without default features (release-claim refuses to build beside
    # some, feature_check.py ALONE), all targets, -D warnings. Clippy, not `cargo check` with RUSTFLAGS=-D warnings:
    # those flags change every unit's fingerprint and would rebuild the dependencies cold. A diff whose crates have no
    # such feature runs nothing. Without this, a crate that does not compile under release-claim, or dead code there,
    # passes a green bar.
    rcnote=""
    local rcset=() rcargs=() rcfeat=""
    mapfile -t rcset < <(python3 - "$here/feature_check.py" "$logs/metadata.json" "${packages[@]}" <<'PY' 2>> "$logs/clippy-rc.err"
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("feature_check", sys.argv[1])
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)
pk = json.load(open(sys.argv[2]))["packages"]
edited = sys.argv[3:]
todo = [(p["name"], f) for p in pk if p["name"] in edited for f in fc.checked_features(p.get("features", {}))]
todo += fc.forwarded(pk, edited)
print("\n".join(dict.fromkeys(c for c, f in todo if f == "release-claim")))
PY
)
    for c in ${rcset[@]+"${rcset[@]}"}; do [ -z "$c" ] || { rcargs+=(-p "$c"); rcfeat+="${rcfeat:+,}$c/release-claim"; }; done
    if [ ${#rcargs[@]} -gt 0 ]; then
      local rt0 rs=0
      rt0=$(ms_now)
      echo "== clippy: release-claim build: ${rcargs[*]}"
      run_logged "$logs/clippy-release-claim.log" env CARGO_TARGET_DIR="$CARGO_TARGET_DIR/clippy" cargo clippy \
        --manifest-path "$ws/Cargo.toml" "${rcargs[@]}" --no-default-features --features "$rcfeat" --all-targets --keep-going \
        -- -D warnings || rs=$?
      rcnote="; release-claim build of $((${#rcargs[@]} / 2)) crates (${rcfeat//\/release-claim/}): exit $rs in $(secs_since "$rt0") s"
      [ "$rs" -eq 0 ] || { [ "$s" -ne 0 ] || s=$rs; rcnote+=" (FAILED, see $logs/clippy-release-claim.log)"; }
    fi
    if [ -n "$empty" ]; then
      echo "== clippy: compiles empty, nothing linted: $empty" | tee -a "$logs/clippy.log"
      [ "$s" -ne 0 ] || s=1
    fi
    [ "$s" -eq 0 ] || {
      cat "$logs"/clippy*.log 2> /dev/null | sed -nE 's/^error: could not compile (`[^`]+`( \([^)]*\))?).*/\1/p' | sort -u
      [ -z "$empty" ] || echo "compiles empty: $empty"
      [ -z "$dbad" ] || echo "$dbad"
      [ -z "$hbad" ] || echo "$hbad"
      [ -z "$cbad" ] || echo "$cbad"
      [ -z "$fault_bad" ] || echo "$fault_bad"
    } | fail_lines clippy
    record clippy "$s" "$(secs_since "$t")" "${#packages[@]} edited crates${users[*]:+ and ${#users[@]} that use the macros of one}, -D warnings${fnote:+, features $fnote}${cnote}${hnote}${fault_note}${rcnote}${docnote}${empty:+; EMPTY: $empty}"
  fi
}

# --- test lane: the edited crates' own tests, each test binary capped at test_cap seconds (see "Test lane" in the
# header). The cap is 30 s; BAR_TEST_CAP_S can only lower it.
test_cap=30
[[ "${BAR_TEST_CAP_S:-}" =~ ^[1-9][0-9]*$ ]] && [ "$BAR_TEST_CAP_S" -lt "$test_cap" ] && test_cap=$BAR_TEST_CAP_S
# The most a new test the cap left may take alone (header, "Test lane, the 30 s cap").
NEW_TEST_S=60
[[ "${BAR_NEW_TEST_S:-}" =~ ^[1-9][0-9]*$ ]] && [ "$BAR_NEW_TEST_S" -lt "$NEW_TEST_S" ] && NEW_TEST_S=$BAR_NEW_TEST_S
# The most the edited tests that the cap left may take together, a program (header, "Test lane, the 30 s cap").
OWN_TEST_S=120
CALLED_MOST=6  # so many tests that run an edited helper (own_tests with `*`), each function of its file on the way to the edit by one of them, and more
CALLED_ROOM_S=120  # while the recorded seconds of all fit in here; one without a row in main's costs counts CALLED_LEAST_S, the most that it took. (Six that took no time once had every place, and the one of 22 s that asks the edited list was main's)
CALLED_LEAST_S=10
# All rows of test programs together: a program whose limit is the cap, so that what it does not end is main's anyway, begins no later than this after the first one began; BAR_TEST_RUN_S can only lower it. Gate tests, new and
# edited ones and those that run an edited helper have limits of their own, and an answer to give: they begin whenever their turn comes. (Five rows stood one behind the other, each with its own cap: up to 437 s.)
TEST_RUN_S=180
SHARED_GATES=${BAR_SHARED_GATES-coral-test-plans/served}  # CRATE/PROGRAM whose gate tests run together: each builds the plans of its targets first, most of its time, and in one process every target's once
# keep_memory EXE: into `keep`, the environment by which a program of SHARED_GATES keeps what it gives back and asks for 64 MB at a time (glibc's allocator). It gives back and asks again for gigabytes, a fault a page: its gate tests
# together took 60, 72 and 97 s, and 51, 54 and 59 so, the kernel's part 18 to 23 s in place of 39 to 94, for 5 % more memory. No other program: three that were tried gained nothing.
keep_memory() {
  local e=${1##*/}
  keep=()
  [[ " $SHARED_GATES " != *"/${e%-*} "* ]] || keep=(MALLOC_TOP_PAD_=67108864 MALLOC_TRIM_THRESHOLD_=536870912)
}
BESIDE_TEST_S=1200  # of a run that goes on beside the proofs and clippy (others_work): they end it long before
[[ "${BAR_TEST_RUN_S:-}" =~ ^[0-9]+$ ]] && [ "$BAR_TEST_RUN_S" -lt "$TEST_RUN_S" ] && TEST_RUN_S=$BAR_TEST_RUN_S
# The tests of what is edited (header): each may take MODULE_TEST_S, and none begins later than MODULE_RUN_S after the first of them. BAR_MODULE_TEST_S can only lower both.
MODULE_TEST_S=60
MODULE_RUN_S=60
[[ "${BAR_MODULE_TEST_S:-}" =~ ^[0-9]+$ ]] && [ "$BAR_MODULE_TEST_S" -lt "$MODULE_TEST_S" ] && MODULE_TEST_S=$BAR_MODULE_TEST_S MODULE_RUN_S=$BAR_MODULE_TEST_S
[[ "${BAR_OWN_TEST_S:-}" =~ ^[1-9][0-9]*$ ]] && [ "$BAR_OWN_TEST_S" -lt "$OWN_TEST_S" ] && OWN_TEST_S=$BAR_OWN_TEST_S
# The most a test may take that is red on main and that a red-fix is to cure (header, "what a red-fix cures"): whole, for 30 s say nothing of a test of 139.
RED_TEST_S=600
[[ "${BAR_RED_TEST_S:-}" =~ ^[1-9][0-9]*$ ]] && [ "$BAR_RED_TEST_S" -lt "$RED_TEST_S" ] && RED_TEST_S=$BAR_RED_TEST_S
# The capture runner: cargo test runs each test binary through it (CARGO_TARGET_<HOST>_RUNNER); it records the command
# line, directory and environment cargo gave the binary and exits 0, so cargo builds and lists, and bar.sh runs.
write_test_runner() {
  cat > "$logs/test-runner" <<'RUNNER'
#!/bin/bash
d=$(mktemp -d "$BAR_TEST_CAPTURE/run.XXXXXXXX") || exit 1
pwd > "$d/cwd"
env -0 -u "${BAR_TEST_RUNNER_VAR:-_}" -u BAR_TEST_CAPTURE -u BAR_TEST_RUNNER_VAR > "$d/env"
printf '%s\0' "$@" > "$d/argv"
exit 0
RUNNER
  chmod +x "$logs/test-runner"
}
# cut_unfinished CAPDIR EXE ARGS LOG: the tests of a binary stopped at the cap that printed no result in LOG, one per
# line in the binary's own order (libtest starts them in it), each after its place in the listing (from 1) and a tab:
# its listing under the same arguments (10 s bound), minus every `test NAME ... ` result line (libtest writes
# `NAME - should panic` there) and every `#[ignore]` test, which no run after the merge takes up either, so
# none is named as left to coral-main-tests. Fails when the listing does, or is empty.
cut_unfinished() {
  local d=$1 exe=$2 aq=$3 log=$4 a=() envs=() listed ignored
  mapfile -d '' envs < "$d/env"
  eval "a=($aq)"
  cut_list() {
    (cd "$(cat "$d/cwd")" && exec env -i "${envs[@]}" timeout -k 2 10 "$exe" ${a[@]+"${a[@]}"} "$@" --list --format terse) 2> /dev/null
  }
  listed=$(cut_list) || return 1
  listed=$(sed -n 's/: test$//p' <<< "$listed")
  [ -n "$listed" ] || return 1
  ignored=$(cut_list --ignored) || ignored=""  # not said: they stay in, as tests the cap left
  # a harness of its own that does not know --ignored lists every test again: none is known to be ignored
  [ "$(sed -n 's/: test$//p' <<< "$ignored")" != "$listed" ] || ignored=""
  awk 'NR == FNR { done[$0] = 1; next } !($0 in done) { print FNR "\t" $0 }' \
    <(echo; sed -n 's/^test \(.*\) \.\.\. .*/\1/p' "$log" | sed 's/ - should panic$//'; sed -n 's/: test$//p' <<< "$ignored") \
    - <<< "$listed"
}
# new_tests: the test names (stdin, one a line) of which some `::` part is a word of no .rs file under the workspace at the
# merge base: tests this diff adds, by hand or through a macro's new name. A base git cannot read makes none of them new.
new_tests() {
  python3 - "$ws" "$base" /dev/fd/3 3<&0 <<'PY'
import re, subprocess, sys
ws, base = sys.argv[1:3]
names = [n for n in open(sys.argv[3]).read().splitlines() if n]
if not names:
    sys.exit(0)
git = ["git", "-C", ws]
try:
    files = subprocess.run([*git, "ls-tree", "-r", base, "--", "."], capture_output=True, text=True, check=True).stdout
    blobs = sorted({ln.split()[2] for ln in files.splitlines() if ln.endswith(".rs")})
    # each file's words once: one `git grep` with a pattern a word takes minutes for a thousand names
    text = subprocess.run([*git, "cat-file", "--batch"], input="\n".join(blobs).encode(), capture_output=True, check=True).stdout
except subprocess.CalledProcessError:
    sys.exit(0)
old = {w.decode() for w in set(re.findall(rb"\w+", text))}
print("".join(f"{n}\n" for n in names if not all(p in old for p in n.split("::") if p)), end="")
PY
}
# own_tests CRATE_DIR SOURCE: of the test names on stdin (one a line, of the program whose root file is SOURCE, in the crate at
# CRATE_DIR, from the repository root), `run NAME` for each that the diff edits: a line of the test itself, or of a test module outside
# its tests (a helper), which counts for every test of that module and below it. A file's module is the one that the program's `mod`
# lines give it (affected.py's _module_files). `helper N FILE`: an edited helper that N more of these tests may call, by no name that
# says so (tests/support/x.rs, or the root file of tests/x/main.rs). `call SECONDS NAME FILE`: the quickest on main of them whose own text names a function of that helper
# that the diff touches, or names one that does (of equal ones the first, itself before one that does it through others). With `*` for SOURCE and nothing on stdin: `item SECONDS NAME PROGRAM WAYS`, tests of the programs under
# tests/ that run the edit, so chosen that each function of the edited files on the way to it is run by one of them; WAYS: how many of these no test before it runs, 0 for one more program's quickest. Not of the programs in
# CALLED_SKIP (`,a,b,`), nor one over CALLED_MOST_S. `unseen FUNCTION FILE`: a way that only such a test runs. (A shared list of checks gained a 42nd; two functions of its file ask the list, three tests came through the one, and the
# line `41 checks` stands in the other.) Exit 0 only when the diff and the program were read.
own_tests() {
  python3 - "$(git -C "$ws" rev-parse --show-toplevel)" "$base" "$1" "$2" "$here" /dev/fd/3 3<&0 <<'PY'
import collections, functools, os, re, subprocess, sys, tomllib
from pathlib import Path
root, base, crate, source, tools, names = sys.argv[1:7]
sys.path.insert(0, tools)
import affected
root = os.path.realpath(root)
if source != "*" and not os.path.isfile(f"{root}/{crate}/{source}"):
    sys.exit(f"no root file {crate}/{source}")
LEX = re.compile(r'(//[^\n]*|/\*.*?\*/)|b?r(#*)".*?"\2|b?"(?:\\.|[^"\\])*"|b?\'(?:\\.[^\']*|[^\\\'\n])\'', re.S)
space = lambda m: re.sub(r"[^\n]", " ", m[0])
def close(t, i):  # the place behind the block that opens at or after i, or behind the `;` before it
    d = 0
    for m in re.compile(r"[{};]").finditer(t, i):
        d += {"{": 1, "}": -1}.get(m[0], 0)
        if d <= 0:
            return m.end()
    return len(t)
ATTR = r"((?:#\[[^\]]*(?:\[[^\]]*\][^\]]*)*\]\s*)*)"
FN = re.compile(r"(?m)^[ \t]*" + ATTR + r"(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)")
MOD = re.compile(r"(?m)^[ \t]*" + ATTR + r"(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*\{")
edits, path, skip = {}, None, 0
for l in subprocess.run(["git", "-c", "core.quotePath=false", "-C", root, "diff", "-U0", "-M", "--no-color", "--no-ext-diff", base, "HEAD", "--", "*.rs"],
                        capture_output=True, text=True, errors="replace", check=True).stdout.split("\n"):
    if skip > 0:  # a changed line, whatever it begins with
        skip -= not l.startswith("\\")
    elif l.startswith("+++ "):
        path = l[6:] if l.startswith("+++ b/") else None
    elif m := re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", l):
        gone, a, n = int(m[1] or 1), int(m[2]), int(m[3] or 1)
        skip = gone + n
        if path:
            edits.setdefault(path, set()).update(range(a, a + n) if n else (max(a, 1), a + 1))  # lines taken away: those beside the gap
read = functools.cache(lambda f: open(f"{root}/{f}", errors="replace").read())
def ends(t, i):  # from inside a statement: where it ends, and where the block that it stands in does
    d, end = 0, None
    for m in re.compile(r"[][(){};]").finditer(t, i):
        d += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(m[0], 0)
        if d < 0:
            return end or m.start(), m.start()
        if m[0] == ";" and not d and end is None:
            end = m.end()
    return end or len(t), len(t)
def words_of(t):  # the words of a function's text that may name another function: a name that a `let` binds is none behind the statement, up to the end of its block. (`let ask = |x| ..; ask(x)` was taken for a call of the helper `ask`.)
    bound = [(m[1], m.start(1), *ends(t, m.end(1))) for m in re.finditer(r"\blet\s+(?:mut\s+)?([a-z_]\w*)\s*[:=]", t)]
    return {m[0] for m in re.finditer(r"\w+", t) if not any(n == m[0] and (m.start() == at or end <= m.start() < last) for n, at, end, last in bound)}
@functools.cache
def fns_of(f):  # of a file: each function's inline modules, name, words and whether it is a test
    t = LEX.sub(space, read(f))
    ins, tests = [(m.start(), close(t, m.end() - 1), m[2]) for m in MOD.finditer(t)], set(affected.test_fns(read(f)))  # the one place that says which functions are tests of the file: none that a macro of it writes
    found = [([n for a, b, n in ins if a <= m.start() < b], m) for m in FN.finditer(t)]
    return [(inline, m[2], words_of(t[m.end():close(t, m.end())]), "::".join([*inline, m[2]]) in tests) for inline, m in found]
@functools.cache
def ignored(f):  # the tests of a file that run for nobody who does not ask for them: one of these would be asked, run nothing and end green
    t = LEX.sub(space, read(f))
    return {m[2] for m in FN.finditer(t) if re.search(r"#\[\s*(?:ignore\b|cfg_attr\([^\]]*\bignore\b)", m[1])}
rows = (l.split("\t") for l in read("ci/main_test_costs.tsv").splitlines()) if os.path.isfile(f"{root}/ci/main_test_costs.tsv") else ()
package = re.search(r'(?m)^name = "([^"]+)"', read(f"{crate}/Cargo.toml"))[1]
took = {r[2]: float(r[3]) for r in rows if r[0] in ("own", "light", "test") and r[1] == package}
quick = lambda n: took.get(n, 0.0)  # one without a row took ten seconds at most on main (main_tests_plan.py OWN_TIME_S)
def ways(program, touched):  # {test: the functions (file, name) of the edited files that it runs on its way to an edit, the edited ones too}, by the names that each function's text says
    up = {n for ns in touched.values() for n in ns}
    now, others = up, [(n, words) for _, n, words, test, _ in program if not test]
    while now:
        now = {n for n, words in others if n not in up and words & now}
        up = up | now
    said, ours = collections.defaultdict(set), collections.defaultdict(set)
    for _, n, words, test, f in program:
        if n in up and not test:
            said[n] |= words & up
            if f in touched:
                ours[n].add((f, n))
    out = {}
    for full, n, words, test, f in program:
        run, todo = set(), words & up if test and n not in ignored(f) else set()
        while todo:
            run |= todo
            todo = set().union(*(said[n] for n in todo)) - run
        if hit := set().union(*(ours[n] for n in run)):
            out[full] = hit
    return out
def look(source, left):  # (the tests that the diff edits, {helper: how many more may call it}, [(the quickest caller, helper)]) of the program with this root file; `left` None: all its tests, and ways() in the place of the callers
    mods = {os.path.relpath(f, root): m.split("::") if m else [] for f, m in affected._module_files(Path(f"{root}/{crate}/{source}").resolve())}
    if not any(f in mods for f in edits):
        return set(), {}, {} if left is None else []
    program = [("::".join([*way, *inline, n]), n, words, test, f) for f, way in mods.items() for inline, n, words, test in fns_of(f)]
    whole_program = left is None
    if whole_program:
        left = [full for full, _, _, test, _ in program if test]
    mine, helpers, touched = set(), {}, {}
    for f, ks in edits.items():
        if f not in mods:
            continue
        text = read(f)
        t, said = LEX.sub(space, text), LEX.sub(lambda m: space(m) if m[1] else m[0], text).split("\n")
        ln = lambda i: t.count("\n", 0, i) + 1
        ins = [(ln(m.start()), ln(close(t, m.end() - 1)), m[2], bool(re.search(r"#\[cfg\((?:all\(|any\()?\s*test\b", m[1]))) for m in MOD.finditer(t)]
        tests = {"::".join([*mods[f], n]) for n in affected.test_fns(text)}
        way = lambda k: mods[f] + [n for a, b, n, _ in ins if a <= k <= b]
        fns = [(ln(m.start()), ln(close(t, m.end())), "::".join(way(ln(m.start(2))) + [m[2]])) for m in FN.finditer(t)]
        fns = [x for x in fns if x[2] in tests]
        p = (f[len(crate) + 1:] if f.startswith(crate + "/") else re.sub(r"^.*/(?=(?:src|tests|examples)/)", "", f))[:-3].split("/")
        whole = p[0] == "tests" or any(re.fullmatch(r"(?:\w+_)?tests", x) for x in p[1:] + mods[f]) or re.search(r"(?m)^\s*#!\[cfg\(test\)\]", t)
        for k in ks:
            if k > len(said) or not said[k - 1].strip():
                continue  # a comment, an empty line
            hit = {n for a, b, n in fns if a <= k <= b}
            if hit or not (whole or any(a <= k <= b and c for a, b, _, c in ins)):
                mine |= hit
                continue
            w = "".join(x + "::" for x in way(k))
            got = {n for n in left if n.startswith(w)} if w else {n for n in left if "::" not in n}
            mine |= got
            if not got or not w:
                helpers[f] = len(left) - len(got)
                every = [(ln(m.start()), ln(close(t, m.end())), m[2]) for m in FN.finditer(t)]
                touched.setdefault(f, set()).update([n for a, b, n in every if a <= k <= b] or [n for _, _, n in every])
    def callers(names):  # of the tests that are left, those that name one of these functions, then those that do it through others of the program
        out, seen = [], set()
        while names - seen:
            now, seen = names - seen, seen | names
            near = [(full, n) for full, n, words, *_ in program if words & now]
            out += [full for full, _ in near if full in left and full not in mine and full not in out]
            names = {n for full, n in near if full not in left}
        return out
    if whole_program:  # a way that only an ignored test runs is no way of this check: main's daily run has it
        return mine, helpers, {t: hit for t, hit in ways(program, touched).items() if t not in mine}
    calls = [(min(c, key=quick), f) for f, ns in touched.items() if (c := callers(ns))]
    return mine, helpers, calls
if source == "*":  # which programs of the crate have a test that calls an edited helper: `item SECONDS NAME PROGRAM`, the quickest first; not one with a main of its own, or whose tests stand behind a cfg
    own = {t.get("name") for t in tomllib.loads(read(f"{crate}/Cargo.toml")).get("test", []) if t.get("harness") is False}
    roots = [p for p in sorted(Path(f"{root}/{crate}/tests").glob("*.rs")) + sorted(Path(f"{root}/{crate}/tests").glob("*/main.rs")) if not re.search(r"(?m)^#!\[cfg\(", p.read_text())]
    found = []
    for p in roots:
        name = p.parent.name if p.name == "main.rs" else p.stem
        if name not in own and f",{name}," not in os.environ.get("CALLED_SKIP", ""):
            found += [(quick(n), n, name, hit) for n, hit in look(os.path.relpath(p, f"{root}/{crate}"), None)[2].items()]
    found.sort(key=lambda x: x[0])
    every, most = set().union(*(x[3] for x in found)), float(os.environ.get("CALLED_MOST_S", "inf"))
    found, seen, picks = [x for x in found if x[0] < most], set(), []
    while new := max(((len(x[3] - seen), -i) for i, x in enumerate(found)), default=(0, 0)):  # the one that runs the most that none has run yet, of equal ones the quickest
        if not new[0]:
            break
        x = found[-new[1]]
        picks.append((*x[:3], new[0]))
        seen |= x[3]
    have = {p for _, _, p, _ in picks}
    for s, n, p, _ in found:  # then the quickest of each other program: the same helper can be right for one and wrong for the next
        if p not in have:
            have.add(p)
            picks.append((s, n, p, 0))
    print("".join(f"item {s:.0f} {n} {p} {k}\n" for s, n, p, k in picks) + "".join(f"unseen {n} {f}\n" for f, n in sorted(every - seen)), end="")
    sys.exit(0)
left = [n for n in open(names).read().splitlines() if n]
mine, helpers, calls = look(source, left)
print("".join([f"run {n}\n" for n in left if n in mine] + [f"helper {n} {f}\n" for f, n in helpers.items() if n] + [f"call {quick(n):.0f} {n} {f}\n" for n, f in calls]), end="")
PY
}
# new_cost DIR EXE THREADS OUT NAMES...: runs EXE's tests NAMES in one process, at most NEW_COST_STOP_S CPU seconds and
# NEW_COST_CLOCK_S seconds of time, and writes `CPU_SECONDS RC` to OUT (its output to OUT.log). Python: bash's `time` prints
# nothing for some subshells that end in an exec.
NEW_COST_STOP_S=60
NEW_COST_WARN_S=30  # over it the bar names the tests; BAR_NEW_COST_WARN_S can only lower it
[[ "${BAR_NEW_COST_WARN_S:-}" =~ ^[0-9]+$ ]] && [ "$BAR_NEW_COST_WARN_S" -lt "$NEW_COST_WARN_S" ] && NEW_COST_WARN_S=$BAR_NEW_COST_WARN_S
NEW_COST_CLOCK_S=30  # none starts later than this after the first, so all of them take twice this at most
[ "$NEW_TEST_S" -ge "$NEW_COST_CLOCK_S" ] || NEW_COST_CLOCK_S=$NEW_TEST_S
new_cost() {
  local d=$1 exe=$2 th=$3 out=$4 envs=()
  shift 4
  mapfile -d '' envs < "$d/env"
  python3 - "$NEW_COST_STOP_S" "$NEW_COST_CLOCK_S" "$out" "$(cat "$d/cwd")" env -i RUST_TEST_THREADS="$th" "${envs[@]}" \
    "$exe" --exact "$@" <<'PY'
import resource, subprocess, sys
cpu, secs, out, cwd = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
if hard != resource.RLIM_INFINITY:
    cpu = min(cpu, hard)  # a soft limit over the hard one is an error, and the process would never start
with open(out + ".log", "w") as log:
    p = subprocess.Popen(sys.argv[5:], cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CPU, (cpu, hard)))
    try:
        rc = p.wait(secs)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = p.wait()
u = resource.getrusage(resource.RUSAGE_CHILDREN)
with open(out, "w") as f:
    f.write(f"{u.ru_utime + u.ru_stime:.1f} {rc}\n")
PY
}
WIDE_THREADS=256
# test_threads: the threads libtest would pick in this container (the CPUs it may run on, no more than its cgroup's
# quota), and no more than the slot's jobs: the container of a check may use twice its slot, for a build beside a proof. A binary gets the number (a post-merge crate's: WIDE_THREADS) as RUST_TEST_THREADS, so cut_shards knows which
# tests started at once.
test_threads() {
  local n q p
  n=$(nproc 2> /dev/null) || n=1
  if read -r q p < /sys/fs/cgroup/cpu.max 2> /dev/null && [[ "$q" =~ ^[0-9]+$ ]] && [ $((q / p)) -lt "$n" ]; then
    n=$((q / p))
  fi
  [ "$n" -le "$jobs" ] || n=$jobs
  [ "$n" -ge 1 ] || n=1
  echo "$n"
}
# share_of ALLOWED [BEFORE AFTER]: as many processors as the slot has jobs, out of ALLOWED (`0-31,64-95`, as the kernel writes a list), as such a list; nothing when there are no more than that. The test programs run on these
# alone. It is the one place that bounds the threads that they start themselves: what asks the machine how many processors there are (`available_parallelism`, in the planner and in a dozen helpers of the tests) gets the slot's
# number, and a thread for each served target waits here and not at the cost of the other checks. BEFORE and AFTER, two readings of /proc/stat: the processors that were idle the longest between them, else the first.
share_of() {
  awk -v want="$jobs" -v list="$1" '
    /^cpu[0-9]/ { c = substr($1, 4) + 0; idle[c] = $5 + $6 - (FNR == NR ? 0 : seen[c]); if (FNR == NR) seen[c] = idle[c] }
    END {
      n = split(list, part, ",")
      for (i = 1; i <= n; i++) { m = split(part[i], ends, "-"); for (c = ends[1] + 0; c <= ends[m] + 0; c++) all[k++] = c }
      if (k <= want) exit
      for (i = 0; i < want; i++) { best = i; for (j = i + 1; j < k; j++) if (idle[all[j]] > idle[all[best]]) best = j; c = all[i]; all[i] = all[best]; all[best] = c; out = out (i ? "," : "") all[i] }
      print out }' "${2:-/dev/null}" "${3:-/dev/null}"
}
# at_work PID..: how many threads below these processes run or wait for a processor now.
at_work() {
  grep -H . /proc/[0-9]*/task/[0-9]*/stat 2> /dev/null | awk -v roots="$*" '
    { split($0, at, "/"); pid = at[3]; rest = $0; sub(/^.*\) /, "", rest); split(rest, f, " "); up[pid] = f[2]; if (f[1] == "R") busy[pid]++ }
    END { n = split(roots, r, " "); for (i = 1; i <= n; i++) root[r[i]] = 1
      for (p in busy) { q = p; for (k = 0; k < 50 && q > 1 && !(q in root); k++) q = up[q]; if (q in root) sum += busy[p] }
      print sum + 0 }'
}
# cut_shards THREADS HEAVY: splits cut_unfinished's lines (stdin) by what the cap did to each test, printing
# `left NAME`, `started NAME` or `waiting NAME`. libtest starts tests in listing order and keeps THREADS of them running,
# so the first THREADS unfinished ones were running at the cap and the rest had not started. Left: a test HEAVY (one
# name a line) names, and one in the listing's first THREADS places, which ran from the start and had the whole cap;
# every test when none was still waiting (a second run would mostly repeat the first).
cut_shards() {
  awk -F'\t' -v t="$1" -v heavy="$2" '
    BEGIN { n = split(heavy, h, "\n"); for (i = 1; i <= n; i++) if (h[i] != "") slow[h[i]] = 1 }
    { at[NR] = $2 in slow || $1 <= t ? "left" : NR <= t ? "started" : "waiting"; name[NR] = $2 }
    at[NR] == "waiting" { waited = 1 }
    END { for (i = 1; i <= NR; i++) print (waited ? at[i] : "left"), name[i] }'
}

# test_targets JSONL: one line per test executable cargo built, from its artifact messages: EXE<TAB>CRATE<TAB>TARGET
# <TAB>KIND<TAB>SOURCE (as cargo test's `Running` line names it: `unittests src/lib.rs`, `tests/x.rs`).
test_targets() {
  python3 - "$1" "$logs/metadata.json" <<'PY'
import json, os, sys
names = {}
try:
    names = {p["manifest_path"]: p["name"] for p in json.load(open(sys.argv[2]))["packages"]}
except (OSError, ValueError, KeyError):
    pass
for ln in open(sys.argv[1], errors="replace"):
    try:
        m = json.loads(ln)
    except ValueError:
        continue
    exe = m.get("executable") if m.get("reason") == "compiler-artifact" else None
    if not exe or not (m.get("profile") or {}).get("test"):
        continue
    t = m.get("target") or {}
    kind = (t.get("kind") or ["?"])[0]
    mp = m.get("manifest_path", "")
    src = os.path.relpath(t.get("src_path", ""), os.path.dirname(mp)) if mp else t.get("src_path", "")
    src = src if kind == "test" else f"unittests {src}"
    print("\t".join([exe, names.get(mp, "?"), t.get("name", "?"), kind, src]))
PY
}
# one_build_py: "One build" of the test lane (see the header). A command is its cargo arguments, `-p C.. (--tests|--lib|
# --test T..)`, then `--` and the filters.
#   plan METADATA PLAN           PLAN: a command a line, arguments NUL-separated in hex. Prints the one command's arguments,
#                                one a line; nothing when fewer than two commands can share it
#   pick METADATA JSONL CAPTURE DIR ARGS...   one capture directory in DIR per binary cargo would run for ARGS, from the
#                                one build's; exit 1, DIR untouched, when a target has not exactly one binary there
one_build_py='
import json, os, shutil, sys, tempfile
cmd, meta = sys.argv[1:3]
pk = {p["name"]: p for p in json.load(open(meta))["packages"]}
LIB = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}
def kind(t):
    return "lib" if LIB & set(t["kind"]) else t["kind"][0]
def split(args):
    """(packages, wanted targets as (package, kind, name), filters, [(package, features)] of the targets --tests leaves out
    because they need features), None when it is no command this reads."""
    args, filt = (args[:args.index("--")], args[args.index("--") + 1:]) if "--" in args else (args, [])
    ps, sel, i = [], [], 0
    while i < len(args):
        if args[i] == "-p" and i + 1 < len(args):
            ps.append(args[i + 1]); i += 2
        elif args[i] == "--test" and i + 1 < len(args):
            sel.append(("test", args[i + 1])); i += 2
        elif args[i] in ("--lib", "--tests"):
            sel.append((args[i][2:], None)); i += 1
        else:
            return None
    want, need = [], []
    for p in ps:
        for t in pk.get(p, {}).get("targets", []):
            k = kind(t)
            if k in ("custom-build", "bench") or not any(
                    (s == "tests" and t.get("test")) or (s == "lib" and k == "lib") or (s == "test" and k == "test" and n == t["name"])
                    for s, n in sel):
                continue
            if t.get("required-features"):
                if ("test", t["name"]) in sel:
                    return None
                need.append((p, set(t["required-features"])))  # pick checks that they are off
                continue
            want.append((p, k, t["name"]))
    named = {n for s, n in sel if s == "test"}
    if not ps or not sel or not want or any(p not in pk for p in ps) or named - {n for _, k, n in want if k == "test"}:
        return None
    return ps, want, filt, need
if cmd == "plan":
    got = [split([bytes.fromhex(a).decode() for a in ln.split()]) for ln in open(sys.argv[3])]
    got = [g for g in got if g]
    # A test name counts in every package of the one build: a command with a package whose program of that name needs features
    # (coral-fake-driver has a two_gpus as coral-kernel-h100 has) is built by itself, or cargo refuses the whole build.
    names = {w[2] for g in got for w in g[1] if w[1] == "test"}
    got = [g for g in got if not any(t.get("required-features") and kind(t) == "test" and t["name"] in names for p in g[0] for t in pk[p]["targets"])]
    if len(got) > 1:
        want = [w for g in got for w in g[1]]
        out = [x for p in dict.fromkeys(p for g in got for p in g[0]) for x in ("-p", p)]
        out += ["--lib"] * any(k == "lib" for _, k, _ in want)
        for k in ("bin", "example", "test"):
            out += [x for n in dict.fromkeys(n for _, j, n in want if j == k) for x in ("--" + k, n)]
        print("\n".join(out))
elif cmd == "pick":
    jsonl, cap, dst = sys.argv[3:6]
    got = split(sys.argv[6:])
    if not got:
        sys.exit(1)
    mans = {p["manifest_path"]: n for n, p in pk.items()}
    of, on = {}, {}
    for ln in open(jsonl, errors="replace"):
        try:
            m = json.loads(ln)
        except ValueError:
            continue
        if m.get("reason") == "compiler-artifact":
            on.setdefault(mans.get(m.get("manifest_path")), set()).update(m.get("features") or [])
        if m.get("reason") == "compiler-artifact" and m.get("executable") and (m.get("profile") or {}).get("test"):
            of[m["executable"]] = (mans.get(m.get("manifest_path")), kind(m["target"]), m["target"]["name"])
    # The one build selects more packages, so it turns on every feature this command would: off there, off here.
    if any(p not in on or f <= on[p] for p, f in got[3]):
        sys.exit(1)
    runs = {}
    for d in os.scandir(cap):
        exe = open(d.path + "/argv", "rb").read().split(b"\0")[0].decode()
        runs.setdefault(of.get(exe), []).append((d.path, exe))
    if any(len(runs.get(w, [])) != 1 for w in got[1]):
        sys.exit(1)
    for w in got[1]:
        src, exe = runs[w][0]
        d = tempfile.mkdtemp(prefix="run.", dir=dst)
        for f in ("cwd", "env"):
            shutil.copyfile(f"{src}/{f}", f"{d}/{f}")
        open(d + "/argv", "wb").write(b"".join(a.encode() + b"\0" for a in [exe, *got[2]]))
else:
    sys.exit(f"one_build: unknown command {cmd}")
'
# pm_test_scope DIR: for a post-merge crate at DIR (workspace-relative), the test modules the diff adds or edits, as
# "UNIT_FILTERS|INTEGRATION_TARGETS|WHOLE_REASON" (comma lists; all empty: the diff edits no test of the crate). A test
# module is a src/ file named *_tests.rs or tests.rs, under a src/ directory named tests or *_tests, opening with
# #![cfg(test)], or with tests inside (but for a crate root: edited_targets_py names it); its filter is its module path from src/ (a/b_tests.rs: a::b_tests), read only when its parent
# module declares it by a plain `mod NAME;` (no #[path]). A tests/NAME.rs (or tests/NAME/) file is integration target
# NAME, unless it is a program with a main of its own (`harness = false`), which edited_targets_py judges. A file of examples/ with tests inside is run by the
# targets that take its example, or itself, in by `#[path = "../examples/.."]`: cargo builds an example and runs none of its tests. A test file whose module path cannot be read gives WHOLE_REASON: the crate's tests run for it (fail closed).
# A crate whose build.rs declares its test modules (its root includes `$OUT_DIR/test_modules.rs`): a src/<name>_tests.rs the root does not declare is top-level module <name>_tests, read from the file name;
# any other edited src/ file there (a shared helper such as scenarios.rs or tests.rs) gives WHOLE_REASON.
pm_test_scope() {
  BAR_CHANGED_FILE="$logs/changed.txt" python3 - "$ws" "$wsp" "$1" <<'PY'
import os, re, sys, tomllib
ws, wsp, d = sys.argv[1:4]
pre = f"{wsp}{d}/"
unit, targets, whole = [], [], ""
# A crate root that includes `$OUT_DIR/test_modules.rs` has its build.rs declare every other src/<name>.rs as a
# `#[cfg(test)]` module (affected.py's _DERIVED_MODULES): those are top-level modules though no
# `mod NAME;` line names them. Only a `*_tests` one is a module's own tests; any other file there (a shared helper the
# test modules use, or a module the root declares) runs the crate's tests whole.
try:
    root_text = open(os.path.join(ws, d, "src", "lib.rs"), encoding="utf-8").read()
except OSError:
    root_text = ""
derived = re.search(r'include!\s*\(\s*concat!\s*\(\s*env!\s*\(\s*"OUT_DIR"\s*\)\s*,\s*"/test_modules\.rs"\s*\)', root_text)
root_mods = set(re.findall(r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_]\w*)\s*;", root_text, re.M))
with open(os.path.join(ws, d, "Cargo.toml"), "rb") as f:
    programs = {t.get("name") for t in tomllib.load(f).get("test", []) if t.get("harness") is False}  # edited_targets_py names them
tests = os.path.join(ws, d, "tests")
by_path = [(f[:-3], open(os.path.join(tests, f), encoding="utf-8").read()) for f in sorted(os.listdir(tests)) if f.endswith(".rs")] if os.path.isdir(tests) else []
for p in open(os.environ["BAR_CHANGED_FILE"]).read().split("\n"):
    if not p.startswith(pre) or not p.endswith(".rs"):
        continue
    rel = p[len(pre):]
    path = os.path.join(ws, d, rel)
    if not os.path.isfile(path):
        continue  # deleted: nothing of it to run
    if rel.startswith("tests/"):
        name = rel.split("/")[1].removesuffix(".rs")
        if name not in targets and name not in programs and any(os.path.isfile(os.path.join(ws, d, "tests", f)) for f in (name + ".rs", name + "/main.rs")):
            targets.append(name)
        continue
    if rel.startswith("examples/") and re.search(r"^\s*#\[test\]", open(path, encoding="utf-8").read(), re.M):
        top = "/".join(rel.split("/")[:2]).removesuffix(".rs")
        for name, text in by_path:
            if name not in targets and name not in programs and {top + ".rs", top + "/main.rs", rel} & set(re.findall(r'#\[path = "\.\./([^"]+)"\]', text)):
                targets.append(name)
        continue
    if not rel.startswith("src/"):
        continue
    parts = rel[len("src/"):].removesuffix(".rs").split("/")
    base = parts[-1]
    if derived and parts not in (["lib"], ["main"]) and not parts[0].endswith("_tests"):
        whole = whole or f"{rel}: shared test code of a crate whose build.rs declares its test modules, its crate's tests run whole"
        continue
    try:
        head = open(path, encoding="utf-8").read()
    except OSError:
        head = ""
    is_test = (base.endswith("_tests") or base == "tests" or "tests" in parts[:-1]
               or any(x.endswith("_tests") for x in parts[:-1])
               or re.search(r"^\s*#!\[cfg\(test\)\]", head[:4000], re.M) is not None
               or parts not in (["lib"], ["main"]) and re.search(r"^\s*#\[test\]", head, re.M) is not None)   # a module with its tests inside
    if not is_test:
        continue
    if base == "mod":
        parts = parts[:-1]
    if not parts or parts in (["lib"], ["main"]):
        whole = whole or f"{rel} is a crate root, its tests run whole"
        continue
    if derived and len(parts) == 1 and parts[0] not in root_mods:
        if parts[0] not in unit:
            unit.append(parts[0])  # build.rs declares it: a top-level module by its file name
        continue
    parent = os.path.join(ws, d, "src", *parts[:-1])
    cands = [os.path.join(ws, d, "src", "lib.rs")] if len(parts) == 1 else [parent + ".rs", os.path.join(parent, "mod.rs")]
    decl = re.compile(r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?mod\s+" + re.escape(parts[-1]) + r"\s*;", re.M)
    found = False
    for c in cands:
        try:
            text = open(c, encoding="utf-8").read()
        except OSError:
            continue
        m = decl.search(text)
        if m:
            before = text[:m.start()].rstrip().splitlines()[-3:]
            found = not any("#[path" in ln for ln in before)
            break
    if not found:
        whole = whole or f"{rel}: its module path cannot be read (no plain `mod {parts[-1]};` in its parent), its crate's tests run whole"
        continue
    m = "::".join(parts)
    if m not in unit:
        unit.append(m)
print(f"{','.join(unit)}|{','.join(targets)}|{whole}")
PY
}

# edited_targets_py METADATA WS PREFIX RAN LEFT SCOPED TOOLS BINS: the test targets the diff ($BAR_CHANGED_FILE) adds or edits
# that did not run, one `missing<TAB>CRATE/TARGET (FILE)...` line each, and `left<TAB>...` for each one a rule of this lane
# leaves to main. Then the same for each edited file with a #[test] that no binary holds a test of, though its target ran
# or it has none, and `ignored<TAB>FILE: NAMES`. BINS: EXE<TAB>CAPTURE_DIR of the binaries that ran, with a third field, the
# reason, for one left to main.
# RAN and LEFT: CRATE<TAB>KIND<TAB>TARGET lines (LEFT with a reason); SCOPED: the crates whose suites run in part here.
# A target is its root file and the modules in the root's own directory; a crate's src/ is its library's. The roots are the
# metadata's and, apart from it, the paths cargo finds targets by, so a target that the metadata misses is still asked for.
edited_targets_py='
import json, os, re, subprocess, sys, tomllib
meta, ws, pre, ran, left, scoped, tools, bins, fake = sys.argv[1:10]
sys.path.insert(0, tools)
from affected import _BLANK, _TEST_TOKS, test_fns
LIB = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}
kind = lambda k: "lib" if k in LIB else k
rows = lambda f: [ln.rstrip("\n").split("\t") for ln in open(f)]
ran = {(c, kind(k), n) for c, k, n in rows(ran)}
left = {(c, kind(k), n): why for c, k, n, why in rows(left)}
scoped = {r[0] for r in rows(scoped)}
crates = {}
for p in json.load(open(meta))["packages"]:
    d = os.path.relpath(os.path.dirname(os.path.realpath(p["manifest_path"])), os.path.realpath(ws))
    crates[d] = (p["name"], {os.path.relpath(os.path.realpath(t["src_path"]), os.path.realpath(os.path.join(ws, d))): t for t in p["targets"]})
def target(d, rel):
    """(kind, name, its metadata or None) of the target that file `rel` of crate directory `d` belongs to, else None."""
    roots = crates[d][1]
    of = lambda t: (kind(t["kind"][0]), t["name"], t)
    if rel in roots:
        return of(roots[rel])
    for at, t in roots.items():
        top = os.path.dirname(at)
        if top not in ("", "src", "src/bin", "tests", "examples", "benches") and rel.startswith(top + "/"):
            return of(t)
        if re.fullmatch(r"tests/[^/]+\.rs", at) and rel.startswith(at[:-3] + "/") and not os.path.isfile(os.path.join(ws, d, at[:-3], "main.rs")):
            return of(t)  # tests/x/cases.rs of tests/x.rs, as run.sh and pm_test_scope count it
    m = re.fullmatch(r"(tests|src/bin)/([^/]+)\.rs", rel) or re.match(r"(tests|src/bin)/([^/]+)/", rel)
    if m and (rel.count("/") == m[1].count("/") + 1 or os.path.isfile(os.path.join(ws, d, m[1], m[2], "main.rs"))):
        return "test" if m[1] == "tests" else "bin", m[2], None
    if rel.startswith("src/") and not m:
        whole = [t for at, t in roots.items() if at.startswith("src/") and kind(t["kind"][0]) == "lib"]
        whole = whole or [t for at, t in roots.items() if at == "src/main.rs"]
        return of(whole[0]) if whole else None
    return None
def programs(d):
    """The test targets of crate directory `d` that have a main of their own (`harness = false`)."""
    with open(os.path.join(ws, d, "Cargo.toml"), "rb") as f:
        return {t.get("name") for t in tomllib.load(f).get("test", []) if t.get("harness") is False}
last = lambda names: {n.split("::")[-1] for n in names}
def sources(exe):
    """The source files of a test binary, relative to the workspace, from its .d file (paths from the workspace root)."""
    d = [ln.rstrip("\n") for ln in open(exe + ".d")] if os.path.isfile(exe + ".d") else []
    return {os.path.relpath(os.path.realpath(os.path.join(ws, ln[:-1].replace("\\ ", " "))), os.path.realpath(ws)) for ln in d if ln.endswith(":")}
def listing(exe, cap, *more):
    """The tests a binary lists, in the directory and environment of its captured run (names without their modules)."""
    env = dict(e.split("=", 1) for e in open(cap + "/env").read().split("\0") if "=" in e)
    r = subprocess.run([exe, "--format", "terse", "--list", *more], cwd=open(cap + "/cwd").read().strip(), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    return last(ln[:-len(": test")] for ln in r.stdout.splitlines() if ln.endswith(": test"))
built, kept = [], {}  # kept: file -> why the binary that holds it is left to main
for exe, cap, *why in rows(bins):
    if why:
        kept.update(dict.fromkeys(sources(exe), why[0]))
    elif all(exe != e for e, *_ in built):
        built.append((exe, sources(exe), lambda *more, e=exe, c=cap: listing(e, c, *more)))
faked = set()  # the root files of the programs that ran under the fake-driver cfg
out = open(fake, errors="replace").read() if os.path.isfile(fake) else ""
ended_red = re.search(r"^fake-driver: (FAILED|CUT): ", out, re.M)  # that step is red by itself, and says why
elsewhere = {}  # file -> the pool log that the request names for it, at this head
for m in re.finditer(r"^edited-tests-ran: (.+?) at ([0-9a-f]{40}), log (\S+)\s*$", os.environ.get("CORAL_PR_BODY", ""), re.M):
    if m[2] == os.environ.get("BAR_HEAD"):
        elsewhere.update(dict.fromkeys(m[1].split(), m[3]))
def text_of(rel):
    at = os.path.join(ws, rel)
    return open(at, encoding="utf-8", errors="replace").read() if os.path.isfile(at) else ""
def not_run(what, f):
    """Says that the tests of edited file `f`, which exist under the fake-driver cfg alone, did not run: red, but for a step that is red itself or a run that the request names."""
    if pre + f in elsewhere:
        print(f"left\t{what}: it needs cfg(coral_fake_driver); by the text of the request it ran in the pool at this head (log {elsewhere[pre + f]})")
    elif ended_red:
        print(f"left\t{what}: it needs cfg(coral_fake_driver), and that step did not come to its end")
    else:
        print(f"missing\t{what}: NOT RUN, its tests need cfg(coral_fake_driver) and the fake-driver step left it out. Run it in the pool at this head, "
              f"`bash coral/tests/fake-driver/run.sh --edited {pre + f}`, and give the request the line `edited-tests-ran: {pre + f} at <the head, 40 digits>, log <its name>`")
for part in re.split(r"^ +Running ", out, flags=re.M)[1:]:  # run.sh: `Running FILE (BINARY)`, then its results
    got = re.match(r"(\S+) \((.*)\)", part)
    res = re.findall(r"^test (\S+)(?: - should panic)? \.\.\. (\w+)", part, re.M)
    if got:
        faked.add(got[1])
        built.append((got[2], sources(got[2]), lambda *more, r=res: last(n for n, v in r if not more or v == "ignored")))
def by_file(f, unbuilt):
    """Says when no binary holds a test of file `f`, else names its ignored ones. `unbuilt`: why a
    target of its crate that was not built may hold it, or None."""
    text = open(os.path.join(ws, f), encoding="utf-8", errors="replace").read()
    if not any(m[0].startswith("#") for m in _TEST_TOKS.finditer(_BLANK.sub(" ", text))):
        return
    mine, has = last(test_fns(text)), [names for _, files, names in built if f in files]
    if not has and (f in kept or unbuilt):
        print(f"left\t{f}: {kept.get(f) or unbuilt}")
    elif not has:
        print(f"missing\t{f}: it holds tests, and no test binary that ran has it (no `mod` line names it, or a cfg leaves it out)")
    elif mine and not any(mine & names() for names in has):  # `mine` is empty when a macro names them all
        print(f"missing\t{f}: it compiles to none of its {len(mine)} tests here (a cfg leaves them out)")
    elif ign := mine - last(test_fns(text, ignored=False)):
        ign &= set().union(*(names("--ignored") for names in has))
        if ign:
            print(f"ignored\t{f}: {chr(32).join(sorted(ign))}")
said = set()
for f in open(os.environ["BAR_CHANGED_FILE"]).read().split("\n"):
    if not f.startswith(pre) or not f.endswith(".rs") or not os.path.isfile(os.path.join(ws, f[len(pre):])):
        continue
    f = f[len(pre):]
    d = max((d for d in crates if f.startswith(d + "/")), key=len, default=None)
    got = target(d, f[len(d) + 1:]) if d else None
    asked = got and got[0] in ("lib", "bin", "test") and (got[2] is None or got[2].get("test", True))
    top = next((os.path.join(d, at) for at, t in crates[d][1].items() if got and t is got[2]), None) if d else None
    root = top or (os.path.join(d, "tests", got[1] + ".rs") if got and got[0] == "test" else None)
    # A test file that run.sh runs: without the cfg its target holds less, or nothing, or has an empty main that ran and said nothing. What counts is its run under the cfg.
    if asked and got[0] == "test" and root not in faked and re.search(r"/tests/[^/]+\.rs$", root) and re.search(r"cfg\(.*coral_fake_driver", text_of(root)):
        not_run(f"{crates[d][0]}/{got[1]} ({f})", f)
        continue
    if d and crates[d][0] in scoped and f in (d + "/src/lib.rs", d + "/src/main.rs") and re.search(r"^\s*#\[test\]", open(os.path.join(ws, f)).read(), re.M):
        print(f"left\t{f}: its crate runs in part here")
        continue
    if d and (not asked or (crates[d][0], got[0], got[1]) in ran):
        gated = any(t.get("required-features") for t in crates[d][1].values())
        by_file(f,
                "its crate runs in part here" if crates[d][0] in scoped else "a target of its crate needs features" if gated else None)
    if not asked:
        continue  # no test target: a shared module, an example or bench, or `test = false`
    k, n, t = got
    c = crates[d][0]
    if (c, k, n) in ran or (c, k, n) in said or top in faked:
        continue
    said.add((c, k, n))
    needs = (t or {}).get("required-features")
    why = left.get((c, k, n)) or (needs and "needs features " + ",".join(needs))
    if not why and c in scoped and k != "test":
        why = "its crate runs in part here"
    if not why and c in scoped and n in programs(d):
        why = "only compiled; run by hand on a card (coral_graph_probe), no job starts it" if "coral_graph_probe" in text_of(top or f) else \
              "a program with a main of its own, which its job on main starts"
    print(f"left\t{c}/{n} ({f}): {why}" if why else f"missing\t{c}/{n} ({f})" + ("" if t else ", which cargo metadata does not list"))
'
# dependents_py METADATA WS EDITED RAN UNITS PROVED ITEMS, the files that hold a test on stdin: one line for each crate that names an EDITED one
# among its dependencies, holds a test and is not in RAN (whose tests are chosen as a crate's), those of PROVED first. UNITS: the crates of which
# the library's tests alone run (rl_lib); one of them with no file in tests/ has run.
dependents_py='
import json, os, sys
meta, ws = json.load(open(sys.argv[1])), os.path.realpath(sys.argv[2])
edited, ran, units, proved = (set(a.split()) for a in sys.argv[3:7])
named = {i.split("=")[0].split("/")[0].split("[")[0] for i in sys.argv[7].split()}
ran |= {p["name"] for p in meta["packages"] if p["name"] in units and not any("test" in t["kind"] for t in p["targets"])}
at = {os.path.relpath(os.path.dirname(os.path.realpath(p["manifest_path"])), ws): p["name"] for p in meta["packages"]}
tested = set()
for f in sys.stdin.read().split("\n"):
    while f := os.path.dirname(f):
        if f in at:
            tested.add(at[f])
            break
out = [p["name"] for p in meta["packages"] if p["name"] in tested - ran and edited & {d["name"] for d in p["dependencies"]}]
for n in sorted(out, key=lambda n: (n not in proved, n)):
    print(n + (" (proved here)" if n in proved else "") + (" (its unit tests ran)" if n in units else " (only its named tests ran)" if n in named else ""))
'
# doc_crates_py WS PREFIX METADATA: of `git diff -U0` on stdin, the crates with a changed line inside a doc example that rustdoc runs, one a
# line. A removed line counts at the line before it. And the crates with such an example that says a public name which the diff takes away: a
# type, trait, const or module by its word, a function as it is called, a field as it is read or set; of a method or a field the example has to
# say its type too (the line that git names behind the hunk). No line of that example changes, and its file may be one that the diff does not
# touch: a renamed field stood in the example of another type.
doc_crates_py='
import collections, json, os, re, sys
ws, prefix, meta = sys.argv[1:]
# a crate without a library has None: rustdoc runs none of its examples, and cargo refuses to be asked
homes = sorted(((os.path.dirname(p["manifest_path"]) + "/", p["name"] if any({"lib", "rlib", "proc-macro"} & set(t["kind"]) for t in p["targets"]) else None)
                for p in json.load(open(meta))["packages"]), key=lambda h: -len(h[0]))
lines, f, names, home = {}, None, collections.Counter(), ""
owner = re.compile(r"\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:struct|enum|union|trait)\s+(\w+)|(?:unsafe\s+)?impl\b(?:.*\bfor\s+|\s*<.*?>\s+|\s+)(?:\w+::)*(\w+))")
item = re.compile(r"[-+]\s*pub\s+(?:(?:const|unsafe|async|open|closed|exec|proof|spec|uninterp|broadcast|axiom)\s+)*(struct|enum|union|trait|type|fn|const|static|mod)\s+(\w+)|[-+]\s*pub\s+(?:ghost\s+|tracked\s+)?(\w+)\s*:(?!:)")
for l in sys.stdin:
    m = None if l.startswith(("+++", "---")) else item.match(l)
    if m:
        kind = "field" if m[3] else m[1]
        names[kind, m[3] or m[2], home if kind in ("field", "fn") and l[1:2].isspace() else ""] += 1 if l[0] == "-" else -1
    o = owner.match(l.split("@@", 2)[2] if l.startswith("@@") else l[1:] if l[0] in "-+" else "")
    home = o[1] or o[2] if o else "" if l.startswith("@@") else home
    if l.startswith("+++ "):
        f = l[6:].rstrip("\n") if l.startswith("+++ b/") and l.rstrip().endswith(".rs") else None
    elif l.startswith("@@") and f:
        at, n = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", l).groups()
        lines.setdefault(f, set()).update(range(int(at), int(at) + max(int(n or 1), 1)))
taken = [(re.compile({"field": r"\.%s\b(?!\()|\b%s:(?!:)", "fn": r"\b%s\b(?:::<[^(]*>)?\(|\b%s;"}.get(k, r"\b%s\b").replace("%s", n)), re.compile(r"\b%s\b" % o)) for (k, n, o), c in names.items() if c > 0]
files = {os.path.join(ws, f[len(prefix):]): c for f, c in lines.items() if f.startswith(prefix)}
if taken:
    for d, c in homes:
        for top, dirs, fs in os.walk(d + "src") if c else ():
            for f in fs:
                if f.endswith(".rs"):
                    files.setdefault(os.path.join(top, f), set())
found = set()
for path, changed in files.items():
    crate = next((c for d, c in homes if path.startswith(d)), None)
    if crate is None or crate in found or not os.path.exists(path):
        continue
    inside = runs = False
    said = ""
    for i, l in enumerate(open(path, errors="replace"), 1):
        fence = re.match(r"\s*//[/!]\s*```+\s*([^`]*)$", l)
        if fence and not inside:
            words = re.split(r"[\s,{}]+", fence[1].strip())
            runs = "ignore" not in words and "rust" in words or all(re.fullmatch(r"|rust|should_panic|no_run|compile_fail|E\d{4}|edition\d{4}|test_harness|standalone(_crate)?", w) for w in words)
            said = ""
        inside ^= bool(fence)
        said += l
        if (inside or fence) and runs and (i in changed or not inside and any(n.search(said) and o.search(said) for n, o in taken)):
            found.add(crate)
            break
print("\n".join(sorted(found)))
'
DOC_S=60
# Test lane, an edited public type: the quick tests of other crates that name it run beside the request's own, and the crates of tests/external that name it have to compile. Which these are: ci/type_users.py.
# They go on for as long as the verus or the clippy lane runs, and for OUTSIDE_S seconds in any case, so they add at most those to a check; what is not done then is left to coral-main-quick. From cold they take 270 to 410 s. A limit of
# their own sent all of them to main: a check that names them edits a low crate, no slot had built what stands on it, and as each check left them none ever did. The lanes beside them took 774 s in the middle of 62 such checks.
OUTSIDE_S=60
# oom_kills: how many processes of this container the kernel has ended for memory; nothing where it does not say.
oom_kills() { sed -n 's/^oom_kill //p' "${BAR_MEMORY_EVENTS:-/sys/fs/cgroup/memory.events}" 2> /dev/null; }
# rest_begin: the tests of the edited crates that nothing here chose (ci/rest_tests.py), as long as the proofs or clippy work. Behind the lane's own builds, whose folder it uses. It has two build jobs of its own and none of the
# lanes' tokens, and the lowest priority: the proofs' builds must not wait for it. rest_end waits until it ends or is stopped, and gives its failures to the lane.
# Beside it, what is left of the programs that this lane has built for a few of their tests (rest_built).
rest_begin() {
  oom_before=${oom_before-$(oom_kills)}
  [ -z "${rest_pid:-}" ] && [ -f "$top/ci/rest_tests.py" ] && others_work || return 0
  local rc i c=() a=() names=()
  rest_crates=()
  [ ${#packages[@]} -eq 0 ] || mapfile -t c < <(python3 "$top/ci/rest_tests.py" crates "${readers[*]-}" "${packages[@]}")
  [ -n "${c[0]:-}" ] || c=()
  for i in ${exes[@]+"${!exes[@]}"}; do
    eval "names=(${argsq[$i]})"
    [ "${names[0]:-}" = --exact ] && [[ " ${names[*]} " != *" --skip "* ]] || names=(- -)  # not by name: whole, or by module
    printf '%s\t%s\t%s\t%s\t%s\n' "${exes[$i]}" "${crates[$i]}" "${whys[$i]}" "${srcs[$i]}" "${names[*]:1}"
  done | python3 "$top/ci/rest_tests.py" built "$top/ci/main_test_costs.tsv" "${c[*]-}" > "$logs/rest-built.tsv" || : > "$logs/rest-built.tsv"
  [ ${#c[@]} -gt 0 ] || [ -s "$logs/rest-built.tsv" ] || return 0
  for rc in ${c[@]+"${c[@]}"}; do a+=(-p "$rc"); done
  rest_crates=(${a[@]+"${a[@]}"})
  echo "== test: beside the proofs, the rest of the edited crates' own tests: ${c[*]:-none}; then the rest of $(wc -l < "$logs/rest-built.tsv") programs that are built here"
  local go=(python3 "$here/fair_limit.py" --cores "$jobs" --until "$logs/others-over" 0)
  ( if [ ${#c[@]} -gt 0 ]; then
      rc=0
      env -u CARGO_MAKEFLAGS -u MAKEFLAGS CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=4 nice -n 15 "${go[@]}" "$BESIDE_TEST_S" \
        cargo test --no-fail-fast --manifest-path "$ws/Cargo.toml" "${a[@]}" --tests > "$logs/rest-tests.log" 2>&1 < /dev/null || rc=$?
      echo "$rc" > "$logs/rest-tests.rc"
    fi ) &
  rest_pid=$!
  [ ! -s "$logs/rest-built.tsv" ] || rest_built "${go[@]}" > "$logs/rest-built.log" 2>&1 < /dev/null &
  rest_built_pid=$!
}
# rest_built LIMIT..: of each program that the lane has built and asked by name, the tests that it was not asked, one program after the other, beside the chosen ones. No cargo and nothing to build. First each has FIRST_LAP_S seconds:
# a small check has no proofs, and in the half minute before clippy ends there the program whose rules hold for every target takes a fifth of a second and must not stand behind one of a minute. Then those that this cut, to their end.
FIRST_LAP_S=5
rest_built() {
  local exe d src names n r rc=0 a envs lap long=" " keep=()
  for lap in "$FIRST_LAP_S" "$BESIDE_TEST_S"; do
    while IFS=$'\t' read -r exe d src names; do
      [ "$lap" = "$FIRST_LAP_S" ] || [[ "$long" == *" $exe "* ]] || continue
      [ ! -e "$logs/others-over" ] || { rc=124; break 2; }
      a=(--exact) r=0
      for n in $names; do a+=(--skip "$n"); done
      mapfile -d '' envs < "$d/env"
      keep_memory "$exe"
      printf '     Running %s (%s)\n' "$src" "$exe"
      (cd "$(cat "$d/cwd")" && exec env -i RUST_TEST_THREADS=4 ${keep[@]+"${keep[@]}"} "${envs[@]}" nice -n 15 "$@" "$lap" "$exe" "${a[@]}") < /dev/null || r=$?
      if [ "$r" -eq 124 ]; then long+="$exe "; [ "$lap" = "$FIRST_LAP_S" ] || rc=124
      elif [ "$r" -ne 0 ]; then
        rc=$r
        if [ "$r" -gt 128 ]; then n="signal: $((r - 128))"; else n="exit status: $r"; fi
        echo "  process didn't exit successfully: \`$exe ${a[*]}\` ($n)"  # in the words of cargo, for the one judge of both
      fi
    done < "$logs/rest-built.tsv"
  done
  echo "$rc" > "$logs/rest-built.rc"
}
# Sets rest_note, and rest_bad to 1 when a test failed or a program died.
rest_end() {
  rest_note="" rest_bad=0
  [ -n "${rest_pid:-}" ] || return 0
  wait "$rest_pid" "$rest_built_pid" 2> /dev/null
  rest_said rest-tests "the rest of the edited crates' own tests"
  rest_said rest-built "the rest of the programs built here"
}
# for_memory CRATE/PROGRAM GB: tells the pool that this program was ended for memory, and that this check judges it: without the file it takes any such end (of a linker, say) for no verdict.
for_memory() { mkdir -p "$CARGO_TARGET_DIR/bar" && echo "$1 $2" >> "$CARGO_TARGET_DIR/bar/killed-for-memory"; }
# rest_again RUN CRATE/PROGRAM: a program of this run that the kernel ended for memory had it beside the proofs and other programs, so its tests without an answer are asked once more, alone, when the proofs and clippy have
# ended. No second try of a red test: these had none. True when each of them passes; any other end, one by the limit too, leaves the program red. (30 December: a check of 32 GB ended a program that held 14.)
rest_again() {
  local again=() exe="" d src names envs n r=0 t0 log="$logs/$1.again.log" limit=(python3 "$here/fair_limit.py" --cores "$jobs" "$RED_TEST_S")
  mapfile -t again < <(python3 "$top/ci/rest_tests.py" again "$logs/metadata.json" "$logs/$1.log" "$2")
  [ ${#again[@]} -gt 1 ] || return 1
  while others_work; do sleep 1; done
  t0=$(ms_now)
  if [ "$1" = rest-built ]; then
    IFS=$'\t' read -r exe d src names < <(awk -F'\t' -v e="${again[0]}" '$1 == e' "$logs/rest-built.tsv")
    [ -n "$exe" ] || return 1
    mapfile -d '' envs < "$d/env"
    (cd "$(cat "$d/cwd")" && exec env -i RUST_TEST_THREADS=4 "${envs[@]}" "${limit[@]}" "$exe" --exact "${again[@]:1}") > "$log" 2>&1 < /dev/null || r=$?
  else
    env -u CARGO_MAKEFLAGS -u MAKEFLAGS RUST_TEST_THREADS=4 "${limit[@]}" \
      cargo test --no-fail-fast --manifest-path "$ws/Cargo.toml" "${rest_crates[@]}" --tests -- --exact "${again[@]:1}" > "$log" 2>&1 < /dev/null || r=$?
  fi
  again_said="$((${#again[@]} - 1)) tests without an answer asked once more, alone, in $(secs_since "$t0") s"
  echo "== test: $2: ended for memory beside the proofs; its $again_said (exit $r)"
  grep -vE '^test .* ok$' "$log" | tail -n 100
  [ "$r" -eq 0 ] || return 1
  for n in "${again[@]:1}"; do grep -qxF -e "test $n ... ok" -e "test $n - should panic ... ok" "$log" || return 1; done
}
# rest_said RUN WHAT: what a run of the two said, for the lane.
rest_said() {
  [ -e "$logs/$1.log" ] || return 0
  local n how="" passed=0 why="" bad="" mains="" ours prog r gb names oom again_said
  oom=$(oom_kills)
  [ -n "$oom" ] && [ "$oom" = "${oom_before:-}" ] && oom=0 || oom=1  # 0: nothing was ended for memory since these began
  while read -r n how; do
    case $n in
      passed) passed=$how ;;
      stopped) why=", then the proofs and clippy had ended" ;;
      broken) why=", and it did not go on: $how" ;;
      failed)
        if ours=$(rest_of_main "$1" "${how%% *}"); then mains+="${mains:+, }$ours"; continue; fi
        rest_bad=1 bad+="${bad:+, }${how%% *} (rc 101)"; echo "${how%% *} (rc 101): $(tr ' ' '\n' <<< "${how#* }" | name_list)" | fail_lines test ;;  # in the words of the lane's other reds, by which the lander knows one of main's
      died)
        again_said=""
        read -r prog r gb names <<< "$how"
        [ "$r" -ne 137 ] || for_memory "$prog" "$gb"
        if ours=$(rest_of_main "$1" "$prog" "$r"); then mains+="${mains:+, }$ours"; continue; fi
        if [ "$r" -eq 137 ] && rest_again "$1" "$prog"; then why+=", $prog ended for memory beside the proofs$([ "$gb" = - ] || echo ", the largest process of this run at $gb GB"), its $again_said: all passed"; continue; fi
        names=$(tr ' ' '\n' <<< "$names" | name_list)
        rest_bad=1 bad+="${bad:+, }$prog (rc $r)"
        if [ "$r" -eq 137 ]; then how="KILLED FOR MEMORY"; elif [ "$r" -gt 128 ]; then how="ended by signal $((r - 128))"; else how="ended by itself with exit $r"; fi
        why+=", $prog $how$([ "$r" -ne 137 ] || [ "$gb" = - ] || echo ", the largest process of this run at $gb GB"), at work: $names${again_said:+, its $again_said: again without a pass}"
        echo "$prog (rc $r): $names" | fail_lines test ;;
      outside)
        read -r prog r gb names <<< "$how"
        why+=", $prog was killed from outside, at work: $(tr ' ' '\n' <<< "$names" | name_list)"
        echo "LONG-NOW: ${prog}: killed from outside, not for its memory, so nobody has judged its other tests; at work: $(tr ' ' '\n' <<< "$names" | name_list)" | tee -a "$logs/long-now.txt" ;;
      long)
        echo "LONG-NOW: ${how%% *}: for over a minute at work, not ended when this check had nothing else to do, and not known as long by main's costs: $(tr ' ' '\n' <<< "${how#* }" | name_list)" | tee -a "$logs/long-now.txt" ;;
    esac
  done < <(python3 "$top/ci/rest_tests.py" judge "$logs/metadata.json" "$logs/$1.log" "$(cat "$logs/$1.rc" 2> /dev/null || echo 1)" "$top/ci/main_test_costs.tsv" "$oom" || echo "broken its judge ended without a word")
  [ -z "$bad" ] || grep -vE '^test .* ok$' "$logs/$1.log" | tail -n 300
  rest_note+="; $2, beside the proofs: $passed passed$why${mains:+, red on main too: $mains}${bad:+, FAILED: $bad}"
}
# rest_of_main RUN CRATE/PROGRAM [RC]: true when every red test of this program is main's, or its death by RC, by the rule for the chosen ones (bin_state: the same message on main at the base, or a red-fix beside main's other reds). Prints them.
rest_of_main() {
  local log="$logs/$1.${2//\//.}.part" exc record=${CORAL_MAIN_RECORD:-${CI_CACHE_DIR:-$(dirname "$CARGO_TARGET_DIR")/ci-cache}/main-red.json}
  python3 "$top/ci/rest_tests.py" part "$logs/metadata.json" "$logs/$1.log" "$2" > "$log" || return 1
  if [ "${redfix:-0}" -eq 1 ] && exc=$(python3 "$here/main_red_tests.py" judge --main "$CORAL_MAIN_FAILED" --package "${2%/*}" --rc 101 --log "$log"); then
    sed -n 's/^excused: //p' <<< "$exc" | paste -sd ' '
    return 0
  fi
  [ -s "$record" ] && exc=$(python3 "$here/main_red_tests.py" mains --record "$record" --base "$base" --repo "$top" --package "${2%/*}" --program "${2#*/}" --rc "${3:-101}" --log "$log" --changed "$logs/changed.txt") || return 1
  sed -nE 's/^mains: (.*), red in (.*)$/\1 (\2)/p' <<< "$exc" >> "$logs/mains-own-cargo.txt"
  sed -nE 's/^mains: (.*), red in .*$/\1/p' <<< "$exc" | paste -sd ' '
}
# others_work: the proofs or clippy of this check still run. Not the look at the planted faults behind the proofs, nor the lints: both wait for this lane.
others_work() {
  [ -n "$lane_dir" ] || return 1
  [ -e "$lane_dir/clippy.done" ] || return 0
  [ ! -e "$lane_dir/verus.done" ] && [ ! -e "$logs/ghost-proofs-over" ]
}
# outside_wait PID: waits for them so long.
outside_wait() {
  local at=$SECONDS st on
  while kill -0 "$1" 2> /dev/null; do
    on=0
    for st in verus clippy; do [ -z "$lane_dir" ] || [ -e "$lane_dir/$st.done" ] || on=1; done
    if [ "$on" = 0 ] && [ $((SECONDS - at)) -ge "$OUTSIDE_S" ]; then
      kill -TERM "$(cat "$logs/outside.pid")" 2> /dev/null  # `timeout`, which passes it on to all that it started
      break
    fi
    sleep 0.2
  done
  wait "$1" 2> /dev/null
}
# doc_examples CRATE...: their doc examples, in the lane's own target directory; its exit code and seconds go to doc.rc.
# A stable rustdoc passes a `compile_fail,E0624` example on any compile error, whatever code it names. So rustdoc alone gets RUSTC_BOOTSTRAP=1, as
# ci/main_tests_run.py gives it on main (for all of cargo, build scripts that watch it would rebuild their crates).
doc_examples() {
  local c t0 r=0 args=()
  t0=$(ms_now)
  for c in "$@"; do args+=(-p "$c"); done
  printf '#!/bin/bash\nRUSTC_BOOTSTRAP=1 exec %q "$@"\n' "${RUSTDOC:-rustdoc}" > "$logs/rustdoc" && chmod +x "$logs/rustdoc"
  RUSTDOC="$logs/rustdoc" timeout -k 5 "$DOC_S" cargo test --doc --no-fail-fast --manifest-path "$ws/Cargo.toml" "${args[@]}" > "$logs/doc.log" 2>&1 < /dev/null || r=$?
  echo "$r $(secs_since "$t0")" > "$logs/doc.rc"
}
# test_record CODE SECS NOTE: the test lane's row, with the PR's Python suites (step_test's py-suites run) folded in:
# waits for them, prints their log, fails the row when one failed, and names what ran, what failed and what the cap left.
test_record() {
  local code=$1 lsecs=$2 note=$3 r=1 ps=0 n left bad py="" et no_answer=${gate_cut:-0} mains=""
  : > "$logs/test-built"  # also when the lane built nothing: the pretend card's build waits for this
  [ "$code" != 0 ] || rest_begin  # when the lane chose no program at all
  rest_end
  [ "$rest_bad" = 0 ] || [ "$code" = - ] || code=1
  note+=$rest_note
  wait "$py_pid" 2> /dev/null
  read -r r ps < "$logs/py-suites.rc" 2> /dev/null || { r=1 ps=0; }
  local n1 n2
  n1=$(grep -cE '^py-suites: rc -?[0-9]+ in ' "$logs/py-suites.log" 2> /dev/null)
  n2=$(grep -cE '^ci-tests: ci/[^:]+: ([0-9]+ tests in|import failed)' "$logs/ci-tests.log" 2> /dev/null)
  n=$(( ${n1:-0} + ${n2:-0} ))
  left=$(sed -n 's/^\(py-suites\|ci-tests\): left to coral-main-tests: \([^ ]*\).*/\2/p' "$logs/py-suites.log" \
    "$logs/ci-tests.log" 2> /dev/null | paste -sd' ')
  bad=$( { sed -n 's/^py-suites: FAILED: //p' "$logs/py-suites.log"
           sed -nE 's/^ci-tests: (ci\/[^:]+): (.* FAILED|import failed.*)$/\1/p' "$logs/ci-tests.log"; } 2> /dev/null |
         paste -sd' ')
  echo "== test: Python suites (ci/run_ci_tests.py and ci/py_suites.py, --cap 30; rc $r, $ps s)"
  grep -hE '^(py-suites|ci-tests): ' "$logs/ci-tests.log" "$logs/py-suites.log" 2> /dev/null
  [ -z "$bad" ] || grep -hvE '^(py-suites|ci-tests): ' "$logs/ci-tests.log" "$logs/py-suites.log" 2> /dev/null
  # A red test of these that is red on the merge base too, with the same words, is main's, as in the lint lane: a check of ten minutes was lost to a test of 3 ms that main had broken a minute before its merge base.
  if [ "$r" -ne 0 ] && [ "$(cat "$logs/ci-tests.rc" 2> /dev/null)" = 0 ] && grep -q '^py-suites: FAILED: ' "$logs/py-suites.log"; then
    if mains_own py-suites; then r=0; fi
    echo "== test: Python suites: their red tests on the merge base ${base:0:12}, alone"
    cat "$logs/py-suites.base"
    sed -nE "s/^NOTE: (\S+::[^ ]+) .*fails identically on the merge base .*/\1/p" "$logs/py-suites.base" > "$logs/mains-own-py.txt"
    [ ! -s "$logs/mains-own-py.txt" ] || mains="; MAIN'S OWN: $(sort -u "$logs/mains-own-py.txt" | name_list)"
    [ "$r" -ne 0 ] || bad=""
  fi
  py="$mains; Python suites: $n run in $ps s${bad:+, FAILED: $bad}${left:+; over the 30 s cap, left to coral-main-tests: $left}"
  py+=$(sed -nE 's/^py-suites: rc .*: python3 ([^ ]+) \(a part: (.*)\)$/; of \1: \2/p' "$logs/py-suites.log" 2> /dev/null | tr -d '\n')
  [ "$n" -gt 0 ] || [ -n "$left" ] || [ "$r" -ne 0 ] || py="; Python suites: none selected"
  [ "$r" -eq 0 ] || [ -n "$bad" ] || py+=" (ci/py_suites.py exit $r, see $logs/py-suites.log)"
  [ "$r" -eq 0 ] || suite_failures "$logs/ci-tests.log" "$logs/py-suites.log" | fail_lines test
  [ "$r" -eq 0 ] || [ "$code" = - ] || code=1
  wait "$fd_pid" 2> /dev/null
  read -r r ps < "$logs/fake-driver.rc" 2> /dev/null || { r=1 ps=0; }
  if [ "$r" != - ]; then
    echo "== test: the fake-driver programs that this request edits (coral/tests/fake-driver/run.sh --most 5; rc $r, $ps s)"
    cat "$logs/fake-driver.log"
    left=$(sed -n 's/^fake-driver: left: //p' "$logs/fake-driver.log" | paste -sd';')
    case $r in
      0) py+="; edited fake-driver programs: $(sed -n 's/^fake-driver: ok: //p' "$logs/fake-driver.log" | grep . || echo "none run") in $ps s" ;;
      3)  # a limit stopped its build or its tests, and none had failed: a red lane all the same, below
        py+="; edited fake-driver programs: CUT, none failed, in $ps s"
        { sed -n 's/^.*fake-driver: CUT: /FAKE-DRIVER-CUT: /p' "$logs/fake-driver.log" | grep . ||
          echo "FAKE-DRIVER-CUT: stopped at a limit, see $logs/fake-driver.log"; } >> "$logs/cuts.test"
        no_answer=1 ;;
      *) py+="; edited fake-driver programs: FAILED in $ps s"
        echo "fake-driver: $(grep -m1 -E '^(error|fake-driver: FAILED|test .* FAILED)' "$logs/fake-driver.log" || echo "exit $r, see $logs/fake-driver.log")$(
          awk '/^error/ { e = 1 } e && /^ *--> / { sub(/^ *--> /, ""); print " (" $0 ")"; exit }' "$logs/fake-driver.log")" | fail_lines test
        [ "$code" = - ] || code=1 ;;
    esac
    left=${left:+; left to coral-main-fake-driver: $left}
    py+="$(sed -n 's/^fake-driver: longer: /; LONGER, look at it: /p' "$logs/fake-driver.log" | head -n 1)$left"
  fi
  if [ -s "$logs/fix-by-run-sh.tsv" ] && ! red_fix_fake; then
    [ "$code" = - ] || code=1
  fi
  if [ -n "$outside_pid" ]; then
    outside_wait "$outside_pid"
    read -r r ps < "$logs/outside.rc" 2> /dev/null || { r=1 ps=0; }
    echo "== test: the outside crates that name an edited type (external_build.sh --check $outside; rc $r, $ps s)"
    cat "$logs/outside.log"
    if [ "$r" -eq 0 ]; then
      py+="; the outside crates that it edits or that name an edited type compile, in $ps s: $outside ($(sed -n 's/^external: \([0-9]* planted faults compile\)$/\1/p' "$logs/outside.log" | grep . || echo "no planted fault was compiled"))"
    elif { [ "$r" -eq 124 ] || [ "$r" -eq 137 ] || [ "$r" -eq 143 ]; } && ! grep -qE '^error(\[E[0-9]+\])?:' "$logs/outside.log"; then
      py+="; the outside crates that it edits or that name an edited type: left to coral-main-quick, not compiled after $ps s: $outside"
      ! grep -q '^external: the outside crates .* build against the public API$' "$logs/outside.log" || py+=" (the crates compile; the planted faults had no answer and are left to coral-main-external)"
    else
      py+="; an outside crate that it edits or that names an edited type FAILED to compile in $ps s"
      echo "tests/external: $(grep -m1 -E '^error' "$logs/outside.log" || echo "exit $r, see $logs/outside.log")$(
        awk '/^error/ { e = 1 } e && /^ *--> / { sub(/^ *--> /, ""); print " (" $0 ")"; exit }' "$logs/outside.log")" | fail_lines test
      [ "$code" = - ] || code=1
    fi
  fi
  if [ -n "$doc_pid" ]; then
    wait "$doc_pid" 2> /dev/null
    read -r r ps < "$logs/doc.rc" 2> /dev/null || { r=1 ps=0; }
    echo "== test: the doc examples of ${doc_crates[*]} (cargo test --doc; rc $r, $ps s)"
    cat "$logs/doc.log"
    bad=$(sed -n 's/^test \(.*\) \.\.\. FAILED$/doc example: \1/p' "$logs/doc.log")
    if [ "$r" -eq 0 ]; then
      py+="; doc examples of ${doc_crates[*]}: $(awk '/^test result: ok/ { n += $4 } END { print n + 0 }' "$logs/doc.log") passed in $ps s"
    elif [ -z "$bad" ] && { [ "$r" -eq 124 ] || [ "$r" -eq 137 ]; }; then
      py+="; doc examples of ${doc_crates[*]}: left to coral-main-tests, not done after $DOC_S s"
    else
      py+="; doc examples of ${doc_crates[*]} FAILED in $ps s"
      echo "${bad:-doc examples: exit $r, see $logs/doc.log}" | fail_lines test
      [ "$code" = - ] || code=1
    fi
  fi
  # Every test target and every file with tests that the diff adds or edits has run, or the lane fails (a failed build,
  # code over 1, ran none).
  if [ "$code" = 0 ] || [ "$code" = 1 ]; then
    printf '%s\n' "${!tsc[@]}" "${!pm[@]}" > "$logs/scoped-crates.txt"
    if et=$(BAR_HEAD="$own_head" CORAL_PR_BODY="${CORAL_PR_BODY:-}" BAR_CHANGED_FILE="$logs/changed.txt" python3 -c "$edited_targets_py" "$logs/metadata.json" "$ws" "$wsp" "$logs/ran-targets.tsv" \
      "$logs/left-targets.tsv" "$logs/scoped-crates.txt" "$here" "$logs/ran-binaries.tsv" "$logs/fake-driver.log" 2> "$logs/edited-targets.err"); then
      left=$(sed -n 's/^left\t//p' <<< "$et" | paste -sd';')
      bad=$(sed -n 's/^missing\t//p' <<< "$et")
      [ -z "$left" ] || note+="; edited tests left to coral-main-tests: $left"
      left=$(sed -n 's/^ignored\t//p' <<< "$et")
      [ -z "$left" ] || note+="; $(sed 's/^[^:]*: //' <<< "$left" | wc -w) ignored tests in edited files, run by nothing here: $(paste -sd';' <<< "$left")"
    else
      cat "$logs/edited-targets.err"
      bad="unknown: the check itself failed (see $logs/edited-targets.err)"
    fi
    if [ -n "$bad" ]; then
      code=1 note+="; EDITED TESTS THAT DID NOT RUN: $(paste -sd';' <<< "$bad")"
      sed 's/^/edited tests did not run: /' <<< "$bad" | fail_lines test
    fi
  fi
  # The tests of an edited module that this check left to main, by name (ci/unasked_tests.py): it judges nothing, and without an answer it says so.
  # Not when cut tests of this very head are asked again: its last check said it.
  local ut
  ut=$(git -C "$ws" rev-parse --show-toplevel)/ci/unasked_tests.py
  if { [ "$code" = 0 ] || [ "$code" = 1 ]; } && [ -z "${ask_again:-}" ] && [ -f "$ut" ]; then
    python3 "$ut" "$logs/metadata.json" "$ws" "$logs/changed.txt" "$logs" > "$logs/unasked.txt" 2> "$logs/unasked.err" ||
      echo "not known: $(tail -n 1 "$logs/unasked.err")" > "$logs/unasked.txt"
  fi
  [ "$lsecs" = 0 ] && lsecs=$(secs_since "$t")  # the lane ran only the Python suites
  # A step that its limit cut makes the lane red too, and the row begins with it, also beside a failure: the author's mail and the status show its
  # beginning. cut-only: nothing else is red, so everything else left the code at 0 (not when no failure is listed: a build, or a suite that crashed,
  # may list none). The red stands on no_answer alone; the file has only the words.
  # That holds with BAR_ALL_TESTS=1, and in a request's check for its own, new and gate tests (gate_cut). The fake driver's cut is no red there: main's own runs ask that too, on its newest commit, and the row names it as left to them.
  if [ "$no_answer" = 1 ]; then
    r="$(cut -d: -f1 "$logs/cuts.test" | sort -u | paste -sd+)"
    if [ "$own_only" = 1 ] && [ "${gate_cut:-0}" = 0 ]; then note="CUT AT ITS LIMIT, LEFT TO MAIN: $r; $note"
    elif [ "$code" = 0 ]; then code=1 note="CUT AT ITS LIMIT, SO RED; nothing else failed: $r; $note"; : > "$logs/cut-only"
    else note="CUT AT ITS LIMIT, SO RED: $r; $note"; fi
  fi
  record test "$code" "$lsecs" "$note$py"
}

step_test() {
  t=$(ms_now)
  gate test || return 0
  if [ "$sel_rc" -ne 0 ]; then
    record test 1 0 "not run: selection failed"
    return 0
  fi
  # Post-merge crates (ci/bar_postmerge_crates.txt, one crate per line): their census and integration suites run in
  # coral-main-tests' push shards after merge, even when the diff edits them. A missing file leaves none. The PR's
  # own tests are still pre-merge evidence: the test modules the diff adds or edits in such a crate run here, by
  # their module path as a libtest filter (pm_test_scope below), under the same per-binary cap.
  local -A pm=() hskip=() hown=() mt=() mtt=() tsc=() pm_items=()
  : > "$logs/ran-targets.tsv"
  : > "$logs/left-targets.tsv"
  : > "$logs/ran-binaries.tsv"
  local doc_pid="" doc_crates=() outside="" outside_pid="" typed=""
  local c n how tier pmf top e tcrates=() pm_left="" pm_own="" pm_called="" skip_note="" hl
  for c in "${!mscoped[@]}"; do tsc[$c]=1; done
  top=$(git -C "$ws" rev-parse --show-toplevel 2> /dev/null)
  # The PR's own Python suites (ci/py_suites.py: a changed script's sibling test_*.py, a changed test_*.py, a
  # `# bar-reads` match, a suite that quotes a message the diff takes away; all but the bar-reads ones, --edited, unless BAR_ALL_TESTS asks for all), side by side
  # with the crates' tests, each under the 30 s cap by the seconds this host measured
  # (a suite over it, or stopped at it on its first run here, is left to coral-main-tests' py-suites job and printed as
  # such); test_record folds their verdict
  # into this lane's row. An unguarded `import tomllib` in a ci/ script shows only there.
  local edited_only=()
  [ "$own_only" = 0 ] || edited_only=(--edited)
  # others-over: the file that says that the proofs and clippy have ended (others_work). As long as it is not there, what a cap has left goes on: the suites here, the crates' tests below.
  local over_pid
  rm -f "$logs/others-over"
  (while kill -0 "$$" 2> /dev/null && others_work; do sleep 0.5; done; ! kill -0 "$$" 2> /dev/null || : > "$logs/others-over") > /dev/null 2>&1 &  # `$$`: the check itself, so that nothing of it goes on behind one that was killed
  over_pid=$!
  ( t0=$(ms_now); r=0
    : > "$logs/py-suites.log"
    # the ci/ suites (ci/run_ci_tests.py: a changed ci/<name>.py's test_<name>.py, an edited suite, test_py310.py for
    # any ci/*.py edit), without cargo on PATH as on coral-main-tests' tools runners, in one process, beside the rest (ci/py_suites.py), each list under the 30 s cap
    echo 0 > "$logs/ci-tests.rc"
    if [ -f "$top/ci/run_ci_tests.py" ]; then
      ( python3 "$top/ci/run_ci_tests.py" --base "$base" ${edited_only[@]+"${edited_only[@]}"} --cap 30 --hide-cargo > "$logs/ci-tests.log" 2>&1 < /dev/null
        echo $? > "$logs/ci-tests.rc" ) &
    fi
    if [ -f "$top/ci/py_suites.py" ]; then
      # its measured seconds per suite: this host's cache beside the other bar caches, never the tree
      PY_SUITE_COSTS=${PY_SUITE_COSTS:-${CI_CACHE_DIR:-$(dirname "$CARGO_TARGET_DIR")/ci-cache}/py_suite_seconds.tsv} \
        python3 "$top/ci/py_suites.py" --base "$base" ${edited_only[@]+"${edited_only[@]}"} --cap 30 --beside "$logs/others-over" -j 4 > "$logs/py-suites.log" 2>&1 < /dev/null || r=1
    else
      echo "py-suites: no Python suite selected (no ci/py_suites.py in this tree)" > "$logs/py-suites.log"
    fi
    wait
    [ "$(cat "$logs/ci-tests.rc" 2> /dev/null)" = 0 ] || r=1
    echo "$r $(secs_since "$t0")" > "$logs/py-suites.rc" ) &
  local py_pid=$!
  # A check takes 2 to 4 minutes, and heavy tests run behind the merge. So the tests under the fake-driver cfg (coral-main-quick's fake-driver
  # jobs), the readers' suites and the named tests of other crates (affected.py's lane_tests_left=; coral-main-tests) run on main alone; the watcher names the commit
  # that breaks one. Few requests fail on either: the fake driver stops about 1 in 100, the other crates' tests 1 in 250.
  # But the fake driver's programs that the request itself edits run here, beside the rest: its own tests, as those of any other crate.
  # Five or fewer take about 2 minutes in the middle and 4 at the 90th percentile, and 1 such run in 20 is red. run.sh says which programs the diff selects and
  # names those that it leaves; nothing is decided here. `-`: it has no word on this diff.
  local fdrun="$ws/tests/fake-driver/run.sh" own_fd=()
  # A file that the request's text says ran in the pool at this very head is not built for again here (an edit of the lowest crates and one such file
  # builds 79 crates: over 300 s beside the other lanes, 103 s alone). edited_targets_py reads the same line, and names the log in the row.
  local ran_there; ran_there=$(sed -nE "s/^edited-tests-ran: (.+) at $own_head, log [^[:space:]]+[[:space:]]*\$/\1/p" <<< "${CORAL_PR_BODY:-}" | tr -s ' ' '\n')
  # Test files alone: of any other edit run.sh says what is left to main.
  mapfile -t own_fd < <(sed '/^$/d' "$logs/changed.txt" | grep -vxFf <(grep -E '^coral/.+/tests/.+\.rs$' <<< "$ran_there"))
  # Of main's red tests that an exact revert asks, and of those that a red-fix is to cure, those of a program that cargo starts for run.sh alone (its feature only-by-run-sh) run by it: `<crate>/<program>=`, tab, the program's file.
  # The ones that a red-fix names go into $logs/fix-by-run-sh.tsv (crate/program, test, file), which red_fix_fake judges. (Cargo refused the whole build for such a name, and the check was red beside a green run of that very test.)
  local f v; local -A by_run_sh=()
  : > "$logs/fix-by-run-sh.tsv"
  if [ "$reverts" = 1 ] || [[ ",${CORAL_PR_LABELS:-}," == *,red-fix,* ]] || [ -n "${CORAL_FIX_NOW:-}" ]; then
    while IFS=$'\t' read -r c f; do
      if [ "$reverts" = 1 ]; then
        [[ ",${CORAL_RED_TESTS:-}" != *",$c"* ]] || by_run_sh[$c]=$f own_fd+=("$f")
        continue
      fi
      by_run_sh[$c]=$f
      while IFS= read -r v; do
        printf '%s\t%s\t%s\n' "${c%=}" "${v#*::}" "$f" >> "$logs/fix-by-run-sh.tsv"
        grep -qxF -e "$f" <(printf '%s\n' ${own_fd[@]+"${own_fd[@]}"} "$ran_there") || own_fd+=("$f")
      done < <(red_tests rust | grep -F -e "${c%=}::" | awk -v c="${c%=}::" 'index($0, c) == 1')
    done < <(python3 -c '
import json, os, sys
top = os.path.realpath(sys.argv[2])
for p in json.load(open(sys.argv[1]))["packages"]:
    for t in p["targets"]:
        if "only-by-run-sh" in (t.get("required-features") or []):
            print(p["name"] + "/" + t["name"] + "=", os.path.relpath(os.path.realpath(t["src_path"]), top), sep="\t")
' "$logs/metadata.json" "$(git -C "$ws" rev-parse --show-toplevel)")
  fi
  # It begins when this lane's own builds have ended, for it stands on them: they share one folder (tests/fake-driver/pretend_build.sh), and 46 crates are left of 212.
  local test_lane_pid=$BASHPID
  ( t0=$(ms_now) r=-
    if [ -f "$fdrun" ] && [ ${#own_fd[@]} -gt 0 ]; then
      while [ ! -e "$logs/test-built" ] && kill -0 "$test_lane_pid" 2> /dev/null; do sleep 0.2; done
      t0=$(ms_now) r=0
      # What only a run by hand on a card uses has its compile in the clippy step.
      FAKE_DRIVER_BY_HAND=0 bash "$fdrun" --most 5 --edited "${own_fd[@]}" > "$logs/fake-driver.log" 2>&1 < /dev/null || r=$?
      [ "$r" != 0 ] || ! grep -q '^fake-driver: not run' "$logs/fake-driver.log" || r=-
    fi
    echo "$r $(secs_since "$t0")" > "$logs/fake-driver.rc" ) &
  local fd_pid=$!
  pmf="$top/ci/bar_postmerge_crates.txt"
  if [ -f "$pmf" ]; then
    while read -r c _; do case "$c" in '' | '#'*) ;; *) pm[$c]=1 ;; esac; done < "$pmf"
  fi
  # A request's check runs its own tests alone, so every crate goes by the rule of that list.
  if [ "$own_only" = 1 ]; then for c in ${packages[@]+"${packages[@]}"}; do pm[$c]=1; done; fi
  # Module-scoped crates: the library's unit tests under the edited modules (module_tests=, `*` every one) and the
  # integration targets module_test_targets= names (`*` every one).
  IFS=';' read -r -a e <<< "$(field module_tests)"
  for c in ${e[@]+"${e[@]}"}; do [ -z "$c" ] || mt[${c%%:*}]=${c#*:}; done
  IFS=';' read -r -a e <<< "$(field module_test_targets)"
  for c in ${e[@]+"${e[@]}"}; do [ -z "$c" ] || mtt[${c%%:*}]=${c#*:}; done
  # Reader crates (affected.py's readers=: their tests read a changed file at run time): coral-main-tests runs them.
  local rl_lib=""
  [ ${#readers[@]} -eq 0 ] || skip_note+="; reader crates left to coral-main-tests: ${readers[*]}"
  for c in ${packages[@]+"${packages[@]}"}; do
    if [ -z "${pm[$c]+x}" ]; then tcrates+=("$c"); continue; fi
    local d="" scope pf pt pw secs n prog
    for e in "${package_dirs[@]}"; do [ "${e%%=*}" != "$c" ] || d=${e#*=}; done
    scope=$(pm_test_scope "$d")
    IFS='|' read -r pf pt pw <<< "$scope"
    # A helper that no program has the name of (tests/support/x.rs) is run by tests that call it: one for each function of its file on the way to the edit, CALLED_MOST of them and as many more as fit in CALLED_ROOM_S, and in as many programs as run at once: else a
    # wrong count in one passes the check. Each has a run of its own, first, up to OWN_TEST_S.
    if [ -z "$pw" ] && [ -d "$ws/$d/tests" ]; then
      if CALLED_SKIP=",$pt," CALLED_MOST_S=$OWN_TEST_S own_tests "$wsp$d" '*' < /dev/null > "$logs/helper-items.$c" 2> "$logs/helper-items.$c.err"; then
        local asked_n=0 asked_s=0 unseen=0 k
        while read -r how secs n prog k; do
          if [ "$how" = unseen ]; then unseen=$((unseen + 1)); continue; fi
          [ "$secs" -ge "$CALLED_LEAST_S" ] || secs=$CALLED_LEAST_S
          if [ "$k" -gt 0 ]; then [ "$asked_n" -lt "$CALLED_MOST" ] || [ $((asked_s + secs)) -le "$CALLED_ROOM_S" ] || { unseen=$((unseen + k)); continue; }
          else [ "$asked_n" -lt "${BAR_TEST_PARALLEL:-3}" ] || continue; fi
          asked_n=$((asked_n + 1)) asked_s=$((asked_s + secs))
          pm_items[$c]+="$c/$prog=$n"$'\n'
        done < "$logs/helper-items.$c"
        [ "$unseen" -eq 0 ] || skip_note+="; WAYS TO AN EDITED HELPER that no test runs here: $unseen of $c, main's (helper-items.$c)"
      else
        pw="which programs call an edited helper is not known, see $logs/helper-items.$c.err"
      fi
    fi
    [ -z "${pm_items[$c]:-}" ] || pm_called+="${pm_called:+, }$(paste -sd' ' <<< "${pm_items[$c]%$'\n'}")"
    if [ -z "$pf$pt$pw" ]; then pm_left+=" $c"; continue; fi
    tcrates+=("$c") tsc[$c]=1 mt[$c]=$pf mtt[$c]=$pt
    [ -z "$pw" ] || mt[$c]="*" mtt[$c]="*"
    pm_own+="${pm_own:+; }$c: ${pw:-the tests the diff adds or edits (unit: ${pf:-none}; integration: ${pt:-none})}"
  done
  [ -z "$pm_left" ] || skip_note+="; the diff edits no test of these crates, theirs are left to coral-main-tests:$pm_left"
  [ -z "$pm_own" ] || skip_note+="; own tests run: $pm_own"
  [ -z "$pm_called" ] || skip_note+="; a test that calls an edited helper, in the quickest programs that have one: $pm_called"
  # Named tests (affected.py's lane_tests=: the request's own files that need a feature, and config/consumers's [claim] items, each up to 60 s; the
  # tests of other crates are printed by affected.py as left to coral-main-tests): grouped by crate, features, target and filter kind, one cargo
  # test each, run like the other binaries under the cap with their own filter. An item of a crate whose whole suite
  # runs here (edited, neither module-scoped nor post-merge) is covered by it.
  # not_run I NAMES..: the items of these tests of run I's program, for the summary's NOT RUN line.
  not_run() {
    local o=${of[$1]:-$1} c k t f="" n
    shift
    IFS=$'\t' read -r c k t <<< "${tgts[$o]}"
    [ -z "${lnamed[$o]:-}" ] || IFS='|' read -r _ f _ <<< "${lnamed[$o]}"
    case "$k" in test) t=/$t ;; bin | example) t=/$k:$t ;; *) t="" ;; esac
    for n in "$@"; do echo "$c${f:+[$f]}$t=$n"; done >> "$logs/not-run.txt"
  }
  # fix_tests: what this red-fix is to cure (header), into $logs/fix-tests.tsv (named or reached, crate, program or `-` for its library, test) and among the named tests.
  fix_tests() {
    local v c p t how=named reach
    : > "$logs/fix-tests.tsv"
    [[ ",${CORAL_PR_LABELS:-}," == *,red-fix,* ]] || [ -n "${CORAL_FIX_NOW:-}" ] || return 0
    if [ -n "$(red_tests none)" ]; then
      echo "RED-FIX: its text says that it cures no test" > "$logs/red-fix.txt"
      return 0
    fi
    v=$(red_tests check)
    if [ -n "$v" ]; then
      c=${v%%[, ]*} t=""
      [[ "$c" != coral-* || " ${packages[*]-} " == *" $c "* ]] || t="; $c is not edited here, so main is the first to ask it again"
      echo "RED-FIX: the red it cures is no test, by its check-red line: $v$t" > "$logs/red-fix.txt"
      return 0
    fi
    mapfile -t e < <(red_tests rust)
    [ ${#e[@]} -gt 0 ] || [ -z "$(red_tests tool)" ] || return 0  # tool tests alone: the lint lane says it
    if [ ${#e[@]} -eq 0 ]; then
      how=reached
      reach=" $(tr ' ' '\n' <<< "$(field lane_tests) $(field lane_tests_left)" | sed -E 's/:([0-9.]+s|features)$//' | paste -sd' ') "
      IFS=+ read -r -a e <<< "${CORAL_FIX_NOW:-}"
    fi
    for v in ${e[@]+"${e[@]}"}; do
      c=${v%%/*} p=${v#*/}
      if [ "$how" = named ]; then t=${p#*::} p=${p%%::*}; else t=${p#*=} p=${p%%=*}; fi
      [ "$p" != "${c//-/_}" ] || p=-
      [ -z "${by_run_sh["$c/$p="]:-}" ] || continue  # run.sh's to run, and red_fix_fake's to judge
      v="$c$([ "$p" = - ] || echo "/$p")=$t"
      [ "$how" = named ] || [[ "$reach" == *" $v "* ]] || [[ " ${packages[*]-} " == *" $c "* ]] || continue
      printf '%s\t%s\t%s\t%s\n' "$how" "$c" "$p" "$t" >> "$logs/fix-tests.tsv"
      litems+=("$v")
    done
    [ -s "$logs/fix-tests.tsv" ] || [ -s "$logs/fix-by-run-sh.tsv" ] || echo "RED-FIX: no test that is red on main now is named or reached by this request: name what it cures, \`red-test: <crate>/<program>::<test>\`, or \`red-test: none, <why>\`" > "$logs/red-fix.txt"
  }
  # red_before: what an earlier check of this request showed red (header), behind what a red-fix cures in $logs/fix-tests.tsv (`before`, and the item in a fifth column) and among the named tests.
  # before_line: the summary's word on them. Until they have run they are `not asked`, and so they stay when the lane ends before its programs run.
  local bitems=() bok=() bmain=() bcut=() bred=() bcannot=() bgone=()
  before_line() {
    [ -n "${CORAL_PR_RED_BEFORE+x}" ] || { echo "RED-BEFORE: not known: nobody told this check what an earlier one of this request showed red (CORAL_PR_RED_BEFORE)" > "$logs/red-before.txt"; return 0; }
    [ "$CORAL_PR_RED_BEFORE" != unknown ] || { echo "RED-BEFORE: not known: the earlier checks of this request could not be read" > "$logs/red-before.txt"; return 0; }
    [ ${#bitems[@]} -gt 0 ] || { echo "RED-BEFORE: taken up 0 tests: no earlier check of this request showed one red that has not passed since" > "$logs/red-before.txt"; return 0; }
    local left
    left=$(printf '%s\n' "${bitems[@]}" | grep -vxF -f <(printf '%s\n' "${bok[@]-}" "${bmain[@]-}" "${bcut[@]-}" "${bred[@]-}" "${bcannot[@]-}" "${bgone[@]-}" | sed '/^$/d') | paste -sd' ')
    echo "RED-BEFORE: taken up ${#bitems[@]} tests that an earlier check of this request showed red; passed: ${bok[*]:-none}; red: ${bred[*]:-none}; main has it too: ${bmain[*]:-none}; not ended: ${bcut[*]:-none};" \
      "cannot run here: ${bcannot[*]:-none}; passed over, for no test has the name now: ${bgone[*]:-none}; not asked: ${left:-none}" > "$logs/red-before.txt"
  }
  red_before() {
    local v c p t it named
    if [ -n "${CORAL_PR_RED_BEFORE:-}" ] && [ "$CORAL_PR_RED_BEFORE" != unknown ]; then
      mapfile -t bitems < <(tr '+' '\n' <<< "$CORAL_PR_RED_BEFORE" | awk 'NF && !seen[$0]++')
      if ! python3 "$here/red_tests.py" --before "$logs/metadata.json" "$(field lane_tests)" <<< "$CORAL_PR_RED_BEFORE" > "$logs/red-before.tsv" 2> "$logs/red-before.err"; then
        printf 'cannot\t%s\tits name could not be looked up, see red-before.err\n' "${bitems[@]}" > "$logs/red-before.tsv"
      fi
      while IFS=$'\t' read -r v c p t it named; do
        case $v in
          ask) printf 'before\t%s\t%s\t%s\t%s\n' "$c" "$p" "$t" "$it" >> "$logs/fix-tests.tsv"
            litems+=("$named") ;;
          gone) bgone+=("$c") ;;
          cannot) bcannot+=("$c")
            echo "$c, red in an earlier check of this request, cannot run here: $p" | fail_lines test ;;
        esac
      done < "$logs/red-before.tsv"
    fi
    before_line
  }
  local -a litems=() lkeys=() lleft=()
  local -A lgroup=()
  local it lh ln lc lf lt lk lcovered=0
  read -r -a litems <<< "$(field lane_tests) $(printf '%s ' ${pm_items[@]+"${pm_items[@]}"} | tr '\n' ' ')"
  local -A called=()  # what runs an edited helper has a group, and so a run, of its own
  for it in ${pm_items[@]+"${pm_items[@]}"}; do while read -r n; do [ -z "$n" ] || called[$n]=1; done <<< "$it"; done
  if [ "$reverts" = 1 ]; then  # main's red tests, but for those that went with the landing
    IFS=',' read -r -a e <<< "${CORAL_RED_TESTS:-}"
    for it in ${e[@]+"${e[@]}"}; do
      if [ -n "${by_run_sh["${it%%=*}="]:-}" ]; then
        :  # with the fake-driver programs above
      elif git -C "$ws" grep -qE "\bfn ${it##*[:=]}\b" -- '*.rs'; then litems+=("$it"); else skip_note+="; ${it#*=} went with the landing"; fi
    done
  fi
  fix_tests
  red_before
  # The tests that an earlier check of this head did not end: they alone or, when main has changed since what the request uses (joined.txt), beside the tests of those files. So too beside what an earlier check showed red.
  local asks=() ask_beside=0
  if [ -n "$ask_again" ]; then
    IFS=+ read -r -a asks <<< "$ask_again"
    if [ -s "$logs/joined.txt" ] || grep -q '^before' "$logs/fix-tests.tsv"; then
      ask_beside=1
      mapfile -t asks < <(printf '%s\n' "${asks[@]}" | grep -vxF -f <(awk -F'\t' '{ print $2 ($3 == "-" ? "" : "/" $3) "=" $4 }' "$logs/fix-tests.tsv"))  # what a red-fix is to cure runs first there, with a limit of its own
      mapfile -t litems < <(printf '%s\n' ${litems[@]+"${litems[@]}"} ${asks[@]+"${asks[@]}"} | awk 'NF && !seen[$0]++')
    else litems=("${asks[@]}"); fi
  fi
  # An edited public type of a crate that many use: the quick tests of other crates that name it (ci/type_users.py). Else such an edit passes its check and turns them red on main, for tests of under a second.
  if [ "$own_only" = 1 ] && [ -f "$top/ci/type_users.py" ] && { [ ${#packages[@]} -gt 0 ] || grep -q "/tests/external/" "$logs/changed.txt"; }; then
    if python3 "$top/ci/type_users.py" "$logs/metadata.json" "$ws" "$base" ${packages[@]+"${packages[@]}"} > "$logs/type-users.txt" 2> "$logs/type-users.err" < /dev/null; then
      mapfile -t e < <(sed -n 's/^run\t//p' "$logs/type-users.txt")
      if [ ${#e[@]} -gt 0 ]; then
        typed="${e[*]}"
        litems+=($typed)
        skip_note+="; tests of other crates that name an edited type ($(sed -n 's/^types: //p' "$logs/type-users.err")): $(sed 's/=.*//' <<< "$(printf '%s\n' "${e[@]}")" | paste -sd' ')"
      fi
      n=$(sed -n 's/^left\t//p' "$logs/type-users.txt" | paste -sd';')
      [ -z "$n" ] || skip_note+="; of these left to coral-main-tests: $n"
      # And the crates of tests/external that name one, or that the request edits, have to compile: a workspace of its own, which no other lane builds. In a build folder of its own, so a slot's next check goes on from this one's.
      outside=$(sed -n 's/^outside\t//p' "$logs/type-users.txt")
      if [ -n "$outside" ]; then
        ( t0=$(ms_now) r=0
          timeout --kill-after=5 3600 bash "$here/external_build.sh" --check $outside > "$logs/outside.log" 2>&1 < /dev/null &
          echo $! > "$logs/outside.pid"
          wait $! || r=$?
          echo "$r $(secs_since "$t0")" > "$logs/outside.rc" ) &
        outside_pid=$!
      fi
    else
      skip_note+="; which other crates' tests name an edited type is not known, see $logs/type-users.err"
    fi
  fi
  read -r -a lleft <<< "$(field lane_tests_left)"
  for it in ${litems[@]+"${litems[@]}"}; do
    lh=${it%%=*} ln=${it#*=}
    lc=${lh%%[/[]*} lf="" lt=""
    [[ "$lh" != *"["*"]"* ]] || { lf=${lh#*[}; lf=${lf%%]*}; }
    [[ "$lh" != */* ]] || lt=${lh#*/}
    if [ -z "$lf" ] && [[ " ${tcrates[*]} " == *" $lc "* ]] && [ -z "${tsc[$lc]+x}" ] && [[ " ${asks[*]-} " != *" $it "* ]]; then
      lcovered=$((lcovered + 1))
      continue
    fi
    lk="$lc|$lf|$lt|$([[ "$ln" == *:: ]] && echo module || echo exact)"
    if [ "$ln" = :: ]; then  # a program that died in an earlier check without the name of a test: all of it
      ln="" lk="$lc|$lf|$lt|whole"
      [ -z "${lgroup[$lk]+x}" ] || continue
    fi
    if [ -n "${called[$it]:-}" ]; then
      [ "${called[$it]}" = 1 ] || continue  # named twice
      called[$it]=2 lk="$lc|$lf|$lt|called"
    fi
    [ -n "${lgroup[$lk]+x}" ] || lkeys+=("$lk")
    lgroup[$lk]+=" $ln"
  done
  [ ${#lleft[@]} -eq 0 ] || skip_note+="; ${#lleft[@]} named tests left to coral-main-tests (lane_tests_left= in select.log)"
  [ "$lcovered" -eq 0 ] || skip_note+="; $lcovered named tests covered by their crate's whole suite"
  # The direct dependents whose tests do not run here (header, "Test lane, the direct dependents").
  local dl="" dn
  for c in ${packages[@]+"${packages[@]}"}; do case " ${test_only[*]-} " in *" $c "*) ;; *) dl+=" $c" ;; esac; done
  if dn=$(git -C "$ws" grep -lE '#\[test\]' -- '*.rs' | python3 -c "$dependents_py" "$logs/metadata.json" "$ws" "$dl" \
    "$(printf '%s\n' ${packages[@]+"${packages[@]}"} ${tcrates[@]+"${tcrates[@]}"} | grep -vxF -f <(tr ' ' '\n' <<< "$rl_lib" | sed '/^$/d') | paste -sd' ')" \
    "$rl_lib" "${verus[*]-} ${mscope[*]-}" "${litems[*]-}" 2> "$logs/dependents-left.err"); then
    [ -z "$dn" ] || {
      printf '%s\n' "$dn" > "$logs/dependents-left.txt"
      skip_note+="; $(wc -l <<< "$dn") direct dependents' tests not run here (DEPENDENTS-LEFT)"
    }
  else
    skip_note+="; direct dependents unknown (see $logs/dependents-left.err)"
  fi
  if [ ${#tcrates[@]} -eq 0 ] && [ ${#lkeys[@]} -eq 0 ]; then
    test_record "$([ ${#bcannot[@]} -eq 0 ] && echo 0 || echo 1)" 0 "no crate selected${skip_note}"
    return 0
  fi
  # The heavy tests: skipped by exact name (tier hourly or push), or the whole binary (tier own: its own job after
  # merge). A plan tool or table that cannot be read skips none.
  local nheavy=0
  if [ ${#tcrates[@]} -eq 0 ]; then
    :
  elif hl=$(python3 "$top/ci/main_tests_plan.py" heavy "${tcrates[@]}" 2> "$logs/heavy.err"); then
    while IFS=$'\t' read -r c n _ tier; do
      [ -n "$n" ] || continue
      if [ "$tier" = own ]; then hown[$c]+=" $n "; else hskip[$c]+="$n"$'\n' nheavy=$((nheavy + 1)); fi
    done <<< "$hl"
  else
    skip_note+="; heavy tests not read (main_tests_plan.py heavy failed, see $logs/heavy.err): none skipped"
  fi
  # Build and list: one cargo test for the plain crates, one per module-scoped crate (its targets), each through the
  # capture runner. They run one after another in this lane's target directory (CARGO_TARGET_DIR).
  local host rvar cap="$logs/test-capture" b_rc=0 plain=() runs=() mnote=""
  host=$(rustc -vV 2> /dev/null | sed -n 's/^host: //p')
  rvar="CARGO_TARGET_$(tr 'a-z-' 'A-Z_' <<< "${host:-x86_64-unknown-linux-gnu}")_RUNNER"
  mkdir -p "$cap"
  write_test_runner
  for c in "${tcrates[@]}"; do [ -n "${tsc[$c]+x}" ] || plain+=(-p "$c"); done
  [ ${#plain[@]} -eq 0 ] || runs+=("$(printf '%q ' "${plain[@]}" --tests)")
  for c in "${tcrates[@]}"; do
    [ -n "${tsc[$c]+x}" ] || continue
    local sel=()
    if [[ " $rl_lib " == *" $c "* ]]; then
      sel=(--lib)
    elif [ "${mt[$c]:-}" = "*" ] || [ "${mtt[$c]:-}" = "*" ]; then
      sel=(--tests)
    else
      [ -z "${mt[$c]:-}" ] || sel+=(--lib)
      # A target with required-features: cargo refuses `--test T` without them. An edited one runs with them as named
      # tests (affected.py gated_file_tests, in lane_tests=); any other is not run here.
      local reqf
      reqf=" $(python3 -c 'import json, sys
for p in json.load(open(sys.argv[1]))["packages"]:
    if p["name"] == sys.argv[2]:
        print(" ".join(t["name"] for t in p["targets"] if t.get("required-features") and "test" in t.get("kind", [])))
' "$logs/metadata.json" "$c" 2> /dev/null) "
      for n in ${mtt[$c]//,/ }; do
        if [[ "$reqf" == *" $n "* ]]; then
          if [[ " $(field lane_tests)" == *" $c["*"]/$n="* ]]; then skip_note+="; $c's $n runs with its features, as named tests"
          else skip_note+="; $c's $n needs features and is not edited: not run here"; fi
        else sel+=(--test "$n"); fi
      done
    fi
    mnote+="${mnote:+, }$c (unit tests of: ${mt[$c]:-none}; integration tests: ${mtt[$c]:-none})"
    [ ${#sel[@]} -eq 0 ] || runs+=("$(printf '%q ' -p "$c" "${sel[@]}")")
  done
  [ -z "$mnote" ] || skip_note+="; module-scoped: $mnote"
  : > "$logs/test-build.jsonl"
  : > "$logs/test.log"
  local bt
  bt=$(ms_now)
  echo "== test: ${tcrates[*]}: build and list"
  # one: plan (list the commands), then no or yes (the one build passed: a command takes its binaries from it)
  local one=plan ucap="$logs/test-capture-one" ubuilt=0
  mkdir -p "$ucap"
  : > "$logs/test-plan"
  build_runs() {
    for r in "${runs[@]}"; do
      eval "local rargs=($r)"
      if [ "$one" = plan ]; then one_plan "${rargs[@]}"; continue; fi
      echo "== test: cargo test --no-fail-fast ${rargs[*]}"
      ! one_pick "$cap" "${rargs[@]}" || continue
      env "$rvar=$logs/test-runner" BAR_TEST_RUNNER_VAR="$rvar" BAR_TEST_CAPTURE="$cap" cargo test --no-fail-fast --manifest-path "$ws/Cargo.toml" \
        "${rargs[@]}" --message-format=json-render-diagnostics >> "$logs/test-build.jsonl" 2>> "$logs/test-build.log" < /dev/null ||
        b_rc=$?
    done
  }
  one_plan() {  # ARGS...: a command of the plan (hex: any argument, on one line)
    local a
    for a in "$@"; do printf '%s ' "$(printf '%s' "$a" | od -An -v -tx1 | tr -d ' \n')"; done >> "$logs/test-plan"
    echo >> "$logs/test-plan"
  }
  one_pick() {  # DIR ARGS...: the command's binaries, from the one build; fails when the command has to run
    [ "$one" = yes ] && python3 -c "$one_build_py" pick "$logs/metadata.json" "$logs/test-build.jsonl" "$ucap" "$@" 2>> "$logs/test-one.err" &&
      ubuilt=$((ubuilt + 1))
  }
  # One cargo test for every plain library group with exact names (cargo builds those crates side by side; each
  # binary runs the names it has, libtest filters out the rest), one for each other group (features, an integration
  # target or a module filter). lbkey[N]: the group of invocation N, empty for the shared one.
  local lcap="$logs/test-capture-named" g=0 lshared=() lsnames=() lbkey=()
  build_named() {
    g=0 lshared=() lsnames=() lbkey=()
    for lk in ${lkeys[@]+"${lkeys[@]}"}; do
      IFS='|' read -r lc lf lt lkind <<< "$lk"
      if [ -z "$lf$lt" ] && [ "$lkind" = exact ]; then
        read -r -a ln <<< "${lgroup[$lk]}"
        lshared+=(-p "$lc") lsnames+=("${ln[@]}")
      fi
    done
    named_build() {  # DIR ARGS... -- FILTERS...: one named-test cargo test through the capture runner
      local dir=$1
      shift
      if [ "$one" = plan ]; then one_plan "$@"; return 0; fi
      mkdir -p "$dir"
      echo "== test: named tests: cargo test --no-fail-fast $*"
      ! one_pick "$dir" "$@" || return 0
      env "$rvar=$logs/test-runner" BAR_TEST_RUNNER_VAR="$rvar" BAR_TEST_CAPTURE="$dir" cargo test --no-fail-fast \
        --manifest-path "$ws/Cargo.toml" --message-format=json-render-diagnostics "$@" >> "$logs/test-build.jsonl" \
        2>> "$logs/test-build.log" < /dev/null || b_rc=$?
    }
    if [ ${#lshared[@]} -gt 0 ]; then
      named_build "$lcap/g$g" "${lshared[@]}" --lib -- --exact "${lsnames[@]}"
      lbkey[$g]="" g=$((g + 1))
    fi
    for lk in ${lkeys[@]+"${lkeys[@]}"}; do
      IFS='|' read -r lc lf lt lkind <<< "$lk"
      [ -n "$lf$lt" ] || [ "$lkind" != exact ] || continue
      local largs=(-p "$lc") lfilt=()
      [ -z "$lf" ] || largs+=(--features "$lf")
      case "$lt" in "") largs+=(--lib) ;; *:*) largs+=("--${lt%%:*}" "${lt#*:}") ;; *) largs+=(--test "$lt") ;; esac
      [ "$lkind" = module ] || [ "$lkind" = whole ] || lfilt=(--exact)
      read -r -a ln <<< "${lgroup[$lk]}"
      named_build "$lcap/g$g" "${largs[@]}" -- ${lfilt[@]+"${lfilt[@]}"} ${ln[@]+"${ln[@]}"}
      lbkey[$g]=$lk g=$((g + 1))
    done
  }
  local -x CARGO_PROFILE_DEV_DEBUG=0
  build_runs
  build_named
  local -a uargs=()
  mapfile -t uargs < <(python3 -c "$one_build_py" plan "$logs/metadata.json" "$logs/test-plan" 2>> "$logs/test-one.err")
  one=no
  if [ ${#uargs[@]} -gt 0 ]; then
    echo "== test: one build: cargo test --no-fail-fast ${uargs[*]}"
    if env "$rvar=$logs/test-runner" BAR_TEST_RUNNER_VAR="$rvar" BAR_TEST_CAPTURE="$ucap" cargo test --no-fail-fast \
      --manifest-path "$ws/Cargo.toml" --message-format=json-render-diagnostics "${uargs[@]}" >> "$logs/test-build.jsonl" \
      2>> "$logs/test-build.log" < /dev/null; then
      one=yes
    else
      echo "bar.sh: the one build failed; each command builds its own targets, and those decide" | tee -a "$logs/test-build.log"
    fi
  fi
  build_runs
  build_named
  [ ${#uargs[@]} -eq 0 ] || skip_note+="; one build for $ubuilt of $(grep -c '' "$logs/test-plan") commands"
  local build_s
  build_s=$(secs_since "$bt")
  : > "$logs/test-built"
  if [ "$b_rc" -ne 0 ]; then
    tail -n 40 "$logs/test-build.log"
    echo "the test build failed: $(grep -m1 -E '^error' "$logs/test-build.log")" | fail_lines test
    test_record "$b_rc" "$(secs_since "$t")" "the test build failed in $build_s s (see $logs/test-build.log)${skip_note}"
    return 0
  fi
  # The doc examples that the diff edits: their crates are built now, so this waits for no build.
  mapfile -t doc_crates < <(git -C "$ws" diff -U0 --no-renames --no-color --no-ext-diff "$base...HEAD" -- '*.rs' 2> /dev/null |
    python3 -c "$doc_crates_py" "$ws" "$wsp" "$logs/metadata.json" 2> "$logs/doc-crates.err" || echo unknown)
  [ "${doc_crates[*]}" != "" ] || doc_crates=()
  if [ -n "$join_note" ] && [ "${doc_crates[*]}" != unknown ]; then  # of these too the join's own
    mapfile -t doc_crates < <(printf '%s\n' ${doc_crates[@]+"${doc_crates[@]}"} | grep -xF -f <(printf '%s\n' ${packages[@]+"${packages[@]}"}) | sed '/^$/d')  # no crate at all is one empty line on both sides
  fi
  if [ ${#doc_crates[@]} -gt 0 ]; then doc_examples "${doc_crates[@]}" & doc_pid=$!; fi
  test_targets "$logs/test-build.jsonl" > "$logs/test-targets.tsv"
  # The binaries to run, in cargo's order (the capture directories sort by creation through mktemp's random names, so
  # order by modification time).
  local -a dirs=() exes=() crates=() srcs=() argsq=() whys=() tgts=() cap_of=()
  local d exe crate target kind src
  while IFS= read -r d; do dirs+=("$d"); done < <(ls -dtr "$cap"/run.* 2> /dev/null)
  local own_skipped="" scope_skipped=""
  for d in ${dirs[@]+"${dirs[@]}"}; do
    local argv=()
    mapfile -d '' argv < "$d/argv"
    exe=${argv[0]:-}
    IFS=$'\t' read -r _ crate target kind src < <(awk -F'\t' -v e="$exe" '$1 == e { print; exit }' "$logs/test-targets.tsv")
    crate=${crate:-?} target=${target:-${exe##*/}} kind=${kind:-?} src=${src:-?}
    if [[ "${hown[$crate]:-}" == *" $target "* ]]; then
      own_skipped+="${own_skipped:+, }$crate/$target"
      printf '%s\t%s\t%s\tits own job\n' "$crate" "$kind" "$target" >> "$logs/left-targets.tsv"
      printf '%s\t%s\tits own job\n' "$exe" "$d" >> "$logs/ran-binaries.tsv"
      continue
    fi
    local extra=() hv=()
    while IFS= read -r n; do [ -z "$n" ] || hv+=("$n"); done <<< "${hskip[$crate]:-}"
    if [ -n "${tsc[$crate]+x}" ]; then
      # substring filters per edited module, heavy tests as substring skips (--exact would make the filters exact)
      if [ "$kind" = lib ] && [ "${mt[$crate]:-}" != "*" ] && [ "${mtt[$crate]:-}" != "*" ]; then
        for n in ${mt[$crate]//,/ }; do extra+=("$n::"); done
      fi
      for n in ${hv[@]+"${hv[@]}"}; do extra+=(--skip "$n"); done
    elif [ ${#hv[@]} -gt 0 ]; then
      extra=(--exact)
      for n in "${hv[@]}"; do extra+=(--skip "$n"); done
    fi
    exes+=("$exe") crates+=("$crate") srcs+=("$src") whys+=("$d") tgts+=("$crate"$'\t'"$kind"$'\t'"$target")
    argsq+=("$(printf '%q ' "${argv[@]:1}" ${extra[@]+"${extra[@]}"})")
  done
  # The named tests' binaries: their own filter (argv as cargo passed it), no heavy skips (each item is under
  # the cost line by its record); lnamed marks them for the regenerate hint.
  # A binary that also runs whole leaves those tests to the named run, which reports them:
  # run twice, they are half the run time of the plan tests in most of the slowest bars.
  local -A lnamed=()
  local j nwhole=${#exes[@]} lonce=0
  for ((i = 0; i < g; i++)); do
    while IFS= read -r d; do
      local argv=()
      mapfile -d '' argv < "$d/argv"
      exe=${argv[0]:-}
      IFS=$'\t' read -r _ crate target kind src < <(awk -F'\t' -v e="$exe" '$1 == e { print; exit }' "$logs/test-targets.tsv")
      lnamed[${#exes[@]}]=${lbkey[$i]:-${crate:-?}|||exact}
      [[ "${lnamed[${#exes[@]}]}" != *"|called" ]] || cap_of[${#exes[@]}]=$OWN_TEST_S
      exes+=("$exe") crates+=("${crate:-?}") srcs+=("${src:-?}") whys+=("$d")
      tgts+=("${crate:-?}"$'\t'"${kind:-?}"$'\t'"${target:-?}")
      argsq+=("$(printf '%q ' "${argv[@]:1}")")
      [ "${argv[1]:-}" = --exact ] || continue
      for ((j = 0; j < nwhole; j++)); do
        [ "${exes[$j]}" = "$exe" ] || continue
        # not a run with module filters (--exact would change what they match)
        [ -z "${tsc[$crate]+x}" ] || [ "${mt[$crate]:-}" = "*" ] || [ "${mtt[$crate]:-}" = "*" ] || continue
        # no argument is quoted as '': an empty filter, which matches every test without --exact and none with it
        [ "${argsq[$j]}" != "'' " ] || argsq[$j]=""
        [[ " ${argsq[$j]}" == *" --exact "* ]] || argsq[$j]+="--exact "
        argsq[$j]+=$(printf -- '--skip %q ' "${argv[@]:2}")
        lonce=$((lonce + 1))
      done
    done < <(ls -dtr "$lcap/g$i"/run.* 2> /dev/null)
  done
  [ "$lonce" -eq 0 ] || skip_note+="; $lonce whole binaries leave their named tests to the named run"
  [ -z "$own_skipped" ] || skip_note+="; binaries with their own job after merge, not run: $own_skipped"
  [ "$nheavy" -eq 0 ] || skip_note+="; $nheavy heavy tests (recorded over 60 s) left to coral-main-tests"
  if [ ${#exes[@]} -eq 0 ] && [ -z "$ask_again" ] && [ ! -s "$logs/fix-tests.tsv" ]; then
    test_record "$([ ${#bcannot[@]} -eq 0 ] && echo 0 || echo 1)" "$(secs_since "$t")" "${#tcrates[@]} crates, no test binary to run (build $build_s s)${skip_note}"
    return 0
  fi
  # Run: up to BAR_TEST_PARALLEL at once, each under the cap; a failed binary stops no other.
  local par=${BAR_TEST_PARALLEL:-3} i rt redfix=0
  [[ "$par" =~ ^[1-9][0-9]*$ ]] || par=3
  local fill=$((2 * jobs))  # threads at work, those that wait for a processor too: with as many as the slot has jobs 2.3 programs ran in place of 3.8, and the lane took 8 % longer
  [ -z "${BAR_TEST_PARALLEL:-}" ] || fill=0  # a number given by hand is the number
  local atonce="up to $par at once"
  [ "$fill" -eq 0 ] || atonce="as many at once as have $fill threads at work"
  # a red-fix with main's failed tests: a failure may be main's (excused below)
  [ "${CORAL_PR_REDFIX:-0}" = 1 ] && [ -n "${CORAL_MAIN_FAILED:-}" ] && redfix=1
  # state[I]: ok, cut (stopped at the cap, no failure of its own), fail; of[I]: the binary whose tests
  # run I runs again. bin_state I sets state[I] from the run's exit code and log.
  # cap_of[I] (above): run I's own cap, when it is not test_cap. stopped[I]: a cap ended run I, whatever its state. late: the runs that TEST_RUN_S kept from beginning.
  local -a state=() of=() excused=() stopped=() late=() for_mem=() once_more=() mem_again=()
  bin_state() {
    local i=$1 r exc capped=""
    if ! read -r r _ 2> /dev/null < "$logs/test-bin.$i.rc"; then  # its shell died: no result is no pass
      r=1
      echo "1 0" > "$logs/test-bin.$i.rc"
      echo "bar.sh: this run ended without a result" >> "$logs/test-bin.$i.log"
    fi
    { [ "$r" -ne 124 ] && [ "$r" -ne 137 ]; } || capped=1
    if [ "$r" -eq 137 ] && [ "$(oom_kills)" != "${oom_before:-}" ]; then  # no limit of ours: the kernel ended it for memory, and it would again
      capped="" for_mem[$i]=1 exc=${exes[$i]##*/}
      for_memory "${crates[$i]}/${exc%-*}" -
    fi
    stopped[$i]=$capped
    if [ "$r" -eq 0 ]; then
      state[$i]=ok
    elif [ -n "$capped" ] && ! grep -qE '^test .* \.\.\. FAILED$' "$logs/test-bin.$i.log"; then
      state[$i]=cut
    elif [ "$redfix" -eq 1 ] && exc=$(python3 "$here/main_red_tests.py" judge --main "$CORAL_MAIN_FAILED" \
      --package "${crates[$i]}" --rc "$r" --log "$logs/test-bin.$i.log"); then
      excused+=($(sed -n 's/^excused: //p' <<< "$exc"))
      echo "bar.sh: red-fix: every failed test of this run also fails on main (coral-main-tests): excused" >> "$logs/test-bin.$i.log"
      state[$i]=${capped:+cut}
      [ -n "$capped" ] || state[$i]=excused
    elif [ -z "$capped" ] && [ -s "$main_record" ] && exc=$(python3 "$here/main_red_tests.py" mains --record "$main_record" --base "$base" --repo "$top" --package "${crates[$i]}" \
      --program "$(e=${exes[$i]##*/}; echo "${e%-*}")" --rc "$r" --log "$logs/test-bin.$i.log" --changed "$logs/changed.txt"); then
      # red on main at the base of this request, with the same message, and in no file or name of its own: main's, not this request's
      sed 's/^mains: /bar.sh: main has this red too, with the same message: /' <<< "$exc" >> "$logs/test-bin.$i.log"
      sed -nE 's/^mains: (.*), red in (.*)$/\1 (\2)/p' <<< "$exc" >> "$logs/mains-own-cargo.txt"
      state[$i]=excused
    else
      state[$i]=fail
    fi
  }
  oom_before=${oom_before-$(oom_kills)}
  # What main's last runs showed red: the lander lays it on each build host every two minutes (its main_red_now.py), read when a test fails, for main's answer often comes while a check runs.
  local main_record=${CORAL_MAIN_RECORD:-${CI_CACHE_DIR:-$(dirname "$CARGO_TARGET_DIR")/ci-cache}/main-red.json}
  rm -f "$logs/mains-own-cargo.txt"
  # wide I: a post-merge crate's own suite, not a named test's run (each recorded under the cost line).
  wide() { [ -n "${pm[${crates[$1]}]+x}" ] && [ -z "${lnamed[$1]+x}" ]; }
  # weight I: how many tests run I has at work at once: as many as it names, or as its program lists for it, and no more than its threads; a quarter of the slot when it lists none.
  # A whole program counts as a quarter of the slot at the most: in a slot of 16 those of one check had 3.9 processors each, with 9 tests as with 45.
  # A program that this lane has run already counts by the processors that it had then (its tests wait for a plan that one of them makes: 17 at work keep two or three busy), when that is less; and as an eighth
  # of the slot at the least. A full host gives each fewer, and more of them would begin just then: 15 at once held 57 GB, 8 held 20.
  weight() {
    local a=() n=0 cpu=0 s=0 o=${of[$1]:-}
    eval "a=(${argsq[$1]})"
    if [ "${a[0]:-}" = --exact ] && [[ " ${a[*]} " != *" --skip "* ]]; then n=$((${#a[@]} - 1))
    elif [ "$fill" -gt 0 ]; then n=$(cut_unfinished "${whys[$1]}" "${exes[$1]}" "${argsq[$1]}" /dev/null | grep -c .)
      [ "$n" -gt 0 ] && [ "$n" -le $(((jobs + 3) / 4)) ] || n=$(((jobs + 3) / 4)); fi  # one that lists nothing as well: what it really has at work is counted beside this
    [ "$n" -gt 0 ] && [ "$n" -lt "$threads" ] || n=$threads
    if [ -n "$o" ] && [ -s "$logs/test-bin.$o.rc" ] && [ -s "$logs/test-bin.$o.cpu" ]; then
      read -r _ s < "$logs/test-bin.$o.rc"
      read -r cpu < "$logs/test-bin.$o.cpu"
      [ "$s" -lt 5 ] || [ $((cpu / s + 1)) -ge "$n" ] || n=$((cpu / s + 1))
      [ "$n" -ge $(((jobs + 7) / 8)) ] || n=$(((jobs + 7) / 8))
    fi
    echo "$n"
  }
  # run_bins I...: runs them, each under the cap, waits for them and sets their state. One more begins while all that run and it have no more threads at work than twice the slot's jobs ($fill), by what each is expected to have
  # (weight) and by what they have now (at_work), whichever is more: a program that starts a thread for each of 22 targets counts as 22. One always runs. (A dozen at once had 130 threads at work in a slot of 16, beside four other
  # checks on 64 processors: each took twice as long, met its cap and was asked again.) A number given by hand (BAR_TEST_PARALLEL) is the number.
  # Each program gets the processors that were the idlest since the one before it began: other checks come to those that were idle once, and a program that is held on them stands still (chosen once for the lane, six gave two to three).
  # Two that begin within a second share them: so short a time tells nothing of who is idle.
  local pin=() share may read_at=0
  may=$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status 2> /dev/null)
  cat /proc/stat > "$logs/stat.before" 2> /dev/null; sleep 1
  run_bins() {
    local i p w load now running=0 pids=() lim=() left_s e
    local -A weighs=()
    for i in "$@"; do
      w=$(weight "$i")
      while :; do
        running=0 load=0 now=()
        for p in $(jobs -rp); do [ -z "${weighs[$p]:-}" ] || { running=$((running + 1)) load=$((load + weighs[$p])) now+=("$p"); }; done
        if [ "$fill" -eq 0 ]; then
          [ "$running" -ge "$par" ] || break
          wait -n 2> /dev/null || true
          continue
        fi
        [ "$running" -gt 0 ] || break
        if [ $((load + w)) -le "$fill" ]; then
          p=$(at_work "${now[@]}")
          [ $((p + w)) -gt "$fill" ] || break
        fi
        sleep 0.3
      done
      if [ -n "${beside[$i]:-}" ]; then
        if ! others_work; then
          echo "124 0" > "$logs/test-bin.$i.rc"
          echo 0 > "$logs/test-bin.$i.cpu"
          echo "bar.sh: not begun: the proofs and clippy of this check had ended; left to coral-main-tests" > "$logs/test-bin.$i.log"
          continue
        fi
      elif [ -z "${cap_of[$i]:-}" ] && [ $(($(ms_now) - rt)) -ge $((TEST_RUN_S * 1000)) ]; then  # as one that its cap stopped before its first test had ended
        echo "124 0" > "$logs/test-bin.$i.rc"
        echo 0 > "$logs/test-bin.$i.cpu"
        echo "bar.sh: not begun: the test programs of this check had run for $TEST_RUN_S s; left to coral-main-tests" > "$logs/test-bin.$i.log"
        late+=("$i")
        continue
      fi
      # Past its time one of the tests of what is edited begins all the same while the proofs or clippy work, and goes with them.
      if [ -n "${begin_by[$i]:-}" ] && [ "$(ms_now)" -ge "${begin_by[$i]}" ] && others_work; then beside[$i]=1
      elif [ -n "${begin_by[$i]:-}" ] && [ "$(ms_now)" -ge "${begin_by[$i]}" ]; then
        echo "124 0" > "$logs/test-bin.$i.rc"
        echo 0 > "$logs/test-bin.$i.cpu"
        echo "bar.sh: not begun: the tests of what is edited had run for $MODULE_RUN_S s; left to coral-main-tests" > "$logs/test-bin.$i.log"
        continue
      fi
      if [ $(($(ms_now) - read_at)) -ge 1000 ]; then
        cat /proc/stat > "$logs/stat.after" 2> /dev/null
        share=$(share_of "$may" "$logs/stat.before" "$logs/stat.after") pin=() read_at=$(ms_now)
        if [ -n "$share" ] && taskset -c "$share" true 2> /dev/null; then pin=(taskset -c "$share"); fi
        mv "$logs/stat.after" "$logs/stat.before"
      fi
      (
        d=${whys[$i]} t0=$(ms_now) r=0
        mapfile -d '' envs < "$d/env"
        eval "a=(${argsq[$i]})"
        th=$threads ni=0
        ! wide "$i" || th=$WIDE_THREADS ni=10  # nice: the many threads take no more of the other lanes' CPU time
        # A cut at test_cap leaves tests to main and fails nothing: by the clock. One at a cap of its own makes the check red: without the time that a full machine took.
        keep_memory "${exes[$i]}"
        lim=(timeout --foreground -k 5 "$test_cap")
        [ -z "${cap_of[$i]:-}" ] || lim=(python3 "$here/fair_limit.py" --cores "$jobs" "${cap_of[$i]}")
        [ -z "${beside[$i]:-}" ] || lim=(python3 "$here/fair_limit.py" --cores "$jobs" --until "$logs/others-over" 0 "$BESIDE_TEST_S") ni=15  # behind the proofs and clippy, which these must not slow
        # One that the change speaks of goes on past the cap while the proofs or clippy work, inside the time that all programs have together: so nothing behind it begins later.
        left_s=$((TEST_RUN_S - ($(ms_now) - rt) / 1000))
        [ -z "${spoken[$i]:-}" ] || [ "$left_s" -le "$test_cap" ] || lim=(python3 "$here/fair_limit.py" --cores "$jobs" --until "$logs/others-over" "$test_cap" "$left_s")
        (cd "$(cat "$d/cwd")" && exec env -i RUST_TEST_THREADS="$th" ${keep[@]+"${keep[@]}"} "${envs[@]}" \
          "${lim[@]}" nice -n "$ni" ${pin[@]+"${pin[@]}"} "${exes[$i]}" ${a[@]+"${a[@]}"}) \
          > "$logs/test-bin.$i.log" 2>&1 < /dev/null || r=$?
        times > "$logs/test-bin.$i.times"  # not in a pipe: a part of one is another shell, with times of its own
        awk 'NR == 2 { for (i = 1; i <= 2; i++) { split($i, a, /[ms]/); s += 60 * a[1] + a[2] } printf "%d\n", s }' "$logs/test-bin.$i.times" > "$logs/test-bin.$i.cpu"  # its processor seconds, of a run that was cut too
        echo "$r $(secs_since "$t0")" > "$logs/test-bin.$i.rc"
      ) &
      pids+=("$!") weighs[$!]=$w
    done
    [ ${#pids[@]} -eq 0 ] || wait "${pids[@]}" 2> /dev/null || true
    for i in "$@"; do bin_state "$i"; done
    # One that the kernel ended for memory had it beside the proofs and other programs: once more, alone, when these have ended (as rest_again). What the shared run leaves is asked by itself anyway.
    for i in "$@"; do
      [ -n "${for_mem[$i]:-}" ] && [ "$i" != "${tog:-}" ] && [ -z "${once_more[$i]:-}" ] && [ "${state[$i]}" = fail ] || continue
      while others_work; do sleep 1; done
      once_more[$i]=1 for_mem[$i]="" cap_of[$i]=$RED_TEST_S beside[$i]="" begin_by[$i]="" spoken[$i]=""
      mv "$logs/test-bin.$i.log" "$logs/test-bin.$i.killed.log"
      run_bins "$i"
      read -r _ p < "$logs/test-bin.$i.rc"
      e=${exes[$i]##*/}
      if [ "${state[$i]}" = ok ]; then mem_again+=("${crates[$i]}/${e%-*}: passed in $p s")
      else
        [ "${state[$i]}" != cut ] || for_mem[$i]=1  # stopped at its limit: its first end stands
        [ "${state[$i]}" = excused ] || state[$i]=fail
        mem_again+=("${crates[$i]}/${e%-*}: again without a pass, after $p s")
      fi
      echo "== test: ended for memory beside the proofs and other programs, and asked once more, alone: ${mem_again[${#mem_again[@]} - 1]}"
    done
  }
  local -A own_of=() begin_by=() beside=() spoken=()
  own_run() {  # I NAMES..: one more run of these tests of run I's program, together
    local i=$1
    shift
    of[${#exes[@]}]=$i own_of[${#exes[@]}]=1 cap_of[${#exes[@]}]=$OWN_TEST_S
    exes+=("${exes[$i]}") crates+=("${crates[$i]}") srcs+=("${srcs[$i]}") whys+=("${whys[$i]}") argsq+=("$(printf '%q ' --exact "$@")")
  }
  module_run() {  # BY I NAMES..: one more run of these tests of run I's program, together, that begins before BY
    local by=$1 i=$2
    shift 2
    of[${#exes[@]}]=$i own_of[${#exes[@]}]=1 cap_of[${#exes[@]}]=$MODULE_TEST_S begin_by[${#exes[@]}]=$by
    exes+=("${exes[$i]}") crates+=("${crates[$i]}") srcs+=("${srcs[$i]}") whys+=("${whys[$i]}") argsq+=("$(printf '%q ' --exact "$@")")
  }
  new_run() {  # I NAME: one more run of this test of run I's program, alone
    of[${#exes[@]}]=$1 cap_of[${#exes[@]}]=$NEW_TEST_S
    exes+=("${exes[$1]}") crates+=("${crates[$1]}") srcs+=("${srcs[$1]}") whys+=("${whys[$1]}") argsq+=("$(printf '%q ' --exact "$2")")
  }
  red_run() {  # I NAME: this test of run I's program (`::`: all of them), which a red-fix is to cure or an earlier check showed red, whole
    of[${#exes[@]}]=$1 cap_of[${#exes[@]}]=$RED_TEST_S
    exes+=("${exes[$1]}") crates+=("${crates[$1]}") srcs+=("${srcs[$1]}") whys+=("${whys[$1]}") argsq+=("$([ "$2" = :: ] || printf '%q ' --exact "$2")")
  }
  # The tests asked again (CORAL_PR_NOT_RUN, header). Every item has to end `ok` in a run of its own program; its limit is the one that cut it.
  # ask_runs: their runs, into asked_runs. Beside other tests (ask_beside) no other run of the lane has them: gate_row and idle say so.
  local asked_runs=() ask_ok=0 ask_bad=()
  ask_runs() {
    local i n f t names=() own=() rest=() fresh=() a b
    for ((i = 0; i < nbins; i++)); do
      [ -n "${lnamed[$i]+x}" ] || continue
      IFS='|' read -r a f t _ <<< "${lnamed[$i]}"
      read -r -a names <<< "${lgroup[${lnamed[$i]}]:-}"
      own=() rest=()
      if [ "$ask_beside" = 1 ]; then
        for n in ${names[@]+"${names[@]}"}; do
          if [[ " ${asks[*]-} " == *" $a${f:+[$f]}${t:+/$t}=$n "* ]]; then own+=("$n")
          elif [ -z "${gate_row["$a"$'\t'"${tgts[$i]##*$'\t'}"$'\t'"$n"]:-}" ]; then rest+=("$n"); fi  # else a red-fix cures it: it runs there
        done
        [ ${#own[@]} -gt 0 ] || continue
        if [ ${#rest[@]} -eq 0 ]; then idle[$i]=1; else argsq[$i]=$(printf '%q ' --exact "${rest[@]}"); fi
        for n in "${own[@]}"; do gate_row["$a"$'\t'"${tgts[$i]##*$'\t'}"$'\t'"$n"]=1; done
        names=("${own[@]}")
      fi
      own=()
      mapfile -t fresh < <(printf '%s\n' ${names[@]+"${names[@]}"} | new_tests)
      for n in ${names[@]+"${names[@]}"}; do
        IFS=$'\t' read -r a _ b <<< "${tgts[$i]}"
        if grep -qxF -e "$a"$'\t'"$n" <<< "$(cut -f 2,4 "$logs/fix-tests.tsv")"; then
          asked_runs+=("${#exes[@]}")
          red_run "$i" "$n"
        elif grep -qxF -e "$n" <<< "$(printf '%s\n' ${fresh[@]+"${fresh[@]}"})" || grep -qxF -e "$a"$'\t'"$b"$'\t'"$n" <<< "$(cut -f 1-3 "$top/ci/bar_gate_tests.tsv" 2> /dev/null)"; then
          asked_runs+=("${#exes[@]}")
          new_run "$i" "$n"
        else own+=("$n"); fi
      done
      [ ${#own[@]} -eq 0 ] || { asked_runs+=("${#exes[@]}"); own_run "$i" "${own[@]}"; }
    done
    for i in ${asked_runs[@]+"${asked_runs[@]}"}; do own_of[$i]=1; done  # cut: CUT AGAIN names it, below
  }
  # ask_judge: ask_ok of them ended `ok`; what did not is in ask_bad; one that was cut again sets gate_cut.
  ask_judge() {
    local i n unf names=() own=() a b s cpu k ncut=0
    for i in ${asked_runs[@]+"${asked_runs[@]}"}; do
      eval "names=(${argsq[$i]})"
      names=("${names[@]:1}")
      read -r _ s < "$logs/test-bin.$i.rc"
      read -r cpu 2> /dev/null < "$logs/test-bin.$i.cpu" || cpu="?"
      if [ "${state[$i]}" = cut ]; then
        unf=$(cut_unfinished "${whys[$i]}" "${exes[$i]}" "${argsq[$i]}" "$logs/test-bin.$i.log" | cut -f 2-) || unf=""
        [ -n "$unf" ] || unf=$(printf '%s\n' "${names[@]}")
        mapfile -t own <<< "$unf"
        gate_cut=1
        not_run "$i" "${own[@]}"
        read -r a b _ < /proc/loadavg
        echo "CUT AGAIN: ${crates[$i]}: ${own[*]}: asked again apart from all others, and stopped at the limit of ${cap_of[$i]} s after $s s, $cpu of them on a processor; load $a, $b over 5 minutes, on $(nproc --all) CPUs" >> "$logs/cuts.test"
        ask_ok=$((ask_ok + ${#names[@]} - ${#own[@]})) ncut=$((ncut + ${#own[@]}))
        continue
      fi
      for n in "${names[@]}"; do
        if grep -qF -e "test $n ... ok" -e "test $n - should panic ... ok" "$logs/test-bin.$i.log"; then ask_ok=$((ask_ok + 1))
        elif grep -qF -e "test $n ... FAILED" -e "test $n - should panic ... FAILED" "$logs/test-bin.$i.log"; then ask_bad+=("$n (${crates[$i]}, failed)")
        else ask_bad+=("$n (${crates[$i]}, no result, rc $(cut -d' ' -f 1 "$logs/test-bin.$i.rc"))"); fi
      done
    done
    # An item whose program was not built, or that no program has, is no pass either.
    k=$((ask_ok + ${#ask_bad[@]} + ncut))
    [ "$k" -eq "${#asks[@]}" ] || ask_bad+=("${#asks[@]} tests were to be asked again, and $k have an answer")
    [ ${#ask_bad[@]} -eq 0 ] || printf 'asked again: %s\n' "${ask_bad[@]}" | fail_lines test
  }
  # ask_named: they and no other test.
  ask_named() {
    local i gate_cut=0 code=0
    ask_runs
    echo "== test: ${#asks[@]} tests that an earlier check of this head did not end, and no other: ${#asked_runs[@]} runs, $atonce"
    run_bins ${asked_runs[@]+"${asked_runs[@]}"}
    for i in ${asked_runs[@]+"${asked_runs[@]}"}; do
      printf '     Running %s (%s)\n' "${srcs[$i]}" "${exes[$i]}" | cat - "$logs/test-bin.$i.log" >> "$logs/test.log"
    done
    ask_judge
    for i in ${asked_runs[@]+"${asked_runs[@]}"}; do  # in the words of the lane's other reds, by which the lander asks them of the next head
      [ "${state[$i]}" != fail ] || echo "${crates[$i]}/$(e=${exes[$i]##*/}; echo "${e%-*}") (rc $(cut -d' ' -f 1 "$logs/test-bin.$i.rc")): $(sed -nE 's/^test (.*) \.\.\. FAILED$/\1/p' "$logs/test-bin.$i.log" | sed 's/ - should panic$//' | name_list)" | fail_lines test
    done
    [ ${#ask_bad[@]} -eq 0 ] || code=1
    printf '%s\n' ${tgts[@]+"${tgts[@]}"} > "$logs/ran-targets.tsv"
    for i in "${!exes[@]}"; do printf '%s\t%s\n' "${exes[$i]}" "${whys[$i]}"; done >> "$logs/ran-binaries.tsv"
    cat "$logs/test.log"
    test_record "$code" "$(secs_since "$t")" "ASKED AGAIN: ${#asks[@]} tests that an earlier check of this head did not end: $ask_ok passed${ask_bad[*]:+, FAILED: $(IFS=,; echo "${ask_bad[*]}")}; build $build_s s, run $(secs_since "$rt") s${skip_note}"
  }
  local threads nbins=${#exes[@]}
  threads=$(test_threads)
  rt=$(ms_now)
  echo "== test: $nbins test binaries, $atonce, each capped at $test_cap s"
  if [ -n "$ask_again" ] && [ "$ask_beside" = 0 ]; then ask_named; return 0; fi
  # The gate tests (header). gate_of[I]: the gate test that run I is.
  local -A gate_of=() gate_row=()
  local gates=() gfile="$top/ci/bar_gate_tests.tsv" gc gt gn gi gsel gok=() gbad=() gwait=() gfail=0 gate_cut=0 names n
  # What a red-fix is to cure (header). fix_of[I]: `named` or `reached` when run I is such a test; idle[I]: run I had nothing but such tests, or but gate tests, so it is not made.
  local -A fix_of=() idle=()
  local fixes=() fixname=() cured=() still=() fixcut=() fixgone=() torun=() how
  # Of what an earlier check showed red (red_before): the runs, before_of[I]: the item that run I answers, asked_of[ITEM]: it has a run, and what is to be said of an item that has none.
  local befores=() bi src_d; local -A before_of=() asked_of=() lost_of=()
  # alone_red LOG NAME: what a run of several says of this failed test, in the form of a run of it alone, so that main's own red is known by it (main_red_tests.py).
  alone_red() {
    awk -v n="$2" '$0 == "test " n " ... FAILED" || $0 == "test " n " - should panic ... FAILED" { print "running 1 test\n" $0 "\n\nfailures:\n" }
      /^---- .* stdout ----$/ { on = $0 == "---- " n " stdout ----" } /^failures:$/ || /^test result: / { on = 0 } on
      END { print "\n\nfailures:\n    " n "\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out" }' "$1"
  }
  # tests_of I: every test of run I's program, whatever its filters.
  tests_of() {
    local envs=()
    mapfile -d '' envs < "${whys[$1]}/env"
    (cd "$(cat "${whys[$1]}/cwd")" && exec env -i "${envs[@]}" timeout -k 2 20 "${exes[$1]}" --list --format terse) 2> /dev/null > "$logs/listed.$1" || return 1
    sed -n 's/: test$//p' "$logs/listed.$1"
  }
  while IFS=$'\t' read -r how gc gt gn bi; do
    gi=""
    for ((i = 0; i < nbins; i++)); do
      if [ "$gt" = - ]; then [[ "${tgts[$i]}" == "$gc"$'\t'lib$'\t'* || "${tgts[$i]}" == "$gc"$'\t'proc-macro$'\t'* ]] || continue
      else [[ "${tgts[$i]}" == "$gc"$'\t'*$'\t'"$gt" ]] || continue; fi
      gi=${gi:-$i}
      [ "$how" != before ] || [[ "${lnamed[$i]:-}" != *"|whole" ]] || idle[$i]=1  # built for the run of its own below
      eval "names=(${argsq[$i]})"
      [ "${names[0]:-}" = --exact ] && [[ " ${names[*]} " != *" --skip "* ]] || continue  # a run of the whole file, or by module: the test is in it too, under its cap
      gsel=()
      for n in "${names[@]:1}"; do [ "$n" = "$gn" ] || gsel+=("$n"); done
      if [ ${#gsel[@]} -eq 0 ]; then idle[$i]=1; else argsq[$i]=$(printf '%q ' --exact "${gsel[@]}"); fi
    done
    if [ "$how" = before ]; then
      [ -n "$gi" ] || { lost_of[$bi]="its program was not built"; continue; }
      gate_row["$gc"$'\t'"${tgts[$gi]##*$'\t'}"$'\t'"$gn"]=1
      names=("$gn")
      if [ "$gn" != :: ]; then
        said="" src_d=""
        for ((i = 0; i < nbins; i++)); do  # one name with and without features is two programs: the one that has the test
          [ "${tgts[$i]}" = "${tgts[$gi]}" ] || continue
          said=$(tests_of "$i") || { said=$gn gi=$i; break; }  # it lists nothing: then its run says it
          src_d+=$(sed -n 's/^\(.*\.rs\):$/\1/p' "${exes[$i]}.d" 2> /dev/null)$'\n'
          ! grep -qxF -e "$gn" <<< "$said" || { gi=$i; break; }
          mapfile -t names < <(awk -v n="${gn##*::}" '{ k = split($0, a, "::"); if (a[k] == n) print }' <<< "$said")
          [ ${#names[@]} -eq 0 ] || { gi=$i; break; }  # in another module now
        done
        if ! grep -qxF -e "$gn" <<< "$said" && [ ${#names[@]} -eq 0 ]; then
          if [ -n "$(cd "$ws" && sed '/^$/d' <<< "$src_d" | sort -u | xargs -r -d '\n' grep -lE "^[[:space:]]*(pub(\([a-z]+\))? )?(async )?fn ${gn##*::}\b" 2> /dev/null)" ]; then
            lost_of[$bi]="its function is there, and no test of the program has the name (a cfg, or no #[test])"
          else lost_of[$bi]=${lost_of[$bi]:-gone}; fi
          continue
        fi
        ! grep -qxF -e "$gn" <<< "$said" || names=("$gn")
      fi
      asked_of[$bi]=1
      for n in "${names[@]}"; do
        befores+=("${#exes[@]}") fixname[${#exes[@]}]=$n fix_of[${#exes[@]}]=before before_of[${#exes[@]}]=$bi
        red_run "$gi" "$n"
      done
      continue
    fi
    [ -n "$gi" ] || { fixgone+=("$gn"); continue; }
    gate_row["$gc"$'\t'"${tgts[$gi]##*$'\t'}"$'\t'"$gn"]=1
    fixes+=("${#exes[@]}") fixname[${#exes[@]}]=$gn fix_of[${#exes[@]}]=$how
    red_run "$gi" "$gn"
  done < "$logs/fix-tests.tsv"
  if [ "$ask_beside" = 1 ]; then
    ask_runs
    echo "== test: ${#asks[@]} tests that an earlier check of this head did not end, in ${#asked_runs[@]} runs of their own, beside the tests of what main has changed since"
  fi
  if [ -f "$gfile" ]; then
    while IFS=$'\t' read -r gc gt gn _ || [ -n "$gc" ]; do  # or: a last row with no line end is a row too
      [ -n "$gn" ] && [[ "$gc" != \#* ]] || continue
      [ -z "${gate_row["$gc"$'\t'"$gt"$'\t'"$gn"]:-}" ] || continue  # listed twice; one name in two crates is two tests
      gate_row["$gc"$'\t'"$gt"$'\t'"$gn"]=1
      gi=""
      for ((i = 0; i < nbins; i++)); do
        [[ "${tgts[$i]}" == "$gc"$'\t'*$'\t'"$gt" ]] || continue
        eval "names=(${argsq[$i]})"
        [ "${names[*]}" != "" ] || names=()  # an empty filter matches every test
        if [ "${names[0]:-}" = --exact ] && [[ " ${names[*]} " != *" --skip "* ]]; then
          # named tests: this one is among them, or it is not selected
          gsel=()
          for n in "${names[@]:1}"; do [ "$n" = "$gn" ] || gsel+=("$n"); done
          [ ${#gsel[@]} -lt $((${#names[@]} - 1)) ] || continue
          if [ ${#gsel[@]} -eq 0 ]; then idle[$i]=1; else argsq[$i]=$(printf '%q ' --exact "${gsel[@]}"); fi  # alone there: that run is not made, or the test ran twice, up to 30 s of them for nothing
        elif [ ${#names[@]} -eq 0 ] || [[ " ${names[*]} " == *" --exact "* ]]; then
          [ ${#names[@]} -gt 0 ] || names=(--exact)
          argsq[$i]=$(printf '%q ' "${names[@]}" --skip "$gn")
        fi  # else module filters, where --skip takes out every test whose name holds this one: it runs twice instead
        [ -n "$gi" ] || gi=$i
      done
      [ -n "$gi" ] || continue
      gates+=("${#exes[@]}")
      gate_of[${#exes[@]}]=$gn of[${#exes[@]}]=$gi cap_of[${#exes[@]}]=$NEW_TEST_S
      exes+=("${exes[$gi]}") crates+=("${crates[$gi]}") srcs+=("${srcs[$gi]}") whys+=("${whys[$gi]}")
      argsq+=("$(printf '%q ' --exact "$gn")")
    done < "$gfile"
  fi
  [ ${#gates[@]} -eq 0 ] || echo "== test: ${#gates[@]} gate tests first, each in a process of its own, up to $NEW_TEST_S s"
  # Those of a program in which one builds for all what they ask (SHARED_GATES) run together, in one process, before any of them runs alone. What did not end `ok` there, whether it failed, was cut or went down with another
  # that ended the process, runs alone behind it as every other gate test does, and that run is its answer. The other tests that are asked of that program by name go with them; those without an `ok` there run behind it as they
  # would have, under their own limit.
  local together=() tog="" tog_s=0 tog_n=0 lone=() said also=() left=()
  local -A also_said=()
  for i in ${gates[@]+"${gates[@]}"}; do
    if [[ " $SHARED_GATES " == *" ${crates[$i]}/${tgts[${of[$i]}]##*$'\t'} "* ]]; then together+=("$i"); else lone+=("$i"); fi
  done
  if [ ${#together[@]} -gt 1 ]; then
    names=() tog=${#exes[@]} gi=${of[${together[0]}]}
    for i in "${together[@]}"; do names+=("${gate_of[$i]}"); done
    for ((i = 0; i < nbins; i++)); do
      [ "${exes[$i]}" = "${exes[$gi]}" ] && [ -z "${idle[$i]:-}${cap_of[$i]:-}" ] || continue
      eval "left=(${argsq[$i]})"
      [ "${left[0]:-}" = --exact ] && [ ${#left[@]} -gt 1 ] && [[ " ${left[*]} " != *" --skip "* ]] || continue
      also+=("$i") names+=("${left[@]:1}")
    done
    of[$tog]=$gi
    cap_of[${#exes[@]}]=$NEW_TEST_S  # the limit of each of them alone, for all together: none has more time here than it had
    exes+=("${exes[$gi]}") crates+=("${crates[$gi]}") srcs+=("${srcs[$gi]}") whys+=("${whys[$gi]}") argsq+=("$(printf '%q ' --exact "${names[@]}")")
    echo "== test: ${#together[@]} of them in one process first, over what one of them builds for all; with them $((${#names[@]} - ${#together[@]})) more tests of that program"
  else lone=(${gates[@]+"${gates[@]}"}) together=(); fi
  for ((i = 0; i < nbins; i++)); do
    [[ " ${also[*]-} " != *" $i "* ]] || continue  # behind the run together, if it leaves any
    [ -n "${idle[$i]:-}" ] || { if [ -n "${cap_of[$i]:-}" ]; then torun=("$i" ${torun[@]+"${torun[@]}"}); else torun+=("$i"); fi; continue; }
    state[$i]=ok
    echo "0 0" > "$logs/test-bin.$i.rc"
    : > "$logs/test-bin.$i.log"
  done
  # Those that the change speaks of first, then the rest, of each lot the cheapest first (ci/order_tests.py); the runs with a limit of their own stay in front.
  local plain=() led=()
  for i in ${torun[@]+"${torun[@]}"}; do if [ -n "${cap_of[$i]:-}" ]; then led+=("$i"); else plain+=("$i"); fi; done
  if [ ${#plain[@]} -gt 1 ] && [ -f "$top/ci/order_tests.py" ]; then
    for i in "${plain[@]}"; do
      eval "names=(${argsq[$i]})"
      [ "${names[0]:-}" = --exact ] && [[ " ${names[*]} " != *" --skip "* ]] || names=()
      printf '%s\t%s\t%s\n' "$i" "${tgts[$i]}" "${names[*]:1}"
    done |
      timeout 20 python3 "$top/ci/order_tests.py" "$top/ci/main_test_costs.tsv" "$logs/metadata.json" "$ws" "$(git -C "$ws" merge-base "$base" HEAD)" > "$logs/test-order" 2> "$logs/test-order.err"
    if [ "$(tr -d '*' < "$logs/test-order" | sort -n | paste -sd ' ')" = "$(printf '%s\n' "${plain[@]}" | sort -n | paste -sd ' ')" ]; then  # each run once, or the order stays
      mapfile -t plain < <(tr -d '*' < "$logs/test-order")
      for i in $(sed -n 's/\*$//p' "$logs/test-order"); do spoken[$i]=1; done
    fi
    torun=(${led[@]+"${led[@]}"} "${plain[@]}")
  fi
  [ ${#fixes[@]} -eq 0 ] || echo "== test: ${#fixes[@]} tests that are red on main and that this red-fix is to cure, each whole, up to $RED_TEST_S s"
  # What an earlier check showed red of a program of SHARED_GATES runs together too, under the limit that each has: 18 processes of that program at once, each with plans of its own, filled a check's 90 GB.
  local btog="" bjoin=() bown=()
  for i in ${befores[@]+"${befores[@]}"}; do
    if [ "${fixname[$i]}" != :: ] && [[ " $SHARED_GATES " == *" ${crates[$i]}/${tgts[${of[$i]}]##*$'\t'} "* ]] && { [ ${#bjoin[@]} -eq 0 ] || [ "${exes[$i]}" = "${exes[${bjoin[0]}]}" ]; }; then bjoin+=("$i"); else bown+=("$i"); fi
  done
  if [ ${#bjoin[@]} -gt 1 ]; then
    names=() btog=${#exes[@]} gi=${bjoin[0]}
    for i in "${bjoin[@]}"; do names+=("${fixname[$i]}"); done
    of[$btog]=${of[$gi]} cap_of[$btog]=$RED_TEST_S
    exes+=("${exes[$gi]}") crates+=("${crates[$gi]}") srcs+=("${srcs[$gi]}") whys+=("${whys[$gi]}") argsq+=("$(printf '%q ' --exact "${names[@]}")")
  else bown=(${befores[@]+"${befores[@]}"}) bjoin=(); fi
  [ ${#befores[@]} -eq 0 ] || echo "== test: ${#bitems[@]} tests that an earlier check of this request showed red, in $((${#bown[@]} + (${#bjoin[@]} > 0))) runs of their own, first, each up to $RED_TEST_S s"
  rest_begin
  run_bins ${btog:+"$btog"} ${bown[@]+"${bown[@]}"} ${fixes[@]+"${fixes[@]}"} ${asked_runs[@]+"${asked_runs[@]}"} ${tog:+"$tog"} ${lone[@]+"${lone[@]}"} ${torun[@]+"${torun[@]}"}
  if [ -n "$btog" ]; then
    read -r r said < "$logs/test-bin.$btog.rc"
    bown=()
    for i in "${bjoin[@]}"; do  # to each what the run said of it, as a run of its own says it
      n=${fixname[$i]}
      echo 0 > "$logs/test-bin.$i.cpu"
      if grep -qxF -e "test $n ... ok" -e "test $n - should panic ... ok" "$logs/test-bin.$btog.log"; then
        grep -xF -e "test $n ... ok" -e "test $n - should panic ... ok" "$logs/test-bin.$btog.log" > "$logs/test-bin.$i.log"
        echo "0 $said" > "$logs/test-bin.$i.rc"
      elif grep -qxF -e "test $n ... FAILED" -e "test $n - should panic ... FAILED" "$logs/test-bin.$btog.log"; then
        alone_red "$logs/test-bin.$btog.log" "$n" > "$logs/test-bin.$i.log"
        echo "101 $said" > "$logs/test-bin.$i.rc"
      elif [ "$r" -eq 124 ] || [ "$r" -eq 137 ]; then
        echo "bar.sh: no answer in the run together (exit $r)" > "$logs/test-bin.$i.log"
        echo "$r $said" > "$logs/test-bin.$i.rc"
      else bown+=("$i"); continue; fi  # another test ended the process: by itself then
      bin_state "$i"
    done
    state[$btog]=ok for_mem[$btog]=""  # the word on each of them is its own
    [ ${#bown[@]} -eq 0 ] || run_bins "${bown[@]}"
  fi
  if [ -n "$tog" ]; then
    read -r _ tog_s < "$logs/test-bin.$tog.rc"
    state[$tog]=ok lone=()  # the word on each of them is its own
    for i in "${together[@]}"; do
      if said=$(grep -E "^test ${gate_of[$i]}( - should panic)? \.\.\. ok$" "$logs/test-bin.$tog.log"); then
        echo "$said" > "$logs/test-bin.$i.log"
        echo "0 $tog_s" > "$logs/test-bin.$i.rc"
        echo 0 > "$logs/test-bin.$i.cpu"
        state[$i]=ok tog_n=$((tog_n + 1))
      else lone+=("$i"); fi
    done
    for i in ${also[@]+"${also[@]}"}; do
      eval "names=(${argsq[$i]})"
      left=()
      : > "$logs/test-bin.$i.log"
      for n in "${names[@]:1}"; do
        if said=$(grep -E "^test $n( - should panic)? \.\.\. ok$" "$logs/test-bin.$tog.log"); then echo "$said" >> "$logs/test-bin.$i.log"; else left+=("$n"); fi
      done
      if [ ${#left[@]} -eq 0 ]; then
        echo "0 $tog_s" > "$logs/test-bin.$i.rc"
        echo 0 > "$logs/test-bin.$i.cpu"
        state[$i]=ok
      else
        also_said[$i]=$(cat "$logs/test-bin.$i.log")
        argsq[$i]=$(printf '%q ' --exact "${left[@]}")
        lone+=("$i")
      fi
    done
    [ ${#lone[@]} -eq 0 ] || run_bins "${lone[@]}"
    for i in "${!also_said[@]}"; do printf '%s\n' "${also_said[$i]}" >> "$logs/test-bin.$i.log"; done  # whoever asks what became of a named test reads its run's log
  fi
  [ "$ask_beside" = 0 ] || { ask_judge; [ ${#ask_bad[@]} -eq 0 ] || gfail=1; }
  # An item stands as its worst run does.
  local -A before_is=()
  for i in ${befores[@]+"${befores[@]}"}; do
    n=${fixname[$i]} bi=${before_of[$i]}
    read -r _ gt < "$logs/test-bin.$i.rc"
    if [ "${state[$i]}" = ok ] && { { [ "$n" = :: ] && grep -qE '^test .* \.\.\. ok$' "$logs/test-bin.$i.log"; } || grep -qF -e "test $n ... ok" -e "test $n - should panic ... ok" "$logs/test-bin.$i.log"; }; then
      before_is[$bi]+=" ok"
    elif [ "${state[$i]}" = excused ]; then before_is[$bi]+=" main"
    elif [ "${state[$i]}" = cut ] && [ "$n" != :: ]; then
      before_is[$bi]+=" cut" gate_cut=1
      not_run "$i" "$n"
      echo "RED TEST CUT: ${crates[$i]}: $n: red in an earlier check of this request, stopped at its limit of $RED_TEST_S s after $gt s; load $(cut -d' ' -f 1 /proc/loadavg), on $(nproc --all) CPUs" >> "$logs/cuts.test"
    elif [ "${state[$i]}" = ok ]; then lost_of[$bi]="its run asked no test (it is ignored)"; before_is[$bi]+=" lost"
    else
      before_is[$bi]+=" red" gfail=1  # a failed one is named with the failed binaries below
      [ "${state[$i]}" != cut ] || echo "$bi, red in an earlier check of this request, was stopped at $RED_TEST_S s" | fail_lines test
    fi
  done
  for bi in ${bitems[@]+"${bitems[@]}"}; do
    case "${before_is[$bi]:-}" in
      *red*) bred+=("$bi") ;; *cut*) bcut+=("$bi") ;; *lost*) ;; *main*) bmain+=("$bi") ;; *ok*) bok+=("$bi") ;;
    esac
    [ -n "${lost_of[$bi]:-}" ] || continue
    if [ -n "${asked_of[$bi]:-}" ] && [[ "${before_is[$bi]:-}" != *lost* ]]; then continue; fi  # another program of the name has it
    if [ "${lost_of[$bi]}" = gone ]; then bgone+=("$bi")
    else
      bcannot+=("$bi") gfail=1
      echo "$bi, red in an earlier check of this request, cannot run here: ${lost_of[$bi]}" | fail_lines test
    fi
  done
  [ ${#bcannot[@]} -eq 0 ] || gfail=1
  before_line
  for i in ${fixes[@]+"${fixes[@]}"}; do
    n=${fixname[$i]}
    read -r _ gt < "$logs/test-bin.$i.rc"
    if [ "${state[$i]}" = ok ] && grep -qF -e "test $n ... ok" -e "test $n - should panic ... ok" "$logs/test-bin.$i.log"; then
      cured+=("$n $gt s")
    elif [ "${state[$i]}" = cut ]; then
      fixcut+=("$n") gate_cut=1
      not_run "$i" "$n"
      echo "RED TEST CUT: ${crates[$i]}: $n: what this red-fix is to cure, stopped at its limit of $RED_TEST_S s after $gt s; load $(cut -d' ' -f 1 /proc/loadavg), on $(nproc --all) CPUs" >> "$logs/cuts.test"
    else
      still+=("$n")
      if [ "${fix_of[$i]}" = named ]; then
        gfail=1
        echo "red-fix: $n, which its text says it cures, does not end ok" | fail_lines test
      else state[$i]=excused; fi  # main's: red here only when nothing is cured
    fi
  done
  if [ ${#fixgone[@]} -gt 0 ]; then
    gfail=1
    echo "red-fix: no program here has the test that it is to cure: ${fixgone[*]}" | fail_lines test
  fi
  if [ ${#still[@]} -gt 0 ] && [ $((${#cured[@]} + ${#fixcut[@]})) -eq 0 ]; then
    gfail=1
    echo "red-fix: it cures nothing: red on main and here: ${still[*]} (for another red, name it in the text: red-test: <crate>/<program>::<test>, or red-test: none, <why>; of a red in Verus or a lint: check-red: <crate>, <its words>)" | fail_lines test
  fi
  [ $((${#fixes[@]} + ${#fixgone[@]})) -eq 0 ] ||
    echo "RED-FIX: cured: $(IFS=,; echo "${cured[*]:-none}"); red still: ${still[*]:-none}; not ended: ${fixcut[*]:-none}" > "$logs/red-fix.txt"
  for i in ${gates[@]+"${gates[@]}"}; do
    read -r _ gt < "$logs/test-bin.$i.rc"
    if [ "${state[$i]}" = excused ] || { [ "${state[$i]}" = ok ] &&
      grep -qE "^test ${gate_of[$i]}( - should panic)? \.\.\. ok$" "$logs/test-bin.$i.log"; }; then
      if [ -n "$tog" ] && [[ " ${together[*]-} " == *" $i "* ]] && [[ " ${lone[*]-} " != *" $i "* ]]; then continue; fi  # told together
      gok+=("${gate_of[$i]} $gt s")
    elif [ "${state[$i]}" = cut ]; then
      echo "bar.sh: gate test not done in $NEW_TEST_S s: ${gate_of[$i]}" >> "$logs/test-bin.$i.log"
      gwait+=("$i")  # judged below: a later run of its file may have it
    else
      gbad+=("${gate_of[$i]}")
      case "${state[$i]}" in
        ok) echo "bar.sh: gate test that ran nothing (renamed, deleted or ignored: ci/bar_gate_tests.tsv): ${gate_of[$i]}" \
          >> "$logs/test-bin.$i.log" ;;
      esac
      gfail=1  # it failed, or ran nothing
      echo "gate test did not end ok (ci/bar_gate_tests.tsv; it is never left to main): ${gate_of[$i]} (${state[$i]}, $gt s)" | fail_lines test
    fi
  done
  printf '%s\n' "${tgts[@]}" > "$logs/ran-targets.tsv"
  for i in "${!exes[@]}"; do printf '%s\t%s\n' "${exes[$i]}" "${whys[$i]}"; done >> "$logs/ran-binaries.tsv"
  # The tests the cap left (header, "Test lane, the 30 s cap"): split by cut_shards, the ones not left run again.
  # cutleft[I]: binary I's tests left for good, one a line; nolist: the cut binaries whose tests could not be listed.
  local -A cutleft=() cutok=() nolist=() cutfail=()
  local unf shard names th again=()
  for ((i = 0; i < nbins; i++)); do
    [ "${state[$i]}" = cut ] || continue
    cutok[$i]=$(grep -cE '^test .* \.\.\. ok$' "$logs/test-bin.$i.log" || true)
    if ! unf=$(cut_unfinished "${whys[$i]}" "${exes[$i]}" "${argsq[$i]}" "$logs/test-bin.$i.log"); then
      nolist[$i]=1
      echo "bar.sh: stopped at the $test_cap s cap; left to coral-main-tests (no test had failed)" >> "$logs/test-bin.$i.log"
      continue
    fi
    # A gate test that ended `ok` in its own process is done: where the file runs by module filters it is in this run too, and a second run of long ones would take the edited tests' time.
    for n in ${gates[@]+"${gates[@]}"}; do
      [ "${exes[$n]}" != "${exes[$i]}" ] || [ "${state[$n]}" != ok ] || unf=$(awk -F'\t' -v g="${gate_of[$n]}" '$2 != g' <<< "$unf")
    done
    [ -n "$unf" ] || continue
    th=$(tr '\0' '\n' < "${whys[$i]}/env" | sed -n 's/^RUST_TEST_THREADS=\([1-9][0-9]*\)$/\1/p' | tail -n 1)
    [ -n "$th" ] || { th=$threads; ! wide "$i" || th=$WIDE_THREADS; }
    unf=$(cut_shards "$th" "${hskip[${crates[$i]}]:-}" <<< "$unf")
    cutleft[$i]=$(sed -n 's/^left //p' <<< "$unf")
    for shard in waiting started; do
      mapfile -t names < <(sed -n "s/^$shard //p" <<< "$unf")
      [ ${#names[@]} -gt 0 ] || continue
      again+=("${#exes[@]}")
      of[${#exes[@]}]=$i
      [ -z "${lnamed[$i]+x}" ] || lnamed[${#exes[@]}]=${lnamed[$i]}
      exes+=("${exes[$i]}") crates+=("${crates[$i]}") srcs+=("${srcs[$i]}") whys+=("${whys[$i]}")
      argsq+=("$(printf '%q ' --exact "${names[@]}")")
    done
    echo "bar.sh: stopped at the $test_cap s cap after ${cutok[$i]} passed; unfinished, left to coral-main-tests:" \
      "$(paste -sd ' ' <<< "${cutleft[$i]:-none}"); run again below: $(grep -vc '^left ' <<< "$unf" || true)" >> "$logs/test-bin.$i.log"
  done
  local again_s=0 at
  if [ ${#again[@]} -gt 0 ]; then
    at=$(ms_now)
    echo "== test: ${#again[@]} more runs, $atonce, of the tests the cap left, each capped at $test_cap s"
    run_bins "${again[@]}"
    again_s=$(secs_since "$at")
    for i in "${again[@]}"; do
      case "${state[$i]}" in
        ok | excused) unf="" ;;
        fail) cutfail[${of[$i]}]=1; continue ;;
        cut) unf=$(cut_unfinished "${whys[$i]}" "${exes[$i]}" "${argsq[$i]}" "$logs/test-bin.$i.log" | cut -f 2-) ||
          { eval "names=(${argsq[$i]})"; unf=$(printf '%s\n' "${names[@]:1}"); }
          echo "bar.sh: stopped at the $test_cap s cap again; unfinished, left to coral-main-tests: $(paste -sd ' ' <<< "$unf")" \
            >> "$logs/test-bin.$i.log" ;;
      esac
      cutok[${of[$i]}]=$((cutok[${of[$i]}] + $(grep -cE '^test .* \.\.\. ok$' "$logs/test-bin.$i.log" 2> /dev/null || true)))
      [ -z "$unf" ] || cutleft[${of[$i]}]+="${cutleft[${of[$i]}]:+$'\n'}$unf"
    done
  fi
  # What the cap and the clock left goes on as long as the proofs or clippy of this check work: one run a program, at the lowest priority, beside the passes below. Nobody waits for it, for it is stopped when they end, and nothing that has to
  # be done begins later for it.
  local more=() moreruns=() more_pid=""
  if others_work; then
    for i in "${!cutleft[@]}"; do [ -z "$(sed '/^$/d' <<< "${cutleft[$i]}")" ] || more+=("$i"); done
  fi
  if [ ${#more[@]} -gt 0 ]; then
    mapfile -t names < <(for i in "${more[@]}"; do printf '%s\t%s\t%s\n' "$i" "${tgts[$i]}" "$(paste -sd' ' <<< "${cutleft[$i]}")"; done |
      timeout 20 python3 "$top/ci/order_tests.py" "$top/ci/main_test_costs.tsv" "$logs/metadata.json" "$ws" "$(git -C "$ws" merge-base "$base" HEAD)" 2> /dev/null | tr -d '*')
    [ ${#names[@]} -ne ${#more[@]} ] || more=("${names[@]}")
    for i in "${more[@]}"; do
      mapfile -t names < <(sed '/^$/d' <<< "${cutleft[$i]}")
      moreruns+=("${#exes[@]}")
      of[${#exes[@]}]=$i beside[${#exes[@]}]=1
      exes+=("${exes[$i]}") crates+=("${crates[$i]}") srcs+=("${srcs[$i]}") whys+=("${whys[$i]}") argsq+=("$(printf '%q ' --exact "${names[@]}")")
    done
    echo "== test: what the cap and the clock left, while the proofs or clippy work, beside what follows: ${#moreruns[@]} runs, $atonce"
    (run_bins "${moreruns[@]}") > /dev/null 2>&1 &
    more_pid=$!
  fi
  # The new tests among the ones left: each alone, up to NEW_TEST_S.
  local alone=() fresh=() newok=() newslow=() newlate=() alone_s alone_cpu a b
  local -A late_of=()
  local fresh_all=""  # asked once for the names of all programs: it reads every source file of the merge base
  for i in "${!cutleft[@]}"; do [ -z "${cutleft[$i]}" ] || fresh_all+=${cutleft[$i]}$'\n'; done
  [ -z "$fresh_all" ] || fresh_all=$(sed '/^$/d' <<< "$fresh_all" | sort -u | new_tests)
  for i in "${!cutleft[@]}"; do
    [ -n "${cutleft[$i]}" ] && [ -n "$fresh_all" ] || continue
    mapfile -t fresh < <(grep -xF -f <(printf '%s\n' "$fresh_all") <<< "${cutleft[$i]}")
    for n in "${fresh[@]}"; do
      alone+=("${#exes[@]}")
      new_run "$i" "$n"
    done
  done
  if [ ${#alone[@]} -gt 0 ]; then
    echo "== test: ${#alone[@]} new tests the cap left, $atonce, each alone and capped at $NEW_TEST_S s"
    run_bins "${alone[@]}"
    for i in "${alone[@]}"; do
      eval "names=(${argsq[$i]})"
      n=${names[1]}
      read -r _ alone_s < "$logs/test-bin.$i.rc"
      case "${state[$i]}" in
        ok | excused) newok+=("$n $alone_s s") ;;
        cut)
          # The clock alone says nothing on a full host. Such a test is dear when it took its limit of processor seconds, and may hang when it took less than a tenth of them: both are red.
          # Between the two the host was slow: no answer, as an edited test that was stopped (on a loaded host 37 s of processor can take 60 s by the clock).
          read -r alone_cpu 2> /dev/null < "$logs/test-bin.$i.cpu" || alone_cpu=0
          if [ "$alone_cpu" -lt "$NEW_TEST_S" ] && [ "$((alone_cpu * 10))" -ge "$NEW_TEST_S" ]; then
            newlate+=("$n ($alone_cpu CPU s)") late_of[$i]=1 gate_cut=1
            not_run "$i" "$n"
            read -r a b _ < /proc/loadavg
            echo "NEW TEST NOT RUN: ${crates[$i]}: $n: stopped at its limit of $NEW_TEST_S s after $alone_s s, $alone_cpu of them on a processor; load $a, $b over 5 minutes, on $(nproc --all) CPUs" >> "$logs/cuts.test"
            cutleft[${of[$i]}]=$(grep -vxF -e "$n" <<< "${cutleft[${of[$i]}]}" || true)
            continue
          fi
          newslow+=("$n")
          not_run "$i" "$n"
          echo "bar.sh: new test over the $NEW_TEST_S s a new test may take alone: $n" >> "$logs/test-bin.$i.log" ;;
        *) ;;  # failed: counted and named with the failed binaries below
      esac
      cutleft[${of[$i]}]=$(grep -vxF -e "$n" <<< "${cutleft[${of[$i]}]}" || true)
      [ "${state[$i]}" = ok ] || cutfail[${of[$i]}]=1
    done
  fi
  # The tests that the diff edits among the ones still left: one run a program, up to OWN_TEST_S.
  local mine=() ownok=0 ownno=() ownbad=() ownhelp=() undone=() calls=() asked=() helpok=() helpcut=() room d e a b c f
  local owns=()
  for i in "${!cutleft[@]}"; do  # which they are is read beside each other, a process a program
    [ -n "${cutleft[$i]}" ] || continue
    d=""
    for e in "${package_dirs[@]}"; do [ "${e%%=*}" != "${crates[$i]}" ] || d=${e#*=}; done
    [ -n "$d" ] || continue
    while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n 2> /dev/null || true; done
    ( r=0
      own_tests "$wsp$d" "${srcs[$i]#unittests }" <<< "${cutleft[$i]}" > "$logs/own-tests.$i" 2> "$logs/own-tests.$i.err" || r=$?
      echo "$r" > "$logs/own-tests.$i.rc" ) &
    owns+=("$!")
  done
  [ ${#owns[@]} -eq 0 ] || wait "${owns[@]}" 2> /dev/null || true
  for i in "${!cutleft[@]}"; do
    [ -n "${cutleft[$i]}" ] || continue
    d=""
    for e in "${package_dirs[@]}"; do [ "${e%%=*}" != "${crates[$i]}" ] || d=${e#*=}; done
    [ -n "$d" ] || continue  # the diff edits no file of this crate
    if [ "$(cat "$logs/own-tests.$i.rc" 2> /dev/null)" != 0 ]; then  # no word is no answer
      ownbad+=("${crates[$i]}")
      continue
    fi
    mapfile -t names < <(sed -n 's/^run //p' "$logs/own-tests.$i" | grep -vxF -f <(printf '%s' "${hskip[${crates[$i]}]:-}"))
    e=${exes[$i]##*/}
    mapfile -t -O "${#ownhelp[@]}" ownhelp < <(sed -nE "s|^helper ([0-9]+) (.*)|\\2 (\\1 tests of ${crates[$i]}/${e%-*})|p" "$logs/own-tests.$i")
    [[ "${lnamed[$i]:-}" != *"|called" ]] || { helpcut+=("${crates[$i]}/${e%-*} $(paste -sd' ' <<< "${cutleft[$i]}")"); continue; }  # it had the time of the edited tests already
    while read -r _ c n f; do [ -z "$n" ] || grep -qxF -e "$n" <<< "${hskip[${crates[$i]}]:-}" || calls+=("$c $i $n $f"); done < <(grep '^call ' "$logs/own-tests.$i")
    [ ${#names[@]} -gt 0 ] || continue
    mine+=("${#exes[@]}")
    own_run "$i" "${names[@]}"
  done
  # An edited helper is run by a test that calls it: else a check passes while the tests that use the helper are red, when the cap has left them.
  # Beside the edited tests, in as many programs as there is room for at once and in one at least, the quickest first. A red counts. One that is stopped, or takes longer on
  # main than it would get, stays with main, as all that the cap left.
  room=$((par - ${#mine[@]})); [ "$room" -ge 1 ] || room=1
  while read -r c i n f; do
    [ -n "$n" ] || continue
    e=${exes[$i]##*/} e=${crates[$i]}/${e%-*}
    if [ "$c" -ge "$OWN_TEST_S" ]; then helpcut+=("$e $n ($c s on main)"); continue; fi
    [ ${#asked[@]} -lt "$room" ] || continue
    asked+=("${#exes[@]}")
    own_run "$i" "$n"
  done < <(printf '%s\n' ${calls[@]+"${calls[@]}"} | sort -s -n -k1,1)
  if [ $((${#mine[@]} + ${#asked[@]})) -gt 0 ]; then
    [ ${#mine[@]} -eq 0 ] || echo "== test: the tests that this diff edits and the cap left: ${#mine[@]} runs, $atonce, each capped at $OWN_TEST_S s"
    [ ${#asked[@]} -eq 0 ] || echo "== test: beside them a test that calls a helper that this diff edits, where the cap left all that do: ${#asked[@]} of ${#calls[@]} programs, each capped at $OWN_TEST_S s"
    run_bins ${mine[@]+"${mine[@]}"} ${asked[@]+"${asked[@]}"}
    for i in ${mine[@]+"${mine[@]}"}; do
      eval "names=(${argsq[$i]})"
      names=("${names[@]:1}")
      cutleft[${of[$i]}]=$(grep -vxF -f <(printf '%s\n' "${names[@]}") <<< "${cutleft[${of[$i]}]}" || true)
      [ "${state[$i]}" = ok ] || cutfail[${of[$i]}]=1
      case "${state[$i]}" in
        ok | excused) ownok=$((ownok + ${#names[@]})) ;;
        cut) unf=$(cut_unfinished "${whys[$i]}" "${exes[$i]}" "${argsq[$i]}" "$logs/test-bin.$i.log" | cut -f 2-) || unf=""
          [ -n "$unf" ] || unf=$(printf '%s\n' "${names[@]}")
          mapfile -t undone <<< "$unf"
          ownno+=("${undone[@]}") gate_cut=1  # no answer, as a gate test that was stopped
          not_run "$i" "${undone[@]}"
          read -r a b _ < /proc/loadavg
          echo "OWN TESTS NOT RUN: ${crates[$i]}: ${undone[*]}: edited here, and stopped at their limit of $OWN_TEST_S s together (they are not left to main). On a quiet host too? Then smaller cases, or a helper that fewer tests hang on: an edited helper counts for every test of its module; load $a, $b over 5 minutes, on $(nproc --all) CPUs" >> "$logs/cuts.test" ;;
        *) ;;  # failed: counted and named with the failed binaries below
      esac
    done
  fi
  if [ ${#asked[@]} -gt 0 ]; then
    for i in "${asked[@]}"; do
      eval "names=(${argsq[$i]})"
      e=${exes[$i]##*/} e=${crates[$i]}/${e%-*}
      case "${state[$i]}" in
        ok | excused) helpok+=("$e ${names[1]}"); cutleft[${of[$i]}]=$(grep -vxF -e "${names[1]}" <<< "${cutleft[${of[$i]}]}" || true) ;;
        cut) helpcut+=("$e ${names[1]}") ;;
        *) cutfail[${of[$i]}]=1 ;;  # failed: counted and named with the failed binaries below
      esac
    done
  fi
  # The tests of what is edited, which nothing above has run (header).
  local mods=() modok=0 modleft=0 modnot="" modrow="" mt=0 by ut=$top/ci/unasked_tests.py
  if [ -f "$ut" ] && [ "$MODULE_TEST_S" -gt 0 ] &&
    ! python3 "$ut" --run "$top/ci/main_test_costs.tsv" "$(git -C "$ws" merge-base "$base" HEAD)" "$logs/metadata.json" "$ws" "$logs/changed.txt" "$logs" > "$logs/module-tests.tsv" 2> "$logs/module-tests.err"; then
    modrow="; the tests of what is edited are not known: $(tail -n 1 "$logs/module-tests.err")"
  elif [ -s "$logs/module-tests.tsv" ]; then
    by=$(($(ms_now) + MODULE_RUN_S * 1000)) mt=$(ms_now)
    local -A lib_of=()
    for ((i = 0; i < nbins; i++)); do
      [[ "${srcs[$i]}" != unittests*lib.rs ]] || [ -n "${lib_of[${crates[$i]}]:-}" ] || lib_of[${crates[$i]}]=$i
    done
    for c in $(cut -f 1 "$logs/module-tests.tsv" | sort -u); do  # the quick ones, together
      [ -n "${lib_of[$c]:-}" ] || continue
      mapfile -t names < <(awk -F'\t' -v c="$c" '$1 == c && $2 == 0 { print $3 }' "$logs/module-tests.tsv" | grep -vxF -f <(printf '%s' "${hskip[$c]:-}"))
      [ ${#names[@]} -eq 0 ] || { mods+=("${#exes[@]}"); module_run "$by" "${lib_of[$c]}" "${names[@]}"; }
    done
    while IFS=$'\t' read -r c _ n; do
      [ -n "${lib_of[$c]:-}" ] && ! grep -qxF -e "$n" <<< "${hskip[$c]:-}" || continue
      mods+=("${#exes[@]}")
      module_run "$by" "${lib_of[$c]}" "$n"
    done < <(awk -F'\t' '$2 > 0' "$logs/module-tests.tsv")
  fi
  if [ ${#mods[@]} -gt 0 ]; then
    echo "== test: the tests of the edited files and modules that nothing has asked: ${#mods[@]} runs, $atonce, each capped at $MODULE_TEST_S s, none begun after $MODULE_RUN_S s"
    run_bins "${mods[@]}"
    for i in "${mods[@]}"; do
      eval "names=(${argsq[$i]})"
      names=("${names[@]:1}")
      unf=""
      case "${state[$i]}" in
        ok | excused) ;;
        cut) unf=$(cut_unfinished "${whys[$i]}" "${exes[$i]}" "${argsq[$i]}" "$logs/test-bin.$i.log" | cut -f 2-) || unf=""
          [ -n "$unf" ] || unf=$(printf '%s\n' "${names[@]}") ;;
        *) cutfail[${of[$i]}]=1; continue ;;  # failed: counted and named with the failed binaries below
      esac
      mapfile -t names < <(printf '%s\n' "${names[@]}" | grep -vxF -f <(printf '%s' "$unf"))
      modok=$((modok + ${#names[@]})) modnot+=${unf:+$unf$'\n'}
      [ ${#names[@]} -eq 0 ] || [ -z "${cutleft[${of[$i]}]:-}" ] ||
        cutleft[${of[$i]}]=$(grep -vxF -f <(printf '%s\n' "${names[@]}") <<< "${cutleft[${of[$i]}]}" || true)
    done
    modrow="; of the edited files and modules $modok more tests ran and passed in $(secs_since "$mt") s"
  fi
  # The gate tests that were stopped at first: one that another run of the same program in this check ended `ok` (the diff edits its file) is done.
  for i in ${gwait[@]+"${gwait[@]}"}; do
    read -r _ gt < "$logs/test-bin.$i.rc"
    for e in "${!exes[@]}"; do
      [ "$e" != "$i" ] && [ "${exes[$e]}" = "${exes[$i]}" ] && grep -qE "^test ${gate_of[$i]}( - should panic)? \.\.\. ok$" "$logs/test-bin.$e.log" || continue
      gok+=("${gate_of[$i]} (stopped after $gt s, ok in the run of its edited file)")
      continue 2
    done
    gbad+=("${gate_of[$i]}") gate_cut=1
    not_run "$i" "${gate_of[$i]}"
    read -r a b _ < /proc/loadavg
    echo "GATE-CUT: ${gate_of[$i]}: stopped at its limit of $NEW_TEST_S s after $gt s (it is never left to main); load $a, $b over 5 minutes, on $(nproc --all) CPUs" >> "$logs/cuts.test"
  done
  local run_s s=0 npass=0 nfail=0 over=() fails=() slow="" slow_s=-1 r bs name lnone="" nbegun=0 nu shown nleft=0 leftn=()
  run_s=$(secs_since "$rt")
  # What the new tests cost main's test shard, in CPU seconds: not when a binary failed, whose tests may do anything.
  local -A costed=()
  local -a cost_i=()
  local all_new="" cnames crun=0 cpids=() ct unasked=0 cost_sum cost_note=""
  if [[ " ${state[*]} " != *" fail "* ]]; then
    for ((i = 0; i < nwhole; i++)); do
      [ -z "${costed[${exes[$i]}]:-}" ] || continue
      costed[${exes[$i]}]=1
      cut_unfinished "${whys[$i]}" "${exes[$i]}" "" /dev/null | cut -f 2- > "$logs/new-cost.$i.names" || true
      cost_i+=("$i")
    done
    [ ${#cost_i[@]} -eq 0 ] || all_new=$(cat "$logs"/new-cost.*.names | sort -u | new_tests)
  fi
  if [ -n "$all_new" ]; then
    ct=$(ms_now)
    for i in "${cost_i[@]}"; do
      mapfile -t cnames < <(grep -xF -f <(echo "$all_new") "$logs/new-cost.$i.names")
      [ ${#cnames[@]} -gt 0 ] || continue
      while [ "$crun" -ge "$par" ]; do wait -n 2> /dev/null || true; crun=$(jobs -rp | grep -cvxF -e "${more_pid:-none}" -e "${over_pid:-none}" || true); done
      [ "$(secs_since "$ct")" -lt "$NEW_COST_CLOCK_S" ] || { unasked=$((unasked + ${#cnames[@]})); continue; }
      printf '%s\n' "${cnames[@]}" > "$logs/new-cost.$i.new"
      new_cost "${whys[$i]}" "${exes[$i]}" "$threads" "$logs/new-cost.$i" "${cnames[@]}" &
      cpids+=("$!") crun=$((crun + 1))
      printf '%s\t%s\t%s\n' "$i" "${#cnames[@]}" "${tgts[$i]##*$'\t'}" >> "$logs/new-cost.tsv"
    done
    wait "${cpids[@]}" 2> /dev/null || true
    # dearest first; `+`: stopped at a limit, so it costs more
    while IFS=$'\t' read -r i n name; do
      read -r cpu r 2> /dev/null < "$logs/new-cost.$i" || { cpu=0.0 r=1; }
      printf '%s\t%s\t%s\t%s\n' "$cpu" "$n" "$name" "$([ "$r" -eq 0 ] || echo +)"
    done < "$logs/new-cost.tsv" | sort -rn | awk -F'\t' -v unasked="$unasked" '
      BEGIN { if (unasked) more = " or more" }
      { s += $1; k += $2; if ($4 != "") more = " or more"; if (NR <= 4) t = t (t ? ", " : "") $3 " " $1 $4 }
      END { if (NR > 4) t = t ", ..."
            if (unasked) t = t "; " unasked " not timed"
            printf("TEST-COST: this pull request adds %.0f CPU s%s to every coral-main-tests run: %d new test%s (%s)\n",
                   s, more, k, (k == 1 ? "" : "s"), t) }' > "$logs/test-cost.txt"
    # from the measured tenths: the line rounds
    cost_sum=$(cut -f 1 "$logs/new-cost.tsv" | while read -r i; do cut -d' ' -f 1 "$logs/new-cost.$i" 2> /dev/null; done |
      awk -v m="$NEW_COST_WARN_S" '{ s += $1 } END { if (s > m) printf "%.0f", s }')
    if [ -n "$cost_sum" ]; then
      while IFS=$'\t' read -r i _ name; do
        read -r cpu _ 2> /dev/null < "$logs/new-cost.$i" || cpu=0.0
        printf '%s\t%s %s CPU s: %s\n' "$cpu" "$name" "$cpu" "$(name_list < "$logs/new-cost.$i.new")"
      done < "$logs/new-cost.tsv" | sort -rn | cut -f 2- |
        sed "s/^/TEST-COST over $NEW_COST_WARN_S CPU s, smaller cases or one shared fixture? /" >> "$logs/test-cost.txt"
      cost_note="; new tests cost $cost_sum CPU s, over $NEW_COST_WARN_S (a warning: see TEST-COST)"
    fi
  fi
  # What went on beside the passes behind the cap: it ends by itself when the proofs and clippy have.
  local morenote="" mok=0 latest=() mpassed=""
  if [ -n "$more_pid" ]; then
    wait "$more_pid" 2> /dev/null || true
    for i in "${moreruns[@]}"; do
      eval "names=(${argsq[$i]})"
      [ -s "$logs/test-bin.$i.rc" ] || { echo "124 0" > "$logs/test-bin.$i.rc"; : > "$logs/test-bin.$i.log"; }
      bin_state "$i"
      case "${state[$i]}" in
        fail) cutfail[${of[$i]}]=1; continue ;;  # counted and named with the failed binaries below
      esac
      mapfile -t names < <(sed -nE 's/^test (.*) \.\.\. ok$/\1/p' "$logs/test-bin.$i.log" | sed 's/ - should panic$//')
      [ ${#names[@]} -gt 0 ] || continue
      mpassed+=$(printf '%s\n' "${names[@]}")$'\n'
      mok=$((mok + ${#names[@]})) cutok[${of[$i]}]=$((${cutok[${of[$i]}]:-0} + ${#names[@]}))
      cutleft[${of[$i]}]=$(grep -vxF -f <(printf '%s\n' "${names[@]}") <<< "${cutleft[${of[$i]}]}" || true)
    done
    [ -z "$modnot" ] || modnot=$(grep -vxF -f <(printf '%s' "${mpassed:-$'\n'}") <<< "$modnot" || true)
    morenote="; while the proofs or clippy worked, ${#moreruns[@]} more runs of what was left: $mok tests passed"
    for i in ${late[@]+"${late[@]}"}; do [ -z "$(sed '/^$/d' <<< "${cutleft[${of[$i]:-$i}]:-}")" ] || latest+=("$i"); done
    late=(${latest[@]+"${latest[@]}"})
  fi
  modleft=$(grep -c . <<< "$modnot" || true)
  [ "$modleft" = 0 ] || modrow+=", $modleft left to main at $MODULE_TEST_S s"
  for i in "${!exes[@]}"; do
    name="${crates[$i]}/${exes[$i]##*/}"
    name=${name%-*}
    printf '     Running %s (%s)\n' "${srcs[$i]}" "${exes[$i]}" >> "$logs/test.log"
    read -r r bs < "$logs/test-bin.$i.rc"
    cat "$logs/test-bin.$i.log" >> "$logs/test.log"
    [ "$bs" -le "$slow_s" ] || { slow_s=$bs slow=$name; }
    if [ -n "${lnamed[$i]+x}" ] && [ "${state[$i]}" != cut ] && [ -z "${of[$i]:-}" ]; then
      # a named test that ran nothing (its row lists a renamed test, or the selection worked its name out wrong) fails the
      # lane below: --exact passes on a name that no test has, and nobody read the note that said so. A run that the cap
      # stopped says nothing of the tests it had not begun, also when another had failed
      for n in ${lgroup[${lnamed[$i]}]}; do
        [ -z "${gate_row["${crates[$i]}"$'\t'"${tgts[$i]##*$'\t'}"$'\t'"$n"]:-}" ] || continue  # it ran in a process of its own
        # libtest writes a #[should_panic] test as `NAME - should panic`
        if [[ "$n" == *:: ]]; then grep -qE "^test ([^ ]*::)?$n[^ ]*( - should panic)? \\.\\.\\. (ok|FAILED)" "$logs/test-bin.$i.log" && continue
        elif grep -qF -e "test $n ... " -e "test $n - should panic ... " "$logs/test-bin.$i.log"; then continue; fi
        if [ -n "${stopped[$i]}" ]; then nbegun=$((nbegun + 1)); else lnone+=" $n"; fi
      done
    fi
    case "${state[$i]}" in
      ok) [ -n "${of[$i]:-}" ] || npass=$((npass + 1)) ;;
      cut)
        if [ -n "${cap_of[$i]:-}" ]; then
          [ -n "${gate_of[$i]:-}${own_of[$i]:-}${late_of[$i]:-}${fix_of[$i]:-}" ] || s=1  # a new test over its limit: named in the row, and no red when the host was slow; a gate test: GATE-CUT; an edited one: OWN TESTS NOT RUN
          continue
        fi
        [ -z "${of[$i]:-}" ] || continue  # counted with its binary
        if [ -n "${nolist[$i]:-}" ]; then
          over+=("$name") leftn+=("$name(not listed)")
        elif [ -n "${cutleft[$i]:-}" ]; then
          nu=$(wc -l <<< "${cutleft[$i]}")
          nleft=$((nleft + nu))
          mapfile -t names <<< "${cutleft[$i]}"
          leftn+=("${names[@]}")
          shown=${names[*]:0:5}
          [ "$nu" -le 5 ] || shown+=" (+$((nu - 5)) more)"
          over+=("$name (${cutok[$i]} passed first; unfinished: $shown)")
        elif [ -z "${cutfail[$i]:-}" ]; then
          npass=$((npass + 1))  # every test of it passed: the cap left none
        fi ;;
      fail)
        nfail=$((nfail + 1)) fails+=("$name (rc $r$([ -z "${for_mem[$i]:-}" ] || echo ", KILLED FOR MEMORY"))") s=1
        echo "$name (rc $r): $(sed -nE 's/^test (.*) \.\.\. FAILED$/\1/p' "$logs/test-bin.$i.log" | name_list)" | fail_lines test
        if [ -n "${lnamed[$i]+x}" ]; then
          # a golden registry test: how to regenerate its file (ci/golden_guard.py hint), in the log and the summary
          IFS='|' read -r lc lf lt _ <<< "${lnamed[$i]}"
          python3 "$top/ci/golden_guard.py" hint --repo "$top" --crate "$lc" --target "${lt:+test:$lt}" \
            $(grep -oE '^test \S+ \.\.\. FAILED$' "$logs/test-bin.$i.log" | awk '{print $2}') \
            >> "$logs/test-bin.$i.log" 2>&1 || true
          grep -m1 '^regenerate: ' "$logs/test-bin.$i.log" | sed 's/^/     /' >> "$logs/test-hints.txt" || true
        fi ;;
    esac
  done
  # The summary's CAP-LEFT line (the lanes are subshells: through a file).
  local lw="$nleft tests left by the cap"
  [ "$nleft" -ne 1 ] || lw="1 test left by the cap"
  [ ${#nolist[@]} -eq 0 ] || lw+=" and ${#nolist[@]} binaries whose tests could not be listed"
  [ ${#leftn[@]} -eq 0 ] || echo "CAP-LEFT: $lw ($test_cap s), run after merge by coral-main-tests: ${leftn[*]}" > "$logs/cap-left.txt"
  cat "$logs/test.log"
  [ ! -s "$logs/test-hints.txt" ] || { echo "== test: golden files to regenerate"; cat "$logs/test-hints.txt"; }
  local note="${#tcrates[@]} crates, ${#lkeys[@]} named-test groups (${#litems[@]} items), $nbins binaries: $npass passed"
  [ "$nfail" -eq 0 ] || note+=", FAILED: ${fails[*]}"
  [ ${#excused[@]} -eq 0 ] || note+="; red-fix: failed on main too, excused: ${excused[*]}"
  [ ! -s "$logs/mains-own-cargo.txt" ] || note+="; MAIN'S OWN: $(sort -u "$logs/mains-own-cargo.txt" | name_list)"
  [ ${#late[@]} -eq 0 ] || note+="; ${#late[@]} runs not begun when the test programs had run for $TEST_RUN_S s, left to coral-main-tests: $(for i in "${late[@]}"; do e=${exes[$i]##*/}; echo "${crates[$i]}/${e%-*}"; done | sort -u | name_list)"
  note+=$morenote
  [ ${#again[@]} -eq 0 ] || note+="; the tests the cap cut ran again in ${#again[@]} runs, $again_s s"
  [ ${#over[@]} -eq 0 ] || note+="; $lw; over the $test_cap s cap, left to coral-main-tests: ${over[*]}"
  [ "$ask_beside" = 0 ] || note+="; ASKED AGAIN: ${#asks[@]} tests that an earlier check of this head did not end: $ask_ok passed${ask_bad[*]:+, FAILED: $(IFS=,; echo "${ask_bad[*]}")}"
  [ "$tog_n" -eq 0 ] || note+="; gate tests over what one of them builds, in one process: $tog_n in $tog_s s"
  [ ${#gok[@]} -eq 0 ] || note+="; gate tests, each alone: $(IFS=,; echo "${gok[*]}")"
  [ ${#gbad[@]} -eq 0 ] || note+="; GATE TESTS NOT DONE: ${gbad[*]}"
  [ "$gfail" = 0 ] || s=1
  [ ${#newok[@]} -eq 0 ] || note+="; new tests over the cap, timed alone: $(IFS=,; echo "${newok[*]}")"
  [ ${#newlate[@]} -eq 0 ] || note+="; new tests that did not end in $NEW_TEST_S s on this host: $(IFS=,; echo "${newlate[*]}")"
  [ ${#newslow[@]} -eq 0 ] || echo "new tests over $NEW_TEST_S s alone: ${newslow[*]}" | fail_lines test
  [ ${#newslow[@]} -eq 0 ] || note+="; NEW TESTS OVER $NEW_TEST_S s ALONE: ${newslow[*]} (main's test job cannot hold them: a smaller case, or split them)"
  [ "$ownok" = 0 ] || note+="; $ownok edited tests that the cap had left ran and passed"
  note+=$modrow
  [ ${#ownhelp[@]} -eq 0 ] || note+="; EDITED HELPERS that tests left by the cap may call, not run here: $(IFS=,; echo "${ownhelp[*]}")"
  [ ${#helpok[@]} -eq 0 ] || note+="; for them ran and passed: $(IFS=,; echo "${helpok[*]}")"
  [ ${#helpcut[@]} -eq 0 ] || note+="; for them not done in $OWN_TEST_S s and left to main: $(IFS=,; echo "${helpcut[*]}")"
  if [ ${#ownbad[@]} -gt 0 ]; then
    s=1 note+="; EDITED TESTS NOT KNOWN: own_tests stopped"
    echo "which tests of ${ownbad[*]} this diff edits is not known, and the cap left some: own_tests stopped, see $logs/own-tests.*.err: $(cat "$logs"/own-tests.*.err | tail -n 1)" | fail_lines test
  fi
  [ ${#ownno[@]} -eq 0 ] || note+="; OWN TESTS NOT RUN in $OWN_TEST_S s: ${ownno[*]}"
  note+=$cost_note
  [ "$nbegun" -eq 0 ] || note+="; $nbegun named tests without a result: the cap stopped their run, and it is not run again after a failure"
  # A name that type_users.py read out of the text and that no binary has (a test behind a cfg, say) is told and is no red: the request wrote none of it.
  if [ -n "$typed" ] && [ -n "$lnone" ]; then
    local ltyped
    ltyped=$(tr ' ' '\n' <<< "$lnone" | sed '/^$/d' | grep -xF -f <(tr ' ' '\n' <<< "$typed" | sed 's/^[^=]*=//; /^$/d') | paste -sd' ')
    lnone=$(tr ' ' '\n' <<< "$lnone" | sed '/^$/d' | grep -vxF -f <(tr ' ' '\n' <<< "$typed" | sed 's/^[^=]*=//; /^$/d') | sed 's/^/ /' | tr -d '\n')
    [ -z "$ltyped" ] || note+="; named by an edited type, and no test here has the name: $ltyped"
  fi
  if [ -n "$lnone" ]; then
    s=1 note+="; NAMED TESTS THAT RAN NOTHING:$lnone"
    echo "named tests that ran nothing: no test has the name (its row in ci/golden_tests.tsv or config/consumers, or" \
      "affected.py's name for its file, is wrong):$lnone" | fail_lines test
  fi
  note+="; build $build_s s, run $run_s s ($atonce), slowest $slow $slow_s s${skip_note}"
  test_record "$s" "$(secs_since "$t")" "$note"
}

# --- the lanes: side by side (see "Lanes" in the header), or one after another with BAR_LANES=0.
run_serial() {
  step_lint
  if lint_ends_bar "${codes[-1]}"; then
    for st in "${LANES[@]:1}"; do record "$st" - 0 "not run: $LINT_ENDED"; done
    return 0
  fi
  step_verus; step_clippy; step_test
}
# jobserver_start TOKENS: a GNU make jobserver every cargo of the lanes draws its build jobs from: a fifo holding
# TOKENS one-byte tokens, named in CARGO_MAKEFLAGS (cargo and rustc read it). Each cargo also holds one implicit
# token. Sets js_fd and js_dir; fails if no fifo can be made.
jobserver_start() {
  js_dir=$(mktemp -d "${TMPDIR:-/tmp}/bar-jobserver.XXXXXX") && mkfifo "$js_dir/fifo" && exec {js_fd}<> "$js_dir/fifo" &&
    head -c "$1" /dev/zero | tr '\0' '+' >&"$js_fd" || { [ -z "${js_dir:-}" ] || rm -rf "$js_dir"; return 1; }
  export CARGO_MAKEFLAGS="-j$jobs --jobserver-auth=fifo:$js_dir/fifo"
}
cargo_lanes=3  # verus, clippy, test
js_tokens=$((jobs - cargo_lanes))
[ "$js_tokens" -ge 1 ] || js_tokens=1
if [ -n "$prose_note" ] && [ "$sel_rc" -eq 0 ]; then
  step_lint
  for st in "${LANES[@]:1}"; do record "$st" - 0 "not run: $prose_note"; done
elif [ "${BAR_LANES:-1}" = 0 ]; then
  run_serial
elif ! jobserver_start "$js_tokens"; then
  echo "bar.sh: no jobserver fifo could be made; the lanes run one after another"
  run_serial
else
  lane_dir="$logs/lanes"
  mkdir -p "$lane_dir"
  lanes_t=$SECONDS lane_pids=()
  echo "== lanes: ${LANES[*]} side by side; $jobs jobs ($js_tokens jobserver tokens, $cargo_lanes cargo lanes); each" \
    "lane's output is printed when it ends (also in $lane_dir/<lane>.out)"
  # Each lane in its own process group (job control, only while starting them), so a stopped bar stops each lane's
  # whole tree, with the groups that began in it (the look at the planted faults), and leaves no build running.
  trap '[ "${#lane_pids[@]}" -eq 0 ] || stop_lanes "${lane_pids[@]}"; exit 143' INT TERM
  set -m
  for name in "${LANES[@]}"; do
    (
      lane=$name
      "step_$name"
      : > "$lane_dir/$name.done"
    ) > "$lane_dir/$name.out" 2>&1 < /dev/null &
    lane_pids+=("$!")
  done
  set +m
  # stop_rest WHY I..: stops these lanes and gives each its row.
  stop_rest() {
    local why=$1 i at=$((SECONDS - lanes_t)) pids=()
    shift
    for i in "$@"; do pids+=("${lane_pids[$i]}"); done
    stop_lanes "${pids[@]}"
    for i in "$@"; do
      wait "${lane_pids[$i]}" 2> /dev/null
      # one that ended while it was being stopped has its row
      [ -e "$lane_dir/${LANES[$i]}.done" ] || printf -- '-\n0\nstopped after %s s: %s\n' "$at" "$why" > "$lane_dir/rec.${LANES[$i]}"
      echo "== lane ${LANES[$i]}: stopped; what it had printed:"
      cat "$lane_dir/${LANES[$i]}.out"
    done
  }
  pending=("${!LANES[@]}") looked=$SECONDS verus_end=0 others_end=$SECONDS
  while [ ${#pending[@]} -gt 0 ]; do
    left=()
    reds_now
    for i in "${pending[@]}"; do
      if [ -e "$lane_dir/${LANES[$i]}.done" ] || ! kill -0 "${lane_pids[$i]}" 2> /dev/null; then
        wait "${lane_pids[$i]}" 2> /dev/null
        # its cargo's implicit token goes back to the jobserver, for the lanes still building
        head -c 1 /dev/zero | tr '\0' '+' >&"$js_fd"
        echo "== lane ${LANES[$i]}: ended after $((SECONDS - lanes_t)) s"
        if [ "${LANES[$i]}" = verus ]; then verus_end=$SECONDS; else others_end=$SECONDS; fi
        cat "$lane_dir/${LANES[$i]}.out"
      else
        left+=("$i")
      fi
    done
    pending=(${left[@]+"${left[@]}"})
    if [ ${#pending[@]} -gt 0 ] && [[ " ${pending[*]} " != *" 0 "* ]] &&
      lint_ends_bar "$(sed -n 1p "$lane_dir/rec.lint" 2> /dev/null || echo 1)"; then
      echo "== lint is red after $((SECONDS - lanes_t)) s: the lanes still running are stopped"
      stop_rest "$LINT_ENDED" "${pending[@]}"
      pending=()
    fi
    if [ $((SECONDS - looked)) -ge 2 ] && [ ${#pending[@]} -gt 0 ] && { looked=$SECONDS; faults_red; clippy_red; compile_red; }; then
      echo "RED-NOW: $red_lane: does not compile, after $((SECONDS - lanes_t)) s: $red_what"
      if lint_ends_bar 1; then
        left=() rest=()
        for i in "${pending[@]}"; do if [ "$i" = 0 ]; then left=(0); else rest+=("$i"); fi; done  # lint has its answer soon, and the author mends both at once
        at=$((SECONDS - lanes_t))
        [ ${#rest[@]} -eq 0 ] || stop_rest "$COMPILE_ENDED" "${rest[@]}"
        if [ ! -e "$lane_dir/$red_lane.done" ]; then
          printf '1\n%s\ndoes not compile: %s; the lane stopped there\n' "$at" "$red_what" > "$lane_dir/rec.$red_lane"
          echo "does not compile: $red_what" > "$logs/failures.$red_lane"
        fi
        pending=(${left[@]+"${left[@]}"})
      fi
    fi
    [ ${#pending[@]} -eq 0 ] || sleep 0.2
  done
  trap - INT TERM
  exec {js_fd}>&-
  rm -rf "$js_dir"
  unset CARGO_MAKEFLAGS
  # The rows in ROWS order; a lane with no row fails closed.
  for st in "${LANES[@]}"; do
    if [ -f "$lane_dir/rec.$st" ]; then
      record "$st" "$(sed -n 1p "$lane_dir/rec.$st")" "$(sed -n 2p "$lane_dir/rec.$st")" "$(tail -n +3 "$lane_dir/rec.$st")"
    else
      record "$st" 1 0 "no result: its lane ended without one (see $lane_dir)"
    fi
  done
fi

[ ! -s "$logs/cut-last.txt" ] || cut_last

# --- summary
rc=0
for c in "${codes[@]}"; do [ "$c" = - ] || [ "$c" -eq 0 ] || rc=1; done
total=$((SECONDS - started)) per_step="" by_time=""
for i in "${!steps[@]}"; do per_step+=" ${steps[$i]}=${secs[$i]}"; done
# The edited fake-driver programs run beside the rest of the test lane: their seconds are named by themselves, as the `test` row has the others' alone.
read -r fd_rc fd_secs < "$logs/fake-driver.rc" 2> /dev/null || { fd_rc=- fd_secs=0; }
[ "$fd_rc" = - ] || [ "$fd_secs" -eq 0 ] || per_step+=" fake-driver=$fd_secs"
by_time=$({ for i in "${!steps[@]}"; do echo "${secs[$i]} ${steps[$i]}"; done; [ "$fd_rc" = - ] || echo "$fd_secs fake-driver"; } | grep -v '^0 ' | sort -rn |
  awk '{printf "%s%s %s s", (NR > 1 ? ", " : ""), $2, $1}')
budget=${BAR_BUDGET_SECS:-240}
tline=$(printf '%s head=%s base=%s host=%s total=%s%s' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$head" "$base" \
  "${BAR_HOST:-$(hostname)}" "$total" "$per_step")
# Every pre-merge run's times (tools/bar_health.py reads them: p50, p90 and the slowest step).
time_log=${BAR_TIME_LOG:-$(dirname "$CARGO_TARGET_DIR")/bar-times.log}
printf '%s\n' "$tline" >> "$time_log" || echo "bar.sh: cannot append to $time_log" >&2
over=""
if [ "$total" -gt "$budget" ]; then
  slow_log=${BAR_SLOW_LOG:-$(dirname "$CARGO_TARGET_DIR")/slow-bars.log}
  printf '%s\n' "$tline" >> "$slow_log" || echo "bar.sh: cannot append to $slow_log" >&2
  over="BUDGET EXCEEDED: ${total} s (budget ${budget} s; logged to $slow_log; a warning, not a failure)"
fi
{
  echo
  # The lint lane's DISCLOSE lines (a missing body sign, report-only: see "Lint lane"), once each, for frun's output
  # and the lander's disclosure log.
  cat "$logs/lint-gates.log" 2> /dev/null | grep '^DISCLOSE: ' | awk '!seen[$0]++'
  echo "bar.sh summary ($mode) for $head (base $base)"
  printf '%-10s %-5s %6s  %s\n' step exit secs note
  for i in "${!steps[@]}"; do
    printf '%-10s %-5s %6s  %s\n' "${steps[$i]}" "${codes[$i]}" "${secs[$i]}" "${notes[$i]}"
  done
  setup=""
  [ $((setup_install + setup_warm)) -eq 0 ] ||
    setup="; setup before the lanes, not counted: tools install ${setup_install} s, verus-lint cache warm-up ${setup_warm} s"
  echo "time: total ${total} s of a ${budget} s budget (wall: select, then the slowest lane); steps, slowest first:" \
    "${by_time:-none over 0 s}$setup"
  [ -z "$over" ] || echo "$over"
  # What the look by Verus at planted faults cost (ghost_end): the end of its lane behind that of all others, as far as the look itself took it.
  if [ -f "$logs/ghost-look" ] && read -r look asked unread behind < "$logs/ghost-look"; then
    last=$((${verus_end:-0} - ${others_end:-0}))
    [ "$last" -gt 0 ] || last=0
    [ "$last" -le "$behind" ] || last=$behind
    echo "GHOST-LOOK: $look s for $asked planted faults, $unread not read; the check waited $last s for it alone"
  fi
  # Every failure of every lane, below the `time:` line, where the lander's row parser has stopped. A failed row whose
  # lane listed nothing gives what its note names as failing, else the note's first part.
  cut_how="SO THE BAR IS RED"
  [ "$own_only" = 0 ] || [ -s "$logs/not-run.txt" ] || cut_how="LEFT TO MAIN'S OWN RUNS"
  if [ "$rc" -ne 0 ] || [ "$own_only" = 1 ]; then
    [ ! -s "$logs/cuts.test" ] || { echo "CUT AT ITS LIMIT, $cut_how (it neither passed nor failed; look at the host's load first):"; sed 's/^/  /' "$logs/cuts.test"; }
  fi
  if [ "$rc" -ne 0 ]; then
    f=1
    for i in "${!steps[@]}"; do
      [ "${codes[$i]}" != - ] && [ "${codes[$i]}" -ne 0 ] || continue
      [ "${steps[$i]}" != test ] || [ ! -e "$logs/cut-only" ] || continue  # a limit stopped it, and nothing in it failed
      [ "$f" = 0 ] || { echo "FAILURES:"; f=0; }
      if [ -s "$logs/failures.${steps[$i]}" ]; then
        sed "s/^/  ${steps[$i]}: /" "$logs/failures.${steps[$i]}"
      else
        why=$(grep -oE '(failing: |over the line: |[^;]*FAILED )[^;]*' <<< "${notes[$i]}" | sed 's/^ *//' | paste -sd ';')
        echo "  ${steps[$i]}: ${why:-${notes[$i]%%;*}}"
      fi
    done
  fi
  cat "$logs/test-cost.txt" 2> /dev/null  # what the diff's new tests cost main's test shard
  # the direct dependents whose tests did not run here: the first 8, and all of them in the file
  [ ! -s "$logs/dependents-left.txt" ] || [ "${codes[-1]}" = - ] ||  # the test lane's row is the last; stopped, it says that itself
    echo "DEPENDENTS-LEFT: $(wc -l < "$logs/dependents-left.txt") crates that depend on an edited one: their tests run after merge" \
      "(coral-main-tests), not here: $(name_list < "$logs/dependents-left.txt")"
  cat "$logs/cap-left.txt" 2> /dev/null  # what the test lane's cap left, for the author and frun's `bar-cap-left` status
  [ ! -s "$logs/unasked.txt" ] || sed 's/^/NOT ASKED, left to coral-main-tests, though their module is edited: /' "$logs/unasked.txt"
  # One line of what is left to main that this edit can turn red: the lander sends it to the author once the request has landed.
  [ "${ask_again:-}" != "" ] || python3 "$(git -C "$ws" rev-parse --show-toplevel)/ci/unasked_tests.py" --yours "$logs/unasked.txt" "$logs/select.log" 2> /dev/null || true
  cat "$logs/planted-unsaid.txt" "$logs/cut-unsaid.txt" 2> /dev/null
  cat "$logs/red-before.txt" 2> /dev/null  # what an earlier check of this request showed red; the lander reads what passed
  cat "$logs/red-fix.txt" "$logs/red-fix-tools.txt" "$logs/red-fix-fake.txt" 2> /dev/null  # what a red-fix cured
  mains=$(cat "$logs/mains-own.txt" "$logs/mains-own-py.txt" 2> /dev/null | sort -u | paste -sd' ')
  [ ! -s "$logs/mains-own-cargo.txt" ] || mains+="${mains:+ }$(sort -u "$logs/mains-own-cargo.txt" | paste -sd' ')"
  [ -z "$mains" ] || echo "MAIN'S OWN: $mains"  # red on main without this request
  cat "$logs/long-now.txt" 2> /dev/null  # no red: a test that may never end
  [ ! -s "$logs/not-run.txt" ] || echo "NOT RUN: $(sort -u "$logs/not-run.txt" | paste -sd' ')"  # the request's own, new and gate tests that a limit cut
  # The verdict's key (ci/bar_verdict.py): the git tree this run checked, the tools hash and the patch (what the tree
  # adds on top of $base, the main it contains). frun copies it into the `bar` status. No line: no reuse.
  python3 "$(git -C "$ws" rev-parse --show-toplevel)/ci/bar_verdict.py" key --repo "$ws" --main "$base" 2> /dev/null || true
  if [ "$rc" -eq 0 ]; then echo "RESULT: PASS"; else echo "RESULT: FAIL"; fi
  echo "logs: $logs"
} | tee "$logs/summary.txt"
exit "$rc"
