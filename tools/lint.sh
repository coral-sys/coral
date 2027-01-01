#!/usr/bin/env bash
# coral's layering and source gates, in one command (about 90 s once the tools are installed and the target directory is
# warm; gate 8, mutate, takes 40-55 s of it):
#
#   1. strata    cargo-strata (strata.toml, one file per layer in config/layers/):
#                crate layers and DAG, external dependencies, closed workspace, and the tier axis (core <-
#                runtime <- std/<kind> <- engines <- cli: no crate depends on a higher tier)
#   2. ast       verus-lint ast (verus-lint.toml, one file per rule instance in config/lint-rules/):
#                spec layers, quarantined syntax, the trusted boundary and its ledger, mint call sites, crate hygiene.
#                Run through tools/cap_delta.py. With a base (--base REV or CORAL_LINT_BASE; tools/bar.sh passes
#                the merge base) the whole-tree count caps are diff-scoped (size's max_file_lines and
#                max_crate_lines): a finding fails only if this change makes its count worse than on the base, else
#                it prints a NOTE. Without a base (--no-base: main and the main watcher) every cap is absolute.
#                The trusted code (rule instance tcb-inventory) has no committed size cap: with a base, growth of
#                its non-test code lines fails (test lines alone need nothing) unless the pull request body carries
#                `tcb-growth: +N non-test / +M total, signed: Core lead` with the measured numbers, the landing
#                delta: HEAD merged into the base, minus the base (git merge-tree when HEAD lacks the base) (body from
#                CORAL_PR with gh or GH_TOKEN, else CORAL_PR_BODY; unreadable: growth fails); without a base it
#                prints the size (tcb-size: ...). Beside it, by tools/could_be_proved.py, the body says
#                `could-be-proved: <N> lines, why not: <words>`; a head older than that file is not asked.
#                Likewise, with a base, a changed line of trust/README.md
#                outside its generated blocks (the kernel-evidence index, `kv_schema.py summary --write`) needs
#                `tcb-text: N changed lines outside generated blocks, signed: Core lead`; lines inside a block need
#                none (the kernel-verifier schema tests check them fresh). About 3 s more with a base. Then tools/trust_sign.py: with a
#                base, a change to a trust assumption (a file of trust/assumptions/; trust/README.md's text is tcb-text's)
#                fails unless the body carries `Core lead: <row> <CLASS>, ..., signed at <sha>` naming exactly the
#                rows it touches, signed at a commit whose own change to each row is the head's (a merge of main
#                keeps it). CORAL_LINT_TRUST_SIGN=advisory (tools/bar.sh pre-merge) prints
#                one `DISCLOSE: trust-sign <row> ...` line per unsigned row and never fails the gate: a sign never
#                blocks a merge (the lander logs the line when the pull request merges). Unset (a local run): it
#                fails the gate as before. CORAL_LINT_SIGNS=advisory
#                (tools/bar.sh pre-merge) does the same for every other body sign (tcb-growth, tcb-text here,
#                release-claim-growth, publish-new): each missing sign prints one `DISCLOSE: <kind> <row-or-path>
#                <detail>` line and the gate passes; the size gate (prsize) still fails.
#                Then tools/driver_runs.py: with a base, a sentence added to a driver's page (trust/assumptions/std/drivers/) fails
#                unless the body names a run of driver_probe on the driver that servers open, or says why it is no wider.
#      prsize    pr_size.py: with a base, the pull request (its landing delta, as for the trusted code) adds at most
#                5,700 lines to .rs, .rs.txt and .py files and touches at most 150 files, deleted files, pure moves and
#                generated files (ci/generated_refresh.py's list) exempt, unless its body carries one line
#                `large-pr-ok: Orchestrator, <reason>` (body read as for tcb-growth). Over the line limit the line
#                does not land it: the arm script refuses the PR without the Orchestrator's sign (asked in mailbox
#                orchestrator-v2). Without a base it passes. Under 1 s.
#      publish   publish_freeze.py: with a base, a crate that joins the crates.io set (a new crate with publish = true or
#                no publish key, or a flip to true) needs `publish-new: <crate>, signed: Core lead` in the body (Path A:
#                no published micro-crate to clear the crate line cap). A new crate that is not published asks no line.
#      meta      publish.py's metadata check (crates.io metadata, versioned dependencies, the planted-control guard;
#                about 1 s), before the slow gates so its finding shows in seconds. CORAL_LINT_META_CRATES="a b" (set,
#                maybe empty: tools/bar.sh's pre-merge run, the edited crates) fails only on those crates' findings; any
#                other is counted and left to coral-main-quick, which checks every crate on main. Unset: every crate.
#                The doc gate runs the check itself, with the same scope, when this gate is not in the run (`--only
#                doc`), unless CORAL_LINT_META_RAN=1 says the caller ran it on this tree already (tools/bar.sh runs
#                meta in its lint step, before any build, judged against the merge base, and skips it in lint-rest).
#      ceilings  trace/ceilings_check.py: a ceiling of tools/trace/ceilings.json loosened without a re-recorded _basis is
#                refused, against the base (none given: the merge base with origin/main).
#   3. kbuild    tools/kbuild's stdlib tests (fake compilers, about 8 s): the kernel object builders' controls, family.py's
#                (each committed onboarded family yields its committed manifests), and the
#                committed model kernel manifests' completeness (every kernel line has its `param` lines). Re-deriving
#                the params from source needs nvcc, so CI checks the committed lines, not a rebuild; and every cargo
#                package a kbuild script names is a workspace crate (test_crate_refs.py)
#      external  tools/external_build.sh: tests/external/ (a third-party plugin crate and engine crate), copied out of the
#                checkout and built against Coral's public API only (cargo check, offline): it fails when what a
#                plugin or engine needs is private or feature-gated. A #[doc(hidden)] item builds: the ast gate's
#                public-surface-hidden rule refuses those
#   4. doc       publish.py --doc: the crates.io set's metadata (unless the meta gate ran) and the rustdoc of every
#                workspace member but the parked crates (CORAL_PARKED=1 keeps them) with warnings denied (no doc link to a ghost or private item; CI also packages
#                the crates.io set). CORAL_LINT_DOC_PACKAGES="a b" limits the rustdoc to those members (tools/bar.sh's
#                pre-merge run: the edited crates); unset with --base, the crates the change edits (affected.py
#                --edited; the metadata check alone when it edits none); unset without a base (main, the watcher),
#                every member
#   5. hygiene   hygiene.py: release hygiene
#      skills    tools/skill_lint.py and tools/skill_scope_lint.py (the repository's tools/): every agent skill's files
#                and required reading are inside their word limits, their citations exist, and repository facts stay in
#                each skill's repo file. Under 1 s.
#      scan      export_release.py --scan-files: the release export's scan (a private IPv4 address, a private host name
#                or path of ci/public_text_check.py's list, a credential) of the files the change adds or edits, or
#                with no base of every tracked file. Seconds.
#      parked    parked.py --check: parked.list (the crates kept in the tree but out of per-change CI) names member
#                crates, sorted, once each, and no crate outside it depends (normal, dev or build) on a crate in it.
#                Under 1 s.
#      stoplist  stop_list.py: with a base, the pull request (its landing delta, as for prsize) adds nothing on the
#                strategy's stop list: (a) no variant of a closed enum listed by name in tools/stop_list_enums.txt
#                (Op, MetaKind, the per-family kind enums; each found by its one `enum <Name>` definition in the
#                non-test .rs files, so a move to another file is free), (b) no per-kind `calls_<kind>_held` retire clause the base never
#                names (the one allowed form is `calls_synced_held`), (c) no new world-1-only specialization in a
#                theorem or proof file (a `world == 1` style guard or `at world 1` prose, counted so they only shrink;
#                a new `*_world1` name), (d) no new `item_<name>.rs` in runtime/plugin, (k) no new closed list of model
#                kinds in core/ or runtime/ (an enum, a macro's enum or integer constants whose entries speak of
#                operators, kinds of state, decode rules or models) and no new entry in one, (l) no new negative group
#                number there; (a), (k) and (l) need the Core lead's own line. (e)-(j) cap, file by file, the sites of forms that
#                may only shrink (stop_list.py's docstring says which). Existing occurrences are the
#                baseline. A body line `stop-list-ok: <Name> lead, <reason>` passes every hit (body read as for
#                tcb-growth, only when there is a hit; unreadable with a hit: fails). A listed name with no definition
#                (drop the line with the enum) or several (add a path hint) is an error no body line passes. Without a
#                base, only the list file (each listed enum has one definition). Under 2 s.
#      claimhome claim_home.py: core/spec holds what the release claim reads and nothing else, no proof but the three that
#                claim_roots.toml lists under `beside`, and no word of the claim stands in core/theorems. Judged at HEAD, 12 s, and
#                only when a file that the claim may read (core/, std/, the server's crates, ...) or one of its tools changes.
#      rights    move_rights.py: with a base, a file or a crate that moves gains no right and loses no guard: every rule, folder
#                list and path pattern (config/lint-rules/, strata.toml, the constants of tools/ and ci/) that read it reads it at its
#                new place, no list spares it more there, and its layer (config/layers/) lets the crate use nothing that it might
#                not use before. No body line lifts it. About 3 s when something moves, else 1 s.
#   6. complete  affected.py --all: every crate with Verus code sets `verify = true`, and no unverified_crates.tsv row is
#                stale (about 2 s)
#   7. sites     cargo verus-mutants list --planted-only (.verus-mutants.toml, require_sites):
#                the controls in the source (values of the cfg `coral_mut`) and the files of config/planted-faults/ are one list,
#                each control in the one form and compiled by a control run; every one has an expect entry (its own file
#                config/planted-faults/<control id>.toml, named after its one id) naming the function and the check that
#                must refuse it, each site one function of a file that parses (no build; the controls gate then
#                runs them); with a base, --none-new-inside: a control in the source that was not there at the merge base is
#                refused (one that moved, or was renamed with its code, passes), so those in the source only become fewer
#                and a new one stands in its own file (.verus-mutants.toml says how); then cargo verus-mutants list --manual-only: every manual mutant (`[[manual_mutant]]`)
#                still finds its replace text, compared as Rust tokens, exactly once in its `fn` (no build, under
#                1 s), so an edit that moves
#                the code under a manual mutant fails pre-merge, not at the manual gate on main; both again for the faults
#                of the outside crates (external_build.sh --sites, tests/external). With a base, and when
#                config/planted-faults/ or .verus-mutants.toml changed: cargo verus-mutants kept --since the merge base with BASE. A control of the
#                base that is gone needs a line `control-retired: <id>, <why>` in the pull request's body; one with
#                another site, judge or planted text needs `control-changed: <id>, <why>` (a `*` behind the package's dot stands for
#                any text; the body is read as cap_delta.py reads it); in an exact revert a control that the reverted landing brought needs none. A control that moved with its function to
#                another file, or crate, and plants the same asks for nothing
#   8. mutate    cargo verus-mutants compile: every planted control still compiles under plain cargo (ghost code erased, lints apart), or fails only at its declared
#                compiler-refusal site; so a refactor cannot break a control's text unseen until the Verus run of the controls on main. Every control but the
#                parked crates' (CORAL_PARKED=1, which main sets, keeps them). CORAL_LINT_MUTATE_SHARD=K/N asks
#                shard K of N of the packages (tools/mutate_shard.py; coral-main-quick's lint-mutate matrix). The merge check asks those that a request touches itself (tools/bar.sh).
#   9. manual    cargo verus-mutants run --manual-only -p PKG for each package of manual_rows: the trusted code's negative controls
#                (`[[manual_mutant]]` in .verus-mutants.toml, each under exactly one row: test_lint_manual_gate.py), each a sabotage that must fail its test oracle, with a
#                base only when that package's path or an entry of .verus-mutants.toml naming it changed. CORAL_LINT_MANUAL_SHARD=K/N runs
#                shard K of N of those packages (tools/mutate_shard.py --packages; coral-main-quick's lint-manual
#                matrix)
#
# Usage:
#   coral/tools/lint.sh                       run every gate against the merge base with origin/main (as the bar
#                                        does; HEAD at or behind origin/main with a clean tree: the absolute mode);
#                                        exit 1 on any finding, 2 on a tool error (also: origin/main unresolvable)
#   coral/tools/lint.sh --base REV            the same against REV (CORAL_LINT_BASE=REV too); --base goes first and
#                                        combines with --only/--skip
#   coral/tools/lint.sh --no-base             the absolute mode (every cap absolute, ratchets print NOTEs only): the
#                                        post-merge jobs (CORAL_LINT_BASE=none too); goes first
#   coral/tools/lint.sh --only NAME,..        run only the named gates (names above)
#   coral/tools/lint.sh --skip NAME,..        run every gate except the named ones. coral-main-quick splits the gates
#                                        across jobs, one --skip job and --only jobs for what it skips, so a gate
#                                        added here runs in the --skip job by default and none is dropped silently.
#   coral/tools/lint.sh --rule ID [--changed FILE..]
#                                        only verus-lint ast, one instance, findings FILE can affect
#   coral/tools/lint.sh tools [NAME..]        install the pinned tools if needed and print their paths: the three that
#                                        lint.sh runs, or only the named ones (cargo-verus-mutants is what `cargo coral
#                                        mutate` runs; verus-lint-impls, which reads a Verus run's files, comes only by name).
#                                        A job that uses one names it: a new pin of another tool is a build of
#                                        several minutes (9 for verus-lint-ast on a light runner)
#
# The tools (pinned in tools/lint-tools.env) install with `cargo install --locked` into
# $CI_CACHE_DIR/tools (CI) or ~/.cache/coral-stack/tools, once per commit; a run never builds them twice.
#
# Every verus-lint-ast run (gate ast through cap_delta.py, --rule, test_lint.py's controls) reuses results across runs
# through verus-lint's own content-addressed cache (`--parse-cache DIR`, persistent on the runner's disk, never in the
# repo): DIR=$CI_CACHE_DIR/vla-cache/<VERUS_LINT_REV> (else ~/.cache/coral-stack/vla-cache/<rev>), or
# CORAL_VLA_CACHE=DIR, or CORAL_VLA_CACHE=off for none. An entry is one file's parse, or the findings of every
# file-scope rule instance on that file, keyed by SHA-256 of the file's path and bytes, its crate's name and
# directory, the run's whole rule config (every enabled instance's parameters) and the tool binary's own hash. So an
# unchanged file is not parsed or judged again, and a changed file, config or tool is a miss. Crate- and
# workspace-scope instances (crate size caps, ledgers, one-name-one-type, tcb-inventory: anything that reads more than
# one file) are never cached and run every time. A warm whole-tree run takes about 7 CPU-s against 29 cold. Entries
# not written for 2 days and other revs' directories unused for four hours are deleted (at most once an hour); a deleted or
# unreadable entry is a miss, never an error. Only directories lint.sh made are pruned (its .coral-vla-cache marker), and
# a cache path beside any other directory is refused (exit 2): the pruner must never reach a work area.
set -euo pipefail
# The base: --base REV, else CORAL_LINT_BASE; --no-base (or CORAL_LINT_BASE=none) is the absolute mode the post-merge
# jobs ask for. Neither given: the merge base with origin/main, resolved below once a gate runs (default_base), so a
# local run judges what the bar judges.
base=${CORAL_LINT_BASE:-}
base_given=${CORAL_LINT_BASE:+env}
if [ "${1:-}" = --base ]; then
  base=${2:?--base needs a revision}
  base_given=flag
  shift 2
elif [ "${1:-}" = --no-base ]; then
  base= base_given=none
  shift
fi
[ "$base" = none ] && base= base_given=none
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ws=$(dirname "$here")
# shellcheck source=lint-tools.env
. "$here/lint-tools.env"
cache_root=${CI_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/coral-stack}
cache=$cache_root/tools
# verus-lint-ast's persistent result cache (see the header); exported for cap_delta.py and test_lint.py.
export CORAL_VLA_CACHE=${CORAL_VLA_CACHE:-$cache_root/vla-cache/$VERUS_LINT_REV}
vla_cache_args=()
if [ "$CORAL_VLA_CACHE" != off ]; then
  vla_cache_args=(--parse-cache "$CORAL_VLA_CACHE")
  # A cache directory is one lint.sh made: it writes .coral-vla-cache into it (.used, which caches from before the
  # marker hold, counts too). The pruner deletes unused sibling directories, so a cache path whose parent
  # holds anything else (a work area: with CORAL_VLA_CACHE=<workdir>/x it would delete the worktrees beside x), or that is
  # itself a non-empty directory lint.sh did not make, is refused before anything is written or deleted.
  vla_is_cache() { [ -e "$1/.coral-vla-cache" ] || [ -e "$1/.used" ]; }
  vla_bad=""
  if [ -d "$CORAL_VLA_CACHE" ] && [ -n "$(ls -A "$CORAL_VLA_CACHE" 2> /dev/null)" ] && ! vla_is_cache "$CORAL_VLA_CACHE"; then
    vla_bad="it is a non-empty directory lint.sh did not create (no .coral-vla-cache in it)"
  else
    for d in "$(dirname "$CORAL_VLA_CACHE")"/*/; do
      d=${d%/}
      [ -d "$d" ] && [ "$d" != "${CORAL_VLA_CACHE%/}" ] || continue
      # (gone since the listing: a cache a concurrent pruner moved away, see below)
      vla_is_cache "$d" || [ ! -d "$d" ] ||
        { vla_bad="its parent holds $d, which is not a verus-lint cache directory"; break; }
    done
  fi
  if [ -n "$vla_bad" ]; then
    echo "lint.sh: refusing CORAL_VLA_CACHE=$CORAL_VLA_CACHE: $vla_bad. Its pruner deletes the unused directories" \
      "beside the cache; give it a directory of its own (like <dir>/vla-cache/$VERUS_LINT_REV) or set it to off." >&2
    exit 2
  fi
  # Prune at most once an hour (the stamp is the root's .pruned): entries of this rev not written for 2 days, and
  # other revs' cache directories (only those: vla_is_cache) whose .used stamp is four hours old: a rev that changes eight
  # times a day left 38 GB in 6.5 million files, on a pool machine whose cache lies in memory. Best effort: a failure
  # here never fails the run.
  (
    root=$(dirname "$CORAL_VLA_CACHE")
    mkdir -p "$CORAL_VLA_CACHE" && touch "$CORAL_VLA_CACHE/.coral-vla-cache" "$CORAL_VLA_CACHE/.used"
    if [ -z "$(find "$root/.pruned" -mmin -60 2> /dev/null)" ]; then
      touch "$root/.pruned"
      find "$CORAL_VLA_CACHE" -mindepth 2 -type f -mmin +2880 -delete
      rm -rf "$root"/.pruning.*  # what a pruner stopped mid-delete left
      for d in "$root"/*/; do
        d=${d%/}
        [ "$d" != "${CORAL_VLA_CACHE%/}" ] && vla_is_cache "$d" || continue
        # Renamed out of sight first (atomic; the check above lists no hidden name), then deleted: deleted in place,
        # a directory loses its marker seconds before it is gone, and a lint.sh starting then refused its own cache
        # (exit 2; a delete of an old rev can take 13 s).
        [ -n "$(find "$d/.used" -mmin -240 2> /dev/null)" ] ||
          { mv "$d" "$root/.pruning.$$.${d##*/}" && rm -rf "$root/.pruning.$$.${d##*/}"; }
      done
    fi
  ) 2> /dev/null || true
fi

# install NAME GIT REV PACKAGE BIN: cargo install into $cache/NAME-REV (atomically, under a lock); echo the binary.
# Each commit is built in a target directory of its own, never the caller's CARGO_TARGET_DIR: there cargo reuses what it
# compiled for another commit of the same package version, and installs the old code under the new commit's name
# (commits of verus-lint share one version number, so runners would lint without a new rule).
# `.own-target` marks a directory built this way; one without it is built again. A build that is cut keeps its target
# directory, so the next run goes on from there.
install() {
  local name=$1 git=$2 rev=$3 pkg=$4 bin=$5 dir="$cache/$1-$3"
  # Set by lint_controls.sh for a suite whose result must not depend on a lint tool's version (test_bar.py).
  [ "${NO_LINT_TOOLS:-}" != 1 ] ||
    { echo "lint.sh: $pkg refused: no lint tool may run in this suite (NO_LINT_TOOLS=1, tools/lint_controls.sh)" >&2; return 1; }
  if [ ! -x "$dir/bin/$bin" ] || [ ! -e "$dir/.own-target" ]; then
    mkdir -p "$cache"
    (
      flock -x 9
      if [ ! -x "$dir/bin/$bin" ] || [ ! -e "$dir/.own-target" ]; then
        echo "lint.sh: installing $pkg at $rev (once per commit)" >&2
        rm -rf "$dir.tmp"
        [ "$pkg" != verus-lint-impls ] || rustc_dev "$dir.target/rustc-dev" || exit 1
        cargo install --quiet --locked --git "$git" --rev "$rev" --root "$dir.tmp" \
          --target-dir "$dir.target" "$pkg" >&2 || exit 1
        touch "$dir.tmp/.own-target" && rm -rf "$dir" && mv "$dir.tmp" "$dir" || exit 1
        rm -rf "$dir.target"
      fi
    ) 9> "$cache/$name.lock" || return 1
  fi
  # install runs in $(...), where set -e does not apply: fail here, or a failed cargo install prints a missing path.
  [ -x "$dir/bin/$bin" ] || { echo "lint.sh: $pkg at $rev did not install into $dir" >&2; return 1; }
  echo "$dir/bin/$bin"
}

# rustc_dev DIR: rustc's own libraries, which verus-lint-impls links, unpacked into DIR, and the environment that builds with them.
# Only the build needs them (install deletes DIR); a run needs the toolchain's lib directory, which the binary names itself.
rustc_dev() {
  local d=$1 sys
  sys=$(rustc --print sysroot) || return 1
  rm -rf "$d" && mkdir -p "$d" && curl -sSfL "$RUSTC_DEV_URL" -o "$d.tar.xz" &&
    echo "$RUSTC_DEV_SHA256  $d.tar.xz" | sha256sum --check --quiet >&2 &&
    tar -xJf "$d.tar.xz" -C "$d" --strip-components=2 && rm "$d.tar.xz" || return 1
  export RUSTC_BOOTSTRAP=1
  export RUSTFLAGS="-L $d/lib/rustlib/x86_64-unknown-linux-gnu/lib -L native=$sys/lib -C link-arg=-Wl,-rpath,$sys/lib"
}

# One pinned tool by name: installs it if needed and prints its path.
pinned() {
  case $1 in
    cargo-strata) install cargo-strata "$CARGO_STRATA_GIT" "$CARGO_STRATA_REV" cargo-strata cargo-strata ;;
    verus-lint-ast) install verus-lint-ast "$VERUS_LINT_GIT" "$VERUS_LINT_REV" verus-lint-ast verus-lint-ast ;;
    cargo-verus-mutants)
      install cargo-verus-mutants "$VERUS_MUTANTS_GIT" "$VERUS_MUTANTS_REV" cargo-verus-mutants cargo-verus-mutants ;;
    verus-lint-impls)
      install verus-lint-impls "$VERUS_LINT_GIT" "$VERUS_LINT_IMPLS_REV" verus-lint-impls verus-lint-impls ;;
    *)
      echo "lint.sh: no pinned tool named $1 (cargo-strata, verus-lint-ast, cargo-verus-mutants, verus-lint-impls)" >&2
      return 2 ;;
  esac
}

if [ "${1:-}" = tools ]; then
  shift
  [ $# -gt 0 ] || set -- cargo-strata verus-lint-ast cargo-verus-mutants
  paths=""
  for name in "$@"; do
    path=$(pinned "$name")
    case $name in
      cargo-strata) paths+="STRATA=$path"$'\n' ;;
      verus-lint-ast) paths+="VERUS_LINT_AST=$path"$'\n'"VLA_CACHE=$CORAL_VLA_CACHE"$'\n' ;;
      cargo-verus-mutants) paths+="VERUS_MUTANTS=$path"$'\n' ;;
      verus-lint-impls) paths+="VERUS_LINT_IMPLS=$path"$'\n' ;;
    esac
  done
  printf '%s' "$paths"
  exit 0
fi

strata=$(pinned cargo-strata)
vla=$(pinned verus-lint-ast)
vm=$(pinned cargo-verus-mutants)
# verus-lint parses on a thread per core; dozens of concurrent runs on one CI host then oversubscribe it several
# times (load 620-690 on 176 cores). Parsing coral takes about 1 s on 8 threads, so cap at min(8, cores) unless the
# caller sets RAYON_NUM_THREADS.
cores=$(nproc)
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$((cores < 8 ? cores : 8))}
steps="strata ast prsize publish meta ceilings kbuild external doc hygiene skills scan parked stoplist rights claimhome complete sites mutate manual"
only= skip=
case "${1:-}" in
  --only | --skip)
    [ $# -eq 2 ] && [ -n "${2//,/}" ] || { echo "lint.sh: $1 takes one comma-separated list of gate names" >&2; exit 2; }
    for n in ${2//,/ }; do
      case " $steps " in *" $n "*) ;; *) echo "lint.sh: unknown gate '$n' (gates: $steps)" >&2; exit 2 ;; esac
    done
    if [ "$1" = --only ]; then only=" ${2//,/ } "; else skip=" ${2//,/ } "; fi
    shift 2 ;;
esac
if [ $# -gt 0 ]; then
  exec "$vla" "${vla_cache_args[@]}" --config "$ws/verus-lint.toml" --workspace "$ws" "$@"
fi
# default_base: with no base given, the merge base of HEAD with origin/main, so the ratchets (cap_delta's presence
# ratchets, stop_list's counts, ...) refuse a new finding here as on the bar; without one they only print a NOTE. HEAD
# at or behind origin/main with a clean tree (main itself, the main watcher) keeps the absolute mode. origin/main not
# resolving, or no merge base (a shallow or offline clone), is an error: never a silent base-less run.
default_base() {
  [ -z "$base_given" ] || return 0
  local head mb
  if ! git -C "$ws" rev-parse -q --verify 'origin/main^{commit}' > /dev/null 2>&1; then
    echo "lint.sh: no base given and origin/main does not resolve here (a shallow or offline checkout?); run" \
      "\`git fetch origin main\`, or pass --base REV, or --no-base for the absolute mode (main, the main watcher)" >&2
    exit 2
  fi
  head=$(git -C "$ws" rev-parse HEAD)
  if ! mb=$(git -C "$ws" merge-base HEAD origin/main 2> /dev/null); then
    echo "lint.sh: no base given and HEAD has no merge base with origin/main (a shallow clone?); fetch more" \
      "history, or pass --base REV, or --no-base for the absolute mode" >&2
    exit 2
  fi
  if [ "$mb" = "$head" ] && [ -z "$(git -C "$ws" status --porcelain -- . 2> /dev/null)" ]; then
    echo "lint: no base (HEAD ${head:0:12} is at or behind origin/main and the tree is clean: the absolute mode)"
    return 0
  fi
  base=$mb
  echo "lint: base $mb (merge-base with origin/main)"
}
default_base

# One stream from here on. The gates write their reasons to stdout and this script its `step <name>: rc=<N>` lines to
# stderr; a run over ssh and docker carries the two apart and joins them in any order, so a step's rc can stand far
# above its reason, in the middle of another line. Unbuffered python: a gate's own stdout and stderr
# keep the order they were written in too.
exec 2>&1
export PYTHONUNBUFFERED=1

rc=0
failed=()  # "<step> rc=<N>" of every step that failed, in order
# step NAME CMD..: run CMD unless --only/--skip leaves NAME out (then say so, so a log shows every gate's fate).
# A failure is named at once (`FAIL: <step> rc=<N>`) and again in a summary before the exit: the exit code is the
# largest of all steps', so without the names a tool error (rc 2) in an early step, with only a NOTE in its output,
# reads as a failure of the last step.
#
# Concurrent gates: CORAL_LINT_JOBS=N (default min(4, cores)) runs up to N steps at once. The gates share no output
# and no variable (the one value a later gate reads, meta_ran, is set before the meta step runs), and the cargo
# gates wait on their target directory's build lock, so the result of each is the serial run's. One run's gates took
# 60 to 110 s one after another (kbuild 25 s, hygiene 15 s, sites 8 s), each mostly on
# one core. The log reads as in a serial run: from the first section on, the script's own output (each `== ` header and
# any note before its step) goes to a holding file; a step takes that file as the start of its own log and runs in the
# background appending to it; the logs are printed whole in step order, each as soon as every earlier one has, then
# its `FAIL:` line. Each log is one stream in the order written, so it ends with the step line, right after what the
# gate said last. CORAL_LINT_JOBS=1: the serial run, printing live.
# selected NAME: --only/--skip leaves gate NAME in this run.
selected() {
  ! { [ -n "$only" ] && [[ $only != *" $1 "* ]]; } && [[ $skip != *" $1 "* ]]
}
lint_jobs=${CORAL_LINT_JOBS:-$((cores < 4 ? cores : 4))}
[[ $lint_jobs =~ ^[1-9][0-9]*$ ]] || { echo "lint.sh: CORAL_LINT_JOBS must be a positive integer" >&2; exit 2; }
queue=()  # held logs, in step order, not yet printed: each "<name> <log file>"; <log>.rc appears when its step ends
# step_end: NAME S: the parent's bookkeeping of a finished step (FAIL line, failed, rc)
step_end() {
  if [ "$2" -ne 0 ]; then
    echo "FAIL: $1 rc=$2"
    failed+=("$1 rc=$2")
  fi
  if [ "$2" -gt "$rc" ]; then rc=$2; fi
}
# flush_done: print every held log whose step ended and all of whose predecessors were printed
flush_done() {
  local name log s
  while [ ${#queue[@]} -gt 0 ]; do
    name=${queue[0]%% *} log=${queue[0]#* }
    [ -e "$log.rc" ] || return 0
    s=$(cat "$log.rc")
    cat "$log" >&3
    [ "$s" = skip ] || step_end "$name" "$s" >&3
    rm -f "$log" "$log.rc"
    queue=("${queue[@]:1}")
  done
}
# running: how many held steps have not ended
running() {
  local e n=0
  for e in ${queue[@]+"${queue[@]}"}; do [ -e "${e#* }.rc" ] || n=$((n + 1)); done
  echo "$n"
}
if [ "$lint_jobs" -gt 1 ]; then
  lint_tmp=$(mktemp -d) || exit 2
  exec 3>&1
  held=0 hold=$lint_tmp/hold.0
  exec > "$hold" 2>&1
  # On any exit (the end, or an `exit` in a section): wait for every step, print the held logs and the holding file.
  lint_finish() {
    local st=$?
    wait || true
    flush_done
    cat "$hold" >&3 2> /dev/null
    exec 1>&3 2>&1
    rm -rf "$lint_tmp"
    return "$st"
  }
  trap lint_finish EXIT
fi
step() {
  local name=$1 s=0
  shift
  if [ "$lint_jobs" -gt 1 ]; then
    local log=$hold
    if ! selected "$name"; then
      echo "   (not selected in this run: $name)"
      echo skip > "$log.rc"
    else
      while [ "$(running)" -ge "$lint_jobs" ]; do wait -n || true; flush_done; done
      (
        t0=$SECONDS
        "$@" || s=$?
        echo "   step $name: rc=$s in $((SECONDS - t0)) s"
        # What a failed step said, at once, for who asks (CORAL_LINT_SEEN, a folder; bar.sh): this log is printed only behind the steps before it.
        if [ "$s" -ne 0 ] && [ -n "${CORAL_LINT_SEEN:-}" ]; then
          cp "$log" "$CORAL_LINT_SEEN/$name.part" && mv "$CORAL_LINT_SEEN/$name.part" "$CORAL_LINT_SEEN/$name.seen" || true
        fi
        echo "$s" > "$log.rc"
      ) >> "$log" 2>&1 < /dev/null &
    fi
    queue+=("$name $log")
    held=$((held + 1))
    hold=$lint_tmp/hold.$held
    exec > "$hold" 2>&1
    flush_done
    return
  fi
  if ! selected "$name"; then
    echo "   (not selected in this run: $name)"
    return
  fi
  local t0=$SECONDS
  "$@" || s=$?
  # Per-step seconds, so a slow lint-rest can be ranked by gate.
  echo "   step $name: rc=$s in $((SECONDS - t0)) s"
  step_end "$name" "$s"
}
echo "== cargo-strata"
step strata "$strata" strata check --manifest-path "$ws/Cargo.toml" --config "$ws/strata.toml"
echo "== verus-lint ast"
# ast_check: verus-lint ast with the diff-scoped caps and the trusted code's growth (cap_delta.py), then the trust assumptions'
# signature line (trust_sign.py) and the runs that a driver's page needs (driver_runs.py); all read the pull request body, all only with a base. rc: the largest. What fails is
# printed last: a passing trust_sign or driver_runs speaks before cap_delta, a failing one after it.
ast_check() {
  local s=0 t=0 r=0 signs runs
  signs=$(python3 "$here/trust_sign.py" --workspace "$ws" --base "$base" 2>&1) || t=$?
  # Advisory (see the header): disclosed, never a failure; the lander logs the DISCLOSE lines on merge.
  if [ "$t" -ne 0 ] && [ "${CORAL_LINT_TRUST_SIGN:-}" = advisory ]; then
    signs=${signs//error\[trust-sign\]/note[trust-sign]}  # it fails nothing here, and was counted as a red by who read the log
    signs+=$'\n'"trust-sign: advisory here (rc=$t), not a failure of this gate: reported as DISCLOSE lines, logged on merge"
    t=0
  fi
  # Never advisory: what a driver is newly trusted with was run on that driver.
  runs=$(python3 "$here/driver_runs.py" --workspace "$ws" --base "$base" 2>&1) || r=$?
  [ "$t" -ne 0 ] || printf '%s\n' "$signs"
  [ "$r" -ne 0 ] || printf '%s\n' "$runs"
  python3 "$here/cap_delta.py" --vla "$vla" --workspace "$ws" --base "$base" || s=$?
  [ "$t" -eq 0 ] || printf '%s\n' "$signs"
  [ "$r" -eq 0 ] || printf '%s\n' "$runs"
  [ "$s" -ge "$r" ] || s=$r
  return $((s > t ? s : t))
}
step ast ast_check
echo "== pull request size"
step prsize python3 "$here/pr_size.py" --workspace "$ws" --base "$base"
echo "== published-crate freeze"
step publish python3 "$here/publish_freeze.py" --workspace "$ws" --base "$base"
echo "== crates.io metadata"
# meta_check: the metadata check (see the header). A tree whose publish.py predates --findings-for (the pool's main
# lint.sh over an older tree) leaves it to the doc gate (meta_ran stays 0).
meta_ran=0
selected meta && grep -q -- '--findings-for' "$ws/tools/publish.py" && meta_ran=1
# CORAL_LINT_META_RAN=1: the caller ran the meta gate on this tree (tools/bar.sh's lint step), so the doc gate runs
# rustdoc alone (--no-metadata), not the check again unjudged against the merge base.
if [ "${CORAL_LINT_META_RAN:-}" = 1 ] && ! selected meta && grep -q -- '--findings-for' "$ws/tools/publish.py"; then
  meta_ran=1
fi
meta_check() {
  if [ "$meta_ran" -eq 0 ]; then
    echo "   (meta: this tree's publish.py has no --findings-for; the doc gate runs the metadata check)" >&2
    return 0
  fi
  if [ -n "${CORAL_LINT_META_CRATES+x}" ]; then
    echo "   (meta: findings of only ${CORAL_LINT_META_CRATES:-no crate}, from CORAL_LINT_META_CRATES)" >&2
    python3 "$ws/tools/publish.py" --workspace "$ws" --findings-for "$CORAL_LINT_META_CRATES"
  else
    python3 "$ws/tools/publish.py" --workspace "$ws"
  fi
}
step meta meta_check
echo "== trace ceilings"
# ceilings_check: a trace_check ceiling loosened (raised, a floor lowered, a key or profile removed) without a
# re-recorded _basis is refused, against the base (default: merge base with origin/main; none = nothing to compare).
step ceilings python3 "$ws/tools/trace/ceilings_check.py" ${base:+--base "$base"}
echo "== external plugin and engine build"
step external bash "$here/external_build.sh"
echo "== kbuild tests"
# kbuild_tests: the stdlib test files, each its own process (each puts tools/kbuild on its own import path), up to
# CORAL_LINT_JOBS at once (each works in its own temporary directories; one after another they took 25 s, 11 s of it
# test_cuda_rebuild.py); the result of each file is printed in list order, the failed files after the passing ones.
kbuild_tests() {
  local t i dir s=0 pids=() red=()
  local files=(test_cuda_rebuild.py test_image_params.py test_gfx90a_rebuild.py test_family.py test_stage_sources.py test_sass_fastmath.py test_sass_fp8_sums.py test_manifest_drift.py test_deepgemm_sm90.py test_abi_witness.py test_abi_witness_cuda.py test_struct_witness.py test_mi210_lanes.py test_bf16_store.py test_ds_mla_kgather.py test_crate_refs.py test_humming_form.py test_coral_tuner.py)
  dir=$(mktemp -d) || return 2
  for i in "${!files[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$lint_jobs" ]; do wait -n || true; done
    { python3 -I "$ws/tools/kbuild/${files[$i]}" > "$dir/$i.out" 2>&1; echo $? > "$dir/$i.rc"; } < /dev/null &
    pids+=($!)
  done
  for i in "${!files[@]}"; do
    t=${files[$i]}
    wait "${pids[$i]}" || true
    if [ "$(cat "$dir/$i.rc" 2> /dev/null)" = 0 ]; then
      echo "ok   kbuild/$t: $(grep -E '^Ran [0-9]+ tests' "$dir/$i.out")"
    else
      red+=("$i")
    fi
  done
  for i in ${red[@]+"${red[@]}"}; do
    echo "FAIL kbuild/${files[$i]}:"
    cat "$dir/$i.out"
    s=1
  done
  rm -rf "$dir"
  return "$s"
}
step kbuild kbuild_tests
echo "== crates.io metadata and rustdoc"
# CORAL_LINT_DOC_PACKAGES="a b": rustdoc of only those members; the metadata check still covers every crate. A tree
# whose publish.py predates --doc-package documents all. With a base and CORAL_LINT_DOC_PACKAGES unset (a local
# pre-merge run), rustdoc covers the crates the change edits (affected.py --edited --lanes; none: the metadata check
# alone); a selection that fails documents every member (fail closed). coral-main-quick documents every member on main.
doc_meta_only=0
if [ -n "$base" ] && [ -z "${CORAL_LINT_DOC_PACKAGES+x}" ] && selected doc; then
  if dsel=$(python3 "$here/affected.py" --workspace "$ws" --base "$base" --edited --lanes 2> /dev/null); then
    CORAL_LINT_DOC_PACKAGES=$(printf '%s\n' "$dsel" | sed -n 's/^packages=//p' | head -n 1)
    if [ -z "$CORAL_LINT_DOC_PACKAGES" ]; then
      doc_meta_only=1
      echo "   (doc: this change edits no crate; metadata check only)" >&2
    fi
  else
    echo "   (doc: affected.py --edited --base $base failed; documenting every member)" >&2
  fi
fi
dpkgs=()
for p in ${CORAL_LINT_DOC_PACKAGES:-}; do dpkgs+=(--doc-package "$p"); done
# The metadata check: none when the meta gate ran it in this run (--no-metadata), else with the meta gate's scope
# (CORAL_LINT_META_CRATES, when this tree's publish.py takes --findings-for).
nometa=()
if [ "$meta_ran" -eq 1 ]; then
  nometa=(--no-metadata)
elif [ -n "${CORAL_LINT_META_CRATES+x}" ] && grep -q -- '--findings-for' "$ws/tools/publish.py"; then
  nometa=(--findings-for "$CORAL_LINT_META_CRATES")
fi
if [ "$doc_meta_only" -eq 1 ]; then
  if [ "$meta_ran" -eq 1 ]; then
    step doc echo "   (doc: no rustdoc needed; the meta gate ran the metadata check)"
  else
    step doc python3 "$ws/tools/publish.py" --workspace "$ws" ${nometa[@]+"${nometa[@]}"}
  fi
elif [ ${#dpkgs[@]} -gt 0 ] && grep -q -- '--doc-package' "$ws/tools/publish.py"; then
  echo "   (doc: rustdoc of only $CORAL_LINT_DOC_PACKAGES, from CORAL_LINT_DOC_PACKAGES)" >&2
  step doc python3 "$ws/tools/publish.py" --workspace "$ws" ${nometa[@]+"${nometa[@]}"} "${dpkgs[@]}"
else
  [ ${#dpkgs[@]} -eq 0 ] || echo "   (doc: this tree's publish.py has no --doc-package; documenting every member)" >&2
  step doc python3 "$ws/tools/publish.py" --workspace "$ws" ${nometa[@]+"${nometa[@]}"} --doc
fi
echo "== release hygiene"
# With a base, hygiene also judges the change since the merge base: a file or name it deletes that tracked text still
# names (dangling-deletion).
step hygiene python3 "$ws/tools/hygiene.py" --workspace "$ws" ${base:+--base "$base"}
echo "== agent skills"
# skills_check: both lints over .claude/skills/ and the documents a skill requires. They live in the repository's tools/,
# beside the workspace; a copy of the workspace alone has neither the lints nor the skills.
skills_check() {
  local t="$ws/../tools"
  [ -f "$t/skill_lint.py" ] || { echo "   (skills: no $t/skill_lint.py; the skills are not in this tree)"; return 0; }
  python3 "$t/skill_lint.py" && python3 "$t/skill_scope_lint.py"
}
step skills skills_check
echo "== release scan (private addresses, hosts, paths, credentials)"
# export_release.py --scan-files: the release export's own scan of the files the change adds or edits (with a base) or
# of every tracked file (without): a private IPv4 address, a private host name or path, or a credential fails here,
# not when the release is exported.
scan_check() {
  local files
  if [ ! -f "$here/export_release.py" ] || [ ! -f "$(dirname "$ws")/ci/public_text_check.py" ]; then
    echo "scan: no tools/export_release.py or ci/public_text_check.py in this tree"
    return 0
  fi
  if [ -n "$base" ]; then
    files=$(git -C "$ws" diff --name-only --relative --no-renames --diff-filter=AM "$base...HEAD" -- .) || return 2
  else
    files=$(git -C "$ws" ls-files) || return 2
  fi
  # stdin from a process substitution: a reader that stops early cannot fail the step (a plain pipe gives rc 141 under
  # test_lint's stub python3), and no `<<` here-string, which tools/test_lint.py's gate cutter reads as a heredoc
  python3 "$here/export_release.py" --scan-files --root "$ws" < <(printf '%s\n' "$files")
}
step scan scan_check
echo "== parked crates"
step parked python3 "$here/parked.py" --workspace "$ws" --check
echo "== stop list"
step stoplist python3 "$here/stop_list.py" --workspace "$ws" --base "$base"
echo "== rights of what moves"
step rights python3 "$here/move_rights.py" --workspace "$ws" --base "$base"
echo "== core/spec holds the words of the claim"
if [ -n "$base" ] && git -C "$ws" diff --quiet "$base" HEAD -- core trust std tools/claim_roots.toml tools/claim_home.py tools/claim_reach.py tools/needs_sign.py support graph plan runtime server engines tests/block-diffusion-plugins tests/simulated-backend tests/simulated-driver; then
  step claimhome echo "   (claimhome: no file changes that the claim may read, and none of its tools)"
else
  step claimhome python3 "$here/claim_home.py" --git-dir "$(git -C "$ws" rev-parse --absolute-git-dir)"
fi

echo "== verified-crate completeness"
# (its stdout, the selection lines, is not output of the gate; a redirect on the step line would also swallow the
# log lines of a concurrent step)
complete_check() { python3 "$ws/tools/affected.py" --workspace "$ws" --all --output /dev/null > /dev/null; }
step complete complete_check
echo "== planted-control sites and manual-mutant anchors"
sites_check() {
  "$vm" verus-mutants list --planted-only ${base:+--none-new-inside "$base"} --manifest-path "$ws" > /dev/null || return
  # The tool ends at the first manual fault whose text has moved; what runs behind its red names the others too and decides nothing.
  local s=0
  "$vm" verus-mutants list --manual-only --manifest-path "$ws" > /dev/null || s=$?
  [ "$s" -eq 0 ] || { python3 "$here/manual_sites.py" "$vm" "$ws" >&2 || true; return "$s"; }
  # The faults planted in the outside crates (tests/external): their list is another one, in a workspace of its own.
  bash "$here/external_build.sh" --sites || return
  [ -n "$base" ] || return 0
  kept_check
}
# Every planted control of the base is still there and plants the same, when the change touches a control's file or the
# list of them; what the pull request's body names (`control-retired:`, `control-changed:`) may differ.
kept_check() {
  # Since the merge base: a control that main changed after this branch took main in is not this change's.
  local since touched text=() s=0
  since=$(git -C "$ws" merge-base "$base" HEAD) || return 2
  touched=$(git -C "$ws" diff --name-only "$since" -- config/planted-faults .verus-mutants.toml) || return 2
  [ -n "$touched" ] || return 0
  local body; body=$(mktemp) || return 2
  if (cd "$here" && python3 -c 'import sys, cap_delta; b, why = cap_delta.read_pr_body(); sys.exit(f"kept: no body: {why}") if b is None else print(b)') \
    > "$body"; then text=(--retired "$body"); fi
  # An exact revert (CORAL_REVERTS, the landing that it takes back; tools/bar.sh gives it when ci/exact_revert.py has found it so): a control that the landing itself brought goes with it and needs no line. An older one does.
  if [ -n "${CORAL_REVERTS:-}" ]; then
    local f came
    came=$(git -C "$ws" diff --no-renames --diff-filter=A --name-only --relative "$CORAL_REVERTS^" "$CORAL_REVERTS" -- config/planted-faults) || return 2
    [ ${#text[@]} -gt 0 ] || : > "$body"
    text=(--retired "$body")
    for f in $came; do [ -e "$ws/$f" ] || { f=${f##*/}; printf '\ncontrol-retired: %s, it came with %s and goes with it\n' "${f%.toml}" "${CORAL_REVERTS:0:12}" >> "$body"; }; done
  fi
  "$vm" verus-mutants kept --since "$since" --manifest-path "$ws" "${text[@]+"${text[@]}"}" || s=$?
  rm -f "$body"
  return "$s"
}
step sites sites_check
echo "== planted controls compile under plain cargo"
mutate_compile() { PATH="$(dirname "$vm"):$PATH" "$vm" verus-mutants compile --manifest-path "$ws" "$@"; }
# CORAL_LINT_MUTATE_SHARD=K/N: only the packages of shard K of N (tools/mutate_shard.py; coral-main-quick's lint-mutate
# matrix). The N shards partition the packages, so together they check every control exactly once. With no
# shard, shard 1/1: every package with a control, through the same list, which leaves the parked crates'
# controls out unless CORAL_PARKED=1 (coral-main-quick sets it; ci/test_workflow_parked.py).
mutate_shard() {
  local list pkgs p args=() shard=${CORAL_LINT_MUTATE_SHARD:-1/1}
  list=$("$vm" verus-mutants list --planted-only --json --manifest-path "$ws") || return 2
  pkgs=$(printf '%s' "$list" | python3 "$ws/tools/mutate_shard.py" "$shard") || return 2
  [ -n "$pkgs" ] || { echo "   (mutate: shard $shard has no package)" >&2; return 0; }
  for p in $pkgs; do args+=(-p "$p"); done
  echo "   (mutate: shard $shard, the controls of $(echo $pkgs))" >&2
  local r=0
  mutate_first $pkgs || r=1
  mutate_compile "${args[@]}" || r=$?
  return "$r"
}
# mutate_first PACKAGE..: CORAL_LINT_MUTATE_FIRST=N (coral-main-quick): before all others, by themselves and for FIRST_S seconds, the controls of these packages that a line `planted-unasked: ID ..` in the message of one
# of the last N landings names: a request had edited them and its check had no answer in its time (tools/bar.sh NOT ANSWERED). What this finds is red; what it does not reach, the run of all of them asks.
FIRST_S=150
mutate_first() {
  local id ids=() log f
  [ -n "${CORAL_LINT_MUTATE_FIRST:-}" ] || return 0
  while read -r id; do
    [[ " $* " == *" $(sed 's/^PF-//; s/\.mut-.*//' <<< "$id") "* ]] && grep -qs '\.edit\]\]' "$ws/config/planted-faults/$id.toml" && ids+=(--mutant "$id")
  done < <(git -C "$ws" log -n "$CORAL_LINT_MUTATE_FIRST" --format=%B | sed -n 's/^planted-unasked: *//p' | tr -d '\r' | tr ' ' '\n' | grep -E '^PF-[A-Za-z0-9._-]+$' | sort -u)
  [ ${#ids[@]} -gt 0 ] || return 0
  echo "   (mutate: first the $((${#ids[@]} / 2)) that a check of the last $CORAL_LINT_MUTATE_FIRST landings had no answer for)" >&2
  log=$(mktemp) || return 2
  PATH="$(dirname "$vm"):$PATH" timeout -k 5 "$FIRST_S" "$vm" verus-mutants compile --manifest-path "$ws" "${ids[@]}" 2>&1 | tee "$log"
  f=0; ! grep -q '^BROKEN' "$log" || f=1
  rm -f "$log"
  return "$f"
}
step mutate mutate_shard
echo "== trusted-code negative controls (manual mutants, test oracle)"
# The packages whose manual mutants this gate runs, each with the path whose change (or the mutant list's) makes it
# run when there is a base; without a base (main, the post-merge sweep) every one runs. Each rebuilds its tests once.
#   coral-driver-ffi              assumption std/drivers/ffi: blob arguments, descriptors, mapped buffers, events
#   coral-device-tpu               assumption xla-program-contract: a start holds each program's data to its launch
#   coral-lowering-stablehlo      the emitted texts, by their cases computed on simulated chips: no proof reads what writes them
#   coral-shared-tpu                  the root of the mesh opens with the pins that its caller names
#   coral-simulated-programs      the simulated chips refuse a text that breaks its promise: a server on them would not see it
#   coral-backend-compiled-fit            a right pair of plans is not refused: no promise speaks of it
#   coral-runtime-session             a piece of a prompt loses no text: the promise allows the loss
#   coral-backend-compiled, coral-backend-pjrt   what checked code guards against callers that are not checked, and what no proof asks for
manual_rows=(
  "coral-driver-ffi std/drivers/ffi"
  "coral-driver-cuda std/drivers/cuda"
  "coral-driver-hip std/drivers/hip"
  "coral-backend-gpu std/backends/gpu/src"
  "coral-oracle tools/coral-oracle/src/oracle/cuts.rs"
  "coral-backend-compiled std/backends/compiled/src"
  "coral-backend-pjrt std/backends/pjrt/src"
  "coral-device-tpu std/devices/tpu"
  "coral-backend-compiled-fit std/backends/compiled-fit/src"
  "coral-lowering-stablehlo std/lowerings/stablehlo/src"
  "coral-shared-tpu engines/shared/tpu"
  "coral-simulated-programs tests/simulated-programs/src"
  "coral-runtime-session runtime/session/src/execution_state/checked_execution/active_requests"
)
# manual_packages: the packages of manual_rows this run checks, space-separated. CORAL_LINT_MANUAL_SHARD=K/N
# (coral-main-quick's lint-manual matrix): shard K of N of them, dealt by tools/mutate_shard.py by each one's
# seconds (MANUAL_S there), so the N shards together check each package exactly once. One too long for a shard comes as
# PACKAGE#I/M, a part of its mutants, which `mutate_shard.py --part` names.
manual_packages() {
  local row names=() list picked
  for row in "${manual_rows[@]}"; do names+=("${row%% *}"); done
  if [ -z "${CORAL_LINT_MANUAL_SHARD:-}" ]; then
    echo "${names[*]}"
    return 0
  fi
  list=$("$vm" verus-mutants list --manual-only --json --manifest-path "$ws") || return 2
  picked=$(printf '%s' "$list" | python3 "$ws/tools/mutate_shard.py" --packages "$(IFS=,; echo "${names[*]}")" \
    "$CORAL_LINT_MANUAL_SHARD") || return 2
  echo $picked
}
# Every selected package runs, so one failure does not hide another; the step fails with the largest exit code and names
# the failed packages last.
# The mutants of a package build one after another in one directory, each a small edit under the same large test crate: with incremental
# compilation the second and later ones reuse its code (coral-backend-gpu's took 52-60 s each without it, 3-8 s with it).
# CORAL_LINT_MANUAL_KEEP=DIR (coral-main-quick): the source copy and the build stay in DIR for the next run, one run at a time in a DIR.
# verus-mutants compares the copy with the tree by content first, so what a stopped run left behind is put back.
manual_check() {
  local row pkg path pkgs part ids id s rc=0 scope red=() entries="" seen=" "
  pkgs=" $(manual_packages) " || return 2
  [ -z "${CORAL_LINT_MANUAL_SHARD:-}" ] || echo "   (manual: shard $CORAL_LINT_MANUAL_SHARD, the packages${pkgs% })" >&2
  [ -z "$base" ] || entries=$(git -C "$ws" diff -U8 "$base"...HEAD -- '.verus-mutants.toml') || return 2
  for row in "${manual_rows[@]}"; do
    pkg=${row%% *} path=${row#* }
    [[ $pkgs == *" $pkg "* || $pkgs == *" $pkg#"* ]] || continue
    # The package's sources changed, or an entry of .verus-mutants.toml that names it (its `file` at or under the path,
    # or its oracle's `-p`): 8 lines of context cover a whole entry, so an edited `with` still shows its own file and command.
    # Never `git diff | grep -q`: grep -q leaves at its first match, git can die of SIGPIPE from 4 KB of diff on, and
    # pipefail makes that "nothing reaches it" (a PR of 940 files is then one without code).
    if [ -z "$base" ] || [ -n "$(git -C "$ws" diff --name-only "$base"...HEAD -- "$path")" ] ||
      [[ $entries == *"\"$pkg\""* || $entries == *"\"$path/"* || $entries == *"\"$path\""* ]]; then
      for part in $pkgs; do
        [ "${part%%#*}" = "$pkg" ] || continue
        seen+="$part "
        s=0 scope=()
        case $path in *.rs) scope=(--file "$path") ;; esac
        [ -z "${CORAL_LINT_MANUAL_KEEP:-}" ] || scope+=(--worker-root "$CORAL_LINT_MANUAL_KEEP")
        if [ "$part" != "$pkg" ]; then
          ids=$("$vm" verus-mutants list --manual-only --json --manifest-path "$ws" | python3 "$ws/tools/mutate_shard.py" --part "$part") ||
            { red+=("$part: its mutants are not known"); rc=2; continue; }
          for id in $ids; do scope+=(--mutant "$id"); done
        fi
        CARGO_INCREMENTAL=1 "$vm" verus-mutants run --manual-only -p "$pkg" --manifest-path "$ws" "${scope[@]}" || s=$?
        [ "$s" -eq 0 ] || red+=("$part rc=$s")
        [ "$s" -le "$rc" ] || rc=$s
      done
    else
      for part in $pkgs; do [ "${part%%#*}" != "$pkg" ] || seen+="$part "; done
      echo "   (manual $pkg: nothing since $base reaches it)" >&2
    fi
  done
  # A package dealt to this part that no row took would be a green part that ran nothing for it (0 mutants, 2 s, rc 0).
  for pkg in $pkgs; do
    [[ $seen == *" $pkg "* ]] || { red+=("$pkg was dealt and not run"); rc=2; }
  done
  [ ${#red[@]} -eq 0 ] || printf 'manual: FAILED %s (its output is above)\n' "${red[@]}"
  return "$rc"
}
step manual manual_check
if [ "$lint_jobs" -gt 1 ]; then
  wait || true
  flush_done
fi
if [ ${#failed[@]} -gt 0 ]; then
  summary=$(printf '%s, ' "${failed[@]}")
  echo "lint.sh: FAILED steps: ${summary%, } (exit $rc)"
fi
exit "$rc"
