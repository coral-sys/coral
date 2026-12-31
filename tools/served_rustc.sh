#!/bin/sh
# served_rustc.sh: the rustc wrapper of a served build (tools/hardware/lease-kit/node-build.sh). Cargo runs it as
# `served_rustc.sh RUSTC ARGS..` for every crate, as RUSTC_WRAPPER, and for a crate of this workspace a second time inside
# that, as RUSTC_WORKSPACE_WRAPPER: cargo keeps the objects made under that one apart from every other build's. It refuses
# each cfg that selects code a server must never hold, and otherwise becomes the command it was given, with one flag more for one crate.
#
# It reads the arguments rustc really gets, so it does not matter what set the cfg: RUSTFLAGS and its other names, a cargo
# config file or `--config`, a feature (asked for, a default, a dependency's), a build script, a profile, `cargo rustc --`.
#   coral_*                       a planted control (coral_mut), the check that turns the controls' guard off
#                                 (coral_mutant_check), the fake driver
#   verus_keep_ghost, .._body     only `cargo verus` sets them; they turn the planted controls' `compile_error!` off
#   feature="mutant", ="mut-.."   the feature that every planted control needs, and one feature for one control
#   feature="unverified-test-build"   of coral-server-command, with which `coral serve` takes the flag of that name and starts a server for tests, whatever is
#                                 open; and of the binary, which hands it on to that crate
#   any other cfg                 for a crate of this workspace, whoever sets it, its build script too: none has one, and rustc's own are not
#                                 arguments. A crate from outside has cfgs of its own
# It refuses rustc's unstable switches too: an argument -Z.., and RUSTC_BOOTSTRAP in the environment, which makes a stable rustc and cargo take
# them, and crates with `#![feature(..)]`; and cargo's own variable for tests that
# does the same for cargo alone (__CARGO_TEST_CHANNEL_OVERRIDE_DO_NOT_USE_THIS, tests/fake-driver/pretend_build.sh). And RUSTUP_TOOLCHAIN when it names another toolchain than rust-toolchain.toml: `rustc` may be rustup's, which
# would run that one, a nightly for example. (rustup sets the variable itself, to the pinned one, for what a cargo of its own starts.) Whatever set a variable (the caller, `[env]` of a cargo config), rustc gets it, so it is seen here. A
# build script cannot set it: cargo itself refuses that.
# A cfg is read only in cargo's own spelling, name or name="value" with nothing to unescape, and any other spelling is
# refused, because rustc takes many: `feature = "mutant"`, r"mutant", "mut\u{61}nt", r#coral_mut. An argument file
# (@path) is refused too: nothing here reads it. `--check-cfg` only declares names, so it passes.
# Not seen: what a RUSTC that is not rustc adds, so node-build.sh names rustc itself.
# Tests, on real builds: tools/test_served_rustc.py (cfgs, features) and tools/test_served_inputs.py (the compiler, unstable switches).

# The features of planted controls and of builds for tests: names, and starts of names that end in `*`. This is their one list:
# node-build.sh reads this line for its own check of the release tree, and judges by itself. Every feature that the lint rule
# planted-checks-run counts as development code is in it (tools/lint_tests/test_planted_checks_run.py).
PLANTED_FEATURES='mutant mut-* unverified-test-build only-by-run-sh'
# The features that a crate of this workspace may have in a served build; every other one is refused, whatever it is called, so a
# new one for tests is refused before anybody thinks of it. `default` is cargo's word for no choice; what it turns on is judged
# too. node-build.sh reads this line as it reads the one above.
SERVED_FEATURES='default'
set -f # so the shell does not take a `*` for a file name

no() {
  echo "served_rustc: a served build refuses $1" >&2
  exit 1
}
judge() {
  name=${1%%=*} inner=
  case $name in '' | [!a-zA-Z_]* | *[!a-zA-Z0-9_]*) no "--cfg $1: not spelled name or name=\"value\"" ;; esac
  if [ "$name" != "$1" ]; then
    value=${1#*=} inner=${1#*=\"} inner=${inner%\"}
    [ "$value" = "\"$inner\"" ] || no "--cfg $1: not spelled name=\"value\""
    case $inner in *[\"\\]*) no "--cfg $1: a quote or an escape in the value" ;; esac
  fi
  case $name in
    coral_* | verus_keep_ghost | verus_keep_ghost_body) no "--cfg $1" ;;
  esac
  [ "$name" != feature ] || for p in $PLANTED_FEATURES; do
    case $inner in $p) no "--cfg $1" ;; esac
  done
  [ "$own" = 1 ] || return 0
  [ "$name" != feature ] || for p in $SERVED_FEATURES; do
    [ "$inner" != "$p" ] || return 0
  done
  no "--cfg $1"
}
# For a crate of this workspace cargo puts this wrapper before itself: RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTC ARGS..
own=0
[ "$1" != "$0" ] || own=1
case ${RUSTC_BOOTSTRAP+set} in set) no "RUSTC_BOOTSTRAP in the environment" ;; esac
case ${__CARGO_TEST_CHANNEL_OVERRIDE_DO_NOT_USE_THIS+is} in is) no "__CARGO_TEST_CHANNEL_OVERRIDE_DO_NOT_USE_THIS in the environment" ;; esac
if [ -n "${RUSTUP_TOOLCHAIN+set}" ]; then
  pinned=$(sed -n 's/^channel = "\([0-9.]*\)"$/\1/p' "${0%/*}/../rust-toolchain.toml")
  [ -n "$pinned" ] || no "a tree whose rust-toolchain.toml pins no version"
  case $RUSTUP_TOOLCHAIN in "$pinned" | "$pinned"-*) ;; *) no "RUSTUP_TOOLCHAIN=$RUSTUP_TOOLCHAIN: the pinned toolchain is $pinned" ;; esac
fi
after_cfg=0
for a in "$@"; do
  if [ "$after_cfg" = 1 ]; then
    judge "$a"
    after_cfg=0
    continue
  fi
  case $a in
    --cfg) after_cfg=1 ;;
    --cfg=*) judge "${a#--cfg=}" ;;
    @*) no "the argument file $a" ;;
    --*) ;;
    -*Z*) # rustc takes its short flags without a value in one word with the next: -OZthreads=2
      flags=${a%%Z*}
      case ${flags#-} in *[!OVghv]*) ;; *) no "the unstable argument $a" ;; esac
      ;;
  esac
done
# The one crate that sums the checkpoint's files is compiled for AVX2, which takes its eight sums side by side in a third of the time. Such a
# server says so at its start on a processor without it (server/startup/src/processor.rs). No other crate gets the flag.
# Cargo runs this file twice for it: the second time adds the flag.
case "$own $(uname -m) $* " in
  "0 x86_64 "*" --crate-name coral_tcb "*) set -- "$@" -C target-feature=+avx2,+bmi2 ;;
esac
exec "$@"
