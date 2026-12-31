"""Shared harness of test_bar.py's suites (tools/test_bar.py runs them; each class or class part is in
bar_tests/test_<name>.py): the stubs and fixtures, and for the split classes their base `<Class>Case` (setUp
and every helper more than one part uses). Change this file rarely: an edit here runs every test."""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import io
import json
import re
import os
import resource
import shutil
import signal
import subprocess
import tempfile
import unittest
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent  # coral/tools
# lint.sh's gates that every bar runs, bar.sh's own line of them
LINT_GATES = next(ln for ln in (HERE / "bar.sh").read_text().splitlines() if ln.startswith("LINT_GATES=")).split("=", 1)[1]


def clean_env(**extra: str) -> dict[str, str]:
    """This process's environment without the caller's bar and lint settings (every BAR_*, CORAL_* and LINT_CONTROLS_* variable), plus
    `extra`. The build pool exports some of them for the real run in the same slot (BAR_TOOLS_FROM_MAIN_APPLIED=1 makes
    lint_controls.sh skip suites, BAR_SLOW_LOG points at the pool's log): a child bar.sh or lint_controls.sh started
    here must see only what its test sets. BAR_ALL_TESTS=1: with all the tests that a diff selects, which these tests are about
    (test_bar_own_tests.py: without it)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BAR_", "CORAL_", "LINT_CONTROLS_"))}
    env["BAR_ALL_TESTS"] = "1"
    env.update(extra)
    return env


def dry_run(args: list[str], cwd: Path, env: dict[str, str], secs: float = 60) -> subprocess.CompletedProcess:
    """A dry run of lint_controls.sh on this repository: 2 to 3 s as a rule. In a CI job one can take over 60 s, and nothing says why; so
    one that does fails with what it had printed, the machine's load, and each of its processes: seconds since its start, CPU time, what it waits in."""
    p = subprocess.Popen(["bash", str(HERE / "lint_controls.sh"), *args, "--dry-run"], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=secs)
    except subprocess.TimeoutExpired:
        ps = subprocess.run(["ps", "-o", "pid,ppid,etimes,time,stat,wchan:20,args", "--sid", str(p.pid)], capture_output=True, text=True).stdout
        load = " ".join(f"{x:.0f}" for x in os.getloadavg())
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        said = "\n".join((out + err).splitlines()[-10:])
        raise AssertionError(f"lint_controls.sh {' '.join(args)} --dry-run: not done in {secs:.0f} s; load {load}, {os.cpu_count()} CPUs\n"
                             + "\n".join(ln[:200] for ln in ps.splitlines()) + f"\nits last lines:\n{said}") from None
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


# A `python3` for one dry run: it answers the question that this process has answered already, and runs anything else.
ANSWERS = """#!/bin/sh
case "$*" in "$ASKED"*) cat "$ANSWER"; exit 0 ;; esac
exec {python} "$@"
"""


@functools.lru_cache(maxsize=None)
def tool_here(name: str):
    """tools/<name>.py as a module of this process, for asked_here()."""
    spec = importlib.util.spec_from_file_location(f"{name}_asked_here", HERE / f"{name}.py")
    tool = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tool
    spec.loader.exec_module(tool)
    return tool


def asked_here(d: Path, name: str, argv: list[str], env: dict[str, str]) -> dict[str, str]:
    """`env` for a dry run of lint_controls.sh that calls `python3 coral/tools/<name>.py ARGV`: that call gets the answer of the same main()
    in this process, where what it read of the tree stays read. (Else each question of ControlSelection is a start of test_lint.py, and
    each shard of the full list many starts of a suite.) A main() that fails is asked as ever, so the failure is the program's own."""
    out = io.StringIO()
    try:
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            if tool_here(name).main(argv) != 0:
                return env
    except (Exception, SystemExit):  # noqa: BLE001 - the program says it itself
        return env
    (d / "answer").write_text(out.getvalue())
    (d / "bin").mkdir()
    (d / "bin/python3").write_text(ANSWERS.format(python=shutil.which("python3", path=env.get("PATH"))))
    (d / "bin/python3").chmod(0o755)
    return {**env, "PATH": f"{d / 'bin'}:{env.get('PATH', os.defpath)}", "ANSWER": str(d / "answer"),
            "ASKED": f"coral/tools/{name}.py {argv[0]} "}


CPU_SECS = 60  # each process of a bar.sh fixture run; a stub run takes well under 1 CPU second per process


def cpu_bound() -> None:
    """preexec_fn: at most CPU_SECS of CPU time for the child and, inherited, each of its children (SIGXCPU, then
    SIGKILL at the hard limit). CPU time, unlike wall time, does not grow with the slot's load."""
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECS, CPU_SECS + 5))


sys.path.insert(0, str(HERE))
import affected  # noqa: E402
import control_shards  # noqa: E402
OK = "verification results:: 5 verified, 0 errors"
PARTIAL = OK + " (partial verification with `--verify-*`)"

STUB_CARGO = r"""#!/bin/bash
stub=$(dirname "$0")
# Under cargo-verus (STUB_VERUS_ARGS set), `check` (what `cargo verus focus` runs) compiles the same units as `build`.
[ "${1:-}" = check ] && [ -n "${STUB_VERUS_ARGS+x}" ] && set -- build "${@:2}"
# The target dir of this command: --target-dir D, else CARGO_TARGET_DIR. Build state (the units' fingerprints, here
# .stub/built.PKG and .stub/cleaned.PKG, and their rmeta files) lives per target dir, as in cargo.
target_dir() {
  local td=$CARGO_TARGET_DIR
  while [ $# -gt 0 ]; do
    case "$1" in --target-dir) td=$2; shift 2 ;; --target-dir=*) td=${1#*=}; shift ;; *) shift ;; esac
  done
  printf '%s\n' "$td"
}
# STUB_TIMINGS (cargo --timings' UNIT_DATA, JSON): a build or check given --timings writes it as cargo's timing report
timings_out() {
  [ -n "${STUB_TIMINGS:-}" ] || return 0
  case " $* " in *" --timings "*) ;; *) return 0 ;; esac
  local td
  td=$(target_dir "$@")
  mkdir -p "$td/cargo-timings"
  printf '<html><script>\nconst UNIT_DATA = %s;\n</script></html>\n' "$STUB_TIMINGS" > "$td/cargo-timings/cargo-timing.html"
}
case "$1" in
  check | build) timings_out "$@" ;;
esac
case "$1" in
  metadata)
    cat "$STUB_DIR/metadata.json" ;;
  clean)
    # like cargo clean -p: removes the package's units from one target dir (--target-dir, else CARGO_TARGET_DIR) only
    # like cargo 1.100: a folder that --target-dir names has to hold a CACHEDIR.TAG
    case " $* " in *" --target-dir "*) [ -e "$(target_dir "$@")/CACHEDIR.TAG" ] || { echo "error: cannot clean: no CACHEDIR.TAG" >&2; exit 101; } ;; esac
    shift
    td=$(target_dir "$@")
    echo "clean $* in $td" >> "$STUB_DIR/clean.args"
    while [ $# -gt 0 ]; do
      case "$1" in
        -p | --package)
          mkdir -p "$td/.stub"
          echo "$2" > "$td/.stub/cleaned.$2"; rm -f "$td/.stub/built.$2" "$td/debug/deps/lib${2//-/_}-stub.rmeta"
          shift 2 ;;
        *) shift ;;
      esac
    done ;;
  test)
    # like `cargo test --tests -p PKG.. --message-format=json-render-diagnostics` with a target runner
    # (CARGO_TARGET_<HOST>_RUNNER, the bar's capture runner): each selected package's lib test binary (and the
    # integration targets STUB_TEST_TARGETS="PKG:NAME ..." names, or binaries as PKG:bin/NAME, unless the run picks targets
    # with --lib/--test/--bin and leaves it out) is "built" (an artifact message on stdout, a stub binary at its path) and run through the runner
    # from its package directory. STUB_TEST_BUILD_RC: the build fails (no binary run). STUB_TEST_FILTERS=1: with the arguments behind `--`, as cargo does.
    echo "test $*" >> "$STUB_DIR/test.args"
    echo "test ${CARGO_PROFILE_DEV_DEBUG-unset}" >> "$STUB_DIR/debug.args"
    echo "test $*"
    [ "${STUB_TEST_BUILD_RC:-0}" -eq 0 ] || { echo "error[E0425]: planted build failure" >&2; exit "$STUB_TEST_BUILD_RC"; }
    # STUB_TEST_FAIL_ON: a command whose arguments hold this text does not build
    case " $* " in *"${STUB_TEST_FAIL_ON:-<none>}"*) echo "error[E0425]: planted build failure" >&2; exit 101 ;; esac
    runner=$(env | sed -n 's/^CARGO_TARGET_[A-Z0-9_]*_RUNNER=//p' | head -n 1)
    ws=$(dirname "$STUB_DIR")/repo/coral td=$CARGO_TARGET_DIR all=" $* "
    mkdir -p "$td/debug/deps"
    filters=()
    [ -z "${STUB_TEST_FILTERS:-}" ] || [[ "$all" != *" -- "* ]] || read -r -a filters <<< "${all#* -- }"
    pick=  # --lib / --test NAME / --bin NAME: only those targets
    case "$all" in *" --lib "* | *" --test "* | *" --bin "*) pick=1 ;; esac
    emit() {  # PKG KIND NAME SRC, in the package's directory by the metadata
      at_dir=$(grep -o "\"name\": \"$1\", \"manifest_path\": \"[^\"]*" "$STUB_DIR/metadata.json" | sed 's/.*"//; s#/Cargo.toml$##')
      at_dir=${at_dir:-$ws/$1}
      exe="$td/debug/deps/${3//-/_}-0123abcd"
      # Like cargo, a program that is built already is left alone, and a new one comes under its name whole: bar.sh runs it while a second `cargo test` stands beside it, and a file open for writing does not start (Text file busy, rc 126).
      if [ ! -x "$exe" ]; then
        printf '#!/bin/bash\nexec "$STUB_DIR/bin/stub-test-binary" %q %q "$@"\n' "$1" "$3" > "$exe.$BASHPID"
        chmod +x "$exe.$BASHPID"
        mv -f "$exe.$BASHPID" "$exe"
      fi
      # its .d file, relative to the workspace as rustc writes it: the root, and every file below src/ (a library) or below
      # the directory of the root's name; STUB_NOT_IN_D: a file no `mod` line names
      rel=${at_dir#"$ws/"}
      { echo "$rel/$4:"; (cd "$ws" && find "$rel/src" "$rel/${4%.rs}" -name '*.rs' 2> /dev/null) |
        while IFS= read -r f; do
          [[ "$2" != lib && "$f" == "$rel/src/"* ]] || [ "$f" = "${STUB_NOT_IN_D:-}" ] || echo "$f:"
        done; } > "$exe.d"
      printf '{"reason":"compiler-artifact","manifest_path":"%s","target":{"kind":["%s"],"name":"%s","src_path":"%s"},"profile":{"test":true},"executable":"%s","fresh":false}\n' \
        "$at_dir/Cargo.toml" "$2" "$([ "$2" = lib ] && echo "${3//-/_}" || echo "$3")" "$at_dir/$4" "$exe"
      if [ -n "$runner" ]; then (cd "$at_dir" && "$runner" "$exe" "${filters[@]}"); else (cd "$at_dir" && "$exe"); fi
    }
    set -- $*
    while [ $# -gt 0 ]; do
      case "$1" in
        -p)
          p=$2
          if [ -z "$pick" ] || [[ "$all" == *" --lib "* ]]; then emit "$p" lib "$p" src/lib.rs; fi
          for pt in ${STUB_TEST_TARGETS:-}; do
            [ "${pt%%:*}" = "$p" ] || continue
            n=${pt#*:} k=test at=tests
            [[ "$n" != bin/* ]] || { n=${n#bin/} k=bin at=src/bin; }
            if [ -z "$pick" ] || [[ "$all" == *" --$k $n "* ]] || [[ "$all" == *" --tests "* ]]; then
              emit "$p" "$k" "$n" "$at/$n.rs"
            fi
          done
          shift 2 ;;
        *) shift ;;
      esac
    done
    exit 0 ;;
  run)
    case " $* " in
      *" cost-gate "*)
        echo "$*" >> "$STUB_DIR/cost.args"
        [ -n "${STUB_COST_MISS:-}" ] && echo "alpha: baseline x not cached; measured it once (1 s) and cached it"
        [ -z "${STUB_COST_OUT:-}" ] || printf '%b\n' "$STUB_COST_OUT"
        exit "${STUB_COST_RC:-0}" ;;
    esac
    echo "run $*" >> "$STUB_DIR/run.args"; exit "${STUB_CONTROLS_RC:-0}" ;;
  clippy)
    echo "clippy ${CARGO_PROFILE_DEV_DEBUG-unset}" >> "$STUB_DIR/debug.args"
    # like clippy -D warnings: fails on the planted lint (len_zero) in a checked crate's sources
    echo "clippy $*" >> "$STUB_DIR/clippy.args"
    # STUB_CLIPPY_FAIL_ON: a run whose arguments hold this text fails, as rustc on a deleted method (E0599)
    case " $* " in *"${STUB_CLIPPY_FAIL_ON:-<none>}"*) echo "error[E0599]: no method named \`accept\` (planted)"; exit 101 ;; esac
    ws=$(dirname "$STUB_DIR")/repo/coral rc=0 checked=
    while [ $# -gt 0 ]; do
      case "$1" in
        -p) checked="$checked $2" ;;
        --workspace) checked=$(cd "$ws" && ls -d */src | sed 's,/src$,,') ;;
      esac
      shift
    done
    for c in $checked; do
      if grep -q 'len() == 0' "$ws/$c/src/lib.rs" 2>/dev/null; then
        echo "warning: length comparison to zero (in $c)"; rc=101
      fi
      # like rustc on a re-export of an item its crate no longer has, for the crates STUB_REEXPORTS names (a facade
      # crate's `pub use dep::name;`)
      case " ${STUB_REEXPORTS:-} " in *" $c "*) ;; *) continue ;; esac
      while read -r dep name; do
        grep -q "fn $name\b" "$ws/$dep/src/lib.rs" 2>/dev/null || {
          echo "error[E0432]: unresolved import \`$dep::$name\` (in $c)"; rc=101; }
      done < <(sed -n 's/^pub use \([a-z_]*\)::\([a-z_]*\);$/\1 \2/p' "$ws/$c/src/lib.rs" 2>/dev/null)
    done
    exit $rc ;;
  doc)
    # like rustdoc with RUSTDOCFLAGS -D warnings: fails on the planted ambiguous intra-doc link ([`write`], a function
    # and a macro) in a documented crate's sources
    echo "doc $* RUSTDOCFLAGS=${RUSTDOCFLAGS:-}" >> "$STUB_DIR/doc.args"
    ws=$(dirname "$STUB_DIR")/repo/coral rc=0
    while [ $# -gt 0 ]; do
      if [ "$1" = -p ] && grep -q '\[`write`\]' "$ws/$2/src/lib.rs" 2>/dev/null; then
        case " ${RUSTDOCFLAGS:-} " in *" -D warnings "*) echo "error: \`write\` is both a function and a macro (in $2)"; rc=101 ;; esac
      fi
      shift
    done
    exit $rc ;;
  build)
    shift
    rc=0 json= all="$*" td=$(target_dir "$@")
    mkdir -p "$td/.stub"
    case " $* " in *" --message-format=json-render-diagnostics "*) json=1 ;; esac
    ws=$(dirname "$STUB_DIR")/repo/coral
    art() {  # PKG FRESH: like cargo with --message-format=json, the library unit's compiler-artifact message
      [ -n "$json" ] || return 0
      printf '{"reason":"compiler-artifact","manifest_path":"%s","target":{"kind":["lib"],"name":"%s"},"filenames":["%s"],"fresh":%s}\n' \
        "$ws/$1/Cargo.toml" "${1//-/_}" "$td/debug/deps/lib${1//-/_}-stub.rmeta" "$2"
    }
    # STUB_DEP_BUILT="PKG ...": a dependency of the selection that this build compiles unverified (as `cargo verus
    # focus` builds the selection's dependencies): new build output, no results line, no artifact for the selection
    for p in ${STUB_DEP_BUILT:-}; do
      mkdir -p "$td/debug/deps"
      rm -f "$td/debug/deps/lib${p//-/_}-stub.rmeta"
      echo "$p, unverified" > "$td/debug/deps/lib${p//-/_}-stub.rmeta"
      touch "$td/.stub/built.$p"
      art "$p" false
    done
    while [ $# -gt 0 ]; do
      case "$1" in
        -p | --package)
          p=$2; shift 2
          # STUB_FRESH_ALWAYS: fresh even after cargo clean (a clean that does not take)
          case " ${STUB_FRESH_ALWAYS:-} " in *" $p "*) art "$p" true; continue ;; esac
          # STUB_FRESH: found fresh until cleaned; cargo runs no compiler and, like cargo, re-prints the crate's stored
          # messages (STUB_REPLAY)
          if [ ! -e "$td/.stub/cleaned.$p" ]; then
            case " ${STUB_FRESH:-} " in
              *" $p "*) [ -n "${STUB_REPLAY:-}" ] && echo "$STUB_REPLAY" >&2; art "$p" true; continue ;;
            esac
          fi
          # cargo's fingerprint: fresh when built after the last change to the library root (it ignores Verus args)
          lib=$ws/$p/src/lib.rs
          if [ -e "$td/.stub/built.$p" ] && [ "$td/.stub/built.$p" -nt "$lib" ]; then art "$p" true; continue; fi
          touch "$td/.stub/built.$p"
          CARGO_PKG_NAME=$p CARGO_CRATE_NAME=build_script_build "$RUSTC_WRAPPER" rustc --crate-name build_script_build \
            --crate-type bin
          out=$(CARGO_PKG_NAME=$p CARGO_CRATE_NAME=${p//-/_} "$RUSTC_WRAPPER" rustc --crate-name "${p//-/_}" --crate-type lib)
          r=$?
          printf '%s\n' "$out"
          # a failed unit: cargo stores no fingerprint and reports no artifact
          if [ "$r" -ne 0 ] || grep -qE ' [1-9][0-9]* errors?$|"errors": [1-9]' <<< "$out"; then rm -f "$td/.stub/built.$p"; rc=1; continue; fi
          mkdir -p "$td/debug/deps"
          rm -f "$td/debug/deps/lib${p//-/_}-stub.rmeta"  # rustc writes a new file (new inode, mtime)
          echo "$p" > "$td/debug/deps/lib${p//-/_}-stub.rmeta"
          art "$p" false
          # STUB_BINS="PKG:BIN ...": PKG also has a bin target BIN, built unless the build is limited to --lib
          for pb in ${STUB_BINS:-}; do
            [ "${pb%%:*}" = "$p" ] || continue
            case " $all " in *" --lib "*) continue ;; esac
            b=${pb#*:}
            CARGO_PKG_NAME=$p CARGO_CRATE_NAME=${b//-/_} "$RUSTC_WRAPPER" rustc --crate-name "${b//-/_}" --crate-type bin ||
              rc=101
          done
          ;;
        *) shift ;;
      esac
    done
    exit $(( rc ? rc : ${STUB_BUILD_RC:-0} ))
    ;;
  *) echo "stub cargo: unexpected $*" >&2; exit 2 ;;
esac
"""

STUB_CARGO_VERUS = r"""#!/bin/bash
# like cargo-verus: `cargo-verus verus build ARGS [-- VERUS_ARGS]` runs `$CARGO build ARGS` and `verus focus` runs
# `$CARGO check ARGS` (cargo-verus's plan.rs), with the driver as RUSTC_WRAPPER; the driver gets VERUS_ARGS (here in
# STUB_VERUS_ARGS). Like cargo-verus (subcommands.rs, when it does not verify dependencies), focus builds in its own
# target dir, <target dir>/verus-partial, so a partial build never passes for a full one.
case "$1 $2" in "verus build") sub=build ;; "verus focus") sub=check ;;
  *) echo "stub cargo-verus: unexpected $*" >&2; exit 2 ;; esac
echo "$*" >> "$STUB_DIR/cargo-verus.args"
echo "${BAR_EDITED-}" >> "$STUB_DIR/cargo-verus.edited"
shift 2
args=()
[ "$sub" = check ] && args=(--target-dir "$CARGO_TARGET_DIR/verus-partial")
while [ $# -gt 0 ] && [ "$1" != -- ]; do args+=("$1"); shift; done
[ "${1:-}" = -- ] && shift
export STUB_VERUS_ARGS="$*"
# Like cargo-verus: each selected package's driver arguments in its own variable,
# __VERUS_DRIVER_ARGS_FOR_<package>-<version>-<hash>, every argument after a __VERUS_DRIVER_ARGS_SEP__ (its import-dep
# entries first, then the arguments after `--`). STUB_NO_PKG_ARGS: a cargo-verus that no longer sets them.
envs=()
sep=__VERUS_DRIVER_ARGS_SEP__
for ((i = 0; i < ${#args[@]}; i++)); do
  [ "${args[$i]}" = -p ] || continue
  v="${sep}--VIA-CARGO${sep}import-dep-if-present=vstd"
  for a in "$@"; do v+="$sep$a"; done
  [ -n "${STUB_NO_PKG_ARGS:-}" ] || envs+=("__VERUS_DRIVER_ARGS_FOR_${args[$((i + 1))]}-0.1.0-0123456789ab=$v")
done
[ -n "${STUB_IGNORE_CARGO:-}" ] && unset CARGO  # a cargo-verus that no longer honours CARGO
exec env ${envs[@]+"${envs[@]}"} RUSTC_WRAPPER="$STUB_DIR/bin/verus" "${CARGO:-cargo}" "$sub" "${args[@]}"
"""

STUB_DRIVER = r"""#!/bin/bash
# The Verus driver: prints the line planted for this crate (none for "-"); build scripts print nothing. With
# --verify-module M, like Verus, it first prints the note "verifying module M" to stderr (or the line planted as
# "<crate>.module") and marks the results line as partial (unless STUB_NO_PARTIAL is set).
[ "$CARGO_CRATE_NAME" = build_script_build ] && exit 0
# This package's driver arguments, as Verus reads them: its __VERUS_DRIVER_ARGS_FOR_<package>-* variable (the import-dep
# entries dropped), else the arguments after `--`.
var=$(env | grep -oE "^ ?__VERUS_DRIVER_ARGS_FOR_${CARGO_PKG_NAME}-[0-9][^=]*" | head -n 1)
if [ -n "$var" ]; then
  STUB_VERUS_ARGS=$(printenv "$var" | sed 's/__VERUS_DRIVER_ARGS_SEP__/ /g; s/ --VIA-CARGO [^ ]*//g')
fi
set -- $STUB_VERUS_ARGS
echo "$CARGO_PKG_NAME $STUB_VERUS_ARGS" >> "$STUB_DIR/driver-words.args"
# --log vir: one function that the crate reaches, proved; STUB_BELIEVES=<crate>: that crate reaches one that is not.
if [[ " $STUB_VERUS_ARGS " == *" --log vir "* && " $STUB_VERUS_ARGS " =~ \ --log-dir\ ([^ ]+)\  ]]; then
  mkdir -p "${BASH_REMATCH[1]}"
  printf '(Function :name (Fun :path low::f) :proxy None :owning_module low:: :mode Exec :attrs (FunctionAttrs :is_external_body %s :exec_assume_termination false :no_cheating_trusted false))\n' \
    "$([ "${STUB_BELIEVES:-}" = "$CARGO_PKG_NAME" ] && echo true || echo false)" > "${BASH_REMATCH[1]}/crate.vir"
fi
# --no-verify (Verus's front end only, no SMT): no results line; the line planted as "<crate>.compile", if any, is a
# compile error (stderr, exit 1)
if [[ " $STUB_VERUS_ARGS " == *" --no-verify "* ]]; then
  cline=$(sed -n "s/^$CARGO_PKG_NAME.compile //p" "$STUB_DIR/plan")
  [ -z "$cline" ] || { echo "$cline" >&2; exit 1; }
  exit 0
fi
# STUB_PROOF_WAITS=CRATE:FILE: the proof of this crate goes on until the file is there, 20 s at most, and notes whether it came.
if [ "${STUB_PROOF_WAITS%%:*}" = "$CARGO_PKG_NAME" ]; then
  for _ in {1..200}; do [ ! -e "${STUB_PROOF_WAITS#*:}" ] || break; sleep 0.1; done
  if [ -e "${STUB_PROOF_WAITS#*:}" ]; then echo came; else echo missing; fi >> "$STUB_DIR/proof-waited"
fi
partial=
# --verify-module M (repeatable) and --verify-root, as Verus takes them; each module is noted in turn.
mods=() vroot=
while [ $# -gt 0 ]; do
  case "$1" in --verify-module) mods+=("$2"); shift 2 ;; --verify-root) vroot=1; shift ;; *) shift ;; esac
done
echo "${mods[*]-}${vroot:+ +root}" >> "$STUB_DIR/driver-modules.args"
echo "$CARGO_PKG_NAME.$CARGO_CRATE_NAME: ${mods[*]-}${vroot:+ +root}" >> "$STUB_DIR/driver-pkg-modules.args"
for m in ${mods[@]+"${mods[@]}"}; do
  # Like Verus, a module the crate does not have is an error: a bin target (crate name not the package's) has none;
  # the library has the modules in STUB_LIB_MODULES, if set, else any. Verus lists only modules that hold items, so
  # a module whose file holds only `mod` lines is missing from STUB_LIB_MODULES while its submodules are listed.
  if [ "$CARGO_CRATE_NAME" != "${CARGO_PKG_NAME//-/_}" ] ||
     { [ -n "${STUB_LIB_MODULES+x}" ] && [[ " $STUB_LIB_MODULES " != *" $m "* ]]; }; then
    echo "error: could not find module $m specified by --verify-module or --verify-only-module" >&2
    if [ "$CARGO_CRATE_NAME" = "${CARGO_PKG_NAME//-/_}" ] && [ -n "${STUB_LIB_MODULES:-}" ]; then
      echo "       available modules are:" >&2
      for a in $STUB_LIB_MODULES; do echo "       - $a" >&2; done
      echo "       or use --verify-root" >&2
    fi
    exit 1
  fi
  # the note planted for this module ("<crate>.module.<m>"), else for any module ("<crate>.module"); "-" for none
  mline=$(sed -n "s/^$CARGO_PKG_NAME.module.$m //p" "$STUB_DIR/plan")
  [ -n "$mline" ] || mline=$(sed -n "s/^$CARGO_PKG_NAME.module //p" "$STUB_DIR/plan")
  [ "$mline" = - ] || echo "${mline:-note: verifying module $m}" >&2
done
# Like Verus (rust_verify's user_filter.rs, filter_modules), --verify-root on a library whose root holds no Verus item
# of its own panics after the front end: here a root holds one when its file (the lib target's src_path in the stub
# metadata, `//` comments dropped) has a `verus! { .. fn .. }` block (so not one of only `use` lines).
if [ -n "$vroot" ] && [ "$CARGO_CRATE_NAME" = "${CARGO_PKG_NAME//-/_}" ] && ! python3 - "$STUB_DIR/metadata.json" "$CARGO_PKG_NAME" <<'PY'
import json, re, sys
for p in json.load(open(sys.argv[1]))["packages"]:
    if p["name"] == sys.argv[2]:
        src = [t["src_path"] for t in p["targets"] if "lib" in t["kind"]][0]
        text = re.sub(r"//[^\n]*", "", open(src).read())
        sys.exit(0 if re.search(r"\bverus!\s*\{[^}]*\bfn\b", text) else 1)
sys.exit(0)
PY
then
  echo "thread 'rustc' panicked at rust_verify/src/user_filter.rs:137:9:" >&2
  echo "Some modules were not found in the krate modules" >&2
  exit 101
fi
if [ ${#mods[@]} -gt 0 ] || [ -n "$vroot" ]; then
  [ -n "${STUB_NO_PARTIAL:-}" ] || partial=' (partial verification with `--verify-*`)'
fi
line=$(sed -n "s/^$CARGO_PKG_NAME //p" "$STUB_DIR/plan")
[ "$line" = - ] && exit 0
line=${line:-verification results:: 5 verified, 0 errors}
case " $STUB_VERUS_ARGS " in
  *" --output-json "*)
    # like Verus with --output-json: a pretty JSON object instead of the results line
    v=$(sed -nE 's/^verification results:: ([0-9]+) verified.*/\1/p' <<< "$line")
    e=$(sed -nE 's/.* ([0-9]+) errors?( \(.*)?$/\1/p' <<< "$line")
    [[ "$line" != *"(partial verification"* ]] || partial=1
    printf '{\n  "verification-results": {\n    "success": %s,\n    "verified": %s,\n    "errors": %s,\n    "is-verifying-entire-crate": %s\n  }\n}\n' \
      "$([ "${e:-0}" -eq 0 ] && echo true || echo false)" "${v:-0}" "${e:-0}" "$([ -z "$partial" ] && echo true || echo false)" ;;
  *) echo "$line$partial" ;;
esac
"""



STUB_RUSTC = r"""#!/bin/bash
# rustc -vV (the bar's test lane reads the host triple); nothing else is asked of it here
[ "${1:-}" = -vV ] && { echo "rustc 1.0.0-stub"; echo "host: x86_64-unknown-linux-gnu"; exit 0; }
echo "stub rustc: unexpected $*" >&2; exit 2
"""

# `timeout` for the commands under bar.sh: it tells its command how long it may take, and stops nothing. A stub that would sleep as long or longer
# ends at once with timeout's 124 (nap, below), so a stub that has no sleep is never cut, however slow the machine. STUB_REAL_TIMEOUT=TEXT: the real
# one for a command that holds TEXT. A stub that slept to its end writes its package/target to $STUB_DIR/slept.
# verus-lint-impls: its arguments, a line for each package; STUB_SKIPPED=<package> has an impl that Verus skipped.
STUB_IMPLS = r"""#!/bin/bash
echo "$*" >> "$STUB_DIR/impls.args"
rc=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) [ -d "$2" ] || exit 2; shift ;;
    --program) shift ;;
    --metadata) [ -s "$2" ] || exit 2; shift ;;
    --artifacts) [ -s "$2" ] || { echo "verus-lint-impls: not checked: $2" >&2; exit 2; }; shift ;;
    *) [ "$1" != "${STUB_SKIPPED:-}" ] || { rc=1; echo "refused: crate $1: impl t::Dev for $1::A at $1/src/lib.rs:3:1: Verus skipped it"; }
      echo "impls of $1: 1 compared" ;;
  esac
  shift
done
exit $rc
"""
STUB_TIMEOUT = r"""#!/bin/bash
if [ -n "${STUB_REAL_TIMEOUT:-}" ] && [[ " $* " == *"$STUB_REAL_TIMEOUT"* ]]; then
  IFS=: read -r -a dirs <<< "$PATH"
  for d in "${dirs[@]}"; do [ "$d" = "${0%/*}" ] || [ ! -x "$d/timeout" ] || exec "$d/timeout" "$@"; done
  exit 125
fi
while [ $# -gt 0 ]; do case "$1" in -k) shift 2 ;; -*) shift ;; *) break ;; esac; done
export STUB_LIMIT=$1
shift
exec "$@"
"""

STUB_TEST_BINARY = r"""#!/bin/bash
# A test binary of package $1, target $2, as libtest prints: `--list --format terse` prints STUB_TEST_LIST, and `--format terse
# --list` (edited_targets_py's order) the tests of the files in its .d file (with `--ignored` the ignored ones; none of a
# file under a `#![cfg(..)]` that names no feature); a run sleeps
# STUB_TEST_SLEEP whole seconds, or is cut when its `timeout` gives it no longer than that (STUB_TEST_SLEEP_ON: only a binary whose package/target or arguments hold that text), and
# fails (101, a FAILED test) when its package/target or arguments hold STUB_TEST_FAIL_ON. STUB_START_LAST names a
# package/target whose run logs its start only after STUB_START_FIRST's has, so a test picks the order at any host load.
# `--list --ignored` prints STUB_TEST_IGNORED and exits STUB_TEST_IGNORED_RC.
# By name, one that STUB_TEST_PANIC_NAMES holds is a #[should_panic] test, and one of STUB_TEST_GONE_NAMES does not exist.
# STUB_TEST_PRE is printed before the sleep (results of tests that finished before a cap stops it).
# STUB_TEST_ENV=1 prints the thread count and niceness it was run with. STUB_ENV_VAR names a variable whose value each
# binary logs (`unset` without one).
# Run with `--exact NAME...` alone (the bar's second run of the tests a cap left): the listing holds only those names;
# STUB_TEST_BY_NAME=1 replaces the rest of such a run: each NAME takes STUB_TEST_SLEEP s if STUB_TEST_SLOW_NAMES holds
# it and STUB_TEST_BURN s of CPU time if STUB_TEST_BURN_NAMES holds it, then fails if STUB_TEST_FAIL_NAMES holds it, else
# passes.
nap() { [ "$1" -lt "${STUB_LIMIT:-999999}" ] || exit 124; sleep "$1"; echo "$pkg/$tgt" >> "$STUB_DIR/slept"; }
pkg=$1 tgt=$2
shift 2
if [ "$pkg/$tgt" = "${STUB_START_LAST:-}" ] && [[ " $* " != *" --list "* ]]; then
  until grep "^bin $STUB_START_FIRST " "$STUB_DIR/bins.args" | grep -qv -- " --list"; do sleep 0.02; done
fi
echo "bin $pkg/$tgt $*" >> "$STUB_DIR/bins.args"
if [ -n "${STUB_TEST_MEET:-}" ] && [[ " $* " != *" --list "* ]]; then  # STUB_TEST_MEET="N S": a run waits until N have begun, and fails when they have not in S seconds
  read -r meet_n meet_s <<< "$STUB_TEST_MEET"
  mkdir -p "$STUB_DIR/met" && : > "$STUB_DIR/met/$$"
  meet_end=$((SECONDS + meet_s))
  until [ "$(ls "$STUB_DIR/met" | wc -l)" -ge "$meet_n" ]; do
    [ "$SECONDS" -lt "$meet_end" ] || { echo "test alone ... FAILED"; exit 101; }
    sleep 0.05
  done
fi
[ -z "${STUB_ENV_VAR:-}" ] || echo "${!STUB_ENV_VAR:-unset}" >> "$STUB_DIR/env.args"
names=" "
[ "${1:-}" != --exact ] || [[ " $* " == *" --skip "* ]] || names=" ${*:2} "
case " $* " in
  *" --list "*)
    if [ "$1" = --format ]; then
      sed 's/:$//' "$CARGO_TARGET_DIR/debug/deps/${tgt//-/_}-0123abcd.d" | sort -u | while IFS= read -r f; do
        [ ! -f "$STUB_DIR/../repo/coral/$f" ] || awk -v only="$([[ " $* " == *" --ignored "* ]] && echo 1)" '
          /^#!\[cfg/ && !/feature/ { exit } /#\[test\]/ { t = 1 } /#\[ignore/ { i = 1 }
          match($0, /fn [a-z_0-9]+/) { if (t && (i || !only)) print substr($0, RSTART + 3, RLENGTH - 3) ": test"; t = i = 0 }
        ' "$STUB_DIR/../repo/coral/$f"
      done
      exit "${STUB_TEST_LIST_RC:-0}"
    fi
    [[ " $* " != *" --ignored "* ]] || { printf '%b' "${STUB_TEST_IGNORED:-}"; exit "${STUB_TEST_IGNORED_RC:-0}"; }
    printf '%b' "${STUB_TEST_LIST:-}" | while IFS= read -r l; do
      [ "$names" = " " ] || [[ "$names" == *" ${l%: test} "* ]] || continue
      printf '%s\n' "$l"
    done
    exit "${STUB_TEST_LIST_RC:-0}" ;;
esac
if [ "$pkg/$tgt" = "${STUB_DIES_ONCE:-}" ] && [ ! -e "$STUB_DIR/died" ]; then  # its first run is ended for memory
  : > "$STUB_DIR/died"
  echo "oom_kill 1" > "$BAR_MEMORY_EVENTS"
  exit 137
fi
if [ "$names" != " " ] && [ -n "${STUB_TEST_BY_NAME:-}" ]; then
  rc=0
  for n in $names; do
    case " ${STUB_TEST_SLOW_NAMES:-} " in *" $n "*)  # STUB_TEST_BUSY_S: so many of these seconds it computes
      [ "${STUB_TEST_BUSY_S:-0}" = 0 ] || python3 -I -c 'import sys, time
while time.process_time() < float(sys.argv[1]): pass' "$STUB_TEST_BUSY_S"
      nap "${STUB_TEST_SLEEP:-0}" ;; esac
    case " ${STUB_TEST_BURN_NAMES:-} " in *" $n "*)
      python3 -c 'import sys, time
while time.process_time() < float(sys.argv[1]): pass' "${STUB_TEST_BURN:-1}" || exit 101 ;; esac
    case " ${STUB_TEST_GONE_NAMES:-} " in *" $n "*) continue ;; esac
    said=$n
    case " ${STUB_TEST_PANIC_NAMES:-} " in *" $n "*) said="$n - should panic" ;; esac
    case " ${STUB_TEST_FAIL_NAMES:-} " in *" $n "*) echo "test $said ... FAILED"; rc=101 ;; *) echo "test $said ... ok" ;; esac
  done
  exit "$rc"
fi
[ -z "${STUB_TEST_ENV:-}" ] || echo "$pkg/$tgt RUST_TEST_THREADS=${RUST_TEST_THREADS:-} nice=$(nice)"
[ -z "${STUB_TEST_PRE:-}" ] || printf '%b\n' "$STUB_TEST_PRE"
case " $pkg/$tgt $* " in *"${STUB_TEST_SLEEP_ON:-}"*) [ -z "${STUB_TEST_SLEEP:-}" ] || nap "$STUB_TEST_SLEEP" ;; esac
echo "running 1 test"
case " $pkg/$tgt $* " in
  *"${STUB_TEST_FAIL_ON:-<none>}"*)
    echo "test planted ... FAILED"; echo; echo "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s"
    exit 101 ;;
esac
echo "test planted ... ok"
# and the tests that a config/consumers row names, in a run of the whole binary or when they are asked for; no other: a test
# that is gone prints nothing
for n in $(cat "$STUB_DIR"/../repo/coral/config/consumers/*.toml 2> /dev/null | grep -o '=[^"= ]*"' | tr -d '="'); do
  [[ " ${STUB_TEST_GONE_NAMES:-} " != *" $n "* ]] || continue
  [ "$names" != " " ] && [[ "$names" != *" $n "* ]] || echo "test $n ... ok"
done
[ -z "${STUB_TEST_OUT:-}" ] || printf '%b\n' "$STUB_TEST_OUT"
[ -z "${STUB_TEST_OOM:-}" ] || echo "oom_kill 1" > "$BAR_MEMORY_EVENTS"
echo; echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s"
exit "${STUB_TEST_RC:-0}"
"""


def wf_text(workflow: str = "coral-next.yml") -> str:
    """A workflow file (default coral-next's)."""
    return (HERE.parent.parent / ".github" / "workflows" / workflow).read_text()


def wf_job(name: str, workflow: str = "coral-next.yml") -> str:
    """One job of a workflow (default coral-next's), from its `  name:` line to the next job's."""
    wf = wf_text(workflow)
    start = wf.index(f"\n  {name}:\n")
    nxt = re.search(r"\n  [a-z][a-z0-9-]*:\n", wf[start + 1:])
    return wf[start:start + 1 + nxt.start()] if nxt else wf[start:]


class BarCase(unittest.TestCase):
    LINT_GATES = LINT_GATES

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test_bar."))
        self.addCleanup(shutil.rmtree, self.tmp)
        repo, ws = self.tmp / "repo", self.tmp / "repo" / "coral"
        (ws / "tools").mkdir(parents=True)
        for name in ("bar.sh", "affected.py", "contract_items.py", "feature_check.py", "main_drift.py", "main_red_tests.py",
                     "test_lint.py", "api_safety.py", "checked_roots.py", "claim_reach.py", "verus_results.py", "red_tests.py"):
            shutil.copy(HERE / name, ws / "tools" / name)
        # The limit of a run of its own, by the stand-in for `timeout`: a stub with no sleep is never cut, however slow the machine. Its arguments are kept (fair_limit.args). The program has tests of its own.
        (ws / "tools" / "fair_limit.py").write_text(
            f"import os, sys\nif '--until' in sys.argv: os.execv(sys.executable, [sys.executable, {str(HERE / 'fair_limit.py')!r}, *sys.argv[1:]])\n"  # that one ends by a file, not by a time
            "n, cap, *cmd = sys.argv[2:]\n"
            "open(os.environ['STUB_DIR'] + '/fair_limit.args', 'a').write(f'{cap} {\" \".join(cmd)}\\n')\n"
            "assert sys.argv[1] == '--cores' and int(n) > 0\nos.execvp('timeout', ['timeout', '--foreground', '-k', '5', cap, *cmd])\n")
        shutil.copytree(HERE / "lint_tests", ws / "tools" / "lint_tests", ignore=shutil.ignore_patterns("__pycache__"))
        # affected.py reads WORKSPACE_WIDE from the declared-reads rule's config.
        # Named as one path, not by its directory: naming "config/lint-rules" would make every rule edit select this suite.
        declared = "config/lint-rules/declared-reads.toml"
        (ws / declared).parent.mkdir(parents=True)
        shutil.copy(HERE.parent / declared, ws / declared)
        for name, var in (("fmt_check.sh", "STUB_FMT_RC"), ("lint.sh", "STUB_LINT_RC")):
            (ws / "tools" / name).write_text(
                # One-time costs, paid by whichever call comes first (as lint.sh's install and verus-lint's cache):
                # STUB_INSTALL_SLEEP seconds once per stub dir; with STUB_VLA_CACHE, STUB_COLD_SLEEP seconds for the
                # first verus-lint run (the warm-up `--format json` or the lint step's ast) into that cache directory.
                f'[ {name} = lint.sh ] && [ -n "${{STUB_INSTALL_SLEEP:-}}" ] && [ ! -e "$STUB_DIR/installed" ] && '
                '{ sleep "$STUB_INSTALL_SLEEP"; touch "$STUB_DIR/installed"; }\n'
                '[ "$*" = "tools verus-lint-impls" ] && { [ -n "${STUB_NO_IMPLS:-}" ] || echo "VERUS_LINT_IMPLS=$STUB_DIR/bin/verus-lint-impls"; exit 0; }\n'
                '[ "${1:-}" = tools ] && { echo "VERUS_MUTANTS=$STUB_DIR/bin/cargo-verus-mutants"; '
                '[ -z "${STUB_VLA_CACHE:-}" ] || echo "VLA_CACHE=$STUB_VLA_CACHE"; exit 0; }\n'
                f'[ {name} = lint.sh ] && [ -n "${{STUB_VLA_CACHE:-}}" ] && '
                '{ [ "${1:-}" = --format ] || [ "${1:-}" = --only ] || [ "${3:-}" = --only ]; } && '
                '[ ! -e "$STUB_VLA_CACHE/filled" ] && { sleep "${STUB_COLD_SLEEP:-0}"; touch "$STUB_VLA_CACHE/filled"; }\n'
                '[ "${1:-}" = --format ] && { echo "$*" >> "$STUB_DIR/warm.args"; exit 0; }\n'
                # the lint step (`--only`): STUB_LINT_SLEEP seconds every run (a steady-state cost)
                # and STUB_LINT_SEEN: what a gate, hygiene, has printed when it ends red, before the others end
                f'[ {name} = lint.sh ] && [ -n "${{STUB_LINT_SEEN:-}}" ] && [ -n "${{CORAL_LINT_SEEN:-}}" ] && printf "%b" "$STUB_LINT_SEEN" > "$CORAL_LINT_SEEN/hygiene.seen"\n'
                f'[ {name} = lint.sh ] && {{ [ "${{1:-}}" = --only ] || [ "${{3:-}}" = --only ]; }} && '
                'sleep "${STUB_LINT_SLEEP:-0}"\n'
                # STUB_LINT_SEEN_END: what the same gate has printed at its own end, when it told some of it before
                f'[ {name} = lint.sh ] && [ -n "${{STUB_LINT_SEEN_END:-}}" ] && [ -n "${{CORAL_LINT_SEEN:-}}" ] && {{ printf "%b" "$STUB_LINT_SEEN_END" > "$CORAL_LINT_SEEN/hygiene.seen"; sleep 3; }}\n'
                f'echo "$* RAYON=${{RAYON_NUM_THREADS:-}}'
                f' DOC=${{CORAL_LINT_DOC_PACKAGES:-}} RELBUILD=${{CORAL_RELBUILD_TARGET_DIR:-}} META=${{CORAL_LINT_META_CRATES-unset}}" >> "$STUB_DIR/{name}.args"\n'
                f'echo "${{CORAL_LINT_META_RAN:-}}" >> "$STUB_DIR/{name}.metaran"\n'
                f'[ {name} = fmt_check.sh ] && sleep "${{STUB_FMT_SLEEP:-0}}"\n'
                # lint-rest (`--skip`): STUB_LINT_REST_SLEEP seconds, then STUB_LINT_REST_OUT (its per-step lines)
                f'[ {name} = lint.sh ] && [ "${{1:-}}" != --only ] && [ "${{3:-}}" != --only ] && '
                f'{{ sleep "${{STUB_LINT_REST_SLEEP:-0}}"; [ -z "${{STUB_LINT_REST_OUT:-}}" ] || printf "%b\\n" "$STUB_LINT_REST_OUT" >&2; }}\n'
                f"echo 'stub {name}: step 3 failed'\nexit ${{{var}:-0}}\n")
        (ws / "tools" / "lint_controls.sh").write_text(
            'echo "NO_LINT=${LINT_CONTROLS_NO_LINT:-} WITHIN=${LINT_CONTROLS_WITHIN_S:-} ALSO=$(paste -sd, "${LINT_CONTROLS_ALSO:-/dev/null}") PARTS=${LINT_CONTROLS_PARTS:-} RAYON=${RAYON_NUM_THREADS:-} PLAN_BASE=${CORAL_PLAN_BASE:-} CONTROLS_BASE=${CORAL_CONTROLS_BASE:-} $*" >> "$STUB_DIR/lint_controls.sh.args"\n'
            '[ "${1:-}" = --changed ] && cp "$2" "$STUB_DIR/lint_controls.changed" && echo "selected: stub" > "$4"\n'
            '[ -n "${STUB_LC_RAN:-}" ] && echo "== lint-controls: python3 $STUB_LC_RAN"\n'
            "echo 'stub lint_controls.sh'\nexit ${STUB_LINT_CONTROLS_RC:-0}\n")
        # The skill lints' controls live in the repository's tools/, outside the workspace (coral-next gates-lint).
        (repo / "tools").mkdir()
        for name, var in (("test_skill_lint", "STUB_SKILL_LINT_RC"), ("test_skill_scope_lint", "STUB_SKILL_SCOPE_RC")):
            (repo / "tools" / f"{name}.py").write_text(
                "import os, pathlib\n"
                f"with open(pathlib.Path(os.environ['STUB_DIR']) / '{name}.args', 'a') as f: f.write(os.getcwd() + '\\n')\n"
                f"print('stub {name}')\nraise SystemExit(int(os.environ.get('{var}', '0')))\n")
        # The reverts step's tool lives in the repository's ci/, outside the workspace (the real one: it reads only git).
        (repo / "ci").mkdir()
        shutil.copy(HERE.parent.parent / "ci" / "revert_guard.py", repo / "ci" / "revert_guard.py")
        # What test_lint.py imports there; its name in pieces, so that an edit of it does not run this suite whole.
        shutil.copy(HERE.parent.parent / "ci" / ("named_" + "paths.py"), repo / "ci")
        # test_contract_items.py (the lint step, every diff): a stub here.
        (ws / "tools" / "test_contract_items.py").write_text(
            "import os, pathlib\n"
            "log = pathlib.Path(os.environ['STUB_DIR']) / 'test_contract_items.args'\n"
            "with open(log, 'a') as f: f.write('ran\\n')\n"
            "print('stub test_contract_items')\nraise SystemExit(int(os.environ.get('STUB_CONTRACT_ITEMS_RC', '0')))\n")
        (ws / "sdk").mkdir()
        (ws / "sdk" / "Cargo.toml").write_text('[package]\nname = "sdk"\n')
        (ws / "Cargo.toml").write_text("[workspace]\n")
        # The names in the suites' stub listings (STUB_TEST_LIST), as tests the base already has: bar.sh takes a test for
        # new when a part of its name is in no .rs file of the base. A suite that plants a new one names it otherwise.
        (ws / "old_tests.rs").write_text("// a b c d x fast slow cheap skipped heavy\n")
        # name: (dependencies, verus! block, verify); affected.py's UNVERIFIED crates exist as plain Rust
        crates = {"alpha": (["vstd"], True, True), "beta": (["vstd", "alpha"], True, True),
                  "gamma": (["vstd"], False, True)}
        crates.update((n, (["vstd"], False, False)) for n in affected.UNVERIFIED)
        pkgs = []
        for name, (deps, macro, verify) in crates.items():
            src = ws / name / "src"
            src.mkdir(parents=True)
            (ws / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n')
            # alpha's and beta's unit tests that the fixtures' [premerge] items name (affected.py refuses an item
            # naming a test its target lacks: premerge_item_errors)
            tests = ("#[cfg(test)]\nmod tests {\n    #[test]\n    fn generated_is_current() {}\n    #[test]\n    fn first() {}\n"
                     "    #[test]\n    fn second() {}\n    #[test]\n    fn plain() {}\n}\n#[cfg(test)]\nmod mesh {\n"
                     "    #[test]\n    fn two_ranks() {}\n}\n") if name in ("alpha", "beta") else ""
            (src / "lib.rs").write_text(("verus! { proof fn p() {} }\n" if macro else "pub fn f() {}\n") + tests)
            pkgs.append({"id": name, "name": name, "manifest_path": str(ws / name / "Cargo.toml"),
                         "dependencies": [{"name": d} for d in deps], "metadata": {"verus": {"verify": verify}},
                         "targets": [{"kind": ["lib"], "name": name.replace("-", "_"), "src_path": str(src / "lib.rs")}]})
        stub = self.tmp / "stub"
        (stub / "bin").mkdir(parents=True)
        (stub / "metadata.json").write_text(json.dumps(
            {"workspace_root": str(ws), "workspace_members": list(crates), "packages": pkgs}))
        for name, body in (("cargo", STUB_CARGO), ("cargo-verus", STUB_CARGO_VERUS), ("verus", STUB_DRIVER),
                           ("rustc", STUB_RUSTC), ("stub-test-binary", STUB_TEST_BINARY), ("timeout", STUB_TIMEOUT),
                           ("verus-lint-impls", STUB_IMPLS)):
            (stub / "bin" / name).write_text(body)
            (stub / "bin" / name).chmod(0o755)
        (stub / "plan").write_text("")
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "base"], check=True)
        for name in ("alpha", "gamma"):
            with open(ws / name / "src" / "lib.rs", "a") as fh:
                fh.write("// edit\n")
        subprocess.run(git + ["commit", "-qam", "head"], check=True)
        self.ws, self.stub, self.git = ws, stub, git

    def bar(self, plan: dict[str, str] | None = None, base: str | None = "HEAD~1",
            module: tuple[str, ...] = (), extra: tuple[str, ...] = (), **env: str):
        (self.stub / "plan").write_text("".join(f"{k} {v}\n" for k, v in (plan or {}).items()))
        e = clean_env(PATH=f"{self.stub / 'bin'}:{os.environ['PATH']}", STUB_DIR=str(self.stub),
                      CARGO_TARGET_DIR=str(self.tmp / "target"), VERUS_RELEASE="stub")
        e.pop("CI_CACHE_DIR", None)  # the pool's per-host cache; a test that wants one sets it
        e.update(env)
        e.pop("CARGO", None)
        e.pop("RAYON_NUM_THREADS", None)
        e.pop("LINT_CONTROLS_JOBS", None)
        e.pop("LINT_CONTROLS_PARTS", None)  # the outer bar's lint-tests setting (bar.sh sizes it from the slot)
        args = list(extra)
        if module:
            args, base = ["--module", *module], None
        args += ["--base", base] if base else []
        # No wall-clock bound: on a loaded slot a timeout of 60 s fails a passing test, such as
        # Bar.test_a_test_failing_only_on_head_fails_the_bar. A runaway loop is bounded in CPU seconds instead, per
        # process (RLIMIT_CPU, inherited by every child), and no child can wait on this process's stdin.
        out = subprocess.run(["bash", str(self.ws / "tools" / "bar.sh"), *args], cwd=self.ws, env=e,
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, preexec_fn=cpu_bound)
        return out.returncode, out.stdout + out.stderr

    def ask(self, *names: str, **coral) -> None:
        """The crates `names` (alpha) ask: their manifests' key in cargo's metadata, and a stub for the `cargo rustc` that
        api_safety.py runs. STUB_LEAK=<crate>: that crate shows a type of another. The build beside Verus takes STUB_WARM_S."""
        names = names or ("alpha",)
        p = self.stub / "metadata.json"
        meta = json.loads(p.read_text())
        src = {}
        for k in meta["packages"]:
            if k["name"] in names:
                k["metadata"]["coral"] = coral or {"check-api-safety": True}
                k["targets"][0].update(name=k["name"].replace("-", "_"), test=True)
                src[k["name"]] = k["targets"][0]["src_path"]
        p.write_text(json.dumps(meta))
        cargo = self.stub / "bin" / "cargo"
        arms = "\n".join(f"      {n}) src={s} ;;" for n, s in src.items())
        cargo.write_text(cargo.read_text().replace('case "$1" in\n  metadata)', f'''if [ "$1" = check ] && [[ " $* " == *" -Zpublic-dependency "* ]]; then  # api_safety.py warm
  echo "$*" >> "$STUB_DIR/warm.args"; sleep "${{STUB_WARM_S:-0}}"; echo built > "$STUB_DIR/warm.end"; [ ! -e "$STUB_DIR/api.args" ] || echo late >> "$STUB_DIR/warm.args"
  exit 0
fi
case "$1" in
  rustc)
    echo "$*" >> "$STUB_DIR/api.args"
    p=$(sed -E 's/.* -p ([^ ]+) .*/\\1/' <<< " $* ")
    case "$p" in
{arms}
    esac
    [ "${{STUB_LEAK:-}}" != "$p" ] || echo '{{"reason":"compiler-message","target":{{"src_path":"'"$src"'"}},"message":{{"level":"warning","code":{{"code":"exported_private_dependencies"}},"message":"type `Tracked` from private dependency","rendered":"type `Tracked` from private dependency"}}}}'
    echo "     Running \\`rustc --crate-name ${{p//-/_}} --extern priv:vstd=x --force-warn exported_private_dependencies\\`" >&2
    exit 0 ;;
  metadata)''', 1))

    def name_targets(self) -> None:
        """The stub's metadata with the target names and test flags cargo's has: without them bar.sh cannot plan."""
        p = self.stub / "metadata.json"
        m = json.loads(p.read_text())
        for k in m["packages"]:
            k["targets"][0].update(name=k["name"].replace("-", "_"), test=True)
        p.write_text(json.dumps(m))

    def list_target(self, crate: str, kind: str, name: str, src: str, **more) -> None:
        """Adds a target to the stub's metadata, as cargo does by itself when its file appears: no manifest changes."""
        p = self.stub / "metadata.json"
        m = json.loads(p.read_text())
        (k,) = [k for k in m["packages"] if k["name"] == crate]
        k["targets"].append({"kind": [kind], "name": name, "test": True, "src_path": str(Path(k["manifest_path"]).parent / src), **more})
        p.write_text(json.dumps(m))

    def let_named_run(self) -> None:
        """The fixture's affected.py names tests of other crates to run too. In the real one a request's own gated files alone stand on that list; what
        bar.sh does with a named test is tested with these, which need no crate features."""
        p = self.ws / "tools" / "affected.py"
        text = p.read_text()
        assert text.count("if item not in gated and item not in claim or (") == 1 or "        if (s is not None and s > line)" in text   # a test may ask for it twice
        p.write_text(text.replace("if item not in gated and item not in claim or (", "if ("))

    def ran_binaries(self) -> list[str]:
        """The test binaries the test lane ran, each as `PKG/TARGET ARGS` (the stub binaries' log), listings left
        out, sorted: the lane runs up to BAR_TEST_PARALLEL binaries at once, so the log's order is whichever started
        first, which means nothing (the bar's own report lists them in cargo's order)."""
        return sorted(ln[len("bin "):].rstrip() for ln in self.args("bins").splitlines() if " --list" not in ln)

    def row(self, out: str, step: str) -> str:
        table = out.split("bar.sh summary (", 1)[1].splitlines()
        return next(line for line in table if line.startswith(f"{step} "))

    LIB = 'pub mod cases {\n    include!(concat!(env!("OUT_DIR"), "/cases.rs"));\n}\n'

    def commit_manifest_change(self):
        with open(self.ws / "gamma" / "Cargo.toml", "a") as fh:
            fh.write('[dependencies]\nalpha = { path = "../alpha" }\n')
        subprocess.run(self.git + ["commit", "-qam", "gamma depends on alpha"], check=True)

    def add_crate(self, name: str, deps: list[str], lib: str = "pub fn f() {}\n", verify: bool = False,
                  meta: dict | None = None, features: dict | None = None, manifest: str = "") -> None:
        """A workspace crate `name` (committed) depending on `deps`, with `meta` as its package metadata."""
        src = self.ws / name / "src"
        src.mkdir(parents=True)
        (self.ws / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n{manifest}')
        (src / "lib.rs").write_text(lib)
        mpath = self.stub / "metadata.json"
        m = json.loads(mpath.read_text())
        m["workspace_members"].append(name)
        m["packages"].append({"id": name, "name": name, "manifest_path": str(self.ws / name / "Cargo.toml"),
                              "dependencies": [{"name": d} for d in deps],
                              "metadata": dict(meta or {}, verus={"verify": verify}), "features": features or {},
                              "targets": [{"kind": ["lib"], "name": name.replace("-", "_"), "src_path": str(src / "lib.rs")}]})
        mpath.write_text(json.dumps(m))
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", f"add {name}"], check=True)

    def commit(self, rel: str, text: str, msg: str = "change") -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as fh:
            fh.write(text)
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", msg], check=True)

    def plant_long_paths(self) -> None:
        """1,000 files, committed. Moved, they have 230 KB of paths, where Linux takes 128 KiB in one argument or variable."""
        (self.ws / "old").mkdir()
        for i in range(1000):
            (self.ws / "old" / f"{i:0100d}.txt").write_text(f"{i}\n")
        self.commit("old/README.md", "data\n")

    def move_long_paths(self) -> None:
        """They move; the next `commit` has it."""
        subprocess.run([*self.git, "mv", str(self.ws / "old"), str(self.ws / "new")], check=True)

    def verus_runs(self) -> list[str]:
        """Each cargo-verus call's arguments, without the flags every focus run has for the rlimit check
        (test_bar_rlimit.py reads those)."""
        return [ln.removesuffix(" -- --smt-option smt.random_seed=0 --output-json --time-expanded")
                for ln in self.args("cargo-verus").splitlines()]

    def args(self, name: str) -> str:
        p = self.stub / f"{name}.args"
        return p.read_text() if p.exists() else ""

    def consumers(self, table: str) -> None:
        self.commit("config/consumers/10-fixture.toml", f"[consumers]\n{table}\n", "consumer table")

    def log(self, name: str) -> tuple[str, ...]:
        runs = sorted((self.tmp / "target" / "bar").iterdir())
        return ("bar", runs[-1].name, name)


class ControlSelectionCase(unittest.TestCase):
    """tools/lint_controls.sh --changed on the real workspace: test_lint.py's plan() attributes each lint-relevant
    path to the control entries it can affect and fails closed to the full list (no cargo: --dry-run only prints)."""

    ROOT = HERE.parent.parent

    FULL = ["coral/tools/test_lint.py -j 6", "coral/tools/test_cap_delta.py", "coral/tools/test_rule_controls.py",
            "coral/tools/test_hygiene.py", "coral/tools/test_replay_sources.py",
            "coral/tools/test_bar.py", "coral/tools/test_feature_check.py", "coral/tools/test_affected.py",
            "coral/tools/test_contract_items.py", "coral/tools/test_pr_size.py", "coral/tools/test_publish_freeze.py",
            "coral/tools/test_rust_items.py",
            "ci/test_suite_ran.py", "ci/test_disk_guard.py",
            "ci/test_fresh_main_check.py", "ci/test_pre_push_fmt.py", "ci/test_hooks_size_freeze.py"]

    def select(self, *paths: str, env: dict[str, str] | None = None, anew: bool = False) -> tuple[list[str], str]:
        """What lint_controls.sh runs for a change of `paths`, and its summary. The plan is asked in this process, or `anew`, by the program."""
        with tempfile.TemporaryDirectory() as d:
            changed, summary = Path(d) / "changed", Path(d) / "summary"
            changed.write_text("".join(p + "\n" for p in paths))
            args = ["--changed", str(changed), "--summary", str(summary)] if paths else []
            env = {**{k: v for k, v in clean_env().items() if k != "CARGO_BUILD_JOBS"}, **(env or {})}  # how many controls run at once goes by the slot's cores
            if paths and not anew:
                env = asked_here(Path(d), "test_lint", ["--plan", str(changed), *control_shards.suites_of_lint_controls()], env)
            out = dry_run(args, self.ROOT, env)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            runs = [ln.split("python3 ", 1)[1] for ln in out.stdout.splitlines() if ln.startswith("== lint-controls: ")]
            return runs, summary.read_text() if paths else ""

    ROOT_MANIFEST = "coral/Cargo.toml"

    def root_base(self, edit, path: str = ROOT_MANIFEST, full_tree: bool = False) -> dict[str, str]:
        """A merge base whose `path` (coral/<file>) is `edit(the live one)`, so the live file reads as the reverse edit:
        a tree object written to a scratch object directory (the repository's own objects as its alternate; nothing is
        written into the checkout), with the git variables that let plan()'s `git show BASE:<path>` read it. The tree
        holds that one file, or with `full_tree` HEAD's whole tree with the file replaced (for a plan() rule that asks
        which directories the base has)."""
        live = (self.ROOT / path).read_text()
        text = edit(live)
        self.assertNotEqual(text, live)
        common = subprocess.run(["git", "-C", str(self.ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        objects = tempfile.mkdtemp(prefix="test_bar.objects.")
        self.addCleanup(shutil.rmtree, objects, True)
        env = {"GIT_OBJECT_DIRECTORY": objects, "GIT_ALTERNATE_OBJECT_DIRECTORIES": f"{common}/objects"}
        git = lambda *a, inp: subprocess.run(["git", "-C", str(self.ROOT), *a], input=inp, capture_output=True,
                                             text=True, check=True, env=clean_env(**env)).stdout.strip()
        blob = git('hash-object', '-w', '--stdin', inp=text)
        if full_tree:  # a scratch index beside the scratch objects: the checkout's own index is never touched
            env["GIT_INDEX_FILE"] = f"{objects}/index"
            git("read-tree", "HEAD", inp=None)
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", inp=None)
            env["CORAL_PLAN_BASE"] = git("write-tree", inp=None)
            del env["GIT_INDEX_FILE"]
            return env
        entry = f"100644 blob {blob}\t{Path(path).name}\n"
        for d in reversed(Path(path).parts[:-1]):  # coral/, then any directory between it and the file
            entry = f"040000 tree {git('mktree', inp=entry)}\t{d}\n"
        env["CORAL_PLAN_BASE"] = git("mktree", inp=entry)
        return env

    @staticmethod
    def tools_dir_readers() -> set[str]:
        """The lint controls that read tools/ by pattern (the tools on the import path, every *.py there, a stub for
        all of them): selected by any edit of a file directly in tools/."""
        return {"Inventory.test_comment_and_blank_lines_not_counted", "Inventory.test_growth_is_measured_not_capped",
                "Inventory.test_total_counts_tests", "LintGateSelection.test_bad_lists_are_tool_errors",
                "LintGateSelection.test_only_runs_the_named_gate_and_names_the_rest",
                "LintGateSelection.test_passing_steps_print_no_verdict",
                "LintGateSelection.test_skip_runs_every_other_gate", "NoRustInPython.test_real_tools_pass",
                # The manual gate's shard and base controls run lint.sh with mutate_shard.py from tools/.
                "LintGateSelection.test_an_edit_of_a_manual_mutant_alone_runs_its_package",
                "LintGateSelection.test_manual_mutants_build_incrementally_and_in_a_kept_directory_when_asked",
                "LintGateSelection.test_manual_shards_run_each_package_once_and_every_failure_counts"}

    def shard_runs(self, k: int, n: int, *extra: str, anew: bool = False) -> subprocess.CompletedProcess:
        """lint_controls.sh's shard k of n. The deal is asked in this process, where each suite is listed once, or `anew`, by the program."""
        with tempfile.TemporaryDirectory() as d:
            env = clean_env()
            if not anew:
                shards = tool_here("control_shards")
                with mock.patch.object(shards, "suite_ids", listed_once):
                    env = asked_here(Path(d), "control_shards", ["--shard", f"{k}/{n}", *shards.suites_of_lint_controls()], env)
            return dry_run(["--shard", f"{k}/{n}", *extra], self.ROOT, env)


listed_once = functools.lru_cache(maxsize=None)(control_shards.suite_ids)


# --- the suite's layout and assembly (tools/test_bar.py runs both before it loads a test) ---------------------------

BAR_TESTS = Path(__file__).resolve().parent
HARNESS = Path(__file__).resolve().name


def control_files(d: Path = BAR_TESTS) -> list[Path]:
    """The suite's files, found by glob: every bar_tests/test_*.py. There is no list of them to edit."""
    return sorted(p.resolve() for p in d.glob("test_*.py"))


def _part_of(c) -> str | None:
    """A class's `PART_OF = "<Class>"` string, read from its source (a part of a split class), else None."""
    import ast
    for st in c.body:
        if (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == "PART_OF" and isinstance(st.value, ast.Constant)):
            return st.value.value
    return None


def file_test_ids(path: Path) -> list[str]:
    """The test ids one suite file defines, read from its source: `<PART_OF>.test_x` for a part of a split class,
    `<Class>.test_x` for a test case class (one with a base). tools/test_lint.py's plan() selects an edited file's
    tests by them."""
    import ast
    out = []
    for c in ast.parse(path.read_text(encoding="utf-8"), str(path)).body:
        if not isinstance(c, ast.ClassDef):
            continue
        owner = _part_of(c) or (c.name if c.bases else None)
        if owner:
            out += [f"{owner}.{n.name}" for n in c.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
    return out


def layout_problems(runner: Path, d: Path = BAR_TESTS) -> list[str]:
    """Why the suite's layout breaks its rules, or []: the runner and this harness define no test (a `test*` method of
    a class with a base); every .py file here is this harness or a test_*.py file; no test file imports another; no
    two files define a class of the same name; a part of a split class (`PART_OF = "<Class>"`, no base) names a base
    `<Class>Case` here, defines no member another part of the same class defines, and uses (as `self.<name>`) no member
    only another part defines (so an edit of one file reaches only its own tests; shared helpers go in the base)."""
    import ast
    errs: list[str] = []
    for p in (runner, d / HARNESS):
        for c in ast.walk(ast.parse(p.read_text(encoding="utf-8"), str(p))):
            if isinstance(c, ast.ClassDef) and c.bases:
                errs += [f"{p.name}:{n.lineno}: defines test `{c.name}.{n.name}`; put it in a file {d.name}/test_<name>.py"
                         for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and n.name.startswith("test")]
    errs += [f"{d.name}/{p.name}: not a test file (test_*.py) or {HARNESS}" for p in sorted(d.glob("*.py"))
             if p.name != HARNESS and not p.name.startswith("test_")]
    harness_tree = ast.parse((d / HARNESS).read_text(encoding="utf-8"))
    bases = {c.name: {m.name if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) else
                      (m.targets[0].id if isinstance(m, ast.Assign) else m.target.id)
                      for m in c.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign))
                      or (isinstance(m, ast.Assign) and isinstance(m.targets[0], ast.Name))}
             for c in harness_tree.body if isinstance(c, ast.ClassDef)}
    local = {p.stem for p in d.glob("*.py")} - {Path(HARNESS).stem}
    owner: dict[str, str] = {}
    members: dict[str, dict[str, str]] = {}  # split class -> member -> defining file
    uses: list[tuple[str, str, int, str, str]] = []  # (split class, file, line, attr, part class)
    for p in control_files(d):
        tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            errs += [f"{d.name}/{p.name}:{n.lineno}: imports test file {m}; move what both use into {HARNESS}"
                     for m in mods if m.split(".")[0] in local]
        for c in tree.body:
            if not isinstance(c, ast.ClassDef):
                continue
            if c.name in owner:
                errs.append(f"{d.name}/{p.name}:{c.lineno}: class {c.name} is also defined in {owner[c.name]}")
            owner.setdefault(c.name, f"{d.name}/{p.name}")
            part = _part_of(c)
            if part is None:
                continue
            if c.bases:
                errs.append(f"{d.name}/{p.name}:{c.lineno}: part {c.name} of {part} has a base; parts are plain classes")
            if f"{part}Case" not in bases:
                errs.append(f"{d.name}/{p.name}:{c.lineno}: part {c.name} of {part}: {HARNESS} has no {part}Case")
            mine = members.setdefault(part, {})
            for m in c.body:
                name = (m.name if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) else
                        m.targets[0].id if isinstance(m, ast.Assign) and isinstance(m.targets[0], ast.Name) else None)
                if name is None or name == "PART_OF":
                    continue
                if name in mine:
                    errs.append(f"{d.name}/{p.name}:{m.lineno}: {part}.{name} is also defined in {mine[name]}")
                mine.setdefault(name, f"{d.name}/{p.name}")
            uses += [(part, f"{d.name}/{p.name}", a.lineno, a.attr, c.name) for a in ast.walk(c)
                     if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id == "self"]
    for part, f, line, attr, _ in uses:
        where = members.get(part, {}).get(attr)
        if where is not None and where != f and attr not in bases.get(f"{part}Case", set()):
            errs.append(f"{f}:{line}: uses {part}.{attr}, which only {where} defines; move it into {part}Case")
    return errs


def assemble(modules) -> dict[str, type]:
    """The suite's test classes from the loaded test modules: each plain test case class, and each split class built
    from its parts (`PART_OF = "<Class>"`) over `<Class>Case`, named `<Class>` so test ids stay `<Class>.test_name`."""
    out: dict[str, type] = {}
    parts: dict[str, list[type]] = {}
    for mod in modules:
        for v in vars(mod).values():
            if not isinstance(v, type) or v.__module__ != mod.__name__:
                continue
            part = v.__dict__.get("PART_OF")
            if part:
                parts.setdefault(part, []).append(v)
            elif issubclass(v, unittest.TestCase):
                out[v.__name__] = v
    for name, ps in sorted(parts.items()):
        base = globals()[f"{name}Case"]
        cls = type(name, (*sorted(ps, key=lambda c: c.__name__), base), {"__doc__": base.__doc__})
        cls.__module__ = "bar_tests"
        out[name] = cls
    return out
