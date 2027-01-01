#!/usr/bin/env python3
"""Which coral crates a change touches, for CI's Verus step (Python 3 standard library; needs `cargo`).

  affected.py --workspace coral --base B [--head H] [--edited] [--output FILE]
  affected.py --workspace coral --all [--output FILE]

Prints `full=`, `packages=` (the crates owning a changed file, plus their reverse dependencies), `verus_packages=`
(those with Verus code: a vstd dependency or a `verus!` macro), `verus_dirs=` (those of them that set `verify = true`,
as `name=dir` pairs, each after the selected crates it depends on), `verus_code=` (those of the `verus_dirs=` crates
whose sources hold a `verus!` block: a verified crate without one may legitimately report 0 verified) and `run=`;
without --edited, `external_verus_dirs=`, as `name=dir` pairs too: the crates of tests/external that set `verify = true` and
stand on what changed (outside_verus). They are another workspace, with a lock file of its own, so no other line has them:
`tools/external_build.sh --verus <the folder below tests/external>` proves one. With
--edited, `verus_test_only=` (the `verus_dirs=` crates, less the readers below, whose changed files are all under their
tests/, benches/ or examples/: tools/bar.sh's verus step leaves them out) and `verus_plain=` (plain_verus_crates: the
crates with `verify = false` that main builds under Verus, where an edited file holds or compiles in an impl of a trait not
std's: tools/bar.sh builds them in its verus step); with --output also appends them to FILE
(GitHub step-output format). With --edited, `packages=` holds only the crates owning a changed file, without their
reverse dependencies, and a workspace-wide or shared build input selects nothing (the pre-merge bar, tools/bar.sh;
the watcher on main checks the dependents). The bar runs only what the change edits (ci/test_premerge_minimal.py), so it
reads none of the outputs below that reach further: extra_tests=, premerge_tests=, premerge_verus=, reader_tests=,
contract_dependents=, shape_dependents=, symbol_verus=, symbol_tests=, feature_targets= and controls_run=.
`manifests=` says whether a Cargo.toml or Cargo.lock changed, and
`package_dirs=` lists the `packages=` crates as `name=dir` pairs. A file a crate compiles in from outside its own directory (include_str!, include_bytes!,
include!) selects that crate too, like one of its own files, and so does a file under a directory the crate declares it
reads at run time (`[package.metadata.coral] reads = ["../dir"]`, relative to the crate: read_dir, fs::read), unless a
config/consumers/ [exec_data] row names the crate for that file (only exec code with no ensures reads it): then the
file selects that crate's tests only (`extra_tests=`), not the crate, its Verus or its dependents. A crate whose
Cargo.toml lists its package in `[package] include` owns only
what it packages plus what a build or test of it can read: a file under it matching no pattern selects nothing unless
it is Rust source, build.rs, compiled in by its sources or named by one of their path literals (unpackaged). Markdown files and the tools' Python tests (test_*.py) select nothing. A change to a workspace-wide input (Cargo.toml,
Cargo.lock, .cargo/, any other tools/ file outside a crate) or to a
shared build input outside the workspace (the toolchain pin, the CI image, the workflows that run Verus) selects every
crate. One exception: a workspace-root Cargo.toml edit that only changes `members` entries, `[workspace.dependencies]`
path entries (a crate move or split) and `[profile.<p>.package.<crate>]` tables selects the crates those lines name,
plus the crates depending on a removed or re-pathed entry (root_manifest_scope); any other root manifest edit stays workspace-wide.
`root_manifest=` says how a workspace-root Cargo.toml edit was read (unchanged, scoped or wide) and `root_scope=` names
the crates a scoped one reaches.
`premerge_tests=` names the `crate=test::path` and `crate/target=test` items of config/consumers/'s [premerge] rows
whose glob a changed path matches (a consumer or reader crate's named test that checks the changed data, cheap enough
to run before a merge), less those of an edited crate (a reader through a declared read is not edited: its item
stays); each stands for `cargo test -p crate --lib -- --exact test`, or `--test target` for the second form
(an integration test, `tests/<target>.rs`), with `--features f1,f2` when the item names them (`crate[f1,f2]=...`).
`premerge_verus=` names the `crate::module` items of config/consumers/'s [premerge_verus] rows whose glob a changed
path matches (one module of a verified crate the change may not edit, whose proof calls into the changed code).
`premerge_verus_absent=`
names the matching items whose module has no source file in this tree (not landed yet): skipped, with a note.
`extra_tests=` names the consumer crates config/consumers/ maps a changed path to (a crate whose tests check data
another crate defines, without depending on it: its [consumers] rows, and its [derived] rows, computed from the tree on
each run as the crates whose code names the row's patterns), less the `packages=` crates: main's test plan runs their
tests, with no Verus and no clippy for them. With --edited it also names the reverse dependencies of the edited crates whose
files read out of their own crate at run time (CARGO_MANIFEST_DIR in one file, a `..` path literal in any) under a
path holding or inside an edited crate's directory, or under a path its literals do not place (`.parent()`, a
literal relative to another base; reader_dependents): their tests can check the edited crates' sources. A tree that predates config/consumers/ reads its one old file (EARLIER_CONSUMERS), else
origin/main's table (then nothing is derived or checked: main's table describes main's tree); a tree with both is
refused. A name there that is not a workspace crate fails closed (exit 1), and so does each finding of table_errors (a
glob matching no tracked file, a build input reading a .md, .py or .sh file).
With --edited, `contract_dependents=` (as `name=dir` pairs, dependencies first) names the verified crates outside the
selection, and those of `readers=`, that depend on an edited verified crate and whose library sources name an item whose verification contract
the diff changes (tools/contract_items.py: a signature, a requires/ensures clause, a visible spec fn body, a type, a
type invariant; not an exec or proof fn body), `contract_items=` those items, comma-separated, as `crate:name` (`crate:*`: a change the
reader cannot judge, which keeps every verified dependent) and `contract_code=` the dependents with a `verus!` block: a
caller broken by a new requires is one of them.
With --edited, `leaf_crates=` names the edited crates no workspace crate depends on (tools/main_drift.py --leaf), and
`shape_reach=` the selected crates that can name each shape_items= crate's items (shape_reach; main_drift.py --reach).
With --edited, `reader_tests=` names the crates that read a changed file at run time without owning one (the readers=
crates, the parked crates whose declared `reads` or includes cover it, the [exec_data] crates of it) whose whole test
suite ci/main_test_costs.tsv records at most READER_SUITE_S (10 s), or not at all (reader_suites), and whose sources
name the changed file or its directory as a path segment (names_changed_kind); their [premerge]
items are dropped (the whole suite covers them). `premerge_tests=` also
holds, as [premerge] items, every `#[test]` of a source file naming a changed file in a string literal, in the crates
whose whole suite does not run (named_file_tests).
With --edited, `lane_tests=` names, as [premerge] items, the tests that tools/bar.sh's test lane runs beside the edited crates' own (lane_items): those of each
edited test file that needs a feature to hold any (gated_file_tests), the [claim] items of an edited data file, the tests of a list of sources that declares an edited file (declared_source_tests), and the quick tests of other crates that read a folder of this one (folder_reader_tests), up to GATED_LINE_S. `lane_tests_left=` (`item:Ns`, `item:features`) names those of other
crates, which coral-main-tests runs after the merge: the ci/golden_tests.tsv rows and the config/consumers [premerge] items that a changed path reaches, and
the tests that read a changed file. Computed under --lanes too.
With --edited, `feature_targets=` names, as `crate/kind/target/feat1,feat2`, the targets with `required-features` of
the crates depending (directly or through others, any dependency kind) on a crate whose pub item shape the diff changes
(shape_items=), and of that crate itself, whose own files name a changed item, or all of them for a `crate:*` item
(feature_targets).
With --edited, `shape_dependents=` names the workspace crates that depend directly (a library dependency) on an
edited crate, verified or not, and whose library sources name a pub item whose shape the diff changes (a struct's
fields, an enum's variants, a fn's signature; contract_items.py's caller-visible items, shape_dependents), and
`shape_items=` those items as `crate:name`: a literal or call that the change breaks in an unedited crate is in one of
them.
With --edited, `symbol_verus=` names, as `crate::a::b`, the library modules (files holding verus! code) of verified
reverse dependencies of the edited crates whose source names a contract_items= item (an added variant: a match on the
enum), and `symbol_tests=` the `#[test]` functions, as [premerge] items, of the files of any reverse dependency that
name a changed pub const or static or match on an enum that gains variants, or that match on an enum without naming a
variant an edited crate's library starts to build (`Enum::Variant`), less heavy tests and the crates whose whole suite
runs; both capped (SYMBOL_MAX_*), the rest in `symbol_left=` (symbol_dependents). symbol_tests= items are also in
premerge_tests=.
A deletion of a pub free spec fn or broadcast lemma narrows visibility (every verified dependent kept) unless no
source of the tree can still resolve to it (removal_bound): then only the crates whose changed files named it at the
base are kept.
`mutants_config=` says how an edit of .verus-mutants.toml was read (unchanged; entries: only per-control entries were
added, changed or removed, named as `expect:<id>` or `manual:<id>` by `mutants_entries=` and `mutants_removed=`; wide: a shared setting changed or a side
does not parse; mutants_config_change). An added, changed or deleted control file config/planted-faults/<id>.toml is read the
same way, as if its entries were entries of .verus-mutants.toml (mutants_files_change); one that does not parse names
its crate in `mutants_crates=` (every control of that crate), or makes the edit wide when its name names no crate.
With --edited, `controls_sites=` names the planted controls whose expected site's file the diff changes (any crate),
plus those whose control file cannot be read (fail closed), and `controls_reach=` the other controls of the edited
crates and the contract dependents (select_controls). `controls_run=` is the part of them that fits
--controls-budget estimated seconds after the `mutants_entries=` controls (always run), sites first and cheapest
first (plan_controls, costs from --controls-secs and --controls-costs; a crate the bar's verus step verifies pays no
baseline); `controls_left=` names the rest with their
estimates (`id:Ns`), `controls_est=` the seconds taken.
`controls_modules=` maps each of them that plants into a module-scoped crate to the top-level modules of its expected
sites (`id=m[,m..]`, `id=` when unmapped; control_modules): the controls step's module-scoped baseline.

  affected.py --workspace coral --base B --doc-dependents --doc-seed CRATE.. [--doc-wide-seed CRATE..]
prints only `doc_packages=`: the seeds (crates whose sources the diff edits) and the reverse dependencies rustdoc must
document again, those whose doc links spell a name the seeds' diffs add, remove or change (doc_dependents), and every
reverse dependency of a wide seed; the reason for each kept dependent goes to stderr.
A seed that is not a workspace crate fails (exit 1).

  affected.py --workspace coral --base B --doc-edited --doc-seed CRATE..
prints only `doc_packages=`: those of the seeds in which the edit can break a doc link of the crate itself (doc_edited), which tools/bar.sh asks rustdoc of.

  affected.py --workspace coral --base B [--head H] --compile-dependents
--compile-dependents adds `compile_full=` and `compile_dependents=`: the reverse dependencies of the crates owning or
including a changed file, less those crates (every crate when a build-wide input changed; `compile_full_by=` then
names the changed path that made it so); ci/fresh_main_check.py reads them. It uses the build scope (build_inert): a workflow or a tools/ .py or .sh
script outside every crate selects nothing there, since no build reads one.

Parked crates (coral/parked.list, tools/parked.py: features kept in the tree but out of per-change CI) are left out
of every selection above, the `--all` universe included, unless the diff edits one of their own files: then that
crate is kept (its own checks run) but its reverse dependencies are not added for it. One exception:
`compile_dependents=` reads every crate, parked ones included, since coral-main-tests compiles them all (CORAL_PARKED=1):
a parked crate that a change breaks the build of is compiled before merge, its tests still parked (it can read a renamed
field through a dev-dependency). CORAL_PARKED=1
keeps every crate (a run that checks the parked crates). The completeness check below still covers them.

Fails closed (exit 1, after writing the outputs) when a crate with Verus code lacks `[package.metadata.verus]
verify = true`: `cargo verus build` only compiles such a crate, so its proofs would pass CI unchecked. The only
exceptions are the crates of tools/unverified_crates.tsv, each with its reason.
"""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import functools
import importlib.util
import json
import math
import os
import posixpath
import re
import subprocess
import sys
from collections.abc import Callable, Collection
from pathlib import Path

# Workspace-relative inputs every crate depends on (a file here outside any crate selects every crate). One list, kept
# where the source rule declared-reads also needs it: a crate reading one of them needs no `reads` entry.
DECLARED_READS = Path(__file__).resolve().parent.parent / "config/lint-rules" / "declared-reads.toml"


def _parse_workspace_inputs(text: str) -> list[str]:
    lines = re.findall(r'^workspace_inputs\s*=\s*\[([^\]]*)\]\s*$', text, re.M)
    items = re.findall(r'"([^"]*)"', lines[0]) if len(lines) == 1 else []
    if len(lines) != 1 or not items or re.sub(r'"[^"]*"|[\s,]', "", lines[0]):
        raise SystemExit("affected: config/lint-rules/declared-reads.toml needs exactly one one-line workspace_inputs list")
    return items


def _main_copy(path: Path) -> str | None:
    """origin/main's declared-reads.toml, for a tree that predates the file: the build pools run main's affected.py on
    pull requests based on an older main. The list is the same one source; only its copy comes from main."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             cwd=path.parent.parent, check=True).stdout.strip()
        rel = path.resolve().relative_to(Path(top).resolve()).as_posix()
        out = subprocess.run(["git", "show", f"origin/main:{rel}"], capture_output=True, text=True, cwd=top)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _workspace_inputs(path: Path = DECLARED_READS, from_main=_main_copy) -> list[str] | None:
    """declared-reads.toml's one-line `workspace_inputs = [...]` list, read without tomllib (CI's path filter runs this
    module on the runner host's Python 3.10, which has no tomllib). A tree that predates the file uses origin/main's
    copy; None only when neither exists. Fails closed unless exactly one such line holds only double-quoted strings."""
    if path.is_file():
        return _parse_workspace_inputs(path.read_text())
    text = from_main(path)
    if text is None:
        return None
    global DECLARED_READS_FROM_MAIN
    DECLARED_READS_FROM_MAIN = True
    return _parse_workspace_inputs(text)


DECLARED_READS_FROM_MAIN = False
_WORKSPACE_INPUTS = _workspace_inputs()
# Without the list (no file in the tree and no origin/main copy), selection cannot tell a workspace-wide input from any
# other file, so it fails closed: every change selects every crate (slower, never wrong). main() says so on stderr.
DECLARED_READS_MISSING = _WORKSPACE_INPUTS is None
WORKSPACE_WIDE: list[str] = _WORKSPACE_INPUTS or []
# Repository-relative inputs outside the workspace that every Verus result depends on: the pinned toolchain, the CI
# image (its Dockerfile pins the Verus release) and the workflows that run Verus and the planted controls.
REPO_WIDE = ["rust-toolchain.toml", "ci/verus-oracle", "ci/image.sh", "ci/in-image.sh",
             ".github/workflows/coral-next.yml", ".github/workflows/coral-mutants.yml"]
# Crates that depend on vstd but are plain Rust (no `verus!` block), allowed to skip verification, each with its reason: the
# rows of tools/unverified_crates.tsv. Data, not code.
UNVERIFIED_FILE = Path(__file__).resolve().parent / "unverified_crates.tsv"


def _unverified(path: Path = UNVERIFIED_FILE, from_main=_main_copy) -> dict[str, str]:
    """unverified_crates.tsv's crate -> reason. A tree that predates the file uses origin/main's copy, as
    _workspace_inputs does; with neither, no crate is exempt (verify_errors then names each). A malformed row stops."""
    text = path.read_text() if path.is_file() else from_main(path) or ""
    out: dict[str, str] = {}
    for n, ln in enumerate(text.splitlines(), 1):
        if not ln.strip() or ln.startswith("#"):
            continue
        name, tab, reason = ln.partition("\t")
        if not (tab and re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) and reason.strip()) or name in out:
            raise SystemExit(f"affected: tools/unverified_crates.tsv:{n}: needs `crate<tab>reason`, each crate once: {ln!r}")
        out[name] = reason.strip()
    return out


UNVERIFIED: dict[str, str] = _unverified()
VERUS_MACRO = re.compile(r"\bverus\s*!")
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# Raw string literals (r"..", r#".."#, ...): a code template such as `cargo coral new`'s holds `verus!` as text, not code.
RAW_STR = re.compile(r'\br(#*)"(?:.|\n)*?"\1')
# An item a build may leave out: `#[cfg(PRED)]` (outer, on the next item) or `#![cfg(PRED)]` (inner, the whole file),
# PRED over `feature = "F"`, `test`, `any(..)`, `all(..)` and `not(..)` (cfg_value). Any other predicate (target_os,
# verus_keep_ghost, ...) is unknown, and an item is left out only when its cfg is false whatever the unknowns are (fail
# closed: otherwise the module is selected and Verus judges it).
CFG_START = re.compile(r'#(!?)\s*\[\s*cfg\s*\(')
CFG_TOKEN = re.compile(r'\s*(?:([A-Za-z_][A-Za-z0-9_]*)|("(?:\\.|[^"\\])*")|([(),=]))')


def cfg_value(pred: str, enabled: set[str], test: bool | None) -> bool | None:
    """The value of cfg predicate `pred` in a build with the features `enabled` and `test` (None: either): True, False,
    or None when it depends on a predicate not read here (or does not parse)."""
    toks: list[tuple[str, str]] = []
    i = 0
    while i < len(pred):
        m = CFG_TOKEN.match(pred, i)
        if not m or m.end() == i:
            if pred[i:].strip() == "":
                break
            return None
        i = m.end()
        toks.append(("id", m.group(1)) if m.group(1) else ("str", m.group(2)[1:-1]) if m.group(2) else ("p", m.group(3)))
    pos = 0

    def expr() -> bool | None:
        nonlocal pos
        if pos >= len(toks) or toks[pos][0] != "id":
            raise ValueError(pred)
        name = toks[pos][1]; pos += 1
        if pos < len(toks) and toks[pos] == ("p", "="):
            if pos + 1 >= len(toks) or toks[pos + 1][0] != "str":
                raise ValueError(pred)
            val = toks[pos + 1][1]; pos += 2
            return (val in enabled) if name == "feature" else None
        if pos < len(toks) and toks[pos] == ("p", "(") and name in ("any", "all", "not"):
            pos += 1
            vals = []
            while pos < len(toks) and toks[pos] != ("p", ")"):
                vals.append(expr())
                if pos < len(toks) and toks[pos] == ("p", ","):
                    pos += 1
            if pos >= len(toks):
                raise ValueError(pred)
            pos += 1
            if name == "not":
                return None if len(vals) != 1 or vals[0] is None else not vals[0]
            if name == "any":
                return True if True in vals else (False if all(v is False for v in vals) else None)
            return False if False in vals else (True if all(v is True for v in vals) else None)
        return test if name == "test" else None

    try:
        v = expr()
    except ValueError:
        return None
    return v if pos == len(toks) else None


def cfg_attrs(text: str):
    """Each `#[cfg(..)]` / `#![cfg(..)]` in `text` (comments and raw strings already blanked): (start, end, inner,
    predicate), the predicate's parentheses matched."""
    for m in CFG_START.finditer(text):
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
        if depth:
            continue
        close = re.match(r"\s*\]", text[j:])
        if close:
            yield m.start(), j + close.end(), bool(m.group(1)), text[m.end():j - 1]
STR_LIT = re.compile(r'"(?:\\.|[^"\\])*"')
OUTER_ATTR = re.compile(r'\s*#\s*\[[^\]]*\]')
GATED_MOD = re.compile(r'\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;')


def default_features(cargo_toml: Path) -> set[str]:
    """The features a plain build of the crate enables: `default` and what it enables, transitively (`dep:x` and
    `x/feat` entries name dependencies, not this crate's features). An unreadable manifest enables none. Read without
    tomllib (this module runs on Python 3.10 too, see _parse_workspace_inputs): the [features] table's `name = [..]`
    lines."""
    try:
        text = cargo_toml.read_text(encoding="utf-8")
    except OSError:
        return set()
    return default_features_text(text)


TEST_SUPPORT = "test-support"


def declared_features(cargo_toml: Path) -> set[str]:
    """Every feature the manifest's [features] table names (an unreadable manifest: none)."""
    try:
        text = cargo_toml.read_text(encoding="utf-8")
    except OSError:
        return set()
    text = re.sub(r'(?m)^\s*#[^\n]*$|\s#[^"\n]*$', "", text)
    sec = re.search(r"(?ms)^\[features\][^\n]*\n(.*?)(?=^\[|\Z)", text)
    return {k.strip('"') for k in re.findall(r'(?m)^\s*("[^"]+"|[A-Za-z0-9_.-]+)\s*=', sec.group(1) if sec else "")}


def default_features_text(text: str) -> set[str]:
    """default_features of a manifest's text."""
    text = re.sub(r'(?m)^\s*#[^\n]*$|\s#[^"\n]*$', "", text)
    sec = re.search(r"(?ms)^\[features\][^\n]*\n(.*?)(?=^\[|\Z)", text)
    feats = {k.strip('"'): re.findall(r'"([^"]+)"', body)
             for k, body in re.findall(r'(?ms)^\s*("[^"]+"|[A-Za-z0-9_.-]+)\s*=\s*\[(.*?)\]', sec.group(1) if sec else "")}
    on, todo = set(), ["default"]
    while todo:
        f = todo.pop()
        if f in on or f not in feats:
            continue
        on.add(f)
        todo += [x for x in feats[f] if isinstance(x, str) and not x.startswith("dep:") and "/" not in x]
    return on - {"default"}


def _blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


def ungated(text: str, enabled: set[str], test: bool | None = None) -> tuple[str, set[str]]:
    """`text` without comments, raw strings and every item under a `#[cfg(PRED)]` that is false in a build with the
    features `enabled` and `test` (None: either; cfg_value) (all of it for such an inner `#![cfg(...)]`), and the names
    of the `mod x;` items so gated (their files are gated too). String literals are blanked for the brace matching, so
    the result is for searching code, not reading it."""
    code = STR_LIT.sub(_blank, RAW_STR.sub(_blank, COMMENT.sub(_blank, text)))
    attrs = list(cfg_attrs(COMMENT.sub(_blank, RAW_STR.sub(_blank, text))))
    out, gated_mods = list(code), set()
    for start, aend, inner, pred in attrs:
        if cfg_value(pred, enabled, test) is not False:
            continue
        if inner:  # inner: the whole file
            return "", gated_mods
        i = aend
        while (a := OUTER_ATTR.match(code, i)):
            i = a.end()
        if (g := GATED_MOD.match(code, i)):
            gated_mods.add(g.group(1))
            end = g.end()
        else:
            semi, brace = code.find(";", i), code.find("{", i)
            if brace < 0 or 0 <= semi < brace:
                end = semi + 1 if semi >= 0 else len(code)
            else:
                depth, end = 0, len(code)
                for j in range(brace, len(code)):
                    depth += {"{": 1, "}": -1}.get(code[j], 0)
                    if depth == 0:
                        end = j + 1
                        break
        out[start:end] = [" "] * (end - start)
    return "".join(out), gated_mods


def verus_code_ungated(files: list[Path], enabled: set[str]) -> bool:
    """Whether any of a module's files holds verus! code a build with `enabled` compiles: code under a disabled
    feature's cfg, and the files of a `mod x;` so gated (x.rs and x/ beside the declaring file's module directory),
    do not count."""
    texts = {f: f.read_text(encoding="utf-8", errors="replace") for f in files}
    seen, gated_dirs = {}, []
    for f, t in texts.items():
        code, mods = ungated(t, enabled)
        seen[f] = code
        base = f.parent if f.name in ("mod.rs", "lib.rs") else f.with_suffix("")
        gated_dirs += [base / x for x in mods]
    def gated(f: Path) -> bool:
        return any(f == g.with_suffix(".rs") or g in f.parents for g in gated_dirs)
    return any(VERUS_MACRO.search(code) for f, code in seen.items() if not gated(f))


# A file compiled into a crate from outside its directory: `include_str!("../x")`, `include_bytes!`, `include!`, and
# the `concat!(env!("CARGO_MANIFEST_DIR"), "/x")` form (relative to the crate, not the including file).
INCLUDE = re.compile(r'\binclude(?:_str|_bytes)?\s*!\s*\(\s*(concat\s*!\s*\(\s*env\s*!\s*\(\s*"CARGO_MANIFEST_DIR"\s*\)'
                     r'\s*,\s*)?"([^"]+)"')




def crates(ws: Path, metadata: Path | None = None) -> list[dict]:
    """Workspace members: name, directory relative to the workspace root, absolute directory, dependency names.
    `metadata`: a file holding `cargo metadata --no-deps --format-version 1` of this workspace (tools/bar.sh writes
    one a run, so a bar runs cargo metadata once); unreadable, cargo metadata runs here."""
    meta = None
    if metadata is not None:
        try:
            meta = json.loads(metadata.read_text())
        except (OSError, ValueError):
            meta = None
    if meta is None:
        out = subprocess.run(["cargo", "metadata", "--manifest-path", str(ws / "Cargo.toml"), "--no-deps",
                              "--format-version", "1", "--offline"], capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"affected: cargo metadata failed:\n{out.stderr}")
        meta = json.loads(out.stdout)
    root = Path(meta["workspace_root"]).resolve()
    members = set(meta["workspace_members"])
    res = []
    for p in meta["packages"]:
        if p["id"] in members:
            d = Path(p["manifest_path"]).resolve().parent
            verify = ((p.get("metadata") or {}).get("verus") or {}).get("verify")
            rel = d.relative_to(root).as_posix()
            coral_meta = (p.get("metadata") or {}).get("coral") or {}
            reads = coral_meta.get("reads") or []
            scope = coral_meta.get("verify_scope", "crate")
            if scope not in ("crate", "modules"):  # a typo would silently verify the whole crate or nothing
                raise SystemExit(f"affected: {p['name']} declares verify_scope {scope!r}, not \"crate\" or \"modules\"")
            for r in reads:  # a stale declaration would silently select nothing
                if not (d / r).is_dir():
                    raise SystemExit(f"affected: {p['name']} declares reads {r!r}, which is not a directory")
            libs = [t for t in p.get("targets") or () if {"lib", "proc-macro", "rlib"} & set(t.get("kind") or ())]
            lib_root = Path(libs[0]["src_path"]).resolve() if libs else d / "src" / "lib.rs"
            lib_rel = lib_root.relative_to(d).as_posix() if lib_root.is_relative_to(d) else "src/lib.rs"
            # targets cargo builds only with named features on (`required-features`): `cargo test -p` and clippy's
            # default run skip them (feature_targets)
            ftargets = [{"kind": k, "name": t["name"], "features": list(t["required-features"]),
                         "src": Path(t["src_path"]).resolve()}
                        for t in p.get("targets") or () if t.get("required-features")
                        for k in (t.get("kind") or ())[:1] if k in ("test", "bin", "example", "bench")]
            res.append({"name": p["name"], "rel": rel, "dir": d, "lib_root": lib_rel,
                        "deps": [x["name"] for x in p["dependencies"]], "verify": verify is True,
                        "lib_deps": [x["name"] for x in p["dependencies"] if x.get("kind") in (None, "build")],
                        "reads": [posixpath.normpath(posixpath.join(rel, r)) for r in reads],
                        "verify_scope": scope, "include": manifest_include(d / "Cargo.toml"),
                        "feature_targets": ftargets})
    return res


def rust_files(d: Path):
    """The crate's own .rs files: skips target/, any nested directory with its own Cargo.toml, and a linked one, whose files are the crate's it leads to."""
    for f in sorted(d.iterdir()):
        if f.is_dir():
            if f.name != "target" and not f.name.startswith(".") and not f.is_symlink() and not (f / "Cargo.toml").exists():
                yield from rust_files(f)
        elif f.suffix == ".rs":
            yield f


def has_verus_macro(c: dict) -> bool:
    return any(VERUS_MACRO.search(COMMENT.sub("", RAW_STR.sub("", f.read_text(encoding="utf-8", errors="replace"))))
               for f in rust_files(c["dir"]))


def has_verus(c: dict) -> bool:
    return any(d in ("vstd", "builtin", "verus_builtin") for d in c["deps"]) or has_verus_macro(c)


_INCLUDED: dict[str, set[str]] = {}  # crate directory -> included_files (one scan per run: select() may run twice)


def included_files(c: dict) -> set[str]:
    """Workspace-relative paths of the files outside the crate's own directory that its sources include at compile
    time (INCLUDE): a change to one must rebuild and retest this crate, which no Cargo dependency edge records."""
    key = str(c["dir"])
    if key not in _INCLUDED:
        _INCLUDED[key] = _scan_included(c)
    return _INCLUDED[key]


def _scan_included(c: dict) -> set[str]:
    out: set[str] = set()
    for f in rust_files(c["dir"]):
        here = f.parent.relative_to(c["dir"]).as_posix()
        for m in INCLUDE.finditer(COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace"))):
            sub = m.group(2).lstrip("/") if m.group(1) else posixpath.join(here, m.group(2))
            rel = posixpath.normpath(posixpath.join(c["rel"], sub))
            if not rel.startswith("../") and not rel.startswith(c["rel"] + "/"):
                out.add(rel)
    return out



# Package scope: a crate whose Cargo.toml lists its package in `[package] include` (cargo's
# gitignore-style patterns) owns only what it packages plus what a build or test of it can read. A file under its
# directory that matches no pattern selects nothing (a crate may sit over large data trees that other
# crates read), unless unpackaged_reads() says a build or test may read it.
_PKG_TABLE = re.compile(r"(?ms)^\[package\][ \t]*(?:#[^\n]*)?\n(.*?)(?=^\[|\Z)")
_PKG_INCLUDE = re.compile(r"(?ms)^include\s*=\s*\[(.*?)\]")


def manifest_include(manifest: Path) -> list[str] | None:
    """The `[package] include` patterns of a Cargo.toml, read without tomllib (the runner host's Python 3.10 has none);
    None when it has none, or when the list holds anything but plain strings, a `!` pattern, or cannot be read: then
    every file under the crate selects it (fail closed)."""
    try:
        text = manifest.read_text(encoding="utf-8")
    except OSError:
        return None
    pkg = _PKG_TABLE.search(text)
    m = _PKG_INCLUDE.search(pkg.group(1)) if pkg else None
    if m is None:
        return None
    body = re.sub(r"#[^\n]*", "", m.group(1))
    pats = re.findall(r'"([^"\\]*)"', body)
    if re.sub(r'"[^"\\]*"', "", body).replace(",", "").strip() or any(not x or x.startswith("!") for x in pats):
        return None
    return pats


def _include_re(pat: str) -> re.Pattern | None:
    """A gitignore-style include pattern as a regex over crate-relative file paths: it matches the path or one of its
    directories (a directory pattern packages everything under it). A trailing `/` (directories only) is dropped, so
    the regex may match more files, never fewer. None for a form it cannot read (an unclosed `[`)."""
    anchored = pat.startswith("/") or "/" in pat.rstrip("/")
    p, out, i = pat.strip("/"), "", 0
    while i < len(p):
        if p.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif p.startswith("**", i):
            out, i = out + ".*", i + 2
        elif p[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif p[i] == "?":
            out, i = out + "[^/]", i + 1
        elif p[i] == "[":
            j = p.find("]", i + 1)
            if j < 0:
                return None
            cls = p[i + 1:j]
            out, i = out + "[" + ("^" + cls[1:] if cls.startswith("!") else cls) + "]", j + 1
        else:
            out, i = out + re.escape(p[i]), i + 1
    return re.compile(("" if anchored else "(?:.*/)?") + out + "(?:/.*)?")


def packaged(include: list[str], sub: str) -> bool:
    """Whether crate-relative path `sub` is in the package `include` lists (Cargo.toml always is); an unreadable
    pattern counts as matching everything (fail closed)."""
    if sub == "Cargo.toml":
        return True
    for pat in include:
        r = _include_re(pat)
        if r is None or r.fullmatch(sub):
            return True
    return False


_OWN_READS: dict[str, tuple[set[str], list[tuple[str, ...]]]] = {}  # crate directory -> (own includes, literal paths)


def _own_reads(c: dict) -> tuple[set[str], list[tuple[str, ...]]]:
    """(the crate-relative files its sources include from inside its own directory, the components of every string
    literal of its sources outside include*! read as a path: each run of components between run-time placeholders or
    globs, its empty, `.` and `..` components dropped)."""
    key = str(c["dir"])
    if key not in _OWN_READS:
        inc: set[str] = set()
        lits: set[tuple[str, ...]] = set()
        for f in rust_files(c["dir"]):
            here = f.parent.relative_to(c["dir"]).as_posix()
            text = COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace"))
            for m in INCLUDE.finditer(text):
                sub = posixpath.normpath(m.group(2).lstrip("/") if m.group(1) else posixpath.join(here, m.group(2)))
                if not sub.startswith(".."):
                    inc.add(sub)
            for lit in string_literals(INCLUDE.sub("", text)):
                parts: list[str] = []
                for x in lit.split("/") + ["{"]:
                    if any(ch in x for ch in "{*?[\n"):  # a run-time placeholder or a glob ends a run
                        if parts:
                            lits.add(tuple(parts))
                        parts = []
                    elif x not in ("", ".", ".."):
                        parts.append(x)
        _OWN_READS[key] = (inc, sorted(lits))
    return _OWN_READS[key]


def unpackaged(c: dict, sub: str) -> bool:
    """Whether crate-relative path `sub` under package-scoped crate `c` (manifest_include) changes nothing a build or a
    test of c reads, so it selects nothing: it matches no `include` pattern, is not Rust source (a test, bench, example
    or `#[path]` module compiles without being packaged), is not build.rs, is not compiled in from c's own sources
    (include_str!, include_bytes!, include!), and no string literal of c's sources names it (a path whose components
    run, in order, inside the file's workspace-relative path: a test reading `kernels/h100/x` at run time, from
    CARGO_MANIFEST_DIR or the test's working directory, names it). A crate without `include` packages every file."""
    inc = c.get("include")
    if inc is None or packaged(inc, sub) or sub.endswith(".rs") or not c.get("dir"):
        return False
    own, lits = _own_reads(c)
    if sub in own:
        return False
    comps = tuple(f"{c['rel']}/{sub}".split("/"))
    return not any(comps[i:i + len(lit)] == lit for lit in lits for i in range(len(comps) - len(lit) + 1))


def verify_errors(cs: list[dict], allow: dict[str, str] = UNVERIFIED) -> list[str]:
    """Every crate with Verus code verifies (`[package.metadata.verus] verify = true`) or is in `allow`."""
    errs = []
    names = {c["name"] for c in cs}
    for c in cs:
        allowed = c["name"] in allow
        if c["verify"]:
            if allowed:
                errs.append(f"{c['name']} ({c['rel']}) sets verify = true: drop its stale UNVERIFIED entry")
            continue
        if not has_verus(c):
            if allowed:
                errs.append(f"{c['name']} ({c['rel']}) has no Verus code: drop its stale UNVERIFIED entry")
            continue
        if not allowed:
            errs.append(f"{c['name']} ({c['rel']}) has Verus code (a vstd dependency or a verus! block) but no "
                        "`[package.metadata.verus] verify = true`, so cargo verus would compile it without checking "
                        "a proof; set it, or add the crate to tools/unverified_crates.tsv with its reason")
        elif has_verus_macro(c):
            errs.append(f"{c['name']} ({c['rel']}) is UNVERIFIED as plain Rust but has a verus! block: set "
                        "`[package.metadata.verus] verify = true`")
    errs += [f"UNVERIFIED lists {n}, which is not a workspace crate" for n in sorted(set(allow) - names)]
    return errs


def changed_files(base: str, head: str, deleted: bool = False) -> list[str]:
    """Paths changed between `base` and `head`; with `deleted`, only the paths `head` deletes. A moved file counts at
    both paths (`--no-renames`): git otherwise lists a rename under its new path only, and the crate it left (whose
    proofs and callers changed) would not be selected."""
    flt = ["--no-renames", "--diff-filter=D"] if deleted else ["--no-renames"]
    out = subprocess.run(["git", "diff", "--name-only", *flt, f"{base}...{head}"], capture_output=True, text=True)
    if out.returncode != 0:  # shallow clone without a merge base: plain two-point diff
        out = subprocess.run(["git", "diff", "--name-only", *flt, base, head], capture_output=True, text=True,
                             check=True)
    return [line for line in out.stdout.splitlines() if line]


# The tool data the tool suites read that names Rust code by path, module path or mutant name (repo-relative
# pathspecs): a diff that deletes the code those names point at leaves the data stale, and the suites reading it fail on
# main though the deleting diff edited no tool file (data entries naming deleted mutants, a selection that
# test_affected expects). removed_data finds the files here naming what a diff removes.
TOOL_DATA = ("coral/config/consumers", "ci/golden_tests.tsv", "coral/tools/lint_tests/known_red.toml",
             "coral/tools/test_affected.py")
# The tool suites' own files: searched for the names of removed Rust tests only (a deleted file's stem may be any word a
# fixture uses). A test that becomes a helper is one: test_affected.py asks for some by name.
TOOL_TESTS = ("coral/tools/test_*.py", "coral/tools/*_tests/*.py", "ci/test_*.py")
_REMOVED_TEST = "test function"
# `#[test]` and the function it marks, in `git grep -A` output, whose groups `--` separates; a macro's `fn $f` has no name.
_GREP_TEST = re.compile(r"#\[test\](?:(?!#\[test\]|^--$).)*?\bfn\s+(\w+|\$)", re.S | re.M)
# Bare names too common to identify removed code by (a file stem or a `mod` name; a module path or a path is used).
_GENERIC_NAMES = frozenset({"tests", "test", "mod", "lib", "main", "build", "common", "types", "utils", "util", "spec",
                            "proofs", "lemmas", "helpers", "fixtures"})
_MUT_NAME = re.compile(r"\bmut-[a-z0-9][a-z0-9-]*[a-z0-9]")
_REMOVED_MOD = re.compile(r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*[;{]")


def _rs_module_path(cs: list[dict], ws_rel: str, path: str) -> str | None:
    """The module path of repo-relative Rust file `path` from its crate's src/ layout (`src/a/b.rs`, `src/a/b/mod.rs`:
    `a::b`; the crate root: ""), or None when it is under no crate's src/."""
    for c in cs:
        pre = f"{ws_rel}/{c['rel']}/src/"
        if path.startswith(pre) and path.endswith(".rs"):
            parts = path[len(pre):-3].split("/")
            if parts[-1] in ("mod", "lib", "main"):
                parts = parts[:-1]
            return "::".join(parts)
    return None


def _test_names(rev: str) -> set[str]:
    """The names of the `#[test]` functions in `rev`'s Rust files that read as a phrase (two `_` or more: a name such as
    `words` is any tool's word). One git grep over the tree (0.2 s), so a moved test is still there."""
    p = subprocess.run(["git", "grep", "-h", "-A6", "-F", "#[test]", rev, "--", ":/*.rs"], capture_output=True, text=True,
                       errors="replace")
    return {n for n in _GREP_TEST.findall(p.stdout) if n.count("_") >= 2}


def removed_names(base: str, head: str, ws_rel: str, cs: list[dict]) -> dict[str, str]:
    """name -> what it names, for the Rust code the diff removes and the head no longer has: each deleted .rs file
    (its repo path, crate-relative path, module path, and its stem when not generic), each `mod NAME` declaration a
    removed line holds that the head's file no longer declares (its module path), each [features] key a changed
    Cargo.toml loses, each `mut-*` name (a planted control's or a mutant's) a removed line holds that no .rs
    file or manifest at the head still spells, and each `#[test]` function no file at the head has (_test_names)."""
    out: dict[str, str] = {}
    for path in changed_files(base, head, deleted=True):
        if not path.endswith(".rs"):
            continue
        why = f"deleted {path}"
        out[path] = why
        if path.startswith(ws_rel + "/"):
            out[path[len(ws_rel) + 1:]] = why
        mp = _rs_module_path(cs, ws_rel, path)
        if mp and "::" in mp:
            out[mp] = why
        stem = Path(path).stem
        if stem not in _GENERIC_NAMES and len(stem) >= 5:
            out[stem] = why
    mb = _merge_base_or(base, head)
    diff = subprocess.run(["git", "diff", "-U0", "--no-renames", f"{mb}..{head}", "--", "*.rs", "*Cargo.toml"],
                          capture_output=True, text=True)
    # The files `head` holds: a deleted file's `mod` lines need no read of it (for 4,200 deleted files it takes 60 s of git show).
    kept = set(subprocess.run(["git", "ls-tree", "-r", "-z", "--full-tree", "--name-only", head], capture_output=True,
                              text=True).stdout.split("\0"))
    cur, muts = None, set()
    for line in diff.stdout.splitlines():
        if line.startswith("--- "):
            cur = line[6:] if line.startswith("--- a/") else None
            continue
        if not line.startswith("-") or cur is None:
            continue
        muts |= set(_MUT_NAME.findall(line))
        m = _REMOVED_MOD.match(line[1:])
        if m and cur.endswith(".rs"):
            name = m.group(1)
            now = root_manifest_texts(cur, base, head)[1] if cur in kept else None
            if now is not None and re.search(rf"\bmod\s+{name}\b", now):
                continue
            mp = _rs_module_path(cs, ws_rel, cur)
            if mp is not None:
                full = f"{mp}::{name}" if mp else name
                if "::" in full or (name not in _GENERIC_NAMES and len(name) >= 5):
                    out[full] = f"mod {name} removed from {cur}"
    for path in {p for p in changed_files(base, head) if p.endswith("Cargo.toml")}:
        old, new = root_manifest_texts(path, base, head)
        for f in _feature_keys(old) - _feature_keys(new):
            out[f] = f"feature {f} removed from {path}"
            muts.discard(f)
    if muts:
        still = subprocess.run(["git", "grep", "-h", "-o", "-w", "-F", *[a for n in sorted(muts) for a in ("-e", n)],
                                head, "--", "*.rs", "*Cargo.toml"], capture_output=True, text=True).stdout.split()
        for n in muts - set(still):
            out[n] = f"mutant name {n} removed"
    if any(ln.startswith("-") and not ln.startswith("---") for ln in diff.stdout.splitlines()):
        for n in _test_names(mb) - _test_names(head):
            out.setdefault(n, f"{_REMOVED_TEST} {n} removed or renamed")
    return out


def _feature_keys(text: str | None) -> set[str]:
    """The keys of a manifest's [features] table (read like default_features_text, without tomllib)."""
    if not text:
        return set()
    text = re.sub(r'(?m)^\s*#[^\n]*$|\s#[^"\n]*$', "", text)
    sec = re.search(r"(?ms)^\[features\][^\n]*\n(.*?)(?=^\[|\Z)", text)
    return set(re.findall(r'(?m)^\s*"?([A-Za-z0-9_][A-Za-z0-9_-]*)"?\s*=', sec.group(1))) if sec else set()


_PATH_WORD = re.compile(r"[\w-]+(?:::[\w-]+)*")


def removed_data(top: Path, names: dict[str, str]) -> dict[str, list[str]]:
    """data file (repo-relative, under TOOL_DATA; a TOOL_TESTS file for a removed test) -> the removed names it still
    spells as a word."""
    if not names:
        return {}
    odd = [n for n in names if not _PATH_WORD.fullmatch(n)]  # a file stem with a dot: searched by itself
    def tracked(*spec: str) -> list[str]:
        p = subprocess.run(["git", "-C", str(top), "ls-files", "-z", "--", *spec], capture_output=True, text=True)
        return [f for f in p.stdout.split("\0") if f]
    tests = {n: w for n, w in names.items() if w.startswith(_REMOVED_TEST)}
    data = tracked(*TOOL_DATA)
    out: dict[str, list[str]] = {}
    for f, names in [(f, names) for f in data] + [(f, tests) for f in (tracked(*TOOL_TESTS) if tests else []) if f not in data]:
        try:
            text = (top / f).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # Each word of the file and each run of `::` segments in it: one pass whatever the number of names (a search per
        # name took over 60 s on a change deleting 4,200 files).
        for token in _PATH_WORD.findall(text):
            seg = token.split("::")
            for a in range(len(seg)):
                for b in range(a + 1, len(seg) + 1):
                    n = "::".join(seg[a:b])
                    if n in names and n not in out.setdefault(f, []):
                        out[f].append(n)
        out.setdefault(f, []).extend(n for n in odd if n in names and re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text))
    out = {f: sorted(ns) for f, ns in out.items() if ns}
    return out


@functools.lru_cache(maxsize=None)
def _merge_base_or(base: str, head: str) -> str:
    """The merge base of `base` and `head`, else `base` (a shallow clone without one). One git run per pair a run."""
    mb = subprocess.run(["git", "merge-base", base, head], capture_output=True, text=True)
    return mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else base


@functools.lru_cache(maxsize=None)
def root_manifest_texts(path: str, base: str, head: str) -> tuple[str | None, str | None]:
    """The repo-relative file `path` at the merge base of `base` and `head` (the side changed_files diffs against;
    `base` itself in a shallow clone without one) and at `head`; None for a side where it does not exist. Kept per
    run (one process reads a fixed tree; main() asks for the same file several times, 2 git runs each)."""
    rev = _merge_base_or(base, head)

    def show(r: str) -> str | None:
        out = subprocess.run(["git", "show", f"{r}:{path}"], capture_output=True, text=True)
        return out.stdout if out.returncode == 0 else None
    return show(rev), show(head)


def many_texts(paths: list[str], base: str, head: str) -> dict[str, tuple[str | None, str | None]]:
    """root_manifest_texts of each of `paths`, with one git process for all of them and not two for each: a folder of
    2,188 files that moves took over seven minutes. What is no plain file on one of the two sides (a folder has its
    name there), and a name with a line's end in it, is asked by root_manifest_texts itself."""
    revs = (_merge_base_or(base, head), head)
    plain = [p for p in paths if "\n" not in p and "\r" not in p]
    asked = [(p, f"{r}:{p}") for p in plain for r in revs]
    out = subprocess.run(["git", "cat-file", "--batch"], input="".join(f"{x}\n" for _, x in asked).encode(), capture_output=True,
                         check=True).stdout if asked else b""
    texts: dict[str, list[str | None]] = {p: [] for p in plain}
    at = 0
    for p, x in asked:  # `<id> blob <size>`, the bytes and a line's end; or `<what was asked> missing`
        end = out.index(b"\n", at)
        line, at = out[at:end].decode(), end + 1
        if line == f"{x} missing":
            texts[p].append(None)
        elif m := re.fullmatch(r"[0-9a-f]+ (\w+) (\d+)", line):
            data, at = out[at:at + int(m[2])], at + int(m[2]) + 1
            if m[1] == "blob":
                texts[p].append(data.decode().replace("\r\n", "\n").replace("\r", "\n"))
    return {p: (t[0], t[1]) if len(t := texts.get(p, [])) == 2 else root_manifest_texts(p, base, head) for p in paths}


def deleted_crates(ws_rel: str, deleted: list[str]) -> list[str]:
    """Workspace-relative dirs of the crates the change deletes (their Cargo.toml is deleted). A deleted crate's
    files select no crate: every crate that depended on it must edit its own Cargo.toml, which selects it, and a
    leftover reference to the deleted crate fails the PR's build."""
    pre = ws_rel + "/"
    return [p[len(pre):-len("/Cargo.toml")] for p in deleted if p.startswith(pre) and p.endswith("/Cargo.toml")]


CONSUMERS_DIR = Path(__file__).resolve().parent.parent / "config/consumers"
# The retired single-file table: read only in a tree that predates config/consumers/, refused beside it.
CONSUMERS = Path(__file__).resolve().parent / "consumers.toml"
EARLIER_CONSUMERS = "tools/consumers.toml"  # where a commit from before config/consumers/ has the table
CONSUMER_SECTIONS = ("[consumers]", "[derived]", "[derived_skip]", "[premerge]", "[claim]", "[premerge_verus]", "[exec_data]")
# A [premerge] item: `crate=test::path`, one library unit test of the crate, or `crate/target=test`, one test of its
# integration test target tests/<target>.rs. Either form may name cargo features after the crate,
# `crate[feat1,feat2]=test::path`: the test then runs with `--features feat1,feat2` (each one a key of the crate's
# Cargo.toml [features], checked here: an unknown name fails closed instead of failing the bar's cargo run).
# A library item whose path ends in `::`, `crate[feat]=module::`, names a whole module: the bar runs every test whose
# path contains it (libtest's substring filter, no --exact), and the module must have a source file (checked here: a
# renamed module would otherwise run no test and pass).
_PREMERGE_ITEM = re.compile(
    r"^([A-Za-z0-9_-]+)(?:\[([A-Za-z0-9_-]+(?:,[A-Za-z0-9_-]+)*)\])?(?:/([A-Za-z0-9_]+))?=([A-Za-z0-9_:]+)$")
_PREMERGE_FORMS = "`crate=test::path`, `crate/target=test`, `crate[feat,...]=...`, `crate/target=*` or `crate/*=*` of a crate with an integration test"


def premerge_crate(item: str) -> str:
    """The crate a [premerge] item runs a test of."""
    return re.split(r"[/\[]", item.split("=", 1)[0], maxsplit=1)[0]


USES = "uses:"


def used_crate_rows(rows: list[tuple[str, list[str]]], cs: list[dict], top: Path) -> list[tuple[str, list[str]]]:
    """The [premerge] rows with each `"uses:FILE FILE ..."` key replaced by a row for every workspace crate that one of
    those files (repository-relative) names, by `coral_x` in a `use` line or in the code, comment lines aside: a change
    under that crate's src/ picks the row's items. So nobody writes the row of a crate that a generator starts to use.
    A file that is not there stops the run: it moved."""
    if not any(glob.startswith(USES) for glob, _ in rows):
        return rows
    home = top.resolve()  # the table's own tree; a crate elsewhere (a made-up workspace judged by this table) has no row
    at = {c["name"].replace("-", "_"): d.relative_to(home).as_posix() for c in cs if (d := Path(c["dir"]).resolve()).is_relative_to(home)}
    out: list[tuple[str, list[str]]] = []
    for glob, items in rows:
        if not glob.startswith(USES):
            out.append((glob, items))
            continue
        used: set[str] = set()
        for f in glob[len(USES):].split():
            try:
                text = (top / f).read_text(encoding="utf-8")
            except OSError:
                raise SystemExit(f"affected: config/consumers: `{glob}`: {f} is not there; name the file at its new place") from None
            used |= set(re.findall(r"\b[a-z][a-z0-9_]*\b", re.sub(r"(?m)^\s*//.*$", "", text))) & set(at)  # the bare name: `use coral_x as y;` has no `::`
        if not used and at:
            raise SystemExit(f"affected: config/consumers: `{glob}` names no crate of the workspace")
        out += [(f"{at[c]}/src/**", items) for c in sorted(used)]
    return out


QUICK_PROGRAM_S = 6.0
TARGETS_ALONE_S = 15.0  # beside the other tests of a check one takes three to six times as long: all of 40 s or less took 364 s more, in a slot of 6


def quick_programs(costs: Path) -> set[tuple[str, str]]:
    """(crate, integration program) of ci/main_test_costs.tsv's `bin` rows of QUICK_PROGRAM_S seconds at the most."""
    try:
        rows = [ln.split("\t") for ln in costs.read_text(encoding="utf-8").splitlines() if ln.startswith("bin\t")]
    except OSError:
        return set()
    return {(f[1], f[2]) for f in rows if len(f) > 3 and float(f[3]) <= QUICK_PROGRAM_S}


_JUDGED = re.compile(r"(?ms)^\[package\.metadata\.verus\][^\[]*?^\s*verify\s*=\s*true\b")


def newly_verified_users(workspace: list[dict], ws_rel: str, changed: list[str], texts: Callable[[str], tuple[str | None, str | None]]) -> list[str]:
    """The verified crates whose library builds on a crate that Verus judges only from this change on (its Cargo.toml says `verify = true` and did not). An impl of it that stands outside `verus!` is refused where a crate that asks
    its trait is judged in the same run, and in no other: when coral-driver-ffi became such a crate, each later request that edited its user too was red."""
    new = set()
    for c in workspace:
        manifest = f"{ws_rel}/{c['rel']}/Cargo.toml"
        if c["verify"] and manifest in changed:
            before, _ = texts(manifest)
            if not _JUDGED.search(before or ""):
                new.add(c["name"])
    return [c["name"] for c in workspace if new and new & set(c["lib_deps"]) and c["name"] not in new and c["verify"] and has_verus(c)]


# The lists of a card: what it declares, builds, pins and opens. A row that leaves them is named by the plan tests only by its type, shape or step size, so no test that says its name breaks: on 12-30 two requests took kernels out of
# the H100's, and four tests were red on main. Then the programs that plan for that card are asked, the quickest first (card_row_tests).
CARD_LISTS = re.compile(r"^coral/std/(?:kernels|devices)/(h100|mi210)(?:-[\w-]+)?/(?!tests/|kernels/)(?:src/.+\.rs|[\w-]+\.txt)$")
CARD_WORDS = {"h100": re.compile(r"h100|H100|sm_90a"), "mi210": re.compile(r"mi210|MI210|gfx90a")}
PLAN_TESTS = "coral-test-plans"
CARD_PROGRAM_S, CARD_PROGRAMS_S = 15.0, 180.0  # of one program, and of all of them one behind the other, by ci/main_test_costs.tsv


def gone_card_rows(pairs: dict[str, tuple[str | None, str | None]]) -> dict[str, list[str]]:
    """card -> what left its lists between the two texts of each file of them: the quoted names and the functions of a source, and the first word of each line of a .txt list, that no edited file of that card's lists has any more. A row that moved to another file is there."""
    def names(path: str, text: str | None) -> set[str]:
        t = re.sub(r"(?m)^\s*(?://|#).*$", "", text or "")
        row = r"^([A-Za-z_][\w.-]{3,})(?=[ \t]|$)" if path.endswith(".txt") else r'"([\w.-]{4,})"|\bfn (\w+)'
        return {x for m in re.finditer(row, t, re.M) for x in m.groups() if x and not re.fullmatch(r"[0-9a-f]{16,}", x)}  # a build of another digest is the same row
    out: dict[str, list[str]] = {}
    for card in CARD_WORDS:
        mine = [(p, *v) for p, v in pairs.items() if (m := CARD_LISTS.match(p)) and m[1] == card]
        if gone := set().union(*(names(p, a) for p, a, _ in mine)) - set().union(*(names(p, b) for p, _, b in mine)) if mine else set():
            out[card] = sorted(gone)
    return out


def card_programs(d: Path, cards: Collection[str], costs: Path) -> tuple[list[str], list[str]]:
    """(the test programs of the crate at `d` that a check runs for these cards, those it leaves to main). By their own text, the quickest first, as many as fit CARD_PROGRAMS_S; one of no recorded time is left."""
    try:
        secs = {f[2]: float(f[3]) for ln in costs.read_text(encoding="utf-8").splitlines() if (f := ln.split("\t"))[0] == "bin" and f[1] == PLAN_TESTS and len(f) > 3}
    except OSError:
        secs = {}
    known: list[tuple[float, str]] = []
    left: list[str] = []
    for root in sorted((d / "tests").glob("*.rs")) + sorted((d / "tests").glob("*/main.rs")):
        name, files = (root.parent.name, sorted(root.parent.rglob("*.rs"))) if root.name == "main.rs" else (root.stem, [root])
        text = "".join(x.read_text(encoding="utf-8", errors="replace") for x in files)
        if any(CARD_WORDS[c].search(text) for c in cards):
            (known.append((secs[name], name)) if secs.get(name, math.inf) <= CARD_PROGRAM_S else left.append(name))
    run, total = [], 0.0
    for s, name in sorted(known):
        (left if total + s > CARD_PROGRAMS_S else run).append(name)
        total += s
    return run, sorted(left)


def card_row_tests(workspace: list[dict], changed: list[str], texts: Callable[[list[str]], dict[str, tuple[str | None, str | None]]], costs: Path) -> list[str]:
    """The items of the plan tests that a check runs because a row left the lists of a card, and a word on what it leaves."""
    lists = [p for p in changed if CARD_LISTS.match(p)]
    crate = next((c for c in workspace if c["name"] == PLAN_TESTS), None)
    gone = gone_card_rows(texts(lists)) if lists and crate else {}
    if not gone:
        return []
    run, left = card_programs(Path(crate["dir"]), gone, costs)
    said = "; ".join(f"{card}: {' '.join(names[:6])}{f' (+{len(names) - 6})' if len(names) > 6 else ''}" for card, names in gone.items())
    print(f"affected: gone from the lists of a card ({said}): {len(run)} plan-test programs of that card run here, {len(left)} are main's: {' '.join(left)}", file=sys.stderr)
    return [i for i in crate_target_tests(crate) if i.split("=", 1)[0].split("/", 1)[1] in run]


def slow_alone(tsv: Path) -> set[tuple[str, str]]:
    """(crate, test) of ci/test_alone_seconds.tsv's rows over TARGETS_ALONE_S."""
    try:
        rows = [ln.split("\t") for ln in tsv.read_text(encoding="utf-8").splitlines() if ln.startswith("alone\t")]
    except OSError:
        return set()
    return {(f[1], f[2]) for f in rows if len(f) > 3 and float(f[3]) > TARGETS_ALONE_S}


def whole_crate_rows(rows: list[tuple[str, list[str]]], cs: list[dict], heavy: set[tuple[str, str]] = frozenset(),
                     top: Path = Path(__file__).resolve().parents[2], changed: list[str] | None = None) -> list[tuple[str, list[str]]]:
    """The [premerge] rows, a `uses:` key as used_crate_rows() reads it, with each `crate/*=*` item (every test of the crate's integration files that needs no feature and
    is not `#[ignore]`d) replaced by those tests' items, read from the tree: a new test file needs no edit of its row. A
    test a cost table records as heavy (`heavy`, heavy_tests) is left out: it runs after the merge, and an item that names
    one itself is refused (heavy_premerge_items): a refreshed table
    can make a test of an item heavy. `crate/*=uses` is the same for the tests of the files that use the row's own crate (its glob is that
    crate's directory), and `crate/*=quick` that of those programs alone that ci/main_test_costs.tsv records as quick (quick_programs) and that do not go over the served targets. `crate/*=targets` stands for the tests that
    go over the served targets (target_walkers), but for those that take too long alone (slow_alone). Given `changed`, these last two are read for a row that a changed path matches, and else left out: they read every test file. `crate/target=*` is every test of that one integration target. An item that names no test, or only heavy ones, stays as written, and premerge_item_errors
    refuses it."""
    by_name = {c["name"]: c for c in cs}
    at = {Path(c["dir"]).resolve(): c["name"].replace("-", "_") for c in cs}

    texts = functools.cache(lambda crate: target_texts(by_name[crate]))  # once for all the crates that its rows ask of

    @functools.cache  # many rows hold the same item
    def expanded(crate: str, using: str | None) -> list[str]:
        return [i for i in crate_target_tests(by_name[crate], using, texts(crate)) if (premerge_crate(i), i.split("=", 1)[1]) not in heavy]

    quick = functools.cache(lambda: quick_programs(top / "ci/main_test_costs.tsv"))
    slow = functools.cache(lambda: slow_alone(top / "ci/test_alone_seconds.tsv") | heavy)

    def tests(item: str, glob: str) -> list[str]:
        if (one := re.fullmatch(r"([A-Za-z0-9_-]+)/[A-Za-z0-9_]+=\*", item)) and one[1] in by_name:
            return [i for i in expanded(one[1], None) if i.startswith(item[:-1])] or [item]
        crate, whole, form = item.partition("/*=")
        if form in ("quick", "targets") and changed is not None and not any(fnmatch.fnmatchcase(p, glob) for p in changed):
            return []
        if form == "targets" and crate in by_name:
            over = target_walkers(by_name[crate])
            return [i for i in over if (crate, i.split("=", 1)[1]) not in slow()] if over else [item]  # all of them slow: it asks none now
        if form not in ("*", "uses", "quick") or crate not in by_name:
            return [item]
        using = at.get((top / glob.removesuffix("/**").removesuffix("/src")).resolve()) if form != "*" else None
        if form != "*" and using is None:
            return [item]
        if form == "quick":  # a program that goes over the targets runs in parts on main, and what is recorded is one part of it
            over = {i.split("=", 1)[0] for i in target_walkers(by_name[crate])}
            return [i for i in expanded(crate, using) if (crate, i.split("/", 1)[1].split("=", 1)[0]) in quick() and i.split("=", 1)[0] not in over] or [item]
        return expanded(crate, using) or [item]
    return [(glob, list(dict.fromkeys(i for item in items for i in tests(item, glob)))) for glob, items in used_crate_rows(rows, cs, top)]


def cargo_features(manifest: Path) -> set[str] | None:
    """The keys of a Cargo.toml's [features] table, read without tomllib (the runner host's Python 3.10 has none),
    or None when the file cannot be read. A multi-line feature list's continuation lines hold no `key =`."""
    try:
        text = manifest.read_text(encoding="utf-8")
    except OSError:
        return None
    out: set[str] = set()
    inside = False
    for ln in text.splitlines():
        t = ln.strip()
        if t.startswith("["):
            inside = t.split("#", 1)[0].strip() == "[features]"
        elif inside:
            m = re.match(r'^"?([A-Za-z0-9_-]+)"?\s*=', t)
            if m:
                out.add(m.group(1))
    return out


# A quoted item may hold `[` and `]` (a [premerge] item's feature list); the list's own `]` is outside any quotes.
_CONSUMER_LINE = re.compile(r'^"([^"]+)"\s*=\s*\[((?:"[^"]*"|[^\]"])*)\]\s*(#.*)?$')


def parse_consumer_table(text: str, name: str = EARLIER_CONSUMERS) -> dict[str, list[tuple[str, list[str]]]]:
    """One consumer file's `"key" = ["item", ...]` lines, by section ([consumers], [derived], [derived_skip]), read
    without tomllib (the runner host's Python 3.10 has none). Fails closed on any other line or section: a form this
    reader skipped would drop a consumer silently."""
    table: dict[str, list[tuple[str, list[str]]]] = {s: [] for s in CONSUMER_SECTIONS}
    section = None
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("["):
            section = s
            continue
        m = _CONSUMER_LINE.match(s)
        items = re.findall(r'"([^"]*)"', m.group(2)) if m else []
        if section not in table or not m or not items or re.sub(r'"[^"]*"|[\s,]', "", m.group(2)):
            raise SystemExit(f"affected: {name}:{n}: expected `\"key\" = [\"item\", ...]` under "
                             f"{' or '.join(CONSUMER_SECTIONS)}, got: {s}")
        table[section].append((m.group(1), items))
    return table


def parse_consumers(text: str, name: str = EARLIER_CONSUMERS) -> list[tuple[str, list[str]]]:
    """One consumer file's [consumers] rows: `(glob, [crate, ...])`."""
    return parse_consumer_table(text, name)["[consumers]"]


def parse_consumer_file_tables(files: list[tuple[str, str]]) -> dict[str, list[tuple[str, list[str]]]]:
    """config/consumers's files ((name, text) pairs), in name order, each section's rows joined: one table, as if one file."""
    table: dict[str, list[tuple[str, list[str]]]] = {s: [] for s in CONSUMER_SECTIONS}
    for name, text in sorted(files):
        for s, rows in parse_consumer_table(text, f"config/consumers/{name}").items():
            table[s] += rows
    return table


def parse_consumer_files(files: list[tuple[str, str]]) -> list[tuple[str, list[str]]]:
    """The [consumers] rows of config/consumers's files ((name, text) pairs), in name order."""
    return parse_consumer_file_tables(files)["[consumers]"]


def _main_consumer_files(d: Path) -> list[tuple[str, str]] | None:
    """origin/main's config/consumers/*.toml as (name, text) pairs, or None when main has no such directory."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             cwd=d.parent.parent, check=True).stdout.strip()
        rel = d.resolve().relative_to(Path(top).resolve()).as_posix()
        ls = subprocess.run(["git", "ls-tree", "--name-only", "origin/main", rel + "/"], capture_output=True,
                            text=True, cwd=top, check=True).stdout.split()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    names = [p for p in ls if p.endswith(".toml")]
    if not names:
        return None
    files = []
    for p in names:
        out = subprocess.run(["git", "show", f"origin/main:{p}"], capture_output=True, text=True, cwd=top)
        if out.returncode != 0:
            return None
        files.append((p.rsplit("/", 1)[-1], out.stdout))
    return files


CONSUMERS_FROM_MAIN = False


def _consumer_table(d: Path = CONSUMERS_DIR, path: Path = CONSUMERS, from_main=_main_copy,
                    main_files=_main_consumer_files) -> dict[str, list[tuple[str, list[str]]]] | None:
    """The table: every `*.toml` in config/consumers/, in name order. A tree that predates the directory reads its
    EARLIER_CONSUMERS, else origin/main's directory, else origin/main's single file (CONSUMERS_FROM_MAIN is then
    set); None when none exists. Fails closed on a tree with both forms (rows added to the retired file would be read
    by an older reader only) and on an empty directory."""
    global CONSUMERS_FROM_MAIN
    if d.is_dir():
        if path.is_file():
            raise SystemExit(f"affected: {EARLIER_CONSUMERS} is retired: move its rows into "
                             "config/consumers/<NN-name>.toml (one file per row or group; see config/consumers/README.md)")
        files = [(f.name, f.read_text()) for f in sorted(d.glob("*.toml"))]
        if not files:
            raise SystemExit("affected: config/consumers/ holds no *.toml file")
        return parse_consumer_file_tables(files)
    if path.is_file():
        return parse_consumer_table(path.read_text())
    files = main_files(d)
    if files is not None:
        CONSUMERS_FROM_MAIN = True
        return parse_consumer_file_tables(files)
    text = from_main(path)
    CONSUMERS_FROM_MAIN = text is not None
    return None if text is None else parse_consumer_table(text)


def consumer_tests(rows: list[tuple[str, list[str]]], changed: list[str]) -> dict[str, list[str]]:
    """crate -> the globs of `rows` that a changed (repository-relative) path matches."""
    out: dict[str, list[str]] = {}
    for glob, names in rows:
        if any(fnmatch.fnmatchcase(p, glob) for p in changed):
            for c in names:
                out.setdefault(c, []).append(glob)
    return out


def consumer_extra(rows: list[tuple[str, list[str]]], changed: list[str], selected: set[str],
                   parked_out: set[str]) -> tuple[dict[str, list[str]], list[str]]:
    """(crate -> matching globs for the consumer tests the change reaches beyond `selected`, the parked crates left out).
    A parked crate the diff does not edit (`parked_out`) is out of the universe, so its consumer tests are too: the
    post-merge planner refuses a selected crate outside `--all`, which stops every main-tests shard."""
    got = {c: g for c, g in consumer_tests(rows, changed).items() if c not in selected}
    dropped = sorted(c for c in got if c in parked_out)
    return {c: g for c, g in got.items() if c not in parked_out}, dropped


def premerge_tests(rows: list[tuple[str, list[str]]], changed: list[str], selected: set[str],
                   parked_out: set[str]) -> list[str]:
    """The [premerge] items whose glob a changed (repository-relative) path matches, in table order, once each, less
    those of a `selected` crate (its whole test suite runs in the bar: pass the edited crates, not the readers bar.sh
    drops) or of a parked crate the diff does not edit. An item that names features stays for a selected crate: the
    crate's suite runs with default features and never compiles the test."""
    out: list[str] = []
    for glob, items in rows:
        if any(fnmatch.fnmatchcase(p, glob) for p in changed):
            for item in items:
                crate = premerge_crate(item)
                featured = "[" in item.split("=", 1)[0]
                if (featured or crate not in selected) and crate not in parked_out and item not in out:
                    out.append(item)
    return out


# --- The four-lane bar's named tests (lane_tests=, --edited --lanes): tools/bar.sh's test lane runs them beside the edited crates' own tests.
# Only the request's own gated files stand on it (gated_file_tests), and the tests that guard a data file that the claim rests on, when it is edited
# (config/consumers [claim]: the digests of the kernels' launches). The tests of crates that the diff does not edit, the golden registry's rows
# (ci/golden_tests.tsv), config/consumers's [premerge] items (premerge_tests) and the tests that read a changed file (named_file_tests), are named in
# lane_tests_left= and run on main alone: a check takes 2 to 4 minutes, and heavy tests run behind the merge: an edit of the
# core or a plan crate would run every plan test.
# Edited gated tests (gated_file_tests): a test file the diff adds or edits that cargo builds to no test without a
# feature (a target's required-features, a whole-file `#![cfg(feature = ..)]`) runs with that feature: without it the bar
# skipped it or ran 0 tests and passed. Only the
# edited files, one test binary each, so they have a cost line of their own and run unrecorded; a test recorded over it runs in coral-main-tests' hourly tier.
GATED_LINE_S = 60.0


def item_secs(*tsvs: Path) -> dict[tuple[str, str], float]:
    """(crate, test) -> the most seconds any given cost table's `test` row records (missing tables: none)."""
    out: dict[tuple[str, str], float] = {}
    for tsv in tsvs:
        try:
            lines = tsv.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            f = line.split("\t")
            if len(f) >= 4 and f[0] == "test":
                try:
                    out[(f[1], f[2])] = max(out.get((f[1], f[2]), 0.0), float(f[3]))
                except ValueError:
                    pass
    return out


def _item_cost(item: str, secs: dict[tuple[str, str], float]) -> float | None:
    crate, name = premerge_crate(item), item.split("=", 1)[1]
    if name.endswith("::"):  # a module item: its recorded tests together
        got = [v for (c, n), v in secs.items() if c == crate and name in n]
        return sum(got) if got else None
    return secs.get((crate, name))


def golden_items(rows: list, inputs_of: Callable[[object], tuple[str, ...]], is_input: Callable[[str, tuple], bool],
                 glob_re: Callable[[str], re.Pattern], changed: list[str]) -> list[tuple[str, str]]:
    """(item, why) for each test of each golden row (ci/golden_guard.py's Row) whose golden files or inputs a changed
    path touches, as [premerge] items (`crate=test` for a lib row, `crate/target=test` for a `test:target` row, with the
    row's `[features]` after the crate)."""
    out: list[tuple[str, str]] = []
    for row in rows:
        gold = [glob_re(g) for g in row.inputs or row.files]
        hit = next((p for p in changed if any(g.match(p) for g in gold) and not (row.inputs and p.endswith(".md"))), None)
        kind = "input" if row.inputs else "golden file"
        if hit is None and not row.inputs:
            inputs = inputs_of(row)
            hit, kind = next((p for p in changed if is_input(p, inputs)), None), "input"
        if hit is None:
            continue
        head = row.crate + (f"[{row.features}]" if row.features else "")
        head += "" if row.target == "lib" else f"/{row.target.split(':', 1)[1]}"
        for t in row.tests:
            item = f"{head}={t}"
            if all(item != i for i, _ in out):
                out.append((item, f"ci/golden_tests.tsv row {row.crate} {row.target}: the diff edits its {kind} {hit}"))
    return out


def lane_tests(golden: list[tuple[str, str]], premerge_rows: list[tuple[str, list[str]]], changed: list[str],
               parked_out: set[str], secs: dict[tuple[str, str], float],
               named: list[str] = (), gated: list[str] = (), claim: list[str] = ()) -> tuple[list[tuple[str, str]], list[tuple[str, float | None, str]]]:
    """(the items tools/bar.sh's test lane runs, each with why; the items left to coral-main-tests, each with its recorded seconds and why). `gated`
    (gated_file_tests: the tests of the edited feature-gated test files) and `claim` (config/consumers's [claim] items) run, up to GATED_LINE_S; the golden registry's items, the [premerge] items whose
    glob a changed path matches and `named` (named_file_tests: tests reading a changed file they spell by path) are left, once each. Those of a parked
    crate the diff does not edit are not listed, but for the `named` ones: main runs its tests."""
    cands = [(i, "config/consumers [claim], a source that declares the edited file (declared_source_tests), or a quick test that reads its folder (folder_reader_tests): it guards that file") for i in dict.fromkeys(claim)]
    cands += [(i, why) for i, why in golden if i not in claim]
    for items, why in ((gated, "the diff edits its file, which needs these features"),
                       (premerge_tests(premerge_rows, changed, set(), parked_out), "config/consumers [premerge]"),
                       (named, "its file or a helper of it names a changed file by path")):
        for item in items:
            if all(item != i for i, _ in cands):
                cands.append((item, why))
    run, left = [], []
    for item, why in cands:
        if premerge_crate(item) in parked_out and item not in named:
            continue
        s = _item_cost(item, secs)
        line = GATED_LINE_S
        if item not in gated and item not in claim or (s is not None and s > line):   # tests of other crates run behind the merge
            left.append((item, s, why))
        else:
            run.append((item, why))
    return run, left


def _golden_guard(top: Path):
    """ci/golden_guard.py as a module, or None when this checkout has none (a standalone coral tree)."""
    path = top / "ci" / "golden_guard.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("golden_guard", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("golden_guard", mod)  # its dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


def gate_tests(path: Path) -> list[tuple[str, str]]:
    """(crate, test) of each row of ci/bar_gate_tests.tsv (crate, target, test, why): the tests that must end in every bar
    that selects them (tools/bar.sh, "the gate tests"). None without the file."""
    if not path.is_file():
        return []
    rows = [ln.split("\t") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    bad = [r for r in rows if len(r) != 4 or not all(x.strip() for x in r)]
    if bad:
        raise SystemExit(f"affected: ci/bar_gate_tests.tsv: a row is not `crate, target, test, why`, tab-separated: {bad[0]}")
    return [(r[0], r[2]) for r in rows]


def gate_test_errors(path: Path, crate_dirs: dict[str, Path], crates_by_name: dict[str, dict]) -> list[str]:
    """Each row of ci/bar_gate_tests.tsv that is no gate: its crate, its integration target or its test does not exist
    (premerge_item_errors' checks). The bar passes over a row whose file it does not run, so a renamed target would
    take the gate away without a word."""
    errs = []
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip() or ln.startswith("#"):
                continue
            crate, target, test = ln.split("\t")[:3]
            if crate not in crate_dirs:
                errs.append(f"ci/bar_gate_tests.tsv: no crate {crate} in the workspace (gate test {test})")
                continue
            errs += [e.replace("config/consumers: [premerge] item", "ci/bar_gate_tests.tsv: gate test")
                     for e in premerge_item_errors([("", [f"{crate}/{target}={test}"])], crate_dirs, crates_by_name)]
    return errs


def lane_items(top: Path, head: str, changed: list[str], premerge_rows: list[tuple[str, list[str]]],
               parked_out: set[str], crate_dirs: dict[str, Path] | None = None, named: list[str] = (),
               gated: list[str] = (), claim: list[str] = ()) -> tuple[list[tuple[str, str]], list[tuple[str, float | None, str]]]:
    """lane_tests over this checkout: the golden registry (ci/golden_tests.tsv, its rows' inputs read at HEAD by
    ci/golden_guard.py), the [premerge] rows and the `named` items (lane_tests), each item printed with why, each left item with its seconds. A
    registry that does not parse fails closed (exit 1): the bar must not pass having selected nothing."""
    gg = _golden_guard(top)
    golden: list[tuple[str, str]] = []
    if gg is None:
        print("affected: no ci/golden_guard.py in this checkout: no golden rows selected", file=sys.stderr)
    else:
        try:
            rows = gg.parse_rows((top / gg.ROWS_FILE).read_text(encoding="utf-8"))
            graph = gg.crate_graph(str(top), head)
            golden = golden_items(rows, lambda r: gg.row_inputs(graph, r), gg.is_input, gg.glob_re, changed)
        except (OSError, ValueError, subprocess.CalledProcessError) as err:
            raise SystemExit(f"affected: ci/golden_tests.tsv: {err}")
    secs = item_secs(top / "ci" / "main_test_costs.tsv", top / "ci" / "bar_test_costs.tsv")
    for k in gate_tests(top / "ci" / "bar_gate_tests.tsv"):
        secs.pop(k, None)  # no cost row leaves a gate test to coral-main-tests
    run, left = lane_tests(golden, premerge_rows, changed, parked_out, secs, named=named, gated=gated, claim=claim)
    if crate_dirs is not None:
        # an item cargo cannot even build (a crate or an integration target this tree lacks) would fail every bar that
        # selects it: said and left out here; lint.sh's complete gate (premerge_item_errors) fails it on main
        bad = [(i, w) for i, w in run if premerge_crate(i) not in crate_dirs or (
            "/" in i.split("=", 1)[0] and not test_target_root(crate_dirs[premerge_crate(i)],
                                                               i.split("=", 1)[0].split("/", 1)[1]).is_file())]
        for item, why in bad:
            print(f"affected: lane test {item} left out: its crate or integration target is not in this tree ({why})",
                  file=sys.stderr)
        run = [x for x in run if x not in bad]
    for item, why in run:
        print(f"affected: lane test {item} ({why})", file=sys.stderr)
    for item, s, why in left:
        print(f"affected: row {item} left to coral-main-tests ({'' if s is None else f'{s:.0f} s; '}{why})", file=sys.stderr)
    return run, left


def scoped_out_premerge(rows: list[tuple[str, list[str]]], changed: list[str], items: list[str],
                        mscope: dict[str, dict], crate_rel: dict[str, str], ws_rel: str) -> list[str]:
    """The [premerge] items (of `items`) that a module-scoped edited crate's own edit cannot reach: an item of a crate X
    in `mscope` (scoped, not checked whole), naming a unit test path of X's library whose top-level module is none of
    the units X's scope runs (its edited units and their in-crate users), where every changed file the item's row globs
    match lies in X. X's tests run with other features than its own suite's only in the item (config/consumers/56's
    `coral-clean-boot-tests[release-claim]=receipts_tests::`: its release-claim tests plus a build of boot and
    boot-tests under a second feature set, 22-213 s, when boot-tests is edited); a diff that changes neither the module, a unit it
    uses, nor any other path the row names (boot's sources and data, the receipt table) leaves those tests as main
    has them. An item with an integration target, or of a crate whose scope is its root or every test, stays."""
    out = []
    for item in items:
        x = premerge_crate(item)
        sc = mscope.get(x)
        head, _, path = item.partition("=")
        if sc is None or "/" in head or sc.get("root") or sc.get("all_tests") or x not in crate_rel:
            continue
        pre = f"{ws_rel}/{crate_rel[x]}/"
        matched = {p for glob, its in rows if item in its for p in changed if fnmatch.fnmatchcase(p, glob)}
        if not matched or any(not p.startswith(pre) for p in matched):
            continue
        mod = path.split("::", 1)[0]
        if any(u.split("::", 1)[0] == mod for u in sc.get("filters", ())):
            continue
        out.append(item)
    return out


_MOD_DECL_ATTR = re.compile(r'((?:#\s*\[[^\]]*\]\s*)*)(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;')
_PATH_ATTR = re.compile(r'#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]')


# A crate root that includes `$OUT_DIR/test_modules.rs` has its build.rs declare every `<name>.rs` beside the root that
# the root does not declare itself (coral-clean-boot-tests: no hand-kept module list, so no merge hotspot).
_DERIVED_MODULES = re.compile(r'include!\s*\(\s*concat!\s*\(\s*env!\s*\(\s*"OUT_DIR"\s*\)\s*,\s*"/test_modules\.rs"\s*\)')


_INLINE_MOD = re.compile(r'\bmod\s+(\w+)\s*\{|[{}]')


def _inline_around(text: str, places: list[int]) -> list[tuple[str, ...]]:
    """For each place in `text` (in rising order), the inline modules `mod x { .. }` it stands in, outermost first."""
    t = _BLANK.sub(lambda m: " " * len(m.group(0)), text)
    out: list[tuple[str, ...]] = []
    stack: list[tuple[str, int]] = []
    depth, toks = 0, _INLINE_MOD.finditer(t)
    tok = next(toks, None)
    for at in places:
        while tok is not None and tok.start() < at:
            if tok.group(0) == "}":
                if stack and stack[-1][1] == depth:
                    stack.pop()
                depth -= 1
            else:
                depth += 1
                if tok.group(1):
                    stack.append((tok.group(1), depth))
            tok = next(toks, None)
        out.append(tuple(n for n, _ in stack))
    return out


@functools.lru_cache(maxsize=None)  # by the text: many items and targets read the same files
def _mod_decls(text: str) -> tuple[tuple[tuple[str, str | None, tuple[str, ...]], ...], bool]:
    """Each `mod x;` of one file's text: the name, its `#[path]` and the inline modules around it; and whether the file includes _DERIVED_MODULES."""
    t = _BLANK.sub(lambda m: " " * len(m.group(0)) if not m.group(0).startswith('"') else m.group(0), text)
    decls = list(_MOD_DECL_ATTR.finditer(t))
    paths = [_PATH_ATTR.search(m.group(1) or "") for m in decls]
    around = _inline_around(t, [m.start(2) for m in decls])
    return (tuple((m.group(2), pa.group(1) if pa else None, inline) for m, pa, inline in zip(decls, paths, around)),
            _DERIVED_MODULES.search(t) is not None)


def _module_files(root: Path) -> list[tuple[Path, str]]:
    """(file, module path) for crate root `root` (src/lib.rs, tests/t.rs) and every module file it declares with
    `mod x;`, transitively, `#[path = ".."]` honored (relative to the declaring file's directory), else x.rs or
    x/mod.rs beside a lib.rs, main.rs or mod.rs, or under the declaring file's own directory. Inside an inline `mod y { }`
    both the file's directory and its module path go through `y`, `#[path]` too. A declaration with no file
    is skipped (a cfg'd-out platform module). A root including `$OUT_DIR/test_modules.rs` (_DERIVED_MODULES) also
    declares every other `<name>.rs` beside it, as its build.rs does."""
    out: list[tuple[Path, str]] = []
    todo = [(root, "")]
    seen: set[Path] = set()
    while todo:
        f, mp = todo.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        out.append((f, mp))
        decls, derived = _mod_decls(f.read_text(encoding="utf-8", errors="replace"))
        here = f.parent if f.name in ("lib.rs", "main.rs", "mod.rs") or f == root else f.parent / f.stem
        for name, path, inline in decls:
            under = here.joinpath(*inline)
            if path is not None:
                cand = [(under if inline else f.parent) / path]
            else:
                cand = [under / f"{name}.rs", under / name / "mod.rs"]
            child = next((x for x in cand if x.is_file()), None)
            if child is not None:
                todo.append((child.resolve(), "::".join([*([mp] if mp else []), *inline, name])))
        if f == root and derived:
            declared = {name for name, _, _ in decls}
            todo += [(x.resolve(), x.stem) for x in sorted(f.parent.glob("*.rs"))
                     if x != f and x.stem not in declared and _IDENT.match(x.stem)]
    return out


def test_target_root(crate_dir: Path, target: str) -> Path:
    """Integration target `target`'s root file, as cargo finds it: tests/<target>.rs, else tests/<target>/main.rs."""
    f = crate_dir / "tests" / f"{target}.rs"
    alt = crate_dir / "tests" / target / "main.rs"
    return alt if alt.is_file() and not f.is_file() else f


def target_test_names(c: dict, target: str | None) -> set[str]:
    """The `#[test]` functions of crate `c`'s lib target (`target` None: its lib root) or of its integration test
    target (test_target_root), as the paths libtest names them (`a::b::t`; each module's file found from the root's
    `mod` declarations, _module_files); read statically (module_tests), so a test whose name a macro is given is not seen."""
    d = Path(c["dir"])
    root = test_target_root(d, target) if target else d / c.get("lib_root", "src/lib.rs")
    return set(module_tests([(mp, f.read_text(encoding="utf-8", errors="replace")) for f, mp in _module_files(root.resolve())]))


def premerge_item_errors(rows: list[tuple[str, list[str]]], crate_dirs: dict[str, Path] | None = None,
                         crates_by_name: dict[str, dict] | None = None) -> list[str]:
    """Each [premerge] item that is not `crate=test::path` or `crate/target=test` (either optionally with `[feat,...]`
    after the crate), and, given the crates' directories, each `crate/target=test` whose crate has no
    tests/<target>.rs or tests/<target>/main.rs (a renamed target would otherwise fail in the bar) and each feature
    its crate's Cargo.toml [features] does not define. Given the crates themselves, each item naming a test its target
    has no `#[test]` function for (target_test_names), or a module none of its tests is under: libtest's --exact
    filter then runs 0 tests and the bar passes having checked nothing (a row that names the
    target `served_rows` for a test builds the target in every bar and runs 0 tests)."""
    errs = []
    has_target = functools.cache(lambda crate, target: test_target_root(crate_dirs[crate], target).is_file())  # many items, few targets
    names_cache: dict[tuple[str, str | None], set[str]] = {}
    for _, items in rows:
        for i in items:
            m = _PREMERGE_ITEM.match(i)
            if not m:
                errs.append(f"config/consumers: [premerge] item {i} is not {_PREMERGE_FORMS}")
                continue
            crate, feats, target = m.group(1), m.group(2), m.group(3)
            if crate_dirs is None or crate not in crate_dirs:
                continue
            if target and not has_target(crate, target):
                errs.append(f"config/consumers: [premerge] item {i} names tests/{target}.rs, which "
                            f"{crate} does not have")
            path = m.group(4)
            if path.endswith("::") and not target:
                mod = path[:-2].replace("::", "/")
                src = crate_dirs[crate] / "src"
                if not ((src / f"{mod}.rs").is_file() or (src / mod / "mod.rs").is_file()):
                    errs.append(f"config/consumers: [premerge] item {i} names module {path[:-2]}, which has no "
                                f"src/{mod}.rs or src/{mod}/mod.rs in {crate}")
            if crates_by_name is not None and crate in crates_by_name:
                key = (crate, target)
                if key not in names_cache:
                    names_cache[key] = target_test_names(crates_by_name[crate], target)
                names = names_cache[key]
                where = f"tests/{target}.rs" if target else f"{crate}'s src/"
                if path.endswith("::"):
                    mod = path[:-2].replace("::", "/")
                    src = crate_dirs[crate] / "src"
                    missing = not target and not ((src / f"{mod}.rs").is_file() or (src / mod / "mod.rs").is_file())
                    if not missing and not any(n.startswith(path) for n in names):  # (no module file: said above)
                        errs.append(f"config/consumers: [premerge] item {i}: no #[test] in {where} is under "
                                    f"{path[:-2]} (the filter runs 0 tests); name the module that holds the tests")
                elif path not in names:
                    near = sorted(n for n in names if n.rsplit("::", 1)[-1] == path.rsplit("::", 1)[-1])
                    errs.append(f"config/consumers: [premerge] item {i}: {where} has no #[test] fn {path} (the "
                                f"filter runs 0 tests); " + (f"did you mean {near[0]}?" if near else
                                                             "name an existing test or delete the item"))
            if feats:
                known = cargo_features(crate_dirs[crate] / "Cargo.toml") or set()
                for f in feats.split(","):
                    if f not in known:
                        errs.append(f"config/consumers: [premerge] item {i} names feature {f}, which {crate}'s "
                                    f"Cargo.toml [features] does not define")
    return errs


# A [premerge] item must be a seconds test (README: "cheap enough (seconds) to run before the merge"). One that
# coral-main-tests records over HEAVY_PREMERGE_S (ci/main_test_costs.tsv), or that the bar's own slots record over it
# (ci/bar_test_costs.tsv: a 6-CPU slot beside other lanes runs a test 1.5 to 4 times slower than a main runner), runs
# only after the merge, as the edited crates' heavy tests do in the bar (main_tests_plan.py heavy):
# a test of 266 s alone ran 1785 s in contended bars and made each about 30 minutes long; one accepted at 130 s on the
# main runners' figure ran 114-174 s in the bar.
HEAVY_PREMERGE_S = 60.0
# A heavy [premerge] item still run before the merge, at a stated cost: item -> the most seconds its main_test_costs.tsv
# `test` row may record. Over that it is refused like any heavy item, so the cost cannot grow unseen. Empty: no item
# is worth minutes of every matching bar while coral-main-tests runs it within the hour after the merge.
HEAVY_PREMERGE_ACCEPTED: dict[str, float] = {}


def heavy_premerge_items(rows: list[tuple[str, list[str]]], costs: Path,
                         accepted: dict[str, float] | None = None) -> list[str]:
    """The [premerge] items whose `test` row in ci/main_test_costs.tsv (`test`, crate, name, seconds, runs) records
    over HEAVY_PREMERGE_S (an item of `accepted`: over its own ceiling), as errors. A missing table checks nothing (a
    standalone coral checkout)."""
    accepted = HEAVY_PREMERGE_ACCEPTED if accepted is None else accepted
    try:
        lines = costs.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    secs = {}
    for ln in lines:
        f = ln.split("\t")
        if len(f) >= 4 and f[0] == "test":
            try:
                secs[(f[1], f[2])] = float(f[3])
            except ValueError:
                pass
    errs, seen = [], set()
    for _, items in rows:
        for i in items:
            if "=" not in i:
                continue
            name = i.split("=", 1)[1]
            s = secs.get((premerge_crate(i), name))
            if name.endswith("::"):  # a module item: its recorded tests together
                got = [v for (c, n), v in secs.items() if c == premerge_crate(i) and name in n]
                s = sum(got) if got else None
            if i in seen:
                continue
            seen.add(i)
            if i in accepted and (s is None or s <= HEAVY_PREMERGE_S):
                errs.append(f"config/consumers: [premerge] item {i} is no longer a heavy test in "
                            f"ci/main_test_costs.tsv: drop it from affected.py's HEAVY_PREMERGE_ACCEPTED")
            elif s is not None and s > max(HEAVY_PREMERGE_S, accepted.get(i, 0.0)):
                limit = accepted.get(i, HEAVY_PREMERGE_S)
                errs.append(f"config/consumers: [premerge] item {i} is a heavy test ({s:.0f} s in "
                            f"ci/{costs.name}, over {limit:.0f} s): coral-main-tests runs it after the merge; "
                            f"a pre-merge item must take seconds")
    return errs


# A [premerge_verus] item: `crate::module[::sub...]`, one module of a verified crate's library, named when a changed
# path matches the row's glob: a caller in a crate the change does not edit, whose proof a changed signature of the
# edited crate can break (tools/bar.sh reads none of them: coral-main-verus's dependent sweep checks such a caller).
_PREMERGE_VERUS_ITEM = re.compile(r"^([A-Za-z0-9_-]+)::([A-Za-z0-9_]+(?:::[A-Za-z0-9_]+)*)$")


def module_file(crate_dir: Path, module: str) -> Path | None:
    """The source file of a library module path (`a::b` -> src/a/b.rs or src/a/b/mod.rs), or None when the tree has
    neither: a module that has not landed yet."""
    base = crate_dir / "src" / Path(*module.split("::"))
    for f in (base.with_suffix(".rs"), base / "mod.rs"):
        if f.is_file():
            return f
    return None


def premerge_verus(rows: list[tuple[str, list[str]]], changed: list[str], parked_out: set[str],
                   crate_dirs: dict[str, Path]) -> tuple[list[str], list[str]]:
    """(the [premerge_verus] items whose glob a changed (repository-relative) path matches, in table order, once each;
    those of them whose module has no source file in this tree, left out). A parked crate the diff does not edit is
    left out too."""
    run: list[str] = []
    absent: list[str] = []
    for glob, items in rows:
        if any(fnmatch.fnmatchcase(p, glob) for p in changed):
            for item in items:
                m = _PREMERGE_VERUS_ITEM.match(item)
                if not m or m.group(1) in parked_out or item in run or item in absent:
                    continue
                d = crate_dirs.get(m.group(1))
                (run if d is not None and module_file(d, m.group(2)) else absent).append(item)
    return run, absent


# Module-scoped crates (`[package.metadata.coral] verify_scope = "modules"` in the crate's Cargo.toml): tools/bar.sh's
# pre-merge run checks such a crate per top-level module instead of whole (module_scope). Verus's `--verify-module M`
# verifies M and every module under it (rust_verify's user_filter.rs: a path-prefix match) and repeats in one run;
# `--verify-root` adds the crate root. Each run still type-checks the whole crate, so an in-crate compile error is caught
# before merge; the SMT checks of the modules the diff does not edit (their "in-crate dependents") run after merge in
# coral-main-verus, which verifies the crate whole.
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _top_name(parts: list[str]) -> str | None:
    """`<m>.rs` or `<m>/...` (the parts after `src/` or `tests/`): m when it is an identifier, else None."""
    if len(parts) == 1:
        return parts[0][:-3] if parts[0].endswith(".rs") and _IDENT.match(parts[0][:-3]) else None
    return parts[0] if _IDENT.match(parts[0]) else None


# The crate root's `#[path]` modules: a crate whose modules keep their sources in other directories (root
# lib.rs, `pub mod ops { #[path = "rwkv7/src/lib.rs"] pub mod rwkv7; }` loading
# ops/rwkv7/src/ beside it). Read from the root file alone, with its inline `mod NAME { .. }` nesting.
_MOD_TOKEN = re.compile(r'#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]|\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*([;{])|([{}])')
_PATH_MODS: dict[str, list[tuple[str, str, str]]] = {}  # crate directory -> path_modules


def path_modules(c: dict) -> list[tuple[str, str, str]]:
    """(the target file, its directory, the module path) of each `#[path = ".."] mod NAME;` in the crate root
    (crate-relative paths; the module path joins the inline modules around it with `::`). A `#[path]` file is read as
    a mod-rs file, so its directory holds its submodules: every file under that directory belongs to it."""
    key = str(c.get("dir"))
    if key in _PATH_MODS:
        return _PATH_MODS[key]
    out: list[tuple[str, str, str]] = []
    root = Path(c["dir"]) / c.get("lib_root", "src/lib.rs") if c.get("dir") else None
    text = COMMENT.sub("", root.read_text(encoding="utf-8", errors="replace")) if root and root.is_file() else ""
    rdir = posixpath.dirname(c.get("lib_root", "src/lib.rs"))
    stack: list[str | None] = []  # inline module names, None for any other brace
    pending = None
    for m in _MOD_TOKEN.finditer(text):
        if m.group(1) is not None:
            pending = m.group(1)
        elif m.group(2) is not None:
            if m.group(3) == "{":
                stack.append(m.group(2))
            elif pending is not None:
                base = posixpath.join(rdir, *[x for x in stack if x is not None])
                tgt = posixpath.normpath(posixpath.join(base, pending))
                if not tgt.startswith(".."):
                    out.append((tgt, posixpath.dirname(tgt), "::".join([x for x in stack if x] + [m.group(2)])))
            pending = None
        elif m.group(4) == "{":
            stack.append(None)
        elif stack:
            stack.pop()
    _PATH_MODS[key] = out
    return out


def module_of(c: dict, sub: str) -> str | None:
    """The module crate-relative file `sub` belongs to: "" for the crate root (its lib target, src/lib.rs or a root
    elsewhere), a `#[path]` module of the root (path_modules; the deepest whose directory
    holds the file, a .rs file only: a data file there may be read at run time by any module) such as `ops::rwkv7`,
    else the top-level module beside the root (`<m>.rs`, `<m>/**`; any file under src/ for a src/lib.rs root, a .rs file
    otherwise). None when it is none of these (Cargo.toml, build.rs, src/main.rs, src/bin/, benches/, data elsewhere):
    the caller checks the crate whole."""
    root = c.get("lib_root", "src/lib.rs")
    if sub == root:
        return ""
    best = None
    for tgt, d, mp in path_modules(c):
        if sub == tgt or (sub.endswith(".rs") and sub.startswith(d + "/")):
            if best is None or len(d) > len(best[0]):
                best = (d, mp)
    if best is not None:
        return best[1]
    rdir = posixpath.dirname(root)
    if rdir and not sub.startswith(rdir + "/"):
        return None
    parts = (sub[len(rdir) + 1:] if rdir else sub).split("/")
    if rdir != "src" and not sub.endswith(".rs"):
        return None
    name = _top_name(parts)
    if name is None or name in ("lib", "main", "bin") or (not rdir and name in ("tests", "benches", "examples",
                                                                               "build", "src")):
        return None
    return name


def module_files(c: dict, m: str) -> list[Path]:
    """The source files of module m (module_of's names): a `#[path]` module's target and every .rs file under its
    directory, else <root dir>/<m>.rs and every .rs file under <root dir>/<m>/ (nested crates left out)."""
    d = Path(c["dir"])
    pm = [(tgt, dd) for tgt, dd, mp in path_modules(c) if mp == m]
    if pm:
        tgt, dd = pm[0]
        out = [d / tgt] if (d / tgt).is_file() else []
        return out + [f for f in rust_files(d / dd) if f != d / tgt] if (d / dd).is_dir() else out
    rdir = d / posixpath.dirname(c.get("lib_root", "src/lib.rs"))
    out = [rdir / f"{m}.rs"] if (rdir / f"{m}.rs").is_file() else []
    return out + (list(rust_files(rdir / m)) if (rdir / m).is_dir() else [])


def _in_nested_crate(c: dict, sub: str) -> bool:
    """Whether crate-relative `sub` lies under a nested crate's directory (its own Cargo.toml): not c's file."""
    if not c.get("dir"):
        return False
    d = posixpath.dirname(sub)
    while d:
        if (Path(c["dir"]) / d / "Cargo.toml").is_file():
            return True
        d = posixpath.dirname(d)
    return False


# A root edit that only declares new modules (tools/bar.sh's module scope): each new test module adds a
# `#[cfg(test)] mod x;` line to src/lib.rs, which as a root edit would run the crate whole. root_new_modules reads such an edit as an edit of the new modules. Anything else
# (a removed or changed declaration, a `#[path]` or `#[macro_use]` one, any other line) stays a root edit.
_MOD_DECL = re.compile(r"^(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;$")
_OUTER_ATTR = re.compile(r"^#\s*\[.*\]$")


def _line_comment(ln: str) -> bool:
    """A whole-line `//` comment (`///` and `//!` docs too): no build or unit test reads it (bar.sh leaves doc tests
    to coral-main-tests). A trailing or block comment is code here: fail closed."""
    return ln.startswith("//")


def _root_units(text: str) -> tuple[list[str], dict[str, str]]:
    """(the root file's lines that are not module declarations, without blank lines and whole-line comments; each
    declared module's name -> its declaration with the single-line outer attributes right above it)."""
    other: list[str] = []
    mods: dict[str, str] = {}
    attrs: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or _line_comment(ln):
            continue
        if _OUTER_ATTR.match(ln):
            attrs.append(ln)
            continue
        m = _MOD_DECL.match(ln)
        if m and m.group(1) not in mods:
            mods[m.group(1)] = "\n".join(attrs + [ln])
        else:
            other += attrs + [ln]
        attrs = []
    return other + attrs, mods


def root_new_modules(old: str | None, new: str | None) -> set[str] | None:
    """The modules a root edit declares, when that is all it does: every other line equal (blank lines and whole-line
    comments aside), every old declaration kept with the same attributes, and no new one with `#[path]` (another
    file's module) or `#[macro_use]` (order-dependent). None for any other edit (a root edit: fail closed)."""
    if old is None or new is None:
        return None
    o_other, o_mods = _root_units(old)
    n_other, n_mods = _root_units(new)
    if o_other != n_other or any(n_mods.get(k) != v for k, v in o_mods.items()):
        return None
    added = {k for k in n_mods if k not in o_mods}
    if any(re.search(r"#\s*\[\s*(path|macro_use)\b", n_mods[k]) for k in added):
        return None
    return added


_CHAR_LIT = re.compile(r"'(?:\\.|[^'\\\n])'")
_MACRO_DEF = re.compile(r"\bmacro_rules\s*!\s*([A-Za-z_][A-Za-z0-9_]*)")
_STR_LIT = re.compile(r'"(?:\\.|[^"\\])*"')


def _code_text(f: Path) -> str:
    """A source file without its whole-line comments (a doc listing every module names no dependency)."""
    return "\n".join(ln for ln in f.read_text(encoding="utf-8", errors="replace").splitlines()
                     if not _line_comment(ln.strip()))


def _names_text(f: Path) -> str:
    """A source file as module_users reads it for names: no whole-line comments, no module declarations (`mod x;`
    names no use of x) and no string literals (an attribute's `reason = ".. tests .."` uses no module): raw strings
    first, then char literals (so '"' opens no string), then the rest."""
    code = "\n".join(ln for ln in _code_text(f).splitlines() if not _MOD_DECL.match(ln.strip()))
    return _STR_LIT.sub('""', _CHAR_LIT.sub("' '", RAW_STR.sub('""', code)))


def _unit_of(c: dict, sub: str) -> str | None:
    """The test unit of crate-relative Rust file `sub`: its module path (src/a.rs and src/a/mod.rs are `a`, src/a/b.rs
    is `a::b`), cut back to the deepest module whose parent file declares it with a plain `mod NAME;` (a file reached
    another way, such as a nested `#[path]` module, counts as its declared ancestor: fail closed). A file under a root
    `#[path]` module is that module (module_of). None when the file is in no module (module_of)."""
    top = module_of(c, sub)
    if not top or any(top == mp for _, _, mp in path_modules(c)):
        return top
    rdir = posixpath.dirname(c.get("lib_root", "src/lib.rs"))
    parts = (sub[len(rdir) + 1:] if rdir else sub).split("/")
    if parts[-1] == "mod.rs":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1].removesuffix(".rs")
    if not all(_IDENT.match(x) for x in parts):
        return top
    d = Path(c["dir"]) / rdir if rdir else Path(c["dir"])
    unit = [parts[0]]
    for i in range(1, len(parts)):
        parent = d / Path(*parts[:i])
        pf = parent.with_suffix(".rs") if parent.with_suffix(".rs").is_file() else parent / "mod.rs"
        if not pf.is_file():
            break
        lines = [ln.strip() for ln in pf.read_text(encoding="utf-8", errors="replace").splitlines()]
        ok = any(_MOD_DECL.match(ln) and _MOD_DECL.match(ln).group(1) == parts[i]
                 and not (k > 0 and re.match(r"#\s*\[\s*path\b", lines[k - 1])) for k, ln in enumerate(lines))
        if not ok:
            break
        unit.append(parts[i])
    return "::".join(unit)


def crate_units(c: dict) -> dict[str, list[Path]]:
    """Every test unit of a module-scoped crate's library (_unit_of) -> its source files."""
    d = Path(c["dir"])
    out: dict[str, list[Path]] = {}
    for f in rust_files(d):
        r = f.relative_to(d).as_posix()
        if _in_nested_crate(c, r):
            continue
        u = _unit_of(c, r)
        if u:
            out.setdefault(u, []).append(f)
    return out


def _covered(u: str, units: set[str]) -> bool:
    """Whether unit u lies in one of `units` (itself or under one): its tests already run."""
    return any(u == x or u.startswith(x + "::") for x in units)


def _top_of(c: dict, unit: str) -> str:
    """The top-level module (module_of's name) of test unit `unit`: a root `#[path]` module is its own."""
    return unit if any(unit == mp for _, _, mp in path_modules(c)) else unit.split("::")[0]


def module_users(c: dict, units: set[str]) -> set[str] | None:
    """The in-crate users of `units`, transitively: each other unit whose code (_names_text) names one's last part as
    a word (`crate::m::`, `super::m`, a `use` group, a glob import's bare `m::`). A word match over-selects (fail
    closed); a unit's submodules need no match (its `m::` filter holds their tests). None when the root names one
    outside its declaration (a re-export any module may use): every module's tests run."""
    d = Path(c["dir"])
    root = d / c.get("lib_root", "src/lib.rs")
    root_code = _names_text(root) if root.is_file() else ""
    texts = {u: "\n".join(_names_text(f) for f in fs) for u, fs in crate_units(c).items()}
    users: set[str] = set()
    frontier = set(units)
    while frontier:
        # each unit's last name, and the macros it defines (`macro_rules! name`: used as `name!` from any module)
        lasts = sorted({u.split("::")[-1] for u in frontier} |
                       {x for u in frontier for x in _MACRO_DEF.findall(texts.get(u, ""))})
        pat = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in lasts) + r")\b")
        if pat.search(root_code):
            return None
        frontier = {u for u, t in texts.items() if not _covered(u, units | users) and pat.search(t)}
        users |= frontier
    return users


_PATH_LIT = re.compile(r'"((?:\.\./?)+|[A-Za-z0-9_./-]*[A-Za-z][A-Za-z0-9_./-]*)"')
_WALK = re.compile(r"\b(?:read_dir|read_dirs|WalkDir|walkdir|glob)\b")


def tree_readers(c: dict, ws_root: Path) -> set[str]:
    """The test units that may read the crate's own files at run time by walking a directory: a unit holding a path
    literal (resolved from the crate's directory or the workspace root) that names the crate's directory or one above
    it (refusal_cover_tests walks "../../../engines" for every source naming a refusal variant), or one inside it when
    the unit also lists a directory (read_dir, a walk or a glob). Every module-scoped selection runs them (fail
    closed: an edit of any file may change what they read)."""
    d = Path(c["dir"]).resolve()
    out: set[str] = set()
    for u, fs in crate_units(c).items():
        text = "\n".join(_code_text(f) for f in fs)
        walks = bool(_WALK.search(text))
        for lit in _PATH_LIT.findall(text):
            hit = False
            for base in (d, ws_root):
                try:
                    q = (base / lit).resolve()
                except (OSError, ValueError):
                    continue
                if q.is_dir() and (d.is_relative_to(q) or (walks and q.is_relative_to(d))):
                    hit = True
                    break
            if hit:
                out.add(u)
                break
    return out


def _builds_name(code: str, name: str) -> bool:
    """Whether `code` may build file name `name` at run time: a string literal whose last path part is a format string
    (`"{}-{}.txt"`, each `{..}` any text) or a fragment (`"_gaps.txt"`, `".txt"`: any text before it) that `name` fits."""
    ext = posixpath.splitext(name)[1]
    if not ext:
        return False
    for m in _STR_LIT.finditer(_CHAR_LIT.sub("' '", RAW_STR.sub('""', code))):
        last = m.group(0)[1:-1].rsplit("/", 1)[-1]
        if not last.endswith(ext) or last == name:
            continue
        if "{" in last:
            pat = "".join(".*" if x.startswith("{") else re.escape(x) for x in re.split(r"(\{[^}]*\})", last))
        elif last == ext or last[0] in "._-":
            pat = ".*" + re.escape(last)
        else:
            continue
        if re.fullmatch(pat, name):
            return True
    return False


def data_readers(c: dict, sub: str) -> set[str] | None:
    """The test units that read crate data file `sub` (a file neither Rust nor a manifest, outside any module's
    directory, such as src/<name>.txt or src/matrix_gaps.d/<gap>.txt): those whose code holds a string
    literal ending in its file name (`include_str!("<name>.txt")`, `.join("src/form_gaps.txt")`) or, for a
    file in a directory below src/ (a directory of one file per record, read by listing it), in that directory's
    name (`.join("src/matrix_gaps.d")`). None when no unit does, when the root or a file outside every module does,
    or when any source builds a file name with the same extension at run time (a fragment or a format string ending
    in it): the crate is checked whole (fail closed)."""
    name = posixpath.basename(sub)
    parent = posixpath.basename(posixpath.dirname(sub))
    names = [name] + ([parent + "/?"] if parent not in ("", "src", "tests") else [])
    lit = re.compile(r'"[^"\n]*(?<![A-Za-z0-9_.-])(?:' + "|".join(
        re.escape(n[:-2]) + "/?" if n.endswith("/?") else re.escape(n) for n in names) + ')"')
    d = Path(c["dir"])
    found: set[str] = set()
    for f in rust_files(d):
        r = f.relative_to(d).as_posix()
        if _in_nested_crate(c, r):
            continue
        code = _code_text(f)
        if _builds_name(code, name):
            return None
        if not lit.search(code):
            continue
        u = _unit_of(c, r)
        if not u:
            return None
        found.add(u)
    return found or None


_TOML_HDR = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")
_FEATURE_LINE = re.compile(r'^\s*("[^"]+"|[A-Za-z0-9_.-]+)\s*=\s*\[[^\]]*\]\s*(#.*)?$')


def _other_manifests(c: dict, rel: str) -> list[str]:
    """The texts of the workspace's tracked crate manifests other than workspace-relative `rel` (c's workspace: its
    dir less its rel), for manifest_edit_inert's dependents check."""
    root = Path(c["dir"])
    for _ in Path(c["rel"]).parts:
        root = root.parent
    return [t for r, t in _manifest_texts(str(root)) if r != rel]


@functools.lru_cache(maxsize=None)
def _manifest_texts(root: str) -> tuple[tuple[str, str], ...]:
    out = subprocess.run(["git", "-C", root, "ls-files", "--", "*Cargo.toml"], capture_output=True, text=True)
    res = []
    for r in out.stdout.split():
        try:
            res.append((r, (Path(root) / r).read_text(encoding="utf-8", errors="replace")))
        except OSError:
            pass
    return tuple(res)


_DEP_ENTRY = re.compile(r'^\s*"?([A-Za-z0-9_-]+)"?(?:\.workspace)?\s*=')


def dependency_additions(old: str | None, new: str | None) -> tuple[set[str], str] | None:
    """For a crate manifest edit: (the names of the one-line entries it adds to [dependencies], the new text without
    those lines), or None when it changes or removes an existing [dependencies] line (a version, a path, features).
    What else the edit does is the caller's to judge on the stripped text (manifest_edit_inert)."""
    if old is None or new is None:
        return None
    def tables(lines: list[str]) -> list[str]:
        out, cur = [], ""
        for ln in lines:
            if m := _TOML_HDR.match(ln):
                cur = re.sub(r"[\s\"']", "", m.group(1))
            out.append(cur)
        return out
    a, b = old.splitlines(), new.splitlines()
    ta, tb = tables(a), tables(b)
    names: set[str] = set()
    drop: set[int] = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for i in range(i1, i2):
            if ta[i] == "dependencies" and a[i].strip() and not a[i].strip().startswith("#"):
                return None  # an existing entry changed or went
        for j in range(j1, j2):
            if tb[j] == "dependencies" and (m := _DEP_ENTRY.match(b[j])):
                names.add(m.group(1))
                drop.add(j)
    text = "\n".join(ln for j, ln in enumerate(b) if j not in drop) + ("\n" if new.endswith("\n") else "")
    return names, text


def manifest_edit_inert(old: str | None, new: str | None, others: Collection[str] = ()) -> bool:
    """Whether a crate manifest edit (its text at the base and the head) leaves every plain build of the crate and of
    its dependents as it was: each added or removed line is blank, a comment, in a [package.metadata*] table, or a
    one-line entry of [features] (no unchanged line moves to another table), the edited features are none of what
    `default` enables (before or after) nor `default` itself, and no other manifest of the workspace (`others`, their
    texts) names an edited feature (a dependent could turn it on). The common case: the switch
    `mutant = []`, added with a crate's first planted control (else every such
    edit checks a crate's dependent whole). Fail closed: anything else is not inert."""
    if old is None or new is None:
        return False
    def tables(lines: list[str]) -> list[str]:
        out, cur = [], ""
        for ln in lines:
            if m := _TOML_HDR.match(ln):
                cur = re.sub(r"[\s\"']", "", m.group(1))
            out.append(cur)
        return out
    a, b = old.splitlines(), new.splitlines()
    ta, tb = tables(a), tables(b)
    keys: set[str] = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            if any(ta[i] != tb[j] for i, j in zip(range(i1, i2), range(j1, j2))):
                return False
            continue
        for ln, t in [(a[i], ta[i]) for i in range(i1, i2)] + [(b[j], tb[j]) for j in range(j1, j2)]:
            if not ln.strip() or ln.strip().startswith("#") or t == "package.metadata" or t.startswith("package.metadata."):
                continue
            if t == "features" and _TOML_HDR.match(ln):  # the [features] header of a table the edit adds or drops
                continue
            if t != "features" or not (m := _FEATURE_LINE.match(ln)):
                return False
            keys.add(m.group(1).strip('"'))
    if "default" in keys or keys & (default_features_text(old) | default_features_text(new)):
        return False
    return not any(f'"{k}"' in o for k in keys for o in others)


def doc_readers(c: dict, w: str, dep_dirs: Collection[str] = ()) -> set[str] | None:
    """The test units of a plain test crate `c` that may read doc `w` (workspace-relative, a .md under one of its
    declared `reads`): those whose code holds a string literal with a path segment naming `w`'s file or a directory
    on its path from the read's root down (`rows` for trust/assumptions/<name>.md under a read of trust), or that
    may build a .md name at run time; their in-crate users run with them (module_scope). None (the crate is checked
    whole) when the root or a file outside every unit holds one, when no unit does (a dependency's code may read it),
    or when `w` lies in a dependency crate (`dep_dirs`) whose build.rs or sources name its file (compiled in).
    So an edit of a trust assumption (trust/assumptions) or a page of the claim (docs/guarantee) does not check a crate
    whole whose tests alone read it."""
    root = next((r for r in c.get("reads", ()) if w.startswith(r + "/")), None)
    if root is None:
        return None
    name = posixpath.basename(w)
    for dd in dep_dirs:
        if w.startswith(dd + "/"):
            dp = Path(c["dir"])
            for _ in Path(c["rel"]).parts:
                dp = dp.parent
            dp = dp / dd
            if (dp / "build.rs").is_file() or any(name in lit for f in rust_files(dp)
                                                  for lit in string_literals(f.read_text(encoding="utf-8",
                                                                                         errors="replace"))):
                return None
    want = {name, *posixpath.dirname(w)[len(posixpath.dirname(root)):].strip("/").split("/")} - {""}
    d = Path(c["dir"])
    found: set[str] = set()
    for f in rust_files(d):
        r = f.relative_to(d).as_posix()
        if _in_nested_crate(c, r):
            continue
        code = _code_text(f)
        if not _builds_name(code, "x.md") and not any(want & {seg for seg in re.split(r"[/{}]", lit) if seg}
                                                      for lit in string_literals(code)):
            continue
        u = _unit_of(c, r)
        if not u:
            return None
        found.add(u)
    return found or None


def rust_source_readers(c: dict) -> set[str] | None:
    """The test units that read Rust source files as data at run time (coral-clean-boot-tests' refusal_cover_tests
    walks every .rs file under core/ and engines/ for the refusal enums): those whose code holds the string literal
    `"rs"` (an extension compared), a literal ending in `.rs` (a path, a fragment such as `".rs"`) or a format string
    that may build one (`"{}.rs"`). None when the root or a file outside every unit holds one: the crate is checked
    whole (fail closed). An empty set: no unit reads Rust sources."""
    lit = re.compile(r'"(?:rs|[^"\n]*\.rs)"')
    d = Path(c["dir"])
    found: set[str] = set()
    for f in rust_files(d):
        r = f.relative_to(d).as_posix()
        if _in_nested_crate(c, r):
            continue
        code = _code_text(f)
        if not _builds_name(code, "x.rs") and not lit.search(_CHAR_LIT.sub("' '", RAW_STR.sub('""', code))):
            continue
        u = _unit_of(c, r)
        if not u:
            return None
        found.add(u)
    return found


def dependency_dirs(cs: list[dict], c: dict) -> list[str]:
    """The workspace-relative directories of the workspace crates `c` depends on, transitively (dev-dependencies
    too: a test crate's tests run on them)."""
    by_name = {x["name"]: x for x in cs}
    seen: set[str] = set()
    todo = [n for n in c["deps"] if n in by_name]
    while todo:
        n = todo.pop()
        if n in seen or n == c["name"]:
            continue
        seen.add(n)
        todo += [m for m in by_name[n]["deps"] if m in by_name]
    return sorted(by_name[n]["rel"] for n in seen)


def _build_rs_reads(c: dict, w: str) -> bool:
    """Whether crate c's build.rs may read workspace-relative file `w`: it names the file, its directory, or a declared
    read root holding it (fail closed: a build.rs that cannot be read counts as reading it)."""
    b = Path(c["dir"]) / "build.rs"
    if not b.exists():
        return False
    try:
        text = b.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    names = {Path(w).name, Path(w).parent.name} | {Path(r).name for r in c.get("reads", ()) if w.startswith(f"{r}/")}
    return any(n and n in text for n in names)


def module_scope(c: dict, ws_rel: str, changed: list[str],
                 texts: Callable[[str], tuple[str | None, str | None]] | None = None,
                 verified: bool = True, dep_dirs: Collection[str] = (),
                 crates: Collection[dict] = ()) -> tuple[dict | None, str]:
    """For a module-scoped crate: ({"modules": the edited modules whose files hold a verus! block the verus step
    compiles, "plain": the edited ones without one (tests only), "gated": those of them whose verus! code is all under
    a cfg of a feature the default build leaves off, "users": the other test units that use an edited one (module_users; tests only),
    "filters": the unit test filters (`<unit>::` each: the edited test units, _unit_of, and their users),
    "gone": the edited ones with no file left, "root": the crate root changed, "root_verus": it changed and its own file
    holds verus! code the default build compiles (verified with --verify-root; a root without any is not), "tests": the
    integration test targets to run, or None for every one}, why), or (None, why) when the diff must be checked whole. A crate that is not verified
    (`verified` False: a plain test crate such as coral-clean-boot-tests) has no "modules": every edited module is
    tested, none verified. Attribution (module_of): the lib target's file is the root, except an edit that only declares
    new modules (root_new_modules, read through `texts`: the file at the base and at the head), which is an edit of
    those modules; a top-level module's file, or a file under a `#[path]` module's directory, is that module (`store`,
    `ops::rwkv7`; a file another source includes with include_str!/include! is not attributable); a data file beside
    the modules is the modules that read it (data_readers); tests/<t>.rs and tests/<t>/** are test target t; a Markdown
    file, a file of a nested crate and a file the package leaves out (unpackaged) are not the crate's, nor is its own
    Cargo.toml edited as no plain build sees (manifest_edit_inert: the planted controls' switch; unless a test reads manifests).
    Anything else under the crate (Cargo.toml, build.rs, src/main.rs, src/bin/, benches/, data no module reads by name)
    checks the crate whole: fail closed. Outside the crate: a file it includes or its tests read (declared `reads`) checks it
    whole, except, for a crate that is not verified, a Rust source file (rust_source_readers: only the units that read
    Rust sources run); for such a crate (`dep_dirs`, its dependencies' directories) a dependency's Cargo.toml or build.rs
    checks it whole and the dependency's other files select nothing (their effect on this crate's tests is coral-main-
    tests' after the merge, as for a diff that edits the dependency alone). The unit tests run for the edited modules
    and their in-crate users (module_users; every module's when the root re-exports an edited one).
    The integration tests: a test target runs when its own files changed, when its name is an edited or using module's
    name (`::` as `_`, or its last part) or starts with it and "_" (the folded crates' test files keep their old
    crate's prefix, which is the module's name), or when its sources name `<lib>::<m>` (a path, or a `use <lib>::{...}`
    group naming m's first part); every target when the root changed (a root edit can change any re-export)."""
    pre = f"{ws_rel}/{c['rel']}/"
    inc = included_files(c) if c.get("dir") else set()
    mods: set[str] = set()
    edited_tests: set[str] = set()
    units: set[str] = set()  # the edited test units (_unit_of): a module or a submodule, each a `unit::` filter
    declared: set[str] = set()
    inert_manifest = False
    added_deps: set[str] = set()
    read_hit: list[str] = []  # declared-read files its tests read at run time that changed (Verus stays per module)
    edited: dict[str, set[str]] = {}  # module -> its edited crate-relative files
    data: list[str] = []
    root = False
    for p in changed:
        w = p[len(ws_rel) + 1:] if p.startswith(f"{ws_rel}/") else None
        # A dependency's manifest or build script (features, cfgs, generated code) checks the crate whole. Its other
        # files do not: the edited crate's own tests run before the merge, and the tests of the crates depending on it
        # (this one included) run after it in coral-main-tests, as for a diff that edits the dependency alone.
        if w is not None and not p.startswith(pre) and any(w in (f"{r}/Cargo.toml", f"{r}/build.rs") for r in dep_dirs):
            # except a manifest edit no build sees (manifest_edit_inert: the planted controls' switch, metadata),
            # unless a test of the crate names a Cargo.toml (reads manifests as data)
            if not (w.endswith("Cargo.toml") and texts is not None and c.get("dir")
                    and manifest_edit_inert(*texts(p), _other_manifests(c, w))
                    and data_readers(c, "Cargo.toml") is None):
                return None, f"{w} is a dependency's manifest or build script: any of its tests may see the change"
            continue
        # A file outside the crate that its tests read at run time (its declared `reads`) or its sources include: any
        # test may read it, so the crate is checked whole (fail closed; Markdown too: a test may read the docs).
        # Exceptions, a test crate only: a Rust source file under a declared read is code, not data; it is read only by
        # the units that read Rust sources (rust_source_readers), which run (no unit: none). A doc (.md) under one is
        # read only by the units naming its directory or name (doc_readers), which run.
        if w is not None and not p.startswith(pre) and (w in inc or any(w.startswith(f"{r}/") for r in c.get("reads", ()))):
            rs = None
            if not verified and c.get("dir") and w not in inc:
                if w.endswith(".rs"):
                    rs = rust_source_readers(c)
                elif w.endswith(".md"):
                    rs = doc_readers(c, w, dep_dirs)
                elif w.endswith("Cargo.toml") and texts is not None and manifest_edit_inert(
                        *texts(p), _other_manifests(c, w)) and data_readers(c, "Cargo.toml") is None:
                    rs = set()  # another crate's manifest edit no build sees, and no test reads manifests
            # A verified crate: a file its tests read at run time (not one its sources include, nor one its build.rs
            # reads) cannot change a Verus result, so Verus stays per module and every test runs.
            if rs is None and verified and c.get("dir") and w not in inc and not _build_rs_reads(c, w):
                read_hit.append(w)
                continue
            if rs is None:
                return None, f"{w} is read by the crate's tests (declared reads) or included by its sources"
            mods |= {_top_of(c, u) for u in rs}
            units |= rs
            continue
        if not p.startswith(pre) or inert(p) or unpackaged(c, p[len(pre):]) or _in_nested_crate(c, p[len(pre):]):
            continue
        r = p[len(pre):]
        parts = r.split("/")
        if parts[0] == "tests" and len(parts) >= 2 and _top_name(parts[1:]):
            edited_tests.add(_top_name(parts[1:]))
            continue
        # The crate's own manifest, edited in a way no plain build sees (manifest_edit_inert: the planted
        # controls' switch `mutant = []` with its comment, [package.metadata]), unless a test reads manifests: no module is
        # edited by it, so the scope stays per module (else the crate is verified whole for
        # one, which takes minutes). Any other manifest edit checks the crate whole below.
        if r == "Cargo.toml" and texts is not None and c.get("dir") and data_readers(c, "Cargo.toml") is None:
            old_m, new_m = texts(p)
            others = _other_manifests(c, f"{c['rel']}/Cargo.toml")
            if manifest_edit_inert(old_m, new_m, others):
                inert_manifest = True
                continue
            # Added [dependencies] entries, and nothing else but what no plain build sees: an added crate can change the
            # Verus result only of code naming it, which is edited and selected (a module run still type-checks the
            # whole crate). Not when the added crate is one the crate already reaches (feature unification could change
            # its compiled code), nor when an existing key is edited. Anything else checks the crate whole below.
            add = dependency_additions(old_m, new_m)
            if crates and add and add[0] and manifest_edit_inert(old_m, add[1], others):
                by = {x["name"]: x for x in crates}
                reach: set[str] = set()
                todo = [d for d in c.get("deps", ()) if d not in add[0]]
                while todo:
                    x = todo.pop()
                    if x not in reach:
                        reach.add(x)
                        todo += list(by.get(x, {}).get("deps", ()))
                old_keys = {m.group(1) for ln in (old_m or "").splitlines() if (m := _DEP_ENTRY.match(ln))}
                if not (add[0] & reach) and not (add[0] & old_keys):
                    added_deps |= add[0]
                    continue
        m = module_of(c, r) if f"{c['rel']}/{r}" not in inc else None
        if m == "":
            # a root holding tests of its own runs them on any edit (the root's tests are no module's)
            new = root_new_modules(*texts(p)) if texts is not None else None
            if new is not None and any(re.search(r"#\s*\[\s*test\b", t or "") for t in texts(p)):
                new = None
            if new is None:
                root = True
            else:
                declared |= new
                mods |= new
                units |= new
            continue
        if m:
            mods.add(m)
            edited.setdefault(m, set()).add(r)
            units.add((_unit_of(c, r) if c.get("dir") and not verified else None) or m)
            continue
        if not verified and c.get("dir") and not r.endswith((".rs", ".toml")) and f"{c['rel']}/{r}" not in inc:
            readers = data_readers(c, r)
            if readers is not None:
                mods |= {_top_of(c, u) for u in readers}
                units |= readers
                data.append(r)
                continue
            return None, f"{r} is a data file no test unit names (or one may build its name at run time)"
        return None, f"{r} is not a module's file, the root or an integration test"
    d = Path(c["dir"]) if c.get("dir") else None
    lib = c["name"].replace("-", "_")
    verus_mods, plain, gone, gated = [], [], [], []
    # The verus step builds the crate with its default features (`cargo verus focus -p <crate> --lib`), so verus! code
    # under another feature's cfg is not compiled and Verus would refuse the module: it is not selected (for example a
    # planted control's module, all under `mutant` and its `coral_mut` name, such as the runner's mesh::lead::planted).
    enabled = default_features(d / "Cargo.toml") if d else set()
    # What Verus is asked to verify (--verify-module) for an edited module holding verus! code: the verus step builds
    # the library alone (`cargo verus focus -p <crate> --lib`: no cfg(test), default features; coral-main-verus builds
    # it the same way), and Verus accepts a module only when it holds a Verus item of its own ("could not find module
    # M specified by --verify-module" otherwise, rust_verify's user_filter.rs). So for each edited file, by its module
    # path in the library build (_module_map): a file the library build does not compile (under `#[cfg(test)]` at any
    # depth) selects nothing: it is tested, never verified; a file it does compile selects the outermost module on its
    # path whose own file holds a fn (spec, proof or exec) in verus! code the build compiles (verus_fns: a module whose
    # verus! code holds only types, impls of associated types or consts gives Verus nothing to check, no "verifying
    # module" note and 0 verified; --verify-module verifies every module under it), or,
    # when none does down to the file's module, that module's outermost such descendants. A module with no edited file
    # (declared by a root edit) selects its own outermost such modules. A module selecting nothing is tested, not
    # verified; when its edited files are reached by no `mod` line the default build follows (a feature it leaves off),
    # it is listed in "gated" too.
    def selector(mmap: dict, feats: set[str]):
        """The modules Verus is asked to verify for an edited module m, by the library build with `feats`:
        pick(m) -> (selected modules, whether an edited file is reached by no `mod` line that build follows)."""
        own = {mp: rel for rel, (pre, mp, in_lib) in mmap.items() if pre == f"{c['name']}=" and in_lib}
        own_code: dict[str, bool] = {}

        def own_verus(mp: str) -> bool:
            if mp not in own_code:
                rel = own.get(mp)
                own_code[mp] = rel is not None and verus_fns(lib_build_code(
                    (d / rel).read_text(encoding="utf-8", errors="replace"), feats)[0])
            return own_code[mp]

        def below(mp: str) -> list[str]:
            """mp when its own file holds verus! code, else its outermost descendants whose own files do."""
            if own_verus(mp):
                return [mp]
            kids = sorted({x for x in own if x.startswith(mp + "::") and "::" not in x[len(mp) + 2:]})
            return [t for k in kids for t in below(k)]

        def on_path(m: str, fmp: str) -> list[str]:
            parts = fmp.split("::")
            for i in range(len(m.split("::")), len(parts) + 1):
                if own_verus("::".join(parts[:i])):
                    return ["::".join(parts[:i])]
            return below(fmp)

        def pick(m: str) -> tuple[set[str], bool]:
            sel: set[str] = set()
            unreached = False
            for r in sorted(edited.get(m, ())) or [None]:
                if r is None:
                    sel |= set(below(m))
                elif r in mmap:
                    _, fmp, in_lib = mmap[r]
                    if in_lib:
                        sel |= set(on_path(m, fmp))
                elif (d / r).is_file():
                    unreached = True
            return {x for x in sel if not any(x.startswith(y + "::") for y in sel)}, unreached
        return pick

    pick = selector(_module_map(c) if d and verified else {}, enabled)
    # A module the default library build does not compile but the build with TEST_SUPPORT does (declared under
    # `#[cfg(any(test, feature = "test-support"))]`, the runner's ready_harness) is verified with that feature on
    # (features=: tools/bar.sh adds `--features <crate>/test-support` to the focus run), never dropped: coral-main-verus
    # builds the library without it, so the bar is the only place its Verus code is checked (an impl there can lack
    # spec fns that its trait has got).
    ts_pick = None
    ts_used = False
    if d and verified and TEST_SUPPORT not in enabled and TEST_SUPPORT in declared_features(d / "Cargo.toml"):
        ts_pick = selector(_module_map(c, frozenset({TEST_SUPPORT})), enabled | {TEST_SUPPORT})
    for m in sorted(mods):
        files = module_files(c, m) if d else []
        if not files:
            gone.append(m)
            continue
        if not verified or not any(VERUS_MACRO.search(COMMENT.sub("", RAW_STR.sub("", f.read_text(
                encoding="utf-8", errors="replace")))) for f in files):
            plain.append(m)
            continue
        sel, unreached = pick(m)
        if not sel and ts_pick is not None:
            sel = ts_pick(m)[0]
            ts_used = ts_used or bool(sel)
        if sel:
            verus_mods.extend(sorted(sel))
        else:
            plain.append(m)
            if unreached or not verus_code_ungated(files, enabled):
                gated.append(m)
    # The root is verified (--verify-root) only when its own file holds verus! code the default build compiles. Verus
    # counts the root as a module only when it holds a Verus item, and --verify-root on a root that holds none panics
    # ("Some modules were not found in the krate modules", rust_verify's user_filter.rs filter_modules): a root of `mod`
    # and `use` lines has nothing to verify, and the modules a root edit adds or removes are attributed on their own.
    root_file = d / c.get("lib_root", "src/lib.rs") if d else None
    root_verus = bool(root and verified and root_file and root_file.is_file()
                      and verus_code_ungated([root_file], enabled))
    # A test crate (not verified): its in-crate users and tree readers run too (fail closed), and a root that
    # re-exports an edited unit runs every test. A verified crate keeps the edited modules' tests: Verus checks its
    # in-crate dependents after merge (coral-main-verus) and coral-main-tests their tests.
    users: list[str] = []
    readers: set[str] = set()
    all_tests = bool(read_hit)  # a run-time read changed: every unit and integration test
    if not verified and not root and d and units:
        u = module_users(c, units)
        if u is None:
            all_tests = True
        else:
            users = sorted(u)
            nrel = len(Path(c["rel"]).parts) if c.get("rel") not in (None, "", ".") else 0
            readers = tree_readers(c, d.parents[nrel - 1] if nrel else d)
    # the unit test filters (`<unit>::` each): every unit at most once, none under another, verified modules' first
    reach_units = units | set(users) | readers
    filters = sorted((x for x in reach_units if not _covered(x, reach_units - {x})),
                     key=lambda x: (_top_of(c, x) not in verus_mods, x))
    tests: list[str] | None = None
    if not root and not all_tests:
        tests = []
        tdir = d / "tests" if d else None
        targets: list[str] = []
        if tdir and tdir.is_dir():
            targets = sorted({f.stem for f in tdir.glob("*.rs")} |
                             {t.name for t in tdir.iterdir() if t.is_dir() and (t / "main.rs").is_file()})
        reach = mods | {_top_of(c, u) for u in users}
        names = {n for m in reach for n in (m.replace("::", "_"), m.split("::")[-1])}
        for t in targets:
            hit = t in edited_tests or any(t == n or t.startswith(n + "_") for n in names)
            if not hit:
                srcs = ([tdir / f"{t}.rs"] if (tdir / f"{t}.rs").is_file() else []) + \
                       (sorted((tdir / t).rglob("*.rs")) if (tdir / t).is_dir() else [])
                text = "".join(COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace")) for f in srcs)
                hit = any(re.search(rf"\b{lib}\s*::\s*" + r"\s*::\s*".join(m.split("::")) + r"\b", text)
                          or re.search(rf"\b{lib}\s*::\s*\{{[^}}]*\b{m.split('::')[0]}\b", text) for m in reach)
            if hit:
                tests.append(t)
    why = (f"modules {' '.join(sorted(mods)) or 'none'}{', root' if root else ''}"
           f"{'; its Cargo.toml edit no plain build sees (the switch of the planted controls)' if inert_manifest else ''}"
           f"{'; its Cargo.toml adds dependencies ' + ' '.join(sorted(added_deps)) if added_deps else ''}"
           f"{'; its tests read ' + ' '.join(sorted(read_hit)) + ' at run time: every test, Verus per module' if read_hit else ''}"
           f"{' (no verus! code: tested, not verified)' if root and verified and not root_verus else ''}"
           f"{'; the root re-exports one: every test' if all_tests else ''}"
           f"{'; declared by the root ' + ' '.join(sorted(declared)) if declared else ''}"
           f"{'; read from ' + ' '.join(sorted(data)) if data else ''}"
           f"{'; their users ' + ' '.join(users) if users else ''}"
           f"{'; tree readers ' + ' '.join(sorted(readers)) if readers else ''}"
           f"{'; tests ' + ' '.join(sorted(edited_tests)) if edited_tests else ''}")
    return {"modules": verus_mods, "features": [TEST_SUPPORT] if ts_used else [], "plain": plain, "users": users,
            "filters": filters, "gone": gone, "gated": gated,
            "root": root, "root_verus": root_verus, "all_tests": all_tests, "tests": tests, "verified": verified}, why


def premerge_verus_item_errors(rows: list[tuple[str, list[str]]], crate_secs: Path) -> list[str]:
    """Each [premerge_verus] item that is not `crate::module`, and each whose crate's whole Verus run
    (ci/main_verus_crate_secs.tsv: crate, seconds) records over HEAVY_PREMERGE_S: a module of it may take that long,
    and a pre-merge item must take seconds. An item of a module-scoped crate is judged by its top-level module's row
    (`crate::module`) when the table has one, else by its crate's whole run. A missing table checks no cost (a
    standalone coral checkout)."""
    try:
        lines = crate_secs.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    secs = {}
    for ln in lines:
        f = ln.split("\t")
        if len(f) >= 2 and not f[0].startswith("#") and re.fullmatch(r"[0-9.]+", f[1]):
            secs[f[0]] = float(f[1])
    errs, seen = [], set()
    for _, items in rows:
        for i in items:
            if i in seen:
                continue
            seen.add(i)
            m = _PREMERGE_VERUS_ITEM.match(i)
            if not m:
                errs.append(f"config/consumers: [premerge_verus] item {i} is not `crate::module`")
            elif f"{m.group(1)}::{m.group(2).split('::')[0]}" in secs:
                # a module-scoped crate's top-level module row (`crate::module`): the item is judged by it
                key = f"{m.group(1)}::{m.group(2).split('::')[0]}"
                if secs[key] > HEAVY_PREMERGE_S:
                    errs.append(f"config/consumers: [premerge_verus] item {i}: module {key}'s Verus run takes "
                                f"{secs[key]:.0f} s (ci/main_verus_crate_secs.tsv), over {HEAVY_PREMERGE_S:.0f} s; "
                                f"a pre-merge item must take seconds (coral-main-verus checks it after the merge)")
            elif secs.get(m.group(1), 0.0) > HEAVY_PREMERGE_S:
                errs.append(f"config/consumers: [premerge_verus] item {i}: {m.group(1)}'s whole Verus run takes "
                            f"{secs[m.group(1)]:.0f} s (ci/main_verus_crate_secs.tsv), over {HEAVY_PREMERGE_S:.0f} s; "
                            f"a pre-merge item must take seconds (coral-main-verus checks it after the merge)")
    return errs


def stale_globs(rows: list[tuple[str, list[str]]], files: list[str]) -> list[str]:
    """The globs of `rows` that match none of `files` (repository-relative tracked paths): left behind by a move."""
    return [g for g, _ in rows if not any(fnmatch.fnmatchcase(f, g) for f in files)]


def tree_rust_files(ws: Path) -> list[tuple[str, Path]]:
    """Every .rs file of the workspace (tracked ones in a git checkout, else all on disk), outside target dirs, as
    (workspace-relative path, absolute path)."""
    git = subprocess.run(["git", "-C", str(ws), "ls-files", "-z", "--", "*.rs"], capture_output=True)
    rels = [r.decode() for r in git.stdout.split(b"\0") if r] if git.returncode == 0 else []
    if not rels:
        rels = [f.relative_to(ws).as_posix() for f in ws.rglob("*.rs")]
    return [(r, ws / r) for r in sorted(rels) if "target" not in r.split("/") and (ws / r).is_file()]


_PACKAGE_NAME = re.compile(r'(?m)^\[package\][^\[]*?^name\s*=\s*"([^"]+)"')
_MD_PY_INCLUDE = re.compile(r"include_(str|bytes)!\([^)]*\.(md|py|sh)\b")


def _owner(ws: Path, rel: str, cache: dict[str, str]) -> str | None:
    """The package name of the nearest Cargo.toml above workspace-relative `rel` (None: a manifest with no [package])."""
    d, seen = posixpath.dirname(rel), []
    while d not in cache:
        m = ws / d / "Cargo.toml"
        if m.is_file():
            name = _PACKAGE_NAME.search(m.read_text())
            cache[d] = name.group(1) if name else ""
            break
        seen.append(d)
        if not d:
            cache[d] = ""
            break
        d = posixpath.dirname(d)
    for x in seen:
        cache[x] = cache[d]
    return cache[d] or None


def derived_consumers(ws: Path, table: dict[str, list[tuple[str, list[str]]]],
                      changed: list[str]) -> list[tuple[str, list[str]]]:
    """The consumer rows [derived] declares, for the globs a changed (repository-relative) path matches: each glob maps
    to the crates (by package name) with a .rs file containing one of its patterns, less the [derived_skip] crates
    (the layers that define or re-export the items; their own paths select them). Derived from the tree on each run,
    so a crate that starts using a contract item is selected the moment it does, with no list to keep."""
    hit = [(g, pats) for g, pats in table["[derived]"] if any(fnmatch.fnmatchcase(p, g) for p in changed)]
    if not hit:
        return []
    skip = {c for _, cs in table["[derived_skip]"] for c in cs}
    texts = [(rel, f.read_text(errors="ignore")) for rel, f in tree_rust_files(ws)]
    cache: dict[str, str] = {}
    rows = []
    for g, pats in hit:
        users = {_owner(ws, rel, cache) for rel, t in texts if any(x in t for x in pats)} - {None} - skip
        rows.append((g, sorted(users)))
    return rows


def table_errors(ws: Path, table: dict[str, list[tuple[str, list[str]]]]) -> list[str]:
    """The whole-tree checks of config/consumers and of inert()'s premise, each finding naming the fix:
      - every [consumers], [derived], [premerge], [premerge_verus] and [exec_data] glob matches a tracked file (a glob left behind by a move selects nothing,
        silently);
      - no build script (a build.rs beside its Cargo.toml) names a .md, .py or .sh file and no source includes one
        (inert() treats .md and .py as read by nothing, build_inert() the tools' .py and .sh scripts as read by no
        build)."""
    errs = []
    git = subprocess.run(["git", "-C", str(ws), "ls-files", "--full-name", "-z"], capture_output=True)
    tracked = [r.decode() for r in git.stdout.split(b"\0") if r] if git.returncode == 0 else []
    if tracked:
        for g in stale_globs(table["[consumers]"] + table["[derived]"] + table["[premerge]"] + table["[claim]"]
                             + table["[premerge_verus]"] + table["[exec_data]"], tracked):
            errs.append(f"config/consumers: the glob {g} matches no tracked file: its files were moved or "
                        "deleted; repoint it to the new path (or delete the row)")
    for rel, f in tree_rust_files(ws):
        t = f.read_text(errors="ignore")
        build_script = rel.rsplit("/", 1)[-1] == "build.rs" and (f.parent / "Cargo.toml").is_file()
        if (build_script and re.search(r"\.(md|py|sh)\b", t)) or _MD_PY_INCLUDE.search(t):
            errs.append(f"{rel} reads a .md, .py or .sh file at build time, but affected.py's inert() or build_inert() "
                        "selects no crate for an edit of one; read the data from another file type")
    return errs


def inert(path: str) -> bool:
    """A file no build, proof or Rust test reads: Markdown (no build.rs or include_str! reads one; checked by
    table_errors) and the Python tests of the tools (their own CI steps run them), the lint controls' harness in
    tools/lint_tests/ among them."""
    name = path.rsplit("/", 1)[-1]
    return (name.endswith(".md") or (name.startswith("test_") and name.endswith(".py"))
            or (("/tools/lint_tests/" in "/" + path or "/tools/bar_tests/" in "/" + path) and name.endswith(".py"))
            or path.endswith(EARLIER_CONSUMERS)  # bar.sh's consumer table: read by selection, not by a build
            or ("/config/consumers/" in "/" + path))


_HEADER = re.compile(r"^\s*\[\[?\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")
_ARRAY_OPEN = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*=\s*\[[^\]]*(#.*)?$")
_MEMBER = re.compile(r'^\s*"([^"\\]+)"\s*,?\s*(#.*)?$')
_DEP = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=\s*\{([^{}#]*)\}\s*(#.*)?$")
_FIELD = re.compile(r'^\s*([A-Za-z0-9_-]+)\s*=\s*("[^"\\]*"|true|false)\s*$')


def _contexts(lines: list[str]) -> list[str]:
    """Each line's place in a TOML file read line by line: its table, or `table.key` inside a multi-line array."""
    out, table, array = [], "", None
    for ln in lines:
        m = _HEADER.match(ln)
        if array is not None:
            out.append(array)
            if ln.strip().startswith("]"):
                array = None
            continue
        if m:
            table = re.sub(r"[\s\"']", "", m.group(1))
        else:
            a = _ARRAY_OPEN.match(ln)
            if a:
                array = f"{table}.{a.group(1)}"
        out.append(table)
    return out


def _dep_fields(line: str) -> tuple[str, dict[str, str]] | None:
    """`name = { path = "dir", version = "x", ... }` as (name, fields); None for any other form."""
    m = _DEP.match(line)
    if not m:
        return None
    fields: dict[str, str] = {}
    for part in m.group(2).split(","):
        if not part.strip():
            continue
        f = _FIELD.match(part)
        if not f or f.group(1) in fields:
            return None
        fields[f.group(1)] = f.group(2).strip('"')
    return m.group(1), fields


def root_manifest_changed(old: str | None, new: str | None) -> list[tuple[int, str, str]] | None:
    """The added and removed lines of a workspace-root Cargo.toml edit, read line by line: (0 removed or 1 added, the
    line's table or `table.key` inside a multi-line array (a header line's own table), the line), blank and comment
    lines left out. A line both sides hold in different tables (a header inserted above it, or a repeated line such as
    `opt-level = 1` that the diff pairs across two tables) is removed from the one and added to the other. None when
    the edit cannot be read that way: a side missing or a multi-line string. The one diff of root manifest edits:
    root_manifest_lines here, and test_lint.py's plan() for the edits root_manifest_lines does not scope."""
    if old is None or new is None or any(q in t for t in (old, new) for q in ('"""', "'''")):
        return None
    a, b = old.splitlines(), new.splitlines()
    ca, cb = _contexts(a), _contexts(b)
    out: list[tuple[int, str, str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out += [e for ln, x, y in zip(a[i1:i2], ca[i1:i2], cb[j1:j2])
                    if x != y and ln.strip() and not ln.strip().startswith("#") for e in ((0, x, ln), (1, y, ln))]
            continue
        for side, lines, ctx in ((0, a[i1:i2], ca[i1:i2]), (1, b[j1:j2], cb[j1:j2])):
            out += [(side, c, ln) for ln, c in zip(lines, ctx) if ln.strip() and not ln.strip().startswith("#")]
    return out


# A profile table of one package. `"*"` (every dependency) and `build-override` are not one.
_PACKAGE_PROFILE = re.compile(r"profile\.[A-Za-z0-9_-]+\.package\.([A-Za-z0-9_-]+)")


def root_manifest_lines(old: str | None, new: str | None) \
        -> tuple[set[str], dict[str, list[dict[str, str] | None]], set[str]] | None:
    """What a workspace-root Cargo.toml edit changes, read line by line, or None when the edit is workspace-wide.

    Scoped only when every added or removed line is blank, a comment, an entry of `[workspace] members`, a
    `[workspace.dependencies]` entry with a `path` inside the workspace or a line of a `[profile.<p>.package.<name>]`
    table (it sets how that one package compiles), and every unchanged line keeps its table (a
    header inserted above existing lines is not scoped). A dependency entry both removed and added must differ in its
    path alone. Anything else (every other profile table, workspace.package, lints, [patch], resolver, an external dependency) is None.
    Returns (the added or removed `members` entries, {dependency name: [removed fields, added fields]}, the
    packages whose profile tables change), for root_manifest_scope."""
    changed = root_manifest_changed(old, new)
    if changed is None:
        return None
    members: set[str] = set()
    deps: dict[str, list[dict[str, str] | None]] = {}  # name -> [removed fields, added fields]
    profiled: set[str] = set()
    for side, c, ln in changed:
        if m := _PACKAGE_PROFILE.fullmatch(c):
            profiled.add(m.group(1))
            continue
        if c == "workspace.members" and _MEMBER.match(ln):
            members.add(_MEMBER.match(ln).group(1).rstrip("/"))
            continue
        d = _dep_fields(ln) if c == "workspace.dependencies" else None
        if d is None or "path" not in d[1] or d[1]["path"].startswith(("/", "..")):
            return None
        slot = deps.setdefault(d[0], [None, None])
        if slot[side] is not None:
            return None
        slot[side] = d[1]
    for gone, added in deps.values():
        if gone is not None and added is not None and \
                {k: v for k, v in gone.items() if k != "path"} != {k: v for k, v in added.items() if k != "path"}:
            return None
    return members, deps, profiled


# The planted-control configuration at the workspace root, and the parts of it that are one control each: an expected
# refusal site `[planted_features.expect] "<id>" = ...` and a `[[manual_mutant]]` table with its `id`. Every other key
# (include, prefix, require_sites, [verification], ...) is a setting shared by every control.
MUTANTS_CONFIG = ".verus-mutants.toml"


def _mutants_entries(doc: dict) -> tuple[dict[str, object], dict] | str:
    """(id -> entry, the document without its entries) for a parsed .verus-mutants.toml, or why it cannot be split:
    a `manual_mutant` that is not an array of tables, one without a string `id`, or an id defined twice."""
    import copy
    rest = copy.deepcopy(doc)
    entries: dict[str, object] = {}
    pf = rest.get("planted_features")
    if isinstance(pf, dict) and isinstance(pf.get("expect"), dict):
        entries.update({f"expect:{k}": v for k, v in pf.pop("expect").items()})
    manual = rest.pop("manual_mutant", [])
    if not isinstance(manual, list):
        return "manual_mutant is not an array of tables"
    for m in manual:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str):
            return "a [[manual_mutant]] has no string id"
        if f"manual:{m['id']}" in entries:
            return f"manual mutant {m['id']} is defined twice"
        entries[f"manual:{m['id']}"] = m
    return entries, rest


def mutants_config_change(old: str | None, new: str | None) -> tuple[set[str], set[str]] | str:
    """What an edit of .verus-mutants.toml changes, read as parsed TOML: (the entries it adds or changes, the entries
    it removes), each as `expect:<id>` (an expected refusal site) or `manual:<id>` (a manual mutant), or the reason the
    edit reaches every control. Every control: the file
    is missing on a side or does not parse on one, or a shared setting (anything but the entries, see
    MUTANTS_CONFIG) differs. A comment or layout edit changes nothing: (set(), set()). The one classifier of this
    file's edits: mutants_config= and mutants_entries=, and test_lint.py's plan()."""
    import tomllib
    if old is None or new is None:
        return f"{MUTANTS_CONFIG} is missing on one side"
    try:
        a, b = _mutants_entries(tomllib.loads(old)), _mutants_entries(tomllib.loads(new))
    except (tomllib.TOMLDecodeError, ValueError) as e:
        return f"{MUTANTS_CONFIG} does not parse ({e})"
    for side in (a, b):
        if isinstance(side, str):
            return side
    (ea, ra), (eb, rb) = a, b
    if ra != rb:
        keys = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
        return f"a shared setting changed ({', '.join(keys)})"
    return {k for k in eb if ea.get(k) != eb[k]}, {k for k in ea if k not in eb}


# One control's own file, config/planted-faults/<control id>.toml, holding that control's entries alone (MUTANTS_CONFIG's
# `include`). Its name gives the crate the control plants into: PF-<crate>.<name>.toml (tools/bar.sh reads the
# same pattern).
MUTANTS_DIR = "config/planted-faults"
_CONTROL_FILE = re.compile(r"PF-([A-Za-z0-9_-]+)\.[^/]+\.toml")


def mutants_file_change(name: str, old: str | None, new: str | None) -> tuple[set[str], set[str]] | str:
    """What an add, edit or delete of one control file (MUTANTS_DIR/<name>) changes, read as parsed TOML, in
    mutants_config_change's terms: (the entries it adds or changes, the entries it removes). An added file adds its
    entries, a deleted one removes them (nothing to run). Or the reason it cannot be read entry by entry: a side does
    not parse, or holds anything but per-control entries (the caller then runs every control of the file's crate)."""
    import tomllib
    sides: list[dict[str, object]] = []
    for text in (old, new):
        if text is None:
            sides.append({})
            continue
        try:
            s = _mutants_entries(tomllib.loads(text))
        except (tomllib.TOMLDecodeError, ValueError) as e:
            return f"{MUTANTS_DIR}/{name} does not parse ({e})"
        if isinstance(s, str):
            return f"{MUTANTS_DIR}/{name}: {s}"
        entries, rest = s
        if rest.get("planted_features") == {}:
            del rest["planted_features"]
        if rest:
            return f"{MUTANTS_DIR}/{name} holds more than per-control entries ({', '.join(sorted(rest))})"
        sides.append(entries)
    a, b = sides
    return {k for k in b if a.get(k) != b[k]}, {k for k in a if k not in b}


def control_files(ws_rel: str, changed: list[str]) -> list[str]:
    """The control files of `changed`: the .toml files under ws_rel/MUTANTS_DIR."""
    prefix = f"{ws_rel}/{MUTANTS_DIR}/" if ws_rel not in ("", ".") else f"{MUTANTS_DIR}/"
    return sorted(p for p in changed if p.startswith(prefix) and p.endswith(".toml"))


def moved_whole(base: str, head: str) -> set[str]:
    """The files (repo-relative, by their new path) that the change only moved, byte for byte and under the same name."""
    out = subprocess.run(["git", "diff", "--name-status", "-z", "-M100%", "--diff-filter=R", _merge_base_or(base, head), head], capture_output=True, text=True).stdout.split("\0")
    return {new for old, new in zip(out[1::3], out[2::3]) if old.rsplit("/", 1)[-1] == new.rsplit("/", 1)[-1]}


def mutants_files_change(ws_rel: str, changed: list[str], texts) -> tuple[set[str], set[str], set[str], str | None]:
    """The changed control files of `changed` (repo-relative paths under ws_rel/MUTANTS_DIR) read one by one with
    mutants_file_change; `texts(path)` gives (merge-base text, head text), None where absent. Returns (entries added
    or changed, entries removed, crates whose every control must run because a file of theirs is unreadable, the
    reason every control must run: an unreadable file whose name names no crate, else None)."""
    ids: set[str] = set()
    gone: set[str] = set()
    crates: set[str] = set()
    wide = None
    for p in control_files(ws_rel, changed):
        name = p.split(f"{MUTANTS_DIR}/", 1)[1]
        m = mutants_file_change(name, *texts(p))
        if isinstance(m, str):
            c = _CONTROL_FILE.fullmatch(name)
            if c:
                crates.add(c.group(1))
            else:
                wide = wide or f"{m}, and its name names no crate"
            print(f"affected: {m}: every control of {c.group(1) if c else 'every crate'}", file=sys.stderr)
            continue
        ids |= m[0]
        gone |= m[1]
    return ids, gone, crates, wide


def _sites(v: object) -> list[str] | None:
    """The expected refusal sites (`path::fn`) of one `[planted_features.expect]` value: a string, a table with a
    `site` (a string or a list of them), or a list of either; None for any other shape."""
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return _sites(v.get("site"))
    if isinstance(v, list) and v:
        out: list[str] = []
        for x in v:
            s = _sites(x)
            if s is None:
                return None
            out += s
        return out
    return None


def control_index(ws: Path) -> dict[str, tuple[str, set[str] | None]]:
    """Every planted control of the tree's control files (MUTANTS_DIR/PF-<crate>.<name>.toml): control id -> (its
    crate, from the file name; the workspace-relative files of its expected refusal sites, or None when the file does
    not parse or names no site, so the caller runs it whatever the diff: fail closed)."""
    import tomllib
    out: dict[str, tuple[str, set[str] | None]] = {}
    d = ws / MUTANTS_DIR
    for f in sorted(d.glob("*.toml")) if d.is_dir() else ():
        m = _CONTROL_FILE.fullmatch(f.name)
        if not m:
            continue
        try:
            got = _mutants_entries(tomllib.loads(f.read_text(encoding="utf-8")))
        except (tomllib.TOMLDecodeError, ValueError, OSError):
            got = "unreadable"
        entries = {} if isinstance(got, str) else {k[len("expect:"):]: v for k, v in got[0].items()
                                                   if k.startswith("expect:")}
        if not entries:  # unreadable, or no expected site: its own id, run whatever the diff
            out[f.name[:-len(".toml")]] = (m.group(1), None)
            continue
        for cid, v in entries.items():
            s = _sites(v)
            out[cid] = (m.group(1), None if s is None else {x.split("::", 1)[0] for x in s})
    return out


def select_controls(index: dict[str, tuple[str, set[str] | None]], ws_rel: str, changed: list[str],
                    crates_reached: set[str]) -> tuple[list[str], list[str]]:
    """The planted controls a change can move, in two tiers.
    sites: the controls whose expected refusal site is in a changed file (whatever crate the control plants into), and
    the controls whose file cannot be read (fail closed). reach: the other controls of `crates_reached` (the edited
    crates and the contract dependents: a proof that goes through an edited item can refuse elsewhere, as a control
    refused in an impl fn moves to the trait ensures an edit adds)."""
    prefix = "" if ws_rel in ("", ".") else ws_rel + "/"
    files = {p[len(prefix):] for p in changed if p.startswith(prefix)}
    sites = sorted(i for i, (_, s) in index.items() if s is None or s & files)
    taken = set(sites)
    reach = sorted(i for i, (c, _) in index.items() if c in crates_reached and i not in taken)
    return sites, reach


def control_modules(index: dict[str, tuple[str, set[str] | None]], ids: list[str], crates: list[dict]) -> list[str]:
    """For each control in `ids` that plants into a module-scoped crate (verify_scope = "modules"): `<id>=<m>[,<m>..]`,
    the modules holding its expected sites (module_of: src/<m>.rs, a file under src/<m>/, or a `#[path]` module's
    file), or `<id>=` when a site cannot be mapped to one (no readable site, a site in no module, in the crate root,
    src/main.rs or src/bin/, or in a file another source includes): a controls step then gives that
    crate its whole-crate baseline (fail closed). Controls of other crates and ids the index does not hold are not listed."""
    by_name = {c["name"]: c for c in crates if c.get("verify_scope") == "modules"}
    out: list[str] = []
    for i in ids:
        crate, files = index.get(i, (None, None))
        c = by_name.get(crate or "")
        if c is None:
            continue
        pre = f"{c['rel']}/"
        inc = included_files(c) if c.get("dir") else set()
        mods: set[str] | None = set() if files else None
        for f in files or ():
            name = module_of(c, f[len(pre):]) if f.startswith(pre) and f not in inc else None
            if not name:  # the root, or no module: the whole-crate baseline
                mods = None
                break
            mods.add(name)
        out.append(f"{i}={','.join(sorted(mods or ()))}")
    return out


# tools/bar.sh has no controls step (planted controls run after the merge), so nothing runs the plan made from here on
# (--controls-budget, controls_run=). It is written for such a step.
# A crate's baseline in a controls step: verus-mutants first verifies the crate without its controls
# (`baseline_command`). The step skips it for a crate that the same run's Verus step verified (the premerge-verified
# profile of .verus-mutants.toml: the same crate on the same tree, so the baseline could only repeat that result):
# such a crate's baseline costs nothing here (plan_controls' `verified`). Any other crate (one whose only change is its
# control file, or whose edits are tests only) pays the premerge profile's baseline, `cargo verus focus -p` of the
# crate alone. Measured over 77 crate runs of 49 pre-merge bars on the pool (wall time minus the controls'
# own seconds): median 40 s for a run's first crate and 55 s for a later one, 90th percentile 86 s and 105 s; a later
# crate is no cheaper (each verifies its own crate whole), so one constant serves both. Those baselines were 4,167 s
# of the step's 7,266 s.
CONTROL_BASELINE_S = 90  # a crate whose baseline runs, with no record of this slot (or the table's, if larger)
CONTROL_HISTORY = 5  # baselines kept per crate in the slot record; the estimate is their median
# The seconds per control: the slowest control of each of the crate's last CONTROL_RUNS runs in this slot, the
# largest of them. Over 421 controls, the last run's slowest alone predicted 57% (actual/predicted median
# 0.92, 90th percentile 2.03: a control run beside the bar's test step takes about twice as long); the largest of the
# last 3 runs predicted 75% (median 0.77, 90th percentile 1.43).
CONTROL_RUNS = 3
# A crate this slot has no record of: CONTROL_UNRECORDED_S a control, or the table's 90th percentile when larger. The
# table's figures come from coral-main-verus's build-mode shards and run far under the bar's (coral-clean-serve: 7 s
# there, 38 s median and 52 s 90th percentile over 22 controls in the bar); 25 of serve's controls estimated at 7 s
# each took 633 s in one bar. 50 s is about the slowest crate's 90th percentile (610 bar controls: median 9 s, 90th
# percentile 21 s overall), so a crate's first run in a slot is cautious and its record sizes the next.
CONTROL_UNRECORDED_S = 50


def control_secs_record(text: str) -> tuple[list[float], list[float]]:
    """A slot record (bar-control-secs/<crate>, written after a controls step): its first field, the
    slowest control of each of the crate's last runs, comma-separated, newest last (an older record holds one
    number), then the crate's measured baselines, newest last. Raises ValueError or IndexError on a malformed one."""
    fields = text.split()
    return [float(x) for x in fields[0].split(",")], [float(x) for x in fields[1:]]


def load_control_costs(tsv: Path | None, secs_dir: Path | None) -> dict[str, tuple[float | None, float, float | None]]:
    """crate -> (the table's baseline seconds or None, seconds per control, this slot's baseline or None).
    The table is ci/main_verus_costs.tsv (the watcher's controls jobs: baseline, 90th-percentile control). This build
    slot's record secs_dir/<crate> (control_secs_record) overrides the seconds per control (the table's, but at least
    CONTROL_UNRECORDED_S) with the largest of its last CONTROL_RUNS runs' slowest controls, and gives the slot's baseline as the median of its measured baselines (each a
    run's wall time for the crate minus its controls' seconds, recorded only when the baseline ran). Unreadable input
    reads as no record."""
    out: dict[str, tuple[float | None, float, float | None]] = {}
    try:
        for line in (tsv.read_text().splitlines() if tsv else ()):
            parts = line.split("\t")
            if line.strip() and not line.startswith("#") and len(parts) == 3:
                out[parts[0]] = (float(parts[1]), max(float(parts[2]), CONTROL_UNRECORDED_S), None)
    except (OSError, ValueError):
        pass
    if secs_dir and secs_dir.is_dir():
        for f in secs_dir.iterdir():
            try:
                per, bases = control_secs_record(f.read_text())
                bases = sorted(bases)
                slot = None if not bases else (bases[(len(bases) - 1) // 2] + bases[len(bases) // 2]) / 2
                out[f.name] = (out.get(f.name, (None,))[0], max(1.0, *per[-CONTROL_RUNS:]), slot)
            except (OSError, ValueError, IndexError):
                pass
    return out


def plan_controls(tiers: list[list[str]], crate_of: dict[str, str],
                  costs: dict[str, tuple[float | None, float, float | None]],
                  budget: float | None, unknown_s: float = CONTROL_UNRECORDED_S,
                  always: list[str] = (),
                  verified: Collection[str] = ()) -> tuple[list[str], list[tuple[str, float]], float]:
    """Which selected controls run within `budget` seconds (None: all), after the `always` ones (they run whatever the
    budget, and their seconds count against it), tier by tier (sites first), cheapest first within a tier. A control
    costs its crate's seconds per control (`costs`, else unknown_s: CONTROL_UNRECORDED_S), and the first control of a
    crate also pays the crate's baseline: nothing for a crate in `verified` (the run's Verus step verifies it,
    so the controls step skips its baseline), else this slot's measured baseline when recorded, else the
    table's baseline or, if larger, CONTROL_BASELINE_S. The crates run in the order of the returned
    list. A control that does not fit is left, and later cheaper ones still may run. Returns (the ids to run, in run
    order; (id, estimated seconds) of those left; the estimated seconds taken)."""
    def per(c: str) -> float:
        return costs.get(c, (None, unknown_s, None))[1]

    def base(c: str) -> float:
        if c in verified:
            return 0.0
        table, _, slot = costs.get(c, (None, 0, None))
        if slot is not None:
            return slot
        return max(table or 0, CONTROL_BASELINE_S)
    run: list[str] = []
    left: list[tuple[str, float]] = []
    paid: list[str] = []
    used = 0.0
    for n, tier in enumerate([[i for i in always if i in crate_of], *tiers]):
        for i in sorted(tier, key=lambda i: (per(crate_of[i]), base(crate_of[i]), crate_of[i], i)):
            if i in run:
                continue
            c = crate_of[i]
            s = per(c) + (0 if c in paid else base(c))
            if n == 0 or budget is None or used + s <= budget:
                used += s
                if c not in paid:
                    paid.append(c)
                run.append(i)
            else:
                left.append((i, s))
    return run, left, used


# The profiles a controls step picks by: a crate that the Verus step verified skips its baseline only in a tree whose
# .verus-mutants.toml defines both.
CONTROL_PROFILES = ("[planted_features.profiles.premerge]", "[planted_features.profiles.premerge-verified]")


def skips_verified_baselines(ws: Path) -> bool:
    """Whether a controls step skips the baseline of a crate the Verus step verified: the tree's
    .verus-mutants.toml holds both CONTROL_PROFILES lines (an unreadable file: no)."""
    try:
        lines = set((ws / MUTANTS_CONFIG).read_text().splitlines())
    except OSError:
        return False
    return all(h in lines for h in CONTROL_PROFILES)


def test_only_crates(sel: list[dict], ws_rel: str, changed: list[str], skip: Collection[str] = ()) -> list[str]:
    """The verified crates of `sel` (has_verus and `verify`; not those in `skip`, the readers) with a changed file under
    their tests/, benches/ or examples/ and none elsewhere under the crate's directory: Verus verifies the library, so
    tools/bar.sh's verus step leaves them out (`verus_test_only=`), and their controls pay their baseline."""
    out = []
    for c in sel:
        if not (has_verus(c) and c["verify"]) or c["name"] in skip:
            continue
        mine = [p[len(ws_rel) + len(c["rel"]) + 2:] for p in changed if p.startswith(f"{ws_rel}/{c['rel']}/")]
        mine = [p for p in mine if not unpackaged(c, p)]
        tests = [p for p in mine if p.split("/", 1)[0] in ("tests", "benches", "examples")]
        if tests and len(tests) == len(mine):
            out.append(c["name"])
    return out


TEST_DIRS = ("tests", "benches", "examples")
_COMPILED_IN = re.compile(r'#\s*!?\[\s*path\s*=\s*"([^"]+)"\s*\]|\binclude\s*!\s*\(\s*"([^"]+)"')


# `impl <trait> for`, the trait's name in group 1; and the traits of std, whose impls no Verus cfg changes. A trait
# missing here only costs a build.
_IMPL_FOR = re.compile(r"^\s*(?:unsafe\s+)?impl\b(?:\s*<[^{;]*?>)?\s+([\w:$]+)(?:\s*<[^{;]*?>)?\s+for\b", re.M)
_STD_TRAITS = frozenset("""Add AsRef Borrow BufRead Clone Copy Debug Default Deref DerefMut Display Drop Eq Error Extend Fn
    FnMut FnOnce From FromIterator FromStr Hash Hasher Index IndexMut Into IntoIterator Iterator Ord PartialEq PartialOrd Read
    Send Sub Sync TryFrom TryInto Write""".split())


def _compiled_from(c: dict, start: Collection[Path]) -> dict[Path, str]:
    """`start` and every file outside the crate they compile in (`#[path = ".."] mod x;`, `include!`, then the `mod x;`
    files beside such a file) -> its code in a build without tests: no comment, string or item under a false cfg. An
    unreadable target maps to "" (its name is still known)."""
    root = Path(c["dir"])
    enabled = default_features(root / "Cargo.toml")
    out: dict[Path, str] = {}
    todo = list(start)
    while todo:
        f = todo.pop()
        if f in out:
            continue
        out[f] = ""
        if not f.is_file():
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        out[f] = code = ungated(text, enabled, test=False)[0]
        for m in _COMPILED_IN.finditer(COMMENT.sub(_blank, text)):
            # ungated blanks what a false cfg covers, the attribute included: one it kept is compiled
            if code[m.start():m.start() + 1].strip():
                todo.append(Path(os.path.normpath(f.parent / (m.group(1) or m.group(2)))))
        if not f.is_relative_to(root):
            for x in re.findall(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", code):
                todo += [g for g in (f.parent / f"{x}.rs", f.parent / x / "mod.rs") if g.is_file()]
    return out


def plain_verus_crates(cs: list[dict], ws_rel: str, changed: list[str]) -> list[str]:
    """verus_plain=: the crates coral-main-verus builds under Verus that Verus does not verify (has_verus, `verify = false`)
    in which the diff may break what only Verus's cfg shows: an impl that lacks a trait's spec fn (E0046). So: an
    edited file of the library or a binary (not tests/, benches/, examples/, not `#[cfg(test)]` code), or a file it compiles
    in, holds an impl of a trait that is not std's. Any other edit gives main's build nothing plain cargo does not check, and
    the build is not free: such crates sit on top of the whole workspace."""
    pre = "" if ws_rel in ("", ".") else ws_rel + "/"
    mine = {p[len(pre):] for p in changed if p.startswith(pre) and p.endswith(".rs")}
    out = []
    for c in cs:
        if not mine or c["verify"] or not has_verus(c):
            continue
        root = Path(c["dir"])
        built = [f for f in rust_files(root) if f.relative_to(root).parts[0] not in TEST_DIRS]
        edited = [f for f in built if f"{c['rel']}/{f.relative_to(root).as_posix()}" in mine]
        far = [f for f in _compiled_from(c, built) if posixpath.normpath(posixpath.join(
            c["rel"], os.path.relpath(f, root).replace(os.sep, "/"))) in mine and not f.is_relative_to(root)]
        if any({t.split("::")[-1] for t in _IMPL_FOR.findall(code)} - _STD_TRAITS
               for code in _compiled_from(c, edited + far).values()):
            out.append(c["name"])
    return out


def root_manifest_scope(old: str | None, new: str | None, cs: list[dict]) -> set[str] | None:
    """The crates a workspace-root Cargo.toml edit reaches, or None when the edit is workspace-wide (see
    root_manifest_lines). Selected: the crates under an added or removed `members` entry, the crates an added, removed
    or re-pathed dependency entry names, the crates that depend on a removed or re-pathed one (they must still
    build), and the crates whose own profile tables change. A profile table of a package that is no crate of the
    workspace is workspace-wide."""
    lines = root_manifest_lines(old, new)
    if lines is None:
        return None
    members, deps, out = lines
    if not out <= {c["name"] for c in cs}:
        return None
    for pat in members:
        parts = pat.split("/")
        out |= {c["name"] for c in cs if len(c["rel"].split("/")) == len(parts)
                and all(fnmatch.fnmatchcase(x, p) for x, p in zip(c["rel"].split("/"), parts))}
    for name, (gone, added) in deps.items():
        pkgs = {f.get("package", name) for f in (gone, added) if f is not None}
        out |= {c["name"] for c in cs if c["name"] in pkgs}
        if gone is not None:  # removed or re-pathed: the crates depending on it must still build
            out |= {c["name"] for c in cs if pkgs & set(c["deps"])}
    return out


def build_inert(path: str, ws_rel: str, cs: list[dict] = ()) -> bool:
    """A path that selects every crate (REPO_WIDE, WORKSPACE_WIDE) but changes no crate's build and nothing a built
    binary reads: a workflow under .github/workflows/ (it says how Verus and the controls run, not what compiles), a
    script (.py, .sh) under the workspace's tools/ outside every crate (no build script or include reads one,
    table_errors; a crate whose test runs one is a test of the script), or any other file there that no crate's build
    script names (tools_build_read: lint and cost tables such as legacy_refs.tsv). A file there that a crate's source
    includes is that crate's build input alone: select() takes the
    crates including it by name, plus their dependents, so it does not select every crate. select(build=True) skips
    all of these as build-wide inputs. A tools/ file outside every crate is never a crate's own file, so a run-time read of one is a test input
    (declared reads, config/consumers), not a build input."""
    if path.startswith(".github/workflows/"):
        return True
    if not path.startswith((ws_rel + "/tools/", ws_rel + "/config/")):
        return False
    rel = path[len(ws_rel) + 1:]
    return path.endswith((".py", ".sh")) or (not path.endswith(".rs") and rel not in BUILD_ENV
                                             and rel not in tools_build_read(cs, rel))


# tools/ files outside every crate that change the build environment though no build script names them: the image puts
# the tools lint-tools.env pins on PATH (ci/in-image.sh).
BUILD_ENV = ("tools/lint-tools.env",)
# Its lines that no build and no proof reads: the pins of the lint, of the layer check, of the mutation tool and of the formatter. Every other line counts for every crate, one that is
# new here too (verus-lint-impls judges the impls that Verus skips, so its pin and its compiler's are among them).
# A value is a commit or an address and nothing behind it but a comment: lint.sh reads the file as a script, in a proof run too.
NO_BUILD_PIN = re.compile(r"(?:(?:CARGO_STRATA|VERUS_MUTANTS)_(?:GIT|REV)|VERUS_LINT_REV|VERUSFMT_(?:VERSION|URL|SHA256))=[\w./:-]*\s*(?:#.*)?|\s*(?:#.*)?")


def build_pins(text: str | None) -> list[str] | None:
    """The lines of BUILD_ENV's file that reach a build or a proof."""
    return None if text is None else [ln for ln in text.splitlines() if not NO_BUILD_PIN.fullmatch(ln)]


_BUILD_READ: dict[tuple, list[str]] = {}


def tools_build_read(cs: list[dict], rel: str) -> set[str]:
    """{rel} when a crate's build script may read workspace-relative tools/ file `rel`: a build.rs beside a crate's
    Cargo.toml has a string literal naming its file name or one of its directories (`tools`, `tools/kbuild`: a build
    script that reads the directory); else empty. What a build script does with the file is not known, so it stays an
    input of every build; a source that includes it (included_files) selects its own crate instead."""
    key = tuple(sorted(str(c["dir"]) for c in cs))
    if key not in _BUILD_READ:
        lits = []
        for c in cs:
            b = Path(c["dir"]) / "build.rs"
            if b.is_file():
                lits += [posixpath.normpath(x).lstrip("./").replace("../", "") for x in
                         string_literals(b.read_text(encoding="utf-8", errors="replace")) if x]
        _BUILD_READ[key] = lits
    parts = rel.split("/")
    dirs = {"/".join(parts[:i]) for i in range(1, len(parts))}
    name = parts[-1]
    for x in _BUILD_READ[key]:
        x = x.rstrip("/")
        if x == name or x.endswith("/" + name) or x in dirs or any(x.endswith("/" + d) for d in dirs):
            return {rel}
    return set()


def exec_data_crates(rows: list[tuple[str, list[str]]], path: str) -> set[str]:
    """The crates the [exec_data] rows of config/consumers/ name for a changed (repository-relative) path: crates that
    compile the file in or read it only from exec code with no ensures and no spec use, so an edit of it cannot move
    their Verus result or their dependents' build. select() does not select them through the file (their tests run as
    consumer tests, extra_tests=)."""
    return {c for glob, names in rows if fnmatch.fnmatchcase(path, glob) for c in names}


def select(cs: list[dict], ws_rel: str, changed: list[str], gone: list[str] = (),
           dependents: bool = True, root: set[str] | None = None, build: bool = False,
           exec_data: list[tuple[str, list[str]]] = ()) -> tuple[bool, list[dict]]:
    """(full, affected crates) for repo-relative `changed` paths; `gone` lists deleted crates' dirs (deleted_crates).
    Without `dependents`, only the crates owning a changed file: no reverse dependencies, and a workspace-wide or
    shared build input selects nothing. `root` is root_manifest_scope's result for a changed workspace-root
    Cargo.toml: a set makes that file select those crates (plus, with `dependents`, theirs) instead of every crate.
    With `build`, a workspace-wide or shared input that is build_inert selects nothing (a crate owning, including or
    declaring a read of it is still selected): the scope of what a build can see
    (--compile-dependents). A crate an `exec_data` row names for a changed path (exec_data_crates) is not selected by
    including or declaring a read of that path: only by its own files. Without declared-reads.toml
    (DECLARED_READS_MISSING) everything is selected."""
    if DECLARED_READS_MISSING:
        return True, cs
    owners: set[str] = set()
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)  # a nested crate owns its own files
    includers: dict[str, set[str]] | None = None  # workspace-relative file -> crates that include it (lazy)
    for path in changed:
        if inert(path):
            continue
        if any(path == w or path.startswith(w + "/") for w in REPO_WIDE):
            if not dependents or (build and build_inert(path, ws_rel, cs)):
                continue
            return True, cs
        if not (path == ws_rel or path.startswith(ws_rel + "/")):
            continue
        rel = path[len(ws_rel) + 1:]
        if any(rel.startswith(g + "/") for g in gone):
            continue
        if includers is None:
            includers = {}
            for c in cs:
                for inc in included_files(c):
                    includers.setdefault(inc, set()).add(c["name"])
        narrow = exec_data_crates(exec_data, path)  # exec-only data readers: their tests only (extra_tests=)
        owners |= includers.get(rel, set()) - narrow  # a crate compiling this file in, from outside its own directory
        # a crate reading this file at run time (read_dir, fs::read), declared as `[package.metadata.coral] reads`
        # (`.` is the whole workspace: a crate whose tests read or build against all of it)
        owners |= {c["name"] for c in cs if c["name"] not in narrow
                   and any(r == "." or rel == r or rel.startswith(r + "/") for r in c.get("reads", ()))}
        if rel == "Cargo.toml" and root is not None:  # a scoped root manifest edit (root_manifest_scope)
            owners |= root
            continue
        owner = next((c for c in ordered if rel.startswith(c["rel"] + "/")), None)
        if owner is not None:  # a crate's own file, even under tools/, reaches only it and its dependents
            if not unpackaged(owner, rel[len(owner["rel"]) + 1:]):  # data beside a package-scoped crate: nothing
                owners.add(owner["name"])
        elif dependents and any(rel == w or rel.startswith(w + "/") for w in WORKSPACE_WIDE):
            if build and build_inert(path, ws_rel, cs):
                continue
            return True, cs
    if not dependents:
        return False, [c for c in cs if c["name"] in owners]
    seen = owners | reverse_dependencies(cs, owners)
    return False, [c for c in cs if c["name"] in seen]


def compile_dependents(cs: list[dict], ws_rel: str, changed: list[str], gone: list[str] = (),
                       root: set[str] | None = None,
                       exec_data: list[tuple[str, list[str]]] = ()) -> tuple[bool, list[dict]]:
    """(full, crates): the crates whose build the diff can change but whose own files it does not edit, the set
    ci/fresh_main_check.py asks for, beyond the edited crates the bar checks. The edited
    crates own or include a changed file (a run-time read declared in `reads` changes no build, so a reader is
    neither edited nor a seed); the result is their reverse dependencies. full: a build-wide input changed (a
    workspace-wide or shared input that is not build_inert: a manifest, the lock, .cargo, the toolchain, the CI image,
    a tools/ file outside every crate that a build script names), and the result is every crate. A diff touching no
    compile input of any crate gives (False, [])."""
    noreads = [dict(c, reads=()) for c in cs]
    full, sel = select(noreads, ws_rel, changed, gone, dependents=True, root=root, build=True, exec_data=exec_data)
    if full:
        return True, cs
    _, edited = select(noreads, ws_rel, changed, gone, dependents=False, root=root, build=True, exec_data=exec_data)
    own = {c["name"] for c in edited}
    keep = {c["name"] for c in sel} - own
    return False, [c for c in cs if c["name"] in keep]


def compile_full_cause(cs: list[dict], ws_rel: str, changed: list[str], gone: list[str] = (),
                       root: set[str] | None = None) -> str:
    """Why compile_dependents selected every crate: the first changed path that alone makes it do so (a manifest, the
    lock, the toolchain pin, ...), or "declared-reads.toml missing"; "" when no single path does."""
    if DECLARED_READS_MISSING:
        return "declared-reads.toml missing"
    noreads = [dict(c, reads=()) for c in cs]
    return next((p for p in changed if select(noreads, ws_rel, [p], gone, dependents=True, root=root, build=True)[0]),
                "")


def reverse_dependencies(cs: list[dict], names: set[str]) -> set[str]:
    """The crates depending on one of `names`, directly or through others (reverse dependencies), less `names`."""
    rdeps: dict[str, set[str]] = {c["name"]: set() for c in cs}
    for c in cs:
        for d in c["deps"]:
            if d in rdeps:
                rdeps[d].add(c["name"])
    todo, seen = list(names), set(names)
    while todo:
        for r in rdeps.get(todo.pop(), ()):
            if r not in seen:
                seen.add(r)
                todo.append(r)
    return seen - set(names)


# A path literal that steps out of the crate in a way run_time_read_paths can place: an optional leading format
# placeholder (the manifest directory, as in `format!("{}/../x", env!("CARGO_MANIFEST_DIR"))`), an optional `/`, one
# or more `..` components, then a rest (cut at its first `{`: a placeholder filled at run time).
PLACED = re.compile(r'^(?:\{[A-Za-z_]*\})?/?((?:\.\./)*\.\.)(/.*)?$', re.S)


def string_literals(t: str) -> list[str]:
    """The contents of the Rust string literals in `t` ("..", b"..", r#".."#), comments and char literals skipped."""
    out, i, n = [], 0, len(t)
    while i < n:
        ch = t[i]
        if t.startswith("//", i):
            j = t.find("\n", i)
            i = n if j < 0 else j
        elif t.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if t.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif t.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
        elif ch == '"':
            j = i + 1
            while j < n and t[j] != '"':
                j += 2 if t[j] == "\\" else 1
            out.append(t[i + 1:j])
            i = j + 1
        elif ch == "'":
            if t.startswith("\\", i + 1):
                j = t.find("'", i + 3)
                i = n if j < 0 else j + 1
            elif i + 2 < n and t[i + 2] == "'":
                i += 3
            else:
                i += 1  # a lifetime or label
        elif ch.isalnum() or ch == "_":
            j = i
            while j < n and (t[j].isalnum() or t[j] == "_"):
                j += 1
            raw = re.match(r'(#*)"', t[j:j + 256]) if t[i:j] in ("r", "br", "cr") else None
            if raw:  # a raw string: no escapes, ends at the quote followed by as many `#`s
                start = j + len(raw.group(0))
                end = t.find('"' + raw.group(1), start)
                end = n if end < 0 else end
                out.append(t[start:end])
                i = end + 1 + len(raw.group(1))
            else:  # b"..", c"..": the next turn reads the string
                i = j
        else:
            i += 1
    return out


def run_time_read_paths(c: dict, exists) -> set[str] | None:
    """The workspace-relative paths the crate reads under, out of its own directory, at run time. A crate none of whose
    .rs files names CARGO_MANIFEST_DIR outside include_str!/include_bytes!/include! reads nothing out of itself (an
    empty set). Otherwise every string literal of every one of its files with a `..` path component counts (a path
    can be assembled across files: a `const DIR: &str = "../../x"` in one, `env!("CARGO_MANIFEST_DIR")` joined with
    it in another), read from the crate directory up to its first run-time placeholder; literals inside include*!
    are left out (their files select the includer at compile time). None when the reads cannot be placed: a file
    walks up with `.parent()` or `.ancestors()`, a literal holds a `..` component in another form (`a/../b`), or it
    resolves out of the workspace or to a path `exists` denies (a literal joined to a base other than the crate
    directory, such as `manifest.join("tests").join("../../x")` or a `#[path]` module relative to its file, resolves
    to the wrong place, which then does not exist). A crate's tests can so read a dependency's sources (a layout test
    over its files), which the declared-reads rule (config/lint-rules/declared-reads.toml) lets it leave out of `reads`."""
    texts = [INCLUDE.sub("", f.read_text(encoding="utf-8", errors="replace")) for f in rust_files(c["dir"])]
    if not any("CARGO_MANIFEST_DIR" in t for t in texts):
        return set()
    out: set[str] = set()
    for t in texts:
        if ".parent()" in t or ".ancestors()" in t:
            return None
        for lit in string_literals(t):
            if ".." not in lit.split("/"):
                continue  # no path step-out: `...`, `0..n`, `[..]`
            m = PLACED.match(lit)
            if m is None:
                return None
            rest = m.group(2) or ""
            cut = "{" in rest
            rest = rest.split("{", 1)[0]
            if ".." in rest.split("/"):
                return None
            path = m.group(1) + rest
            if cut and not path.endswith("/"):  # the last component is partly filled at run time: read its directory
                path = posixpath.dirname(path)
            p = posixpath.normpath(posixpath.join(c["rel"], path))
            if p == ".." or p.startswith("../") or not exists(p):
                return None
            out.add(p)
    return out


def overlaps(a: str, b: str) -> bool:
    """Whether a read under workspace path `a` can reach a file under `b`, or the reverse: one holds the other."""
    return a == b or a == "." or b == "." or a.startswith(b + "/") or b.startswith(a + "/")


def reader_dependents(cs: list[dict], edited: list[dict], exists=None, changed: list[str] | None = None) -> list[dict]:
    """The reverse dependencies of the `edited` crates whose files read out of the crate at run time
    (run_time_read_paths) under a path that holds, or lies in, an edited crate's directory, or that cannot be placed:
    their tests can check the edited crates' files (affected.py --edited folds
    them into `extra_tests=`). A reader placed elsewhere (a kernel litmus crate reading std/kernels/.. manifests) sees
    the edited crates only through their compiled code, as do the rest of the reverse dependencies: those are left to
    the post-merge whole-workspace tests, after clippy has built them. With `changed` (the workspace-relative changed
    paths), a placed reader counts only when a changed path lies under one of its read paths: it reads nothing else
    out of its crate, so an edit beside them (vendored kernel sources in std/kernels/h100, which the litmus
    crates' manifest reads lie in) changes nothing it reads. `exists(path)` says whether a workspace-relative path
    exists (default: under the workspace root found from each crate's directory)."""
    names = {c["name"] for c in edited}
    rd = reverse_dependencies(cs, names)
    out = []
    for c in cs:
        if c["name"] not in rd:
            continue
        if exists is None:
            root = c["dir"].parents[len(c["rel"].split("/")) - 1]
            paths = run_time_read_paths(c, lambda p, root=root: (root / p).exists())
        else:
            paths = run_time_read_paths(c, exists)
        if paths is not None and changed is not None:
            paths = {p for p in paths if any(p == "." or f == p or f.startswith(p + "/") for f in changed)}
        if paths is None or any(overlaps(p, e["rel"]) for p in paths for e in edited):
            out.append(c)
    return out


def lib_files(c: dict):
    """The crate's library sources: its .rs files outside tests/, benches/ and examples/ and other than build.rs (what
    `cargo verus build` verifies)."""
    for f in rust_files(c["dir"]):
        rel = f.relative_to(c["dir"]).as_posix()
        if rel != "build.rs" and rel.split("/", 1)[0] not in ("tests", "benches", "examples"):
            yield f


CONTRACT_ITEMS = Path(__file__).resolve().parent / "contract_items.py"


def _contract_items(path: Path = CONTRACT_ITEMS, from_main=_main_copy):
    """tools/contract_items.py as a module: the tree's copy, else origin/main's (the build pools run main's affected.py
    on pull requests based on an older main, whose tree predates the file). Raises when neither loads."""
    import types
    text = path.read_text() if path.is_file() else from_main(path)
    if text is None:
        raise ImportError(f"{path.name} is absent here and on origin/main")
    mod = types.ModuleType("contract_items")
    exec(compile(text, str(path), "exec"), mod.__dict__)  # noqa: S102 -- the repository's own tool source
    return mod


def contract_dependents(cs: list[dict], ws_rel: str, changed: list[str], edited: list[dict], texts,
                        judge=None, narrowed: list | None = None,
                        narrow=None, ws: Path | None = None, items_only: bool = False) -> tuple[list[str], list[dict]]:
    """The dependents to verify for a change of a verification contract (contract_items.py): for each
    edited verified crate, the verified crates depending on it (directly or not) whose library sources name an item
    whose contract the diff changes. (the changed items as `crate:name`, or `crate:*` when a change cannot be judged
    and every verified dependent is kept; the dependents, not already in `edited`, in dependency order.)
    `items_only`: the changed items alone, no dependents (looking for what a deletion can still break is most of the
    time on a large diff).
    `texts(path)` gives a repository-relative file's (merge-base, head) texts. Fails closed: an error reading a file
    or loading the judge keeps every verified dependent of the crate.
    Narrowed visibility (contract_items.spec_narrowings, `narrow`): when the diff makes a spec fn's body or name, a
    broadcast lemma or a broadcast group member less visible to other crates, every verified dependent of the crate is
    kept whatever it names, since a proof can unfold a spec fn reached through another fn's ensures.
    `narrowed`, when given, receives one (crate, [narrowed items], [dependents kept]) per such crate; those dependents
    are to be verified whatever the budget. A judge without spec_narrowings (a tree predating it) uses origin/main's;
    with neither, the crate's narrowing is unknown and reads as narrowed (fail closed).
    Deleted items (removal_bound): when every narrowing of a crate is the deletion of a free spec fn or broadcast lemma
    and no source of the tree (the crates of `cs`, plus every .rs file under `ws`) can still resolve to any deleted
    free fn of the crate, the deletion keeps only the crates whose changed files named one at the base, not every
    verified dependent, and the deleted names leave the caller search (a same-named item elsewhere is not a caller).
    Moves (contract_items.moves, moved_items): an item a crate deletes and another edited crate adds unchanged is
    neither a narrowing nor a changed contract of the first crate: a caller that names it edited its imports, so its
    crate is edited and verified anyway. A crate split keeps only the crates whose imports changed."""
    try:
        ci = _contract_items()
        judge, find = judge or ci.changed_contracts, ci.find
    except Exception as e:  # noqa: BLE001 -- a missing or broken judge must select more, never fail selection
        print(f"affected: contract judge unavailable ({e}): every verified dependent of an edited crate", file=sys.stderr)
        judge, ci = None, None
    # Only the tree's own judges take `moved` (moves between crates); an injected or older one sees no moves.
    ci_judge = getattr(ci, "changed_contracts", None) if hasattr(ci, "moves") else None
    ci_narrow = getattr(ci, "spec_narrowings", None) if hasattr(ci, "moves") else None
    if narrow is None:
        narrow = getattr(ci, "spec_narrowings", None)
        if narrow is None:
            try:
                narrow = _contract_items(Path("/nonexistent/contract_items.py"),
                                         lambda _: _main_copy(CONTRACT_ITEMS)).spec_narrowings
            except Exception:  # noqa: BLE001 -- unknown narrowing reads as narrowed
                narrow = None
    verified = {c["name"] for c in cs if c["verify"] and has_verus(c)}
    rdeps: dict[str, set[str]] = {c["name"]: set() for c in cs}
    for c in cs:
        for d in c["deps"]:
            if d in rdeps:
                rdeps[d].add(c["name"])
    by_name = {c["name"]: c for c in cs}
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)
    taken = {c["name"] for c in edited}
    items: list[str] = []
    keep: set[str] = set()
    moved = moved_items(ci, edited, changed, ws_rel, ordered, texts)
    renames = moved.renames if moved is not None else set()
    for c in edited:
        if c["name"] not in verified:
            continue
        out_c = moved.by_crate.get(c["name"], set()) if moved is not None else set()
        if out_c:
            print(f"affected: {c['name']} moves {len(out_c)} items unchanged to another edited crate "
                  f"({', '.join(sorted(m[0][-1] for m in out_c)[:8])}{' ..' if len(out_c) > 8 else ''}): "
                  f"not a narrowing, not searched for callers (a caller that names them edited its imports)",
                  file=sys.stderr)
        c_judge = ((lambda o, n, _m=out_c: judge(o, n, moved=_m, renames=renames))
                   if (out_c or renames) and ci_judge is not None and judge is ci_judge else judge)
        c_narrow = ((lambda ps, _m=out_c: narrow(ps, moved=_m))
                    if out_c and ci_narrow is not None and narrow is ci_narrow else narrow)
        todo, seen, gone = [c["name"]], set(), set()
        while todo:
            for r in rdeps[todo.pop()]:
                if r not in seen:
                    seen.add(r)
                    todo.append(r)
        cands = sorted((seen & verified) - taken)
        names: set[str] | None = set()
        pairs: list[tuple[str | None, str | None]] = []
        own: list[tuple[str, str | None, str | None]] = []  # (crate-relative path, base, head) of c's library files
        for path in changed:
            rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
            if rel is None or not rel.endswith(".rs"):
                continue
            owner = next((o for o in ordered if rel.startswith(o["rel"] + "/")), None)
            sub = rel[len(c["rel"]) + 1:]
            if owner is not c or sub == "build.rs" or sub.split("/", 1)[0] in ("tests", "benches", "examples"):
                continue
            try:
                both = texts(path)
                pairs.append(both)
                own.append((sub, *both))
                got = c_judge(*both) if c_judge is not None else None
            except Exception as e:  # noqa: BLE001 -- fail closed
                print(f"affected: contract judge failed on {path} ({e})", file=sys.stderr)
                got = None
            if got is None:
                print(f"affected: {path}: a change the contract judge cannot read; every verified dependent of "
                      f"{c['name']}", file=sys.stderr)
                names = None
                break
            names |= got
        if items_only:
            items += [f"{c['name']}:*"] if names is None else [f"{c['name']}:{n}" for n in sorted(names)]
            continue
        if names is not None and pairs:
            try:
                nar = c_narrow(pairs) if c_narrow is not None else None
            except Exception as e:  # noqa: BLE001 -- fail closed
                print(f"affected: visibility judge failed on {c['name']} ({e})", file=sys.stderr)
                nar = None
            if nar is None:
                nar = ["(visibility change not judged)"]
            if nar:
                bound = removal_bound(cs, c, own, nar, changed, ws_rel, texts, ci, ws, moved=out_c)
                if bound is not None:
                    gone, namers = bound
                    namers = sorted((namers & verified) - taken)
                    print(f"affected: {c['name']} deletes {' '.join(sorted(gone))}, which no source of the tree can "
                          f"still name: kept the crates naming one at the base: {' '.join(namers) or 'none'} "
                          f"(not every verified dependent)", file=sys.stderr)
                    keep |= set(namers)
                    nar = []
            if nar and narrowed is not None:
                narrowed.append((c["name"], nar, cands))
            if nar:
                print(f"affected: {c['name']} narrows spec visibility ({'; '.join(nar)}): every verified dependent "
                      f"kept: {' '.join(cands) or 'none'}", file=sys.stderr)
                keep |= set(cands)
        if names is None:
            items.append(f"{c['name']}:*")
            keep |= set(cands)
            if narrowed is not None and cands:
                narrowed.append((c["name"], ["(change not judged)"], cands))
            continue
        items += [f"{c['name']}:{n}" for n in sorted(names)]
        search = names - gone  # a deleted name no source can resolve to has no caller left
        if not search or not cands:
            continue
        for d in cands:
            text = "\n".join(COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace"))
                             for f in lib_files(by_name[d]))
            hit = find(search, text)
            if hit:
                print(f"affected: {d} names a changed contract of {c['name']}: {hit!r}", file=sys.stderr)
                keep.add(d)
    return items, dep_order([by_name[n] for n in sorted(keep)])


OUTSIDE = "tests/external"  # the crates of authors from outside: a workspace of their own, whose members are its folders


def outside_crates(ws: Path) -> list[dict] | None:
    """Each folder below tests/external with a manifest, as tools/external_build.sh takes them: no list names them. `stands`: the
    folders, relative to `ws`, that its path dependencies lead to, those for tests alone left out, for Verus builds none of
    them. A manifest that does not parse counts as one that asks for Verus and leads to no crate (outside_verus names
    it). None on a Python without tomllib."""
    try:
        import tomllib
    except ImportError:
        return None

    def read(f: Path) -> dict | None:
        try:
            return tomllib.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # tomllib's error is a ValueError
            print(f"affected: {f.relative_to(ws).as_posix()} does not parse", file=sys.stderr)
            return None

    if not (ws / OUTSIDE / "Cargo.toml").is_file():
        return []
    shared = ((read(ws / OUTSIDE / "Cargo.toml") or {}).get("workspace") or {}).get("dependencies") or {}
    out = []
    for at, below, files in os.walk(ws / OUTSIDE):
        below[:] = sorted(d for d in below if d != "target" and not d.startswith("."))
        rel = Path(at).relative_to(ws).as_posix()
        if "Cargo.toml" not in files or rel == OUTSIDE:
            continue
        m = read(Path(at) / "Cargo.toml")
        if m is None:
            out.append({"name": rel.rsplit("/", 1)[-1], "rel": rel, "verify": True, "stands": [rel + "/Cargo.toml"]})
            continue
        stands = set()
        for part in (m, *(m.get("target") or {}).values()):
            for dep, d in ((k, v) for kind in ("dependencies", "build-dependencies") for k, v in (part.get(kind) or {}).items()):
                home = rel
                if isinstance(d, dict) and d.get("workspace"):
                    d, home = shared.get(dep), OUTSIDE
                if isinstance(d, dict) and "path" in d:
                    to = d["path"]
                    stands.add(to.removeprefix("CORAL_ROOT/") if to.startswith("CORAL_ROOT/") else posixpath.normpath(posixpath.join(home, to)))
        package = m.get("package") or {}
        verify = ((package.get("metadata") or {}).get("verus") or {}).get("verify")
        out.append({"name": package.get("name", rel), "rel": rel, "verify": verify is True, "stands": sorted(stands)})
    return out


def outside_verus(ws: Path, cs: list[dict], ws_rel: str, changed: list[str] | None, owners: Collection[str] = ()) -> list[dict] | None:
    """The outside crates that Verus has to prove again, each after those that it stands on. `owners`: the crates of the
    workspace `cs` that own one of the repo-relative `changed` paths; None for `changed` is every crate. An outside crate
    is among them when a file of its own changed, or a crate changed that it stands on, directly or through others of
    either workspace. A path that leads to no crate, as after a move, names its crate always: rather one proof too many than
    one that nobody asks for. None: this Python cannot read the manifests."""
    outside = outside_crates(ws)
    if outside is None:
        return None
    lib = [dict(c, deps=c.get("lib_deps", c["deps"])) for c in cs]
    moved = {*owners, *reverse_dependencies(lib, set(owners))}
    hit = {c["rel"] for c in cs if c["name"] in moved}
    inner = sorted(outside, key=lambda c: len(c["rel"]), reverse=True)  # a nested crate owns its own files
    for path in changed or ():
        rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else ""
        if not rel.startswith(OUTSIDE + "/") or inert(path):
            continue
        if rel == f"{OUTSIDE}/Cargo.toml":
            changed = None  # what all of them share
            break
        hit.update([c["rel"] for c in inner if rel.startswith(c["rel"] + "/")][:1])
    homes = {c["rel"] for c in (*cs, *outside)}
    while more := {c["rel"] for c in outside if c["rel"] not in hit
                   and (changed is None or any(d in hit or d not in homes for d in c["stands"]))}:
        hit |= more
    name = {c["rel"]: c["name"] for c in outside}
    return [c for c in dep_order([dict(c, deps=[name[d] for d in c["stands"] if d in name]) for c in outside if c["rel"] in hit])
            if c["verify"]]


def leaf_crates(cs: list[dict], sel: list[dict]) -> list[str]:
    """The crates of `sel` that no workspace crate depends on, through any kind of dependency: nothing outside such a
    crate can name its items. tools/main_drift.py judges a change of one that the shape judge cannot read (`crate:*`)
    by the names the change touches, not by every line main adds to the crate (a macro edit in a test crate would
    fail main-drift on each unrelated test that main adds)."""
    used = {d for c in cs for d in c["deps"] if d != c["name"]}
    return sorted(c["name"] for c in sel if c["name"] not in used)


def shape_reach(cs: list[dict], sel: list[dict], sitems: list[str]) -> str:
    """For each crate with a changed pub item (shape_items=), the selected crates whose code can name it: the crate
    itself and the selected crates depending on it, directly or through others, any dependency kind; as space-separated
    `crate=r1,r2` entries. tools/main_drift.py --reach counts a changed item only in those crates (a dropped field
    `kernel` says nothing of a new `kernel` in a crate that cannot see it)."""
    names = {c["name"] for c in sel}
    out = []
    for e in sorted({it.partition(":")[0] for it in sitems}):
        if any(c["name"] == e for c in cs):
            out.append(f"{e}={','.join(sorted({e} | (reverse_dependencies(cs, {e}) & names)))}")
    return " ".join(out)


def shape_dependents(cs: list[dict], ws_rel: str, changed: list[str], edited: list[dict], texts,
                     judge=None, find=None) -> tuple[list[str], list[dict]]:
    """The direct dependents to compile when the diff changes the shape of a pub item.
    For each edited crate (verified or not), the caller-visible items its changed library files change
    (contract_items.changed_contracts: a pub struct, enum, trait, type alias, const, static or `use` re-export whole, a
    pub fn's signature and clauses; additions of free items do not count), and the workspace crates that depend on it
    directly through a library dependency (`[dependencies]` or `[build-dependencies]`; dev-dependencies and
    dependents of dependents are left to the post-merge jobs) and whose library
    sources name one of those items (contract_items.find). (the changed items as `crate:name`, `crate:*` when a change
    cannot be judged; the dependents, not in `edited`, in dependency order.) Fails closed: a file the judge cannot
    read or a judge that does not load keeps every direct dependent of that crate. A field added to
    a `pub ghost struct` breaks each literal of it in a dependent (E0063), which no build of the edited crate
    shows.
    Re-exported moves (contract_items.moves, then reexported): an item a crate deletes and another edited crate adds
    unchanged, whose old path the first crate still resolves to it through a `pub use`, changes no shape: its type, its
    fields and its methods count nowhere, and the re-export's new binding at the old path is no change either. A move
    without that re-export, or with any edit of the item, counts as before. Else, where types move
    verbatim and are re-exported, every field name (`.kind`, `.args`, ..) is a changed item and
    main-drift fails on main's unrelated lines naming them."""
    ci = None
    if judge is None or find is None:
        try:
            ci = _contract_items()
            judge, find = judge or ci.changed_contracts, find or ci.find
        except Exception as e:  # noqa: BLE001 -- a missing or broken judge must select more, never fail selection
            print(f"affected: shape judge unavailable ({e}): every direct dependent of an edited crate", file=sys.stderr)
            judge = None
    by_name = {c["name"]: c for c in cs}
    direct: dict[str, set[str]] = {c["name"]: set() for c in cs}
    for c in cs:
        for d in c.get("lib_deps", c["deps"]):
            if d in direct and d != c["name"]:
                direct[d].add(c["name"])
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)
    taken = {c["name"] for c in edited}
    items: list[str] = []
    keep: set[str] = set()
    kept = reexported_moves(ci, cs, edited, changed, ws_rel, ordered, texts) \
        if ci is not None and judge is getattr(ci, "changed_contracts", None) else None
    for c in edited:
        cands = sorted(direct.get(c["name"], set()) - taken)
        names: set[str] | None = set()
        out_c = kept.by_crate.get(c["name"], set()) if kept is not None else set()
        came = kept.arrivals(c["name"]) if kept is not None else set()
        if out_c:
            print(f"affected: {c['name']} moves {len(out_c)} items unchanged to another edited crate and re-exports "
                  f"them at their old path ({', '.join(sorted({m[0][-1] for m in out_c})[:8])}"
                  f"{' ..' if len(out_c) > 8 else ''}): no shape change", file=sys.stderr)
        for path in changed:
            rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
            if rel is None or not rel.endswith(".rs"):
                continue
            owner = next((o for o in ordered if rel.startswith(o["rel"] + "/")), None)
            sub = rel[len(c["rel"]) + 1:]
            if owner is not c or sub == "build.rs" or sub.split("/", 1)[0] in ("tests", "benches", "examples"):
                continue
            if sub == "src/main.rs" or sub.startswith("src/bin/"):
                continue  # a binary's items: no other crate can name them
            try:
                if judge is None:
                    got = None
                elif out_c or came or (kept is not None and kept.renames):
                    got = judge(*texts(path), moved=out_c | came, renames=kept.renames,
                                fresh=_fresh(kept, c["name"], sub))
                else:
                    got = judge(*texts(path))
            except Exception as e:  # noqa: BLE001 -- fail closed
                print(f"affected: shape judge failed on {path} ({e})", file=sys.stderr)
                got = None
            if got is None:
                print(f"affected: {path}: a change the shape judge cannot read; every direct dependent of "
                      f"{c['name']}", file=sys.stderr)
                names = None
                break
            names |= got
        if names is None:
            items.append(f"{c['name']}:*")
            keep |= set(cands)
            continue
        items += [f"{c['name']}:{n}" for n in sorted(names)]
        if not names:
            continue
        for d in cands:
            text = "\n".join(COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace"))
                             for f in lib_files(by_name[d]))
            hit = find(names, text)
            if hit:
                print(f"affected: {d} depends on {c['name']} and names a changed pub item: {hit!r}", file=sys.stderr)
                keep.add(d)
    return items, dep_order([by_name[n] for n in sorted(keep)])


# The feature of the programs that only tests/fake-driver/run.sh builds with their code in them (its flag is a cfg).
BY_RUN_SH = "only-by-run-sh"


def gated_targets(c: dict) -> list[dict]:
    """The targets of crate `c` that a feature turns on, without those of BY_RUN_SH: with that feature alone they hold no test."""
    return [t for t in c.get("feature_targets", ()) if BY_RUN_SH not in t["features"]]


# --- Feature-gated targets of dependents (feature_targets): a target with `required-features` is built by no default
# `cargo test` or clippy run, and the pre-merge bar turns on only release-claim. So a function can be
# deleted that such a target still calls, also through a facade, and only main's `features` job sees it (E0599).
MOD_DECL = re.compile(r'(?:#\[\s*path\s*=\s*"([^"]+)"\s*\]\s*)?(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(\w+)\s*;')


def target_files(t: dict) -> list[Path]:
    """A target's own source files: its root file, every .rs file under the directory named for the root beside it
    (tests/<t>/ for tests/<t>.rs; the root's own directory for a main.rs or mod.rs), and the files the root's `mod x;`
    lines name (x.rs or x/mod.rs beside it, a `#[path]` attribute's file, and the directory of each)."""
    root = t["src"]
    out: set[Path] = {root} if root.is_file() else set()
    dirs = [root.parent if root.name in ("main.rs", "mod.rs") else root.parent / root.stem]
    text = root.read_text(encoding="utf-8", errors="replace") if root.is_file() else ""
    for m in MOD_DECL.finditer(COMMENT.sub("", text)):
        if m.group(1):
            f = (root.parent / m.group(1)).resolve()
            out |= {f} if f.is_file() else set()
            dirs.append(f.parent if f.name == "mod.rs" else f.with_suffix(""))
        else:
            out |= {f for f in (root.parent / f"{m.group(2)}.rs",) if f.is_file()}
            dirs.append(root.parent / m.group(2))
    for d in dirs:
        if d.is_dir():
            out |= {f for f in d.rglob("*.rs") if "target" not in f.relative_to(d).parts}
    return sorted(out)


def feature_targets(cs: list[dict], edited: list[dict], sitems: list[str], find=None) -> list[tuple[str, dict, str]]:
    """The feature-gated targets to check when the diff changes the shape of a pub item (shape_items=, `crate:name`
    or `crate:*`): every target with `required-features` of the changed item's crate or of a crate depending on it,
    directly or through others (a facade's re-export reaches it), any
    dependency kind, edited or not (an edited crate's test step skips such a target too), whose own files
    (target_files) name a changed item (contract_items.find). A `crate:*` item, or a judge that does not load, keeps
    every such target of that crate and its dependents (fail closed). (crate, target, what its files named), crates
    and targets in name order."""
    names_by: dict[str, set[str] | None] = {}
    for it in sitems:
        c, _, n = it.partition(":")
        if n == "*" or names_by.get(c, set()) is None:
            names_by[c] = None
        else:
            names_by.setdefault(c, set()).add(n)
    if find is None and any(v is not None for v in names_by.values()):
        try:
            find = _contract_items().find
        except Exception as e:  # noqa: BLE001 -- a missing judge keeps every target
            print(f"affected: shape judge unavailable ({e}): every feature-gated target of a dependent", file=sys.stderr)
    by_name = {c["name"]: c for c in cs}
    hits: dict[tuple[str, str, str], tuple[str, dict, str]] = {}
    for e, names in sorted(names_by.items()):
        if e not in by_name:
            continue
        for r in sorted(reverse_dependencies(cs, {e}) | {e}):
            for t in gated_targets(by_name[r]):
                key = (r, t["kind"], t["name"])
                if key in hits:
                    continue
                if names is None or find is None:
                    hit = f"{e}:*"
                else:
                    hit = find(names, "\n".join(COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace"))
                                                for f in target_files(t)))
                if hit:
                    hits[key] = (r, t, hit)
    return [hits[k] for k in sorted(hits)]


# --- Readers' suites before the merge (reader_tests=): a crate that reads a changed data file at run time but owns no
# changed file (readers=, a declared `reads`; a parked crate whose declared read or include a changed file lies in; an
# [exec_data] crate of the file). Its [premerge] items alone, rows written by hand, would leave the rest of its tests to
# coral-main-tests, though a new key in a declaration can break one whose whole suite takes no time. So a reader whose
# whole suite coral-main-tests records at or under READER_SUITE_S is named to run whole; a costlier one keeps its
# [premerge] items only.
READER_SUITE_S = 10.0


def crate_test_secs(tsv: Path) -> dict[str, float] | None:
    """crate -> its whole test suite's seconds on coral-main-tests' runners (the `crate` rows of
    ci/main_test_costs.tsv), or None when the table cannot be read."""
    try:
        text = tsv.read_text(encoding="utf-8")
    except OSError:
        return None
    out: dict[str, float] = {}
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) >= 3 and f[0] == "crate":
            try:
                out[f[1]] = float(f[2])
            except ValueError:
                pass
    return out


def reader_suites(readers: list[str], secs: dict[str, float] | None,
                  limit: float = READER_SUITE_S) -> tuple[list[str], list[tuple[str, float | None]]]:
    """(the readers whose whole suite runs before the merge, the rest with their recorded seconds), each in `readers`
    order. A reader runs when its suite records at most `limit` seconds, or has no record in a table that reads (a
    new crate); none runs when the table cannot be read (`secs` None)."""
    run: list[str] = []
    left: list[tuple[str, float | None]] = []
    for r in dict.fromkeys(readers):
        s = None if secs is None else secs.get(r)
        if secs is not None and (s is None or s <= limit):
            run.append(r)
        else:
            left.append((r, s))
    return run, left


# --- Tests that name a changed file (named_file_tests): a reader whose suite is too costly to run whole still runs the
# tests of each of its source files that spell a changed file's path in a string literal: a test can name one
# manifest and pin a number in it, with no [premerge] row that names the test.
NAMED_MIN = 12  # a changed file's name shorter than this (lib.rs, mod.rs, a.json) is too common to attribute
_BLANK = re.compile(r'//[^\n]*|/\*.*?\*/|\br(#*)"(?:.|\n)*?"\1|b?"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\'', re.S)
_TEST_TOKS = re.compile(r'\bmod\s+(\w+)\s*\{|#\s*\[\s*test\s*\]|\bfn\s+(?:(\w+)|\$\w+)|\bmacro_rules\s*!\s*(\w+)|\b(\w+)\s*!\s*(?=[{(\[])|[{}]')


def test_fns(text: str, ignored: bool = True) -> list[str]:
    """The `#[test]` functions of one Rust file, as paths within the file's module (`f`, or `tests::f` inside an
    inline `mod tests { .. }`); comments, strings and char literals are blanked first. `ignored` False leaves out the
    ones with an `#[ignore]` between their `#[test]` and their `fn`. A test a macro names (`fn $f`) is left out: its name is
    not in the text, and the next `fn` of the file is no test. One in the body of a macro is a test of the modules that call the macro, not of this file (module_tests)."""
    return list(_test_scan(text, ignored)[0])


def module_tests(files: list[tuple[str, str]], ignored: bool = True, of: list[tuple[str, str]] | None = None) -> list[str]:
    """The `#[test]` functions of one target's files (module path, text), as libtest names them: those of each file, and those that a macro of one of the files writes, in the module that calls it.
    `of`: only those in these of the files."""
    scans = [(mp, _test_scan(t, ignored)) for mp, t in files]
    writes: dict[str, list[str]] = {}
    for _, (_, written, _) in scans:
        for macro, name in written:
            writes.setdefault(macro, []).append(name)
    at = lambda *path: "::".join(x for x in path if x)  # noqa: E731
    return [n for (mp, (own, _, calls)), file in zip(scans, files) if of is None or file in of for n in [*(at(mp, f) for f in own), *(at(mp, mod, f) for mod, macro in calls for f in writes.get(macro, ()))]]


@functools.lru_cache(maxsize=None)  # as _mod_decls
def _test_scan(text: str, ignored: bool) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """(the file's own tests; (macro, name) of each test in a `macro_rules!` body; (module within the file, macro) of each call outside of one)."""
    t = _BLANK.sub(lambda m: " " * len(m.group(0)), text)
    out: list[str] = []
    written: list[tuple[str, str]] = []
    calls: list[tuple[str, str]] = []
    stack: list[tuple[str, int]] = []
    depth, pending = 0, None  # pending: where the last `#[test]` ends
    macro, outside = None, 0  # the macro whose body this is, and the depth outside of it
    for m in _TEST_TOKS.finditer(t):
        tok = m.group(0)
        if m.group(3):
            macro, outside = m.group(3), depth
        elif m.group(4):
            if macro is None:
                calls.append(("::".join(n for n, _ in stack), m.group(4)))
        elif m.group(1):
            depth += 1
            stack.append((m.group(1), depth))
        elif tok == "{":
            depth += 1
        elif tok == "}":
            if stack and stack[-1][1] == depth:
                stack.pop()
            depth -= 1
            if macro is not None and depth <= outside:
                macro = None
        elif tok.startswith("#"):
            pending = m.end()
        elif pending is not None:
            if m.group(2) and (ignored or not re.search(r"#\s*\[\s*ignore\b", t[pending:m.start()])):
                if macro is None:
                    out.append("::".join([n for n, _ in stack] + [m.group(2)]))
                else:
                    written.append((macro, m.group(2)))
            pending = None
    return tuple(out), tuple(written), tuple(calls)


_FILE_CFG = re.compile(r'^\s*#!\[cfg\((?:all\()?((?:\s*feature\s*=\s*"[A-Za-z0-9_-]+"\s*,?)+)\)?\)\]', re.M)


def file_features(root: Path) -> list[str]:
    """The features a whole-file `#![cfg(feature = "f")]` or `#![cfg(all(feature = "f", ..))]` of a test target's root
    needs: without them cargo compiles the file to no test, and it passes. Any other condition gives none."""
    m = _FILE_CFG.search(root.read_text(encoding="utf-8", errors="replace")) if root.is_file() else None
    return re.findall(r'"([^"]+)"', m[1]) if m else []


def other_cfg(root: Path) -> bool:
    """Whether a whole test file stands behind a `#![cfg(..)]` that no feature turns on (coral_fake_driver): the bar's build
    has none of its tests, and one that is asked for by name ran nothing. Its own step runs them (tests/fake-driver/run.sh)."""
    text = root.read_text(encoding="utf-8", errors="replace") if root.is_file() else ""
    return re.search(r"^\s*#!\[cfg\(", text, re.M) is not None and not file_features(root)


def lib_modules(c: dict) -> dict[Path, str]:
    """file -> module path of every file of crate `c`'s library, from the `mod` lines under src/lib.rs."""
    return dict(_module_files((Path(c["dir"]) / "src" / "lib.rs").resolve()))


def _file_unit(c: dict, sub: str, lib: dict[Path, str] | None = None) -> tuple[str, str] | None:
    """(item prefix, module path) for a crate file (`sub`, relative to the crate): `crate=` and `a::b` for src/a/b.rs
    under a src/lib.rs root, or the path that the `mod` lines from there give the file (`#[path]` honored); `crate/t=`
    and `` for tests/t.rs (`x` for tests/t/x.rs), with `[features]` after the crate when the target needs them (its
    required-features, file_features); None for any other file (a bin, a bench, a `#[path]` module of a root outside
    src/). `lib`: the crate's lib_modules, for a caller that asks about many files."""
    parts = sub[:-3].split("/") if sub.endswith(".rs") else None
    if not parts:
        return None
    if parts[0] == "src" and c.get("lib_root", "src/lib.rs") == "src/lib.rs" and parts[1:2] != ["bin"] \
            and parts[1:] not in (["main"],):
        # libtest names a test by its module, not by its file: sync_tests.rs under `#[path] mod tests;` in sync.rs is
        # `sync::tests`. With --exact a name that no test has runs none, and passes.
        at = (lib_modules(c) if lib is None else lib).get((Path(c["dir"]) / sub).resolve())
        return f"{c['name']}=", "::".join(x for x in parts[1:] if x not in ("lib", "mod")) if at is None else at
    if parts[0] == "tests" and len(parts) >= 2:
        t = parts[1]
        feats = next((x["features"] for x in gated_targets(c) if x["kind"] == "test" and x["name"] == t),
                     [])
        feats = list(dict.fromkeys([*feats, *file_features(test_target_root(Path(c["dir"]), t))]))
        pre = f"{c['name']}[{','.join(feats)}]/{t}=" if feats else f"{c['name']}/{t}="
        return pre, "::".join(x for x in parts[2:] if x != "mod")
    return None


def including_targets(c: dict, f: Path) -> list[Path]:
    """The root files of crate `c`'s integration targets (tests/<t>.rs, tests/<t>/main.rs), other than `f` itself, that
    have `f` as a module, directly or through another module (_module_files)."""
    d, want = Path(c["dir"]) / "tests", f.resolve()
    roots = sorted(d.glob("*.rs")) + sorted(d.glob("*/main.rs"))
    return [x for x in roots if x.resolve() != want and any(m == want for m, _ in _module_files(x.resolve()))]


def named_file_tests(cs: list[dict], ws_rel: str, changed: list[str], skip: set[str],
                     heavy: set[tuple[str, str]] = frozenset()) -> dict[str, list[str]]:
    """crate -> the [premerge]-form items (`crate=path::test`, `crate/target=test`, with `[features]` for a gated
    target) of every `#[test]` function in a source file of the crate that names a changed file in a string literal
    (its name, NAMED_MIN or more characters, and the rest of the literal a tail of the changed path; `../` and `./`
    dropped), for the crates not in `skip` (those whose whole suite runs), less the tests ci/main_test_costs.tsv or
    ci/bar_test_costs.tsv records over 60 s (`heavy`: (crate, test name)). A file under tests/ that names one and is a
    module of an integration target (a helper: `mod x;`, `#[path]`) gives every test of the target's root file that is
    not `#[ignore]`d, since any may call it (a target's root file can read a floor through a
    path that only its helper module spells)."""
    paths = [p[len(ws_rel) + 1:] for p in changed if p.startswith(ws_rel + "/")]
    by_name: dict[str, list[str]] = {}
    for p in paths:
        b = p.rsplit("/", 1)[-1]
        if len(b) >= NAMED_MIN:
            by_name.setdefault(b, []).append(p)
    out: dict[str, list[str]] = {}
    if not by_name:
        return out
    for c in cs:
        if c["name"] in skip:
            continue
        for f in rust_files(c["dir"]):
            text = f.read_text(encoding="utf-8", errors="replace")
            if not any(b in text for b in by_name):
                continue
            hit = False
            for lit in string_literals(text):
                tail = lit.rsplit("/", 1)[-1]
                if tail not in by_name:
                    continue
                rest = re.sub(r'^(?:\.\.?/)+', "", lit.split("}", 1)[-1].lstrip("/"))
                if any(p.endswith(rest) for p in by_name[tail]):
                    hit = True
                    break
            if not hit:
                continue
            sub = f.relative_to(c["dir"]).as_posix()
            units = [] if sub.startswith("tests/") and other_cfg(f) else [(_file_unit(c, sub), test_fns(text))]
            if sub.startswith("tests/"):
                for root in including_targets(c, f):
                    if other_cfg(root):
                        continue
                    body = root.read_text(encoding="utf-8", errors="replace")
                    units.append((_file_unit(c, root.relative_to(c["dir"]).as_posix()), test_fns(body, ignored=False)))
            for unit, fns in units:
                if unit is None:
                    continue
                pre, mod = unit
                for t in fns:
                    name = f"{mod}::{t}" if mod else t
                    if (c["name"], name) in heavy:
                        continue
                    item = pre + name
                    if item not in out.setdefault(c["name"], []):
                        out[c["name"]].append(item)
    return {k: v for k, v in out.items() if v}


# A source that takes other files in by a name that its macro is given: `include_str!(concat!($name, ".rs"))`. Such a crate declares what a digest is of.
_TAKES_BY_NAME = re.compile(r'\binclude(?:_str|_bytes)?\s*!\s*\(\s*concat\s*!\s*\(\s*\$\w+\s*,\s*"([^"]*)"\s*\)')


def declared_source_tests(cs: list[dict], ws_rel: str, changed: list[str]) -> list[str]:
    """The [premerge]-form items of the tests that hold a list of sources against a changed file. A crate's source with the _TAKES_BY_NAME form is
    the list: each string literal of it that with the form's ending leads to a file, from the source's own folder, declares that file, of this crate or
    of another (tests/cpu-kernels/src/code.rs: the sources of each kernel, whose digests stand beside them). When the diff edits such a file or the list, the
    tests of each integration target whose own file names the list's module run: nobody who edits a declared file of another crate sees the list."""
    paths = {p[len(ws_rel) + 1:] for p in changed if p.startswith(ws_rel + "/")}
    out: list[str] = []
    for c in cs if paths else ():
        root = Path(c["dir"])
        for f in rust_files(root):
            text = f.read_text(encoding="utf-8", errors="replace")
            ends = set(_TAKES_BY_NAME.findall(COMMENT.sub("", text))) if "concat" in text else set()
            unit = _file_unit(c, f.relative_to(root).as_posix()) if ends else None
            if unit is None or not unit[1]:
                continue
            here = posixpath.join(c["rel"], f.parent.relative_to(root).as_posix())
            declared = {posixpath.normpath(posixpath.join(here, lit + e)) for lit in string_literals(text) for e in ends}
            if not paths & (declared | {posixpath.join(c["rel"], f.relative_to(root).as_posix())}):
                continue
            crate, mod = c["name"].replace("-", "_"), unit[1]
            names = re.compile(rf"\b{crate}::(?:{mod}\b|\{{[^;]*\b{mod.split('::')[0]}\b)")
            for t in sorted((root / "tests").glob("*.rs")):
                code = t.read_text(encoding="utf-8", errors="replace")
                at = _file_unit(c, f"tests/{t.name}") if names.search(COMMENT.sub("", code)) else None
                out += [at[0] + x for x in test_fns(code, ignored=False)] if at else []
    return list(dict.fromkeys(out))


READER_TEST_S = 20.0  # a test that takes no longer on main's runners is asked before the merge when a file that it reads changes
READER_LIBS = 1  # and of so many libraries the quick unit tests in a file that spells the changed file itself: each library's tests are a build of their own
READER_ROOM_S, READER_PROGRAMS = 40.0, 4  # so many seconds of such tests together, in so many programs: an edit of the H100's kernels has 20 that read there, 211 tests of 789 s


def test_secs(tsv: Path) -> dict[tuple[str, str], float]:
    """(crate, test) -> its seconds on main's runners, the most of its rows in ci/main_test_costs.tsv; {} without the table."""
    out: dict[tuple[str, str], float] = {}
    for f in (ln.split("\t") for ln in (tsv.read_text(encoding="utf-8").splitlines() if tsv.is_file() else ())):
        if len(f) >= 4 and f[0] in ("own", "light", "test"):
            out[f[1], f[2]] = max(out.get((f[1], f[2]), 0.0), float(f[3]))
    return out


def folder_reader_tests(cs: list[dict], ws_rel: str, changed: list[str], secs: dict[tuple[str, str], float], edited: set[str] = frozenset()) -> tuple[list[str], list[tuple[str, float]]]:
    """(the [premerge]-form items of the tests that read another crate's folder in which a file changed, those left to main with their seconds: over READER_TEST_S, or of a program that finds no more room). By test program: one whose files, a helper's too, hold a literal
    with the path of a folder or file of one other crate (`../contract-forms/src`), taken from the crate's own folder; and those of a file of a library that spells the very file that changed. A path above several crates (`../../std`) says nothing of one and is left out. `secs`: main's seconds of a test; one
    without a row takes less than a row begins with. `edited`: the crates whose own tests run anyway. A reader's suite was asked whole or not at all, by the seconds of all of it: an edit of the contract macro was red on main by a test of 17 s in a suite of 208 (30 December)."""
    paths = [p[len(ws_rel) + 1:] for p in changed if p.startswith(ws_rel + "/")]
    homes = sorted((c["rel"] for c in cs), key=len, reverse=True)
    home = {p: next((h for h in homes if p.startswith(h + "/")), None) for p in paths}
    run, over, programs = [], [], []
    for c in (x for x in cs if x["name"] not in edited) if paths else ():
        others = [p for p in paths if home[p] not in (None, c["rel"])]
        said = _steps_out(c["dir"]) if others else ""
        for f, reads in _folders_read(c["dir"], c["rel"]) if any(home[p].rsplit("/", 1)[-1] in said for p in others) else ():
            near = max((len(r) for p in others for r in reads if (p == r or p.startswith(r + "/")) and (r == home[p] or r.startswith(home[p] + "/"))), default=0)
            lib = f.is_relative_to(Path(c["dir"]) / "src")
            if not near or other_cfg(f) or lib and not reads & set(others):
                continue
            unit = _file_unit(c, f.relative_to(c["dir"]).as_posix())
            if unit is None or re.split("[/=]", unit[0])[0] != c["name"]:
                continue  # it needs a feature: gated_file_tests' form, which its own edit asks
            of = module_tests([(mp, m.read_text(encoding="utf-8", errors="replace")) for m, mp in _module_files(f.resolve())], ignored=False) if unit[0] != f"{c['name']}=" else \
                [f"{unit[1]}::{t}" if unit[1] else t for t in test_fns(f.read_text(encoding="utf-8", errors="replace"), ignored=False)]
            tests = [(unit[0] + t, secs.get((c["name"], t), 0.0)) for t in of]
            over += [x for x in tests if x[1] > READER_TEST_S]
            if quick := [x for x in tests if x[1] <= READER_TEST_S]:
                programs.append((-near, sum(s for _, s in quick), unit[0], quick))
    room, taken = READER_ROOM_S, {False: set(), True: set()}
    for _, total, program, quick in sorted(programs):  # who names the changed place most closely first, then the quickest
        lib = "/" not in program  # its files are one program, and take no place of a program under tests/
        if total <= room and len(taken[lib] | {program}) <= (READER_LIBS if lib else READER_PROGRAMS):
            run += [i for i, _ in quick]
            room, taken[lib] = room - total, taken[lib] | {program}
        else:
            over += quick
    return list(dict.fromkeys(run)), list(dict.fromkeys(over))


_STEP_OUT = re.compile(r'"(?:\{\w*\})?/?((?:\.\./)+[^"{\s]*)')


@functools.lru_cache(maxsize=None)
def _steps_out(folder: str) -> str:
    """What the literals of the files under a crate's src/ and tests/ spell that step out of a folder: a crate whose name is not in it is not read."""
    return "\n".join(x for at in ("src", "tests") for f in sorted((Path(folder) / at).rglob("*.rs")) for x in _STEP_OUT.findall(f.read_text(encoding="utf-8", errors="replace")))


@functools.lru_cache(maxsize=None)
def _folders_read(folder: str, rel: str) -> list[tuple[Path, set[str]]]:
    """(the root file of each integration program and each file of the library that has tests, the workspace paths outside of the crate that literals of its files spell, a library's from its own folder too, as `include_str!` takes them). A `#[path]` is no read."""
    tests, out = Path(folder) / "tests", []
    for root in sorted(tests.glob("*.rs")) + sorted(tests.glob("*/main.rs")):
        reads = set()
        for m, _ in _module_files(root.resolve()):
            for ln in m.read_text(encoding="utf-8", errors="replace").splitlines():
                if "../" in ln and not ln.lstrip().startswith(("//", "#[path")):
                    reads |= {posixpath.normpath(posixpath.join(rel, x)) for x in _STEP_OUT.findall(ln)}
        if reads:
            out.append((root, reads))
    for f in sorted((Path(folder) / "src").rglob("*.rs")):
        text = f.read_text(encoding="utf-8", errors="replace")
        if "#[test]" in text and _STEP_OUT.search(text) and (reads := {posixpath.normpath(posixpath.join(at, x)) for at in (rel, posixpath.join(rel, f.parent.relative_to(folder).as_posix())) for ln in text.splitlines() if not ln.lstrip().startswith(("//", "#[path")) for x in _STEP_OUT.findall(ln)}):
            out.append((f, reads))
    return out


def gated_file_tests(cs: list[dict], ws_rel: str, changed: list[str]) -> list[str]:
    """The [premerge]-form items (`crate[feat,...]/target=test`) of every `#[test]` function that is not `#[ignore]`d of
    each integration test file among `changed` whose target cargo builds with no test unless a feature is on
    (_file_unit's features). A deleted file has none."""
    out: list[str] = []
    paths = {p[len(ws_rel) + 1:] for p in changed if p.startswith(ws_rel + "/") and p.endswith(".rs")}
    for c in cs:
        for p in sorted(x for x in paths if x.startswith(f"{c['rel']}/tests/")):
            sub = p[len(c["rel"]) + 1:]
            f = Path(c["dir"]) / sub
            unit = _file_unit(c, sub) if f.is_file() else None
            if unit is None or "[" not in unit[0]:
                continue
            pre, mod = unit
            out += [pre + (f"{mod}::{t}" if mod else t)
                    for t in test_fns(f.read_text(encoding="utf-8", errors="replace"), ignored=False)]
    return list(dict.fromkeys(out))


def target_texts(c: dict) -> list[tuple[str, list[tuple[str, str]], dict[str, str]]]:
    """(unit, its files as (module path, text), the text of each without its comment lines) for each integration target of crate `c` that needs no feature."""
    out, d = [], Path(c["dir"])
    for root in sorted((d / "tests").glob("*.rs")) + sorted((d / "tests").glob("*/main.rs")):
        unit = _file_unit(c, root.relative_to(d).as_posix())
        if unit is not None and unit[0].split("/")[0] == c["name"]:
            files = [(mp, m.read_text(encoding="utf-8", errors="replace")) for m, mp in _module_files(root.resolve())]
            out.append((unit[0], files, {t: re.sub(r"(?m)^\s*//.*$", "", t) for _, t in files}))
    return out


def crate_target_tests(c: dict, using: str | None = None, texts: list | None = None) -> list[str]:
    """The items (`crate/target=path::test`) of every `#[test]` function of crate `c`'s integration files that need no feature, but the `#[ignore]`d ones. `using`
    (a crate's name in code): only the tests in files that name it, or of a whole target when a file of it that holds no test does (a helper). `texts`: what target_texts read before, for who asks of many crates."""
    out: list[str] = []
    for unit, every, code in target_texts(c) if texts is None else texts:
        files = every
        if using is not None:
            named = [(mp, t) for mp, t in files if f"{using}::" in code[t] and re.search(rf"\b{using}::", code[t])]
            files = files if any(not test_fns(t) for _, t in named) else named
        if files:
            out += [unit + f for f in module_tests(every, ignored=False, of=files)]
    return list(dict.fromkeys(out))


_TOP_ITEM = re.compile(r"(?:pub(?:\([^)]*\))? )?(?:async |unsafe )*(?:const fn|fn|static|const) (\w+)")


def _top_items(text: str) -> list[tuple[str, str]]:
    """(name, text) of each function, static and const that stands at the left edge of a Rust file, comment lines aside."""
    t = re.sub(r"(?m)^\s*//.*$", "", text)
    at = [m.start() for m in re.finditer(r"(?m)^(?=[#a-zA-Z])", t)]
    return [(m[1], t[a:b]) for a, b in zip(at, [*at[1:], len(t)]) if (m := _TOP_ITEM.match(t, a))]


def target_walkers(c: dict) -> list[str]:
    """The items (`crate/target=path::test`) of the tests of crate `c`'s integration programs that go over the served targets: whose text reaches `coral_cli::SERVED`, what `coral serve` lists, or a
    list `TARGETS` of the program's files, by itself or through what it calls there. A new target is one more round of each, so it can turn them red with no edit of theirs."""
    out: list[str] = []
    d = Path(c["dir"])
    for root in sorted((d / "tests").glob("*.rs")) + sorted((d / "tests").glob("*/main.rs")):
        unit = _file_unit(c, root.relative_to(d).as_posix())
        if unit is None or unit[0].split("/")[0] != c["name"]:
            continue
        files = [(mp, m.read_text(encoding="utf-8", errors="replace")) for m, mp in _module_files(root.resolve())]
        if not any("coral_cli::SERVED" in t or "TARGETS" in t for _, t in files):
            continue
        items = [i for _, t in files for i in _top_items(t)]
        words: dict[str, set[str]] = {}
        for n, t in items:
            words.setdefault(n, set()).update(re.findall(r"\w+", t))
        reach = {n for n, t in items if n == "TARGETS" or re.search(r"\bcoral_cli::SERVED\b", t)}
        while more := {n for n, w in words.items() if n not in reach and w & reach}:
            reach |= more
        out += [unit[0] + t for t in module_tests(files, ignored=False) if t.rsplit("::", 1)[-1] in reach] if reach else []
    return list(dict.fromkeys(out))


def heavy_tests(*tsvs: Path) -> set[tuple[str, str]]:
    """(crate, test) for each `test` row over HEAVY_PREMERGE_S seconds in the given cost tables (missing ones: none)."""
    out: set[tuple[str, str]] = set()
    for tsv in tsvs:
        try:
            lines = tsv.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            f = line.split("\t")
            if len(f) >= 4 and f[0] == "test":
                try:
                    if float(f[3]) > HEAVY_PREMERGE_S:
                        out.add((f[1], f[2]))
                except ValueError:
                    pass
    return out


# --- Symbol-level dependents (symbol_dependents): the bar checks only the crates a diff edits; dependents' Verus and
# tests run on main after the merge. Three things break there: a proof over a definition that changed, a mapping that does not
# handle a variant which another crate starts to produce, and a test that reads another crate's tables. In the edited crates' reverse
# dependencies (any dependency kind, so through facades too), a textual scan that errs toward selecting picks:
#   (a) Verus modules: each library file of a verified crate holding verus! code that names an item whose verification
#       contract the diff changes (contract_items=), as `crate::a::b` for a module-scoped run. A proof reads another
#       crate's contracts only, never its exec bodies.
#   (b) tests: the `#[test]` functions of each file (and its test submodules) that names a changed value, a pub const or
#       static or an enum that gains variants (a match on it), or that matches on an enum without naming a variant an
#       edited crate's library starts to build (`Enum::Variant`, added_variant_paths). A changed signature or field
#       is a compile error, which any build of the dependent catches.
# Bounded by SYMBOL_MAX_*: Verus crates direct dependents first, then cheapest (ci/main_verus_crate_secs.tsv); test
# crates first by a file named like a changed file, then the same way (ci/main_test_costs.tsv). What the cap drops is
# printed and left to the post-merge sweeps, as before.
SYMBOL_MAX_VERUS_MODULES = 12
SYMBOL_MAX_VERUS_CRATES = 4
SYMBOL_MAX_TESTS = 30
SYMBOL_MAX_TEST_CRATES = 1
# Type names whose `T::V` paths are std, vstd or Verus values, never a workspace enum a dependent maps.
_STD_PATHS = {"Self", "Some", "None", "Ok", "Err", "Option", "Result", "Ordering", "Box", "Vec", "String", "Rc", "Arc",
              "Seq", "Set", "Map", "Multiset", "Ghost", "Tracked", "Cow", "HashMap", "HashSet", "BTreeMap", "BTreeSet",
              "VecDeque", "Path", "PathBuf", "Duration", "Instant", "Command", "Stdio", "File", "Default", "From",
              "Into", "Iterator", "Int", "Nat"}
_VARIANT_PATH = re.compile(r"\b([A-Z][A-Za-z0-9_]*)\s*::\s*([A-Z][A-Za-z0-9_]*)\b")


_PATTERN_TAIL = re.compile(r"\s*(?:\([^()]*\)|\{[^{}]*\})?\s*(?:=>|\||\bif\b|=(?!=))")
_CFG_TEST = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")


def added_variant_paths(old: str | None, new: str | None) -> set[str]:
    """The `Type::Variant` paths (both CamelCase, the variant not upper-case: an enum variant) that `new` builds more
    often than `old` (one file's two sides; comments, strings and the `#[cfg(test)]` tail blanked; a path in a pattern,
    `E::V =>`, `E::V |`, `E::V if`, `let E::V(..) =`, matches a value, it does not build one):
    the values a change starts to produce."""
    def counts(t: str | None) -> dict[str, int]:
        out: dict[str, int] = {}
        t = _BLANK.sub(" ", t or "")
        cut = _CFG_TEST.search(t)
        t = t[:cut.start()] if cut else t
        for m in _VARIANT_PATH.finditer(t):
            if m.group(1) in _STD_PATHS or m.group(2).isupper() or _PATTERN_TAIL.match(t, m.end()):
                continue
            k = f"{m.group(1)}::{m.group(2)}"
            out[k] = out.get(k, 0) + 1
        return out
    a, b = counts(old), counts(new)
    return {k for k, n in b.items() if n > a.get(k, 0)}


def _matches_on(enum: str) -> re.Pattern:
    """A match arm, `|` alternative, guard or `let` pattern on a variant of `enum`: `E::V =>`, `E::V(..) =>`,
    `E::V { .. } =>`, `E::V |`, `E::V if`, `let E::V(..) =`."""
    e = re.escape(enum)
    return re.compile(rf"\b{e}\s*::\s*[A-Z]\w*\s*(?:\([^()]*\)|\{{[^{{}}]*\}})?\s*(?:=>|\||\bif\b|=(?!=))")


def _symbol_patterns(ci, names: set[str]) -> list[tuple[str, re.Pattern, str | None, str]]:
    """(a word every match spells, regex finding a file that names one of `names`, a word its crate must also name, or
    None, the name): contract_items'
    pattern(), with `enum+ E` read as a match on E (only a match on it can break) and `struct+ S`/`struct- S` as a
    literal or pattern of S (`S {`)."""
    out = []
    for n in sorted(names):
        word = re.findall(r"\w+", n)[-1]  # a word every match spells: a substring test skips most files
        if n.startswith("enum+ "):
            out.append((word, _matches_on(n[6:]), None, n))
        elif n.startswith(("struct+ ", "struct- ")):
            out.append((word, re.compile(rf"\b{re.escape(n.split(' ', 1)[1])}\s*\{{"), None, n))
        else:
            out += [(word, re.compile(rx), also, n) for rx, also in ci.pattern({n})]
    return out


def _value_item(n: str) -> bool:
    """Whether a changed item's name (contract_items' caller names) can change what a dependent computes, not only
    whether it compiles: a pub const or static (an upper-case name) or an enum's added variants."""
    return n.startswith("enum+ ") or re.fullmatch(r"[A-Z][A-Z0-9_]*", n) is not None


def _secs_table(path: Path, kind: str | None = None) -> dict[str, float]:
    """crate -> seconds from a tab-separated cost table: `crate<TAB>secs` rows (kind None), or the `kind` rows'
    `kind<TAB>crate<TAB>secs`. Missing or unreadable: empty."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    out = {}
    for ln in lines:
        f = ln.split("\t")
        if kind is not None:
            if len(f) < 3 or f[0] != kind:
                continue
            f = f[1:]
        if len(f) >= 2 and not f[0].startswith("#"):
            try:
                out[f[0]] = float(f[1])
            except ValueError:
                pass
    return out


_MODULE_MAPS: dict[str, dict[str, tuple[str, str, bool]]] = {}  # crate directory -> _module_map


def verus_fns(code: str) -> bool:
    """Whether `code` (comments and strings blanked, as lib_build_code returns it) holds a fn item (spec, proof or exec,
    an impl's or trait's method included) inside a `verus!` group: what gives Verus a query, and a module its
    "verifying module" note. Items are read by contract_items.py's parser; a group it cannot parse counts as holding a
    fn (fail closed: the module is selected and Verus judges it)."""
    if not VERUS_MACRO.search(code):
        return False
    try:
        ci = _contract_items()
        toks = ci.tokens(code)
        i = 0
        while i + 2 < len(toks):
            if toks[i][0] == "verus" and toks[i + 1][0] == "!" and toks[i + 2][0] in ("{", "("):
                k = ci._match(toks, i + 2)
                if any(it.kind in FN_KINDS for it in ci.items(toks, i + 3, k)):
                    return True
                i = k + 1
            else:
                i += 1
        return False
    except Exception:  # noqa: BLE001 -- any parse failure fails closed
        return True


def lib_build_code(text: str, enabled: set[str]) -> tuple[str, set[str]]:
    """ungated() for the library build Verus checks (`cargo verus focus --lib`: no cfg(test), the features `enabled`;
    coral-main-verus builds it the same way): an item is left out when its cfg is false there, so a module declared
    under `#[cfg(any(test, feature = "test-support"))]` (the runner's ready_harness) is tested, never verified."""
    return ungated(text, enabled, test=False)


def _module_map(c: dict, extra: frozenset[str] = frozenset()) -> dict[str, tuple[str, str, bool]]:
    """crate-relative .rs file -> (premerge item prefix, module path, whether the library build compiles it) for every
    file the crate's library or an integration test target compiles with its default features (and a target's
    required features), walked from each root through its `mod NAME;` lines (`#[path]` attributes and inline
    `mod NAME { .. }` nesting followed; a `mod NAME;` under a `#[cfg(feature = "F")]` for a feature the build leaves
    off is not followed): `crate=` and `gdn::tests` for src/gdn_tests.rs loaded by `#[path = "gdn_tests.rs"] mod
    tests;` in src/gdn.rs (False: under `#[cfg(test)]`); `crate/t=` (with `[features]` for a gated target) and `x` for
    tests/t/x.rs. A file no root reaches is absent."""
    key = str(c["dir"]) + ("+" + ",".join(sorted(extra)) if extra else "")
    if key in _MODULE_MAPS:
        return _MODULE_MAPS[key]
    d = Path(c["dir"])
    out: dict[str, tuple[str, str, bool]] = {}
    base_feats = default_features(d / "Cargo.toml") | set(extra)

    def walk(rel: str, pre: str, mp: str, mod_rs: bool, feats: set[str], lib: bool, depth: int = 0) -> None:
        f = d / rel
        if rel in out or depth > 32 or not f.is_file():
            return
        out[rel] = (pre, mp, lib)
        raw = f.read_text(encoding="utf-8", errors="replace")
        _, off = ungated(raw, feats)  # `mod x;` items under a feature left off: not compiled
        _, off_lib = lib_build_code(raw, feats)  # ... or under #[cfg(test)]: not in the library build
        text = COMMENT.sub("", RAW_STR.sub('""', raw))
        here = posixpath.dirname(rel)
        own = here if mod_rs else posixpath.join(here, posixpath.basename(rel)[:-3])
        stack: list[str | None] = []
        pending = None
        for m in _MOD_TOKEN.finditer(text):
            if m.group(1) is not None:
                pending = m.group(1)
                continue
            if m.group(2) is not None:
                name = m.group(2)
                if m.group(3) == "{":
                    stack.append(name)
                elif name not in off:
                    inl = [x for x in stack if x is not None]
                    sub_mp = "::".join(x for x in [mp, *inl, name] if x)
                    sub_lib = lib and name not in off_lib
                    if pending is not None:
                        base = posixpath.join(here if not inl else own, *inl)
                        walk(posixpath.normpath(posixpath.join(base, pending)), pre, sub_mp, True, feats, sub_lib,
                             depth + 1)
                    else:
                        base = posixpath.join(own, *inl)
                        for cand, is_mod in ((posixpath.join(base, f"{name}.rs"), False),
                                             (posixpath.join(base, name, "mod.rs"), True)):
                            if (d / cand).is_file():
                                walk(cand, pre, sub_mp, is_mod, feats, sub_lib, depth + 1)
                                break
            elif m.group(4) == "{":
                stack.append(None)
            elif stack:
                stack.pop()
            pending = None

    walk(c.get("lib_root", "src/lib.rs"), f"{c['name']}=", "", True, base_feats, True)
    tdir = d / "tests"
    if tdir.is_dir():
        for t in sorted(tdir.iterdir()):
            root = t if t.suffix == ".rs" else t / "main.rs"
            if not root.is_file():
                continue
            name = t.stem if t.suffix == ".rs" else t.name
            feats = next((x["features"] for x in gated_targets(c) if x["kind"] == "test"
                          and x["name"] == name), None)
            pre = f"{c['name']}[{','.join(feats)}]/{name}=" if feats else f"{c['name']}/{name}="
            walk(root.relative_to(d).as_posix(), pre, "", root.name == "main.rs", base_feats | set(feats or ()), False)
    _MODULE_MAPS[key] = out
    return out


def _stems(sub: str) -> set[str]:
    """A crate file's name and directory names, less the generic ones (`src/rank/pool_cover.rs`: rank, pool_cover;
    `src/gdn_tests.rs`: gdn)."""
    parts = sub[:-3].split("/") if sub.endswith(".rs") else sub.split("/")
    out = set()
    for x in parts:
        x = re.sub(r"_?tests?$", "", x)
        if x and x not in ("src", "lib", "mod", "main", "tests", "test", "bin"):
            out.add(x)
    return out


def _test_child(mod: str, other: str) -> bool:
    """Whether module `other` is `mod` itself or a test module under it (a path component after `mod` naming a test:
    `gdn::tests` for gdn.rs's `mod tests;` in src/gdn/tests.rs)."""
    if other == mod:
        return True
    if mod and not other.startswith(mod + "::"):
        return False
    return any("test" in x for x in (other[len(mod) + 2:] if mod else other).split("::"))


class SymbolSel:
    def __init__(self):
        self.verus: list[str] = []  # crate::module, by crate (cheapest first), then module
        self.tests: list[str] = []  # premerge_tests= items
        self.verus_left: list[str] = []  # dropped by the cap
        self.tests_left: list[str] = []
        self.why: dict[str, str] = {}  # crate::module or crate -> the first name it matched
        self.unjudged: list[str] = []  # edited crates whose change the judge cannot read (`crate:*`)


def symbol_dependents(cs: list[dict], ws_rel: str, changed: list[str], edited: list[dict], texts, sitems: list[str],
                      heavy: set[tuple[str, str]] = frozenset(), whole: set[str] = frozenset(),
                      verus_secs: dict[str, float] | None = None, test_secs: dict[str, float] | None = None,
                      max_modules: int = SYMBOL_MAX_VERUS_MODULES, max_vcrates: int = SYMBOL_MAX_VERUS_CRATES,
                      max_tests: int = SYMBOL_MAX_TESTS, max_tcrates: int = SYMBOL_MAX_TEST_CRATES,
                      ci=None, citems: list[str] | None = None) -> SymbolSel:
    """See the comment above. `sitems`: shape_dependents' changed items (`crate:name`; `crate:*` selects nothing for
    that crate, noted); `citems`: contract_dependents' (contract_items=; None: `sitems`), the only items that select
    Verus modules; `texts(path)`: a repository-relative file's (base, head) texts; `heavy`: (crate, test) pairs never
    run before the merge; `whole`: crates whose whole suite already runs (no items for them)."""
    sel = SymbolSel()
    if ci is None:
        try:
            ci = _contract_items()
        except Exception as e:  # noqa: BLE001 -- symbol selection adds checks; without the judge it adds none
            print(f"affected: symbol dependents: contract_items.py unavailable ({e}); none selected", file=sys.stderr)
            return sel
    names: dict[str, set[str]] = {}
    for it in sitems:
        c, _, n = it.partition(":")
        if n == "*":
            sel.unjudged.append(c)
        elif n:
            names.setdefault(c, set()).add(n)
    # Verus reads contracts (contract_items=); a test can only fail at run time on a changed value (a pub const or
    # static, an enum's added variant) or a new variant produced: a changed signature or field is a compile error,
    # which any build of the dependent catches.
    vnames = set(sitems if citems is None else citems)
    for it in citems or ():
        c, _, n = it.partition(":")
        if n and n != "*":
            names.setdefault(c, set()).add(n)
    variants: dict[str, set[str]] = {}
    stems: set[str] = set()  # the changed library files' names and directories: a dependent file sharing one ranks first
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)
    for path in changed:
        rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
        if rel is None or not rel.endswith(".rs"):
            continue
        owner = next((o for o in ordered if rel.startswith(o["rel"] + "/")), None)
        if owner is None or owner["name"] not in {e["name"] for e in edited}:
            continue
        sub = rel[len(owner["rel"]) + 1:]
        if sub == "build.rs" or sub.split("/", 1)[0] in ("tests", "benches", "examples"):
            continue
        unit = _module_map(owner).get(sub)
        if unit is not None and any("test" in x for x in unit[1].split("::")):
            continue  # a test module's values reach no dependent
        stems |= _stems(sub)
        try:
            got = added_variant_paths(*texts(path))
        except Exception:  # noqa: BLE001 -- an unreadable side adds nothing here; shape_items= judged the file
            continue
        if got:
            variants.setdefault(owner["name"], set()).update(got)
    taken = {e["name"] for e in edited}
    by_name = {c["name"]: c for c in cs}
    direct = {c["name"]: {d for d in c["deps"] if d != c["name"]} for c in cs}
    loaded: dict[str, tuple] = {}  # crate -> (files, their text, their units, also_ok, verified), read once
    vmods: dict[str, dict[str, str]] = {}  # crate -> module -> why
    tests: dict[str, dict[str, tuple[str, tuple[bool, int]]]] = {}  # crate -> item -> (why, rank in the crate)
    for e in sorted(set(names) | set(variants)):
        cn = names.get(e, set())
        pats = _symbol_patterns(ci, cn) if cn else []
        vpats = []
        for v in sorted(variants.get(e, ())):
            en, _, var = v.partition("::")
            vpats.append((v, en, _matches_on(en), re.compile(rf"\b{re.escape(en)}\s*::\s*{re.escape(var)}\b")))
        words = {w for w, _, _, _ in pats} | {en for _, en, _, _ in vpats}
        for d in sorted(reverse_dependencies(cs, {e}) - taken):
            dc = by_name[d]
            if d not in loaded:
                files = []
                for f in rust_files(dc["dir"]):
                    sub = f.relative_to(dc["dir"]).as_posix()
                    if sub == "build.rs" or sub.split("/", 1)[0] in ("benches", "examples"):
                        continue
                    files.append((sub, f.read_text(encoding="utf-8", errors="replace"), {}))
                # also_ok: whether the crate names a word (contract_items.pattern's second part), judged once; units:
                # each file's module (_module_map), walked at the crate's first hit
                loaded[d] = (files, "\n".join(t for _, t, _ in files), {}, {}, dc["verify"] and has_verus(dc))
            files, crate_text, units, also_ok, verified = loaded[d]
            for sub, raw, blank in files:
                if not any(w in raw for w in words):
                    continue
                if "t" not in blank:  # comments and strings blanked, once per file
                    blank["t"] = _BLANK.sub(" ", raw)
                text = blank["t"]
                hit, thit, vhit, score = None, None, None, 0
                for word, rx, also, n in pats:
                    if word not in text:
                        continue
                    if also is not None and also not in also_ok:
                        also_ok[also] = re.search(rf"\b{re.escape(also)}\b", crate_text) is not None
                    ms = rx.findall(text) if also is None or also_ok[also] else []
                    if not ms:
                        continue
                    why = f"{e}:{rx.search(text).group(0).strip()}"
                    if f"{e}:{n}" in vnames and hit is None:
                        hit = why
                    if _value_item(n):
                        thit = thit or why
                        score += len(ms)
                if thit is None:
                    for v, en, on, named in vpats:
                        ms = [] if en not in text or named.search(text) else on.findall(text)
                        if ms and vhit is None:
                            vhit = f"{e} produces {v}; matched here as {on.search(text).group(0).strip()!r}"
                        score += len(ms)
                if hit is None and thit is None and vhit is None:
                    continue
                if not units:
                    mmap = _module_map(dc)
                    units.update({f: mmap.get(f) for f, _, _ in files})
                unit = units[sub]
                if unit is None:
                    continue
                pre, mod, built = unit
                # a module the library build compiles, holding verus! code it compiles (not only under #[cfg(test)]
                # or a feature the bar's build leaves off: --verify-module would name a module Verus cannot find)
                if hit is not None and verified and built and pre == f"{d}=" and mod and VERUS_MACRO.search(
                        lib_build_code(raw, default_features(Path(dc["dir"]) / "Cargo.toml"))[0]):
                    vmods.setdefault(d, {}).setdefault(mod, hit)
                if d in whole or (thit is None and vhit is None):
                    continue
                # the file's tests, and those of its test submodules in files of their own (`mod tests;`)
                for sub2, raw2, _ in files:
                    u2 = units[sub2]
                    if u2 is None or u2[0] != pre or not _test_child(mod, u2[1]):
                        continue
                    rank_in = (bool(_stems(sub) & stems), score)  # named like a changed file, then match count
                    for t in test_fns(raw2):
                        name = f"{u2[1]}::{t}" if u2[1] else t
                        if (d, name) not in heavy:
                            got = tests.setdefault(d, {}).get(pre + name)
                            if got is None or got[1] < rank_in:
                                tests[d][pre + name] = (thit or vhit, rank_in)
    vsecs, tsecs = verus_secs or {}, test_secs or {}

    def rank(secs: dict[str, float], c: str) -> tuple:
        # direct dependents of an edited crate first, then the cheapest crates (unknown cost last), then by name
        return (not (direct[c] & taken), secs.get(c, float("inf")), c)

    crates_v = sorted(vmods, key=lambda c: rank(vsecs, c))
    for i, c in enumerate(crates_v):
        for m, why in sorted(vmods[c].items()):
            key = f"{c}::{m}"
            sel.why[key] = why
            if i < max_vcrates and len(sel.verus) < max_modules:
                sel.verus.append(key)
            else:
                sel.verus_left.append(key)
    # a crate holding a file named like a changed file first (lower's gdn.rs -> receipts' gdn.rs), then as above
    crates_t = sorted(tests, key=lambda c: (not any(r[0] for _, r in tests[c].values()), *rank(tsecs, c)))
    for i, c in enumerate(crates_t):
        # files named like a changed file first, then those matching most (a mapper matching many variants)
        for item, (why, _) in sorted(tests[c].items(), key=lambda kv: kv[1][1], reverse=True):
            sel.why.setdefault(c, why)
            if i < max_tcrates and len(sel.tests) < max_tests:
                sel.tests.append(item)
            else:
                sel.tests_left.append(item)
    return sel


def names_changed_kind(c: dict, paths: list[str]) -> bool:
    """Whether a string literal of the crate's sources names the kind of a changed file it reads (`paths`, those under
    its declared `reads` or included; a crate reading none of them is kept): the changed file's
    name, or its directory's name as a path segment (`decl` in "{}/decl/{e}.json" for .../decl/x.json; `manifests`
    for .../manifests/x.manifest). A reader of a whole tree (`reads = ["../../std/kernels"]`) whose code reads only
    manifests names no `decl` segment, so a declaration edit leaves its suite out (reader_suites)."""
    read = [p for p in paths if p in included_files(c)
            or any(r == "." or p == r or p.startswith(r + "/") for r in c.get("reads", ()))]
    if not read:  # read for another reason (an [exec_data] row): kept
        return True
    want: set[str] = set()
    for p in read:
        parts = p.split("/")
        want.add(parts[-1])
        if len(parts) > 1:
            want.add(parts[-2])
    for f in rust_files(c["dir"]):
        for lit in string_literals(f.read_text(encoding="utf-8", errors="replace")):
            if want & {seg for seg in re.split(r"[/{}]", lit) if seg}:
                return True
    return False


# Not data for data_reads: code (its effect on a reader's tests is a dependency's, judged after the merge), a crate
# manifest and docs.
NOT_DATA_SUFFIXES = (".rs", ".md")
NOT_DATA_NAMES = ("Cargo.toml", "Cargo.lock")


def data_reads(c: dict, paths: list[str]) -> list[str]:
    """The changed files (`paths`, workspace-relative) that crate `c` reads as data at run time or compiles in: under
    a directory it declares in `reads`, or included by its sources, and neither code, a manifest nor a doc
    (NOT_DATA_SUFFIXES, NOT_DATA_NAMES): a declaration (decl/*.json), a receipt key file, a manifest, a plan.
    Each can break a reader whose suite is left to main."""
    inc = included_files(c)
    return [p for p in paths if not p.endswith(NOT_DATA_SUFFIXES) and p.rsplit("/", 1)[-1] not in NOT_DATA_NAMES
            and (p in inc or any(p == r or p.startswith(r + "/") for r in c.get("reads", ())))]


def data_reader_suites(readers: list[str], by_name: dict[str, dict], paths: list[str]) -> list[str]:
    """The readers (too costly for reader_suites) whose whole suite still runs before the merge: those that read a
    changed file as data (data_reads) and whose code names that data's kind (names_changed_kind over the data files
    only), in `readers` order."""
    return [r for r in readers if r in by_name and (d := data_reads(by_name[r], paths))
            and names_changed_kind(by_name[r], d)]


def parked_readers(parked: list[dict], ws_rel: str, changed: list[str], gone: list[str] = ()) -> list[str]:
    """The parked crates (left out of the selection) that read a changed path: one they include (include_str!) or one
    under a directory they declare in `reads`; their own files would have kept them in the selection."""
    if not parked or DECLARED_READS_MISSING:
        return []
    _, got = select(parked, ws_rel, changed, gone, dependents=False)
    return [c["name"] for c in got]


def reexported_moves(ci, cs: list[dict], edited: list[dict], changed: list[str], ws_rel: str, ordered: list[dict],
                     texts):
    """moved_items, less the moves whose old path the crate they left no longer resolves to the moved item
    (contract_items.reexported, reading head files: a changed file's head text, else the file in the tree). None (no
    move recognized) when the judge has no reexported() or the move judge fails."""
    if not hasattr(ci, "reexported"):
        return None
    moved = moved_items(ci, edited, changed, ws_rel, ordered, texts)
    if moved is None:
        return None
    by_name = {c["name"]: c for c in cs}
    changed_set = set(changed)

    def read(crate: str, mod: tuple[str, ...]) -> str | None:  # the head file of a module (no `#[path]` followed)
        c = by_name[crate]
        subs = ["src/lib.rs"] if not mod else [f"src/{'/'.join(mod)}.rs", f"src/{'/'.join(mod)}/mod.rs"]
        for sub in subs:
            path = f"{ws_rel}/{c['rel']}/{sub}"
            if path in changed_set:
                text = texts(path)[1]
                if text is not None:
                    return text
                continue
            f = Path(c["dir"]) / sub
            if f.is_file():
                return f.read_text(encoding="utf-8", errors="replace")
        return None
    try:
        return ci.reexported(moved, {c["name"]: c["name"].replace("-", "_") for c in cs}, read)
    except Exception as e:  # noqa: BLE001 -- fail closed: no move recognized
        print(f"affected: re-export judge failed ({e}): no move recognized", file=sys.stderr)
        return None


def _fresh(kept, crate: str, sub: str) -> set[tuple[tuple, str]]:
    """The (scope, name) bindings file `sub` of `crate` may newly bind without a shape change: the old paths of the
    items `kept` (contract_items.reexported) moved out of this file's module and re-exports there."""
    fm = _module_path(sub)
    out: set[tuple[tuple, str]] = set()
    if fm is None:
        return out
    for (a, _), (old_mod, _, _, name, _) in kept.places.items():
        if a == crate and old_mod[:len(fm)] == fm:
            out.add((tuple(x for m in old_mod[len(fm):] for x in ("mod", m)), name))
    return out


def _module_path(sub: str) -> tuple[str, ...] | None:
    """The module path of a crate's library file `sub` (relative to the crate's directory): `src/lib.rs` (), `src/a.rs`
    and `src/a/mod.rs` (a), `src/a/b.rs` (a, b); None for any other file (a binary; a `#[path]` file is not followed)."""
    if not sub.startswith("src/") or not sub.endswith(".rs"):
        return None
    parts = sub[4:-3].split("/")
    if parts == ["lib"]:
        return ()
    if parts == ["main"] or parts[0] == "bin":
        return None
    return tuple(parts[:-1]) if parts[-1] == "mod" else tuple(parts)


def moved_items(ci, edited: list[dict], changed: list[str], ws_rel: str, ordered: list[dict], texts):
    """contract_items.moves over the edited crates' changed library files (a contract_items.Moves: the old items each
    crate moved unchanged to another edited crate, and their path renames). None (no move recognized) when the judge
    has no moves(), a file cannot be read, or a side does not parse."""
    if ci is None or not hasattr(ci, "moves"):
        return None
    names = {c["name"] for c in edited}
    by: dict[str, tuple[str, list]] = {}
    try:
        for path in changed:
            rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
            if rel is None or not rel.endswith(".rs"):
                continue
            owner = next((o for o in ordered if rel.startswith(o["rel"] + "/")), None)
            if owner is None or owner["name"] not in names:
                continue
            sub = rel[len(owner["rel"]) + 1:]
            if sub == "build.rs" or sub.split("/", 1)[0] in ("tests", "benches", "examples"):
                continue
            by.setdefault(owner["name"], (owner["name"].replace("-", "_"), []))[1].append(
                (*texts(path), _module_path(sub)))
        if len(by) < 2:
            return None
        return ci.moves(by)
    except Exception as e:  # noqa: BLE001 -- fail closed: no move recognized
        print(f"affected: move judge failed ({e}): no move recognized", file=sys.stderr)
        return None


# --- Deleted spec items (removal_bound): a deletion that no source of the tree can still name.
#
# Deleting a pub spec fn or broadcast lemma reads as narrowed visibility (contract_items.spec_narrowings), which keeps
# every verified dependent: a proof can lean on a spec fn's body without spelling its name, through the ensures of a fn
# it calls. After a deletion no ensures or open body can mention the item, so each such mention was edited away and is
# judged as a contract change of its own item; what the deletion itself can break is a source that still names it.
# Rust reaches a free item only by a path that spells its name: `m::f`, a `use` importing `f` (or a module holding it,
# by a glob), or a macro that builds the path. So a token `f` resolves to the deleted `M::f` only when (a) it is
# qualified by a module whose last segment is in S, the names that can denote M (its own name, or for the crate root
# the crate's names, plus every `as` alias of such a name and every module that re-exports one by a `pub` glob), (b) it
# is qualified by `crate`, `self` or `super` (or is bare) in the owning crate or in a crate that glob-imports a module
# of S (a crate tainted by that glob, whose own modules may re-export f), or (c) a macro builds it. Anything this reader
# cannot follow keeps the wide selection: a `#[path]` attribute in the owning crate (S would be wrong), an impl's or a
# trait's item, a macro body spelling `s::$x` with s in S or `$crate::$x` in the owning crate, an identifier-building
# macro (paste!, concat_idents!), a proc-macro whose output a crate with Verus code can receive (proc_macro_reach), a
# file that does not tokenize.

MACRO_BUILDERS = frozenset({"paste", "concat_idents"})
FN_KINDS = frozenset({"spec", "closed-spec", "proof", "exec"})
_DEFINES = frozenset({"fn", "struct", "enum", "union", "trait", "type", "mod", "const", "static", "macro_rules"})
PROC_MACRO = re.compile(r"(?m)^\s*proc[-_]macro\s*=\s*true")
# `pub(crate)`, `pub(super)` and `pub(in ..)` end inside the crate: no other crate names what they bring in.
PUB_EXPORT = re.compile(r"\bpub\s*(?:use|extern\s+crate)\b")


def _lib_name(d: dict) -> str:
    """The crate's library name as sources spell it: its manifest's `[lib] name`, else the package name with `_`."""
    m = d["dir"] / "Cargo.toml"
    section = re.search(r"(?ms)^\[lib\][^\n]*\n(.*?)(?=^\[|\Z)", m.read_text()) if m.is_file() else None
    lib = re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"', section.group(1)) if section else None
    return lib.group(1) if lib else d["name"].replace("-", "_")


# A Rust string, raw or not, a character, or a comment.
QUOTED = re.compile(r"""\b(?:b|c)?r(#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\[^']*|[^'\\])'|//[^\n]*|/\*.*?\*/""", re.S)


def writes_macros(t: str) -> bool:
    """Whether the source `t` of a proc-macro crate may write a `macro_rules` or a `macro_export` for the crate that invokes it: the word stands in a string, or in
    brackets, as in `quote! { .. }`. A `macro_rules!` outside of both is an item of the crate itself, which rustc lets a proc-macro crate not export."""
    if any(re.search(r"macro_rules|macro_export", m[0]) for m in QUOTED.finditer(t) if not m[0].startswith(("//", "/*"))):
        return True
    depth = 0
    for m in re.finditer(r"[({\[]|[)}\]]|\bmacro_(?:rules|export)\b", QUOTED.sub(" ", t)):
        if m[0] in "({[":
            depth += 1
        elif m[0] in ")}]":
            depth -= 1
        elif depth or m[0] == "macro_export":
            return True
    return False


def proc_macro_reach(cs: list[dict], ws: Path | None = None) -> str | None:
    """Why a proc-macro's output may name a deleted item where the removal bound cannot see it, or None.
    A proc macro builds tokens no source spells, and they compile in the crate that invokes it. Rust names another
    crate's macro only through a direct dependency on the crate that defines it or on a crate that re-exports it, so
    the invokers are the direct dependents of each proc-macro crate, then of each such dependent that re-exports (a
    library dependency, one of whose src/ files names the providing crate's library and one of which has a `pub use`
    or `pub extern crate`), and so on. A proc macro whose own source writes `macro_rules` or `macro_export` may emit an exported macro, which any
    dependent of an invoker can call: then every invoker counts as a re-exporter. Plain Rust built by those crates is
    compiled by clippy on every pull request; only a crate with Verus code (verify = true, or a Verus dependency or
    block) can hold ghost code that names a deleted spec fn and that only Verus checks. So the bound fails when such a
    crate is an invoker, or when a manifest renames a crate of the chain (its library name in the sources is then
    unknown). A crate that reaches a proc-macro crate only through a dependency that does not re-export it (boot
    through the kernel catalog) cannot invoke it."""
    manifests = [d["dir"] / "Cargo.toml" for d in cs] + ([ws / "Cargo.toml"] if ws is not None else [])

    def renamed(name: str) -> str | None:
        for m in manifests:
            if m.is_file() and re.search(rf'\bpackage\s*=\s*"{re.escape(name)}"', m.read_text()):
                return f"{m} renames {name}, through which a proc macro can be named"
        return None

    def sources(d: dict, sub: str = "") -> list[str]:
        root = d["dir"] / sub
        files = rust_files(root) if root.is_dir() else []
        return [COMMENT.sub("", f.read_text(encoding="utf-8", errors="replace")) for f in files]

    todo = []
    for p in cs:
        if (p["dir"] / "Cargo.toml").is_file() and PROC_MACRO.search((p["dir"] / "Cargo.toml").read_text()):
            why = renamed(p["name"])
            if why is not None:
                return why
            todo.append((p, p["name"], any(writes_macros(f.read_text(encoding="utf-8", errors="replace")) for f in rust_files(p["dir"]))))
    seen: set[tuple[str, str]] = set()  # (provider, dependent): a dependent re-exports one provider, maybe not another
    while todo:
        prov, root, exports = todo.pop()
        lib = _lib_name(prov)
        for d in cs:
            if prov["name"] not in d["deps"] or (prov["name"], d["name"]) in seen:
                continue
            seen.add((prov["name"], d["name"]))
            if d["verify"] or has_verus(d):
                return f"{d['name']} has Verus code and can invoke the macros of proc-macro crate {root}"
            # Only a library dependency can be re-exported, and only from the library's own sources (src/).
            texts = sources(d, "src") if prov["name"] in d.get("lib_deps", d["deps"]) else []
            if exports or (any(re.search(rf"\b{re.escape(lib)}\b", t) for t in texts)
                           and any(PUB_EXPORT.search(t) for t in texts)):
                why = renamed(d["name"])
                if why is not None:
                    return why
                todo.append((d, root, exports))
    return None


def _file_module(sub: str) -> str | None:
    """The last segment of a crate source file's module (`src/a/b.rs` -> `b`, `src/a/mod.rs` -> `a`), or None for a
    crate root (src/lib.rs, src/main.rs, a bin, test, bench or example file)."""
    parts = sub.split("/")
    if len(parts) < 2 or parts[0] != "src" or parts[1] in ("bin",) or sub in ("src/lib.rs", "src/main.rs"):
        return None
    if parts[-1] == "mod.rs":
        return parts[-2] if len(parts) > 2 else None
    return parts[-1][:-3]


def _removed_free_fns(ci, own: list[tuple[str, str | None, str | None]], moved=frozenset()):
    """{name: module last segment (None: the crate root)} of the pub free fns the crate's library files delete (the
    files compared together: a fn moved between files of the crate is not deleted), plus the set of deleted pub
    names that are not free fns (an impl's or a trait's item, any other kind). None when a side does not parse."""
    old: dict[tuple, tuple] = {}
    new: set[tuple] = set()
    try:
        for sub, a, b in own:
            for side, src in ((0, a), (1, b)):
                for it in ci.items(ci.tokens(src)) if src is not None else []:
                    if it.name is None:
                        continue
                    k = (it.kind in FN_KINDS,) + ci._vkey(it)
                    if not side and moved and ci.identity(it) in moved:
                        continue  # moved unchanged to another crate (contract_items.moves): not deleted
                    if side:
                        new.add(k)
                    elif it.public:
                        old[k] = (it, sub)
    except (ci.ParseError, IndexError, RecursionError):
        return None
    free: dict[str, str | None] = {}
    other: set[str] = set()
    for k, (it, sub) in old.items():
        if k in new:
            continue
        path = it.key[:-2]
        if it.kind in FN_KINDS and not any(path[i] in ("impl", "trait") for i in range(0, len(path), 2)):
            mods = [path[i + 1] for i in range(0, len(path) - 1, 2) if path[i] == "mod"]
            free[it.name] = mods[-1] if mods else _file_module(sub)
        else:
            other.add(ci._name(it))
    return free, other


def _use_entries(toks, i: int, end: int):
    """The paths of the use tree toks[i+1:end] (`i`: the `use` token): yields (kind, segments, token index of the last
    segment or alias), kind 'path' (a leaf path), 'glob' (`p::*`, segments of p) or 'alias' (`p as a`: the alias's
    index)."""
    stack: list[list[str]] = [[]]
    cur: list[str] = []
    last = None
    j = i + 1
    while j < end:
        t = toks[j][0]
        if t == "$" and j + 1 < end:
            cur.append("$" + toks[j + 1][0])
            last, j = j + 1, j + 2
            continue
        if t == "{":
            stack.append(stack[-1] + cur)
            cur, last = [], None
        elif t in (",", "}"):
            if cur and last is not None:
                yield "path", stack[-1] + cur, last
            cur, last = [], None
            if t == "}":
                stack.pop()
        elif t == "*":
            yield "glob", stack[-1] + cur, j
            cur, last = [], None
        elif t == "as" and j + 1 < end:
            yield "alias", stack[-1] + cur, j + 1
            cur, last = [], None
            j += 2
            continue
        elif ci_ident(t):
            cur.append(t)
            last = j
        j += 1
    if cur and last is not None:
        yield "path", stack[-1] + cur, last


def ci_ident(t: str) -> bool:
    return bool(IDENT_RE.fullmatch(t))


def _uses(toks):
    """(start, end, public, entries) of each `use` declaration in toks (`broadcast use` too)."""
    out = []
    i, n = 0, len(toks)
    while i < n:
        if toks[i][0] == "use" and (i == 0 or toks[i - 1][0] not in (".", ":")):
            j = i
            depth = 0
            while j < n and not (toks[j][0] == ";" and depth == 0):
                depth += (toks[j][0] in "({[") - (toks[j][0] in ")}]")
                j += 1
            pub = i > 0 and (toks[i - 1][0] == "pub" or (toks[i - 1][0] == ")" and i > 3 and "pub" in
                                                          (toks[i - 4][0], toks[i - 3][0])))
            out.append((i, j, pub, list(_use_entries(toks, i, j))))
            i = j + 1
        else:
            i += 1
    return out


def _inline_mods(ci, toks) -> list[str | None]:
    """For each token, the name of the innermost inline `mod name { .. }` around it (None: the file's own module)."""
    out: list[str | None] = [None] * len(toks)
    stack: list[tuple[int, str]] = []
    for i in range(len(toks)):
        while stack and i > stack[-1][0]:
            stack.pop()
        out[i] = stack[-1][1] if stack else None
        if toks[i][0] == "mod" and i + 2 < len(toks) and toks[i + 2][0] == "{":
            stack.append((ci._match(toks, i + 2), toks[i + 1][0]))
    return out


def remaining_references(ci, files: list[tuple[str, str, str]], owner: str, owner_names: set[str],
                         gone: dict[str, str | None]) -> dict[str, list[str]]:
    """Where the tree can still reach each deleted free fn of crate `owner`: {name: [where]} for the names with a
    possible reference, and {'*': [why]} when the reader cannot decide (see the section comment). `files`: (crate, path,
    text) of every source of the tree; `owner_names`: the owning crate's names as a path root (its identifier and any
    Cargo rename); `gone`: the deleted fns' names and module last segments (None: the crate root)."""
    out: dict[str, list[str]] = {}
    toks_of: dict[int, list] = {}
    uses_of: dict[int, list] = {}

    def toks_at(idx: int) -> list:
        if idx not in toks_of:
            try:
                toks_of[idx] = ci.tokens(files[idx][2])
            except (ci.ParseError, IndexError, RecursionError):
                out.setdefault("*", []).append(f"{files[idx][1]}: does not tokenize")
                toks_of[idx] = []
        return toks_of[idx]

    def uses_at(idx: int) -> list:
        if idx not in uses_of:
            uses_of[idx] = _uses(toks_at(idx))
        return uses_of[idx]

    def words(xs) -> re.Pattern:
        return re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(xs)) + r")\b")

    for idx, (crate, path, text) in enumerate(files):
        if crate == owner and re.search(r"#\s*\[\s*path\s*=", COMMENT.sub("", text)):
            out.setdefault("*", []).append(f"{path}: a #[path] attribute (module names unknown)")
        if any(m in text for m in MACRO_BUILDERS):
            toks = toks_at(idx)
            for k in range(len(toks) - 1):
                if toks[k][0] in MACRO_BUILDERS and toks[k + 1][0] in ("!", ":"):
                    out.setdefault("*", []).append(f"{path}:{toks[k][1]}: {toks[k][0]} builds identifiers")
                    break
    by_mod: dict[str | None, set[str]] = {}
    for name, m in gone.items():
        by_mod.setdefault(m, set()).add(name)
    for mod, group in sorted(by_mod.items(), key=lambda x: x[0] or ""):
        S = set(owner_names) if mod is None else {mod}
        tainted = {owner}
        while True:  # S and the tainted crates, to a fixed point
            grew = False
            rx = words(S)
            for idx, (crate, path, text) in enumerate(files):
                if not rx.search(text):
                    continue
                toks = toks_at(idx)
                mods = None
                for _, _, pub, entries in uses_at(idx):
                    for kind, segs, at in entries:
                        if kind == "alias" and segs and segs[-1] in S and toks[at][0] not in S:
                            S.add(toks[at][0])
                            grew = True
                        if kind == "glob" and segs and segs[-1] in S:
                            if crate not in tainted:
                                tainted.add(crate)
                                grew = True
                            if pub:
                                mods = mods or _inline_mods(ci, toks)
                                here = mods[at] or (_file_module(path.split("/", 1)[1]) if "/" in path else None)
                                add = {here} if here else set(owner_names if crate == owner else
                                                              {crate.replace("-", "_")})
                                if not add <= S:
                                    S |= add
                                    grew = True
                for k in range(len(toks) - 4):  # `extern crate x as y`
                    if toks[k][0] == "extern" and toks[k + 1][0] == "crate" and toks[k + 2][0] in S \
                            and toks[k + 3][0] == "as" and toks[k + 4][0] not in S:
                        S.add(toks[k + 4][0])
                        grew = True
            if not grew:
                break
        named = words(group)
        for idx, (crate, path, text) in enumerate(files):
            spelled = named.search(text) is not None
            macro = "macro_rules" in text and re.search(r":\s*:\s*\$", text) is not None
            if not spelled and not macro:
                continue
            toks = toks_at(idx)
            n = len(toks)
            # A macro body that builds a path into S (`s::$x`, or `$crate::$x` in the owning crate).
            for k in range(1, n - 3) if macro else ():
                if toks[k][0] == ":" and toks[k + 1][0] == ":" and toks[k + 2][0] == "$":
                    q = toks[k - 1][0]
                    dollar = k >= 2 and toks[k - 2][0] == "$"
                    if (q in S and not dollar) or (q == "crate" and dollar and crate == owner):
                        out.setdefault("*", []).append(f"{path}:{toks[k][1]}: a macro builds a path into "
                                                       f"{'$crate' if dollar else q}")
            if not spelled:
                continue
            in_use: dict[int, str | None] = {}  # token index of a use path's leaf -> its qualifier (None: none)
            spans = []
            for s, e, _, entries in uses_at(idx):
                spans.append((s, e))
                for kind, segs, at in entries:
                    if kind == "path" and toks[at][0] in group:
                        in_use[at] = segs[-2] if len(segs) >= 2 else None
                    elif kind == "alias" and segs and segs[-1] in group:
                        in_use[at - 2] = segs[-2] if len(segs) >= 2 else None
            si = 0
            for k in range(n):
                name = toks[k][0]
                if name not in group:
                    continue
                while si < len(spans) and spans[si][1] < k:
                    si += 1
                where = f"{path}:{toks[k][1]}"
                if si < len(spans) and spans[si][0] <= k <= spans[si][1]:  # inside a use declaration
                    if k not in in_use:
                        continue  # a module segment of a use path (`name::x`), or an alias spelling the name
                    q = in_use[k]
                else:
                    prev = toks[k - 1][0] if k else ""
                    if prev == "." and not (k >= 2 and toks[k - 2][0] == "."):
                        continue  # a method or field
                    if prev in _DEFINES or (prev == "!" and k >= 2 and toks[k - 2][0] == "macro_rules"):
                        continue  # a definition of a same-named item
                    if k + 3 < n and toks[k + 1][0] == ":" and toks[k + 2][0] == ":" and ci_ident(toks[k + 3][0]):
                        continue  # a module or type named like it (`name::x`)
                    if k >= 3 and toks[k - 1][0] == ":" and toks[k - 2][0] == ":":
                        q = toks[k - 3][0]
                        if k >= 4 and toks[k - 4][0] == "$":
                            q = "crate" if q == "crate" else "$"
                        elif q in (">", "Self"):
                            continue  # an associated item of a type
                    else:
                        q = None
                if q == "$":
                    out.setdefault(name, []).append(f"{where} (a macro variable qualifies it)")
                elif q in S:
                    out.setdefault(name, []).append(f"{where} (qualified by {q})")
                elif q in (None, "crate", "self", "super") and crate in tainted:
                    out.setdefault(name, []).append(
                        f"{where} ({'bare' if q is None else q + '::'} in "
                        f"{'the owning crate' if crate == owner else 'a crate glob-importing its module'})")
    return out


def removal_bound(cs: list[dict], c: dict, own: list[tuple[str, str | None, str | None]], nar: list[str],
                  changed: list[str], ws_rel: str, texts, ci, ws: Path | None = None, moved=frozenset()):
    """For contract_dependents: when every narrowing `nar` of crate `c` is the deletion of a pub free spec fn or
    broadcast lemma and no source of the tree can still resolve to any deleted free fn of `c` (remaining_references),
    (the deleted free fns' names, the crates whose changed files spell one of them at the base); else None (keep every
    verified dependent). `own`: c's library files as (crate-relative path, base, head); the tree's sources are the
    files of the crates of `cs` and, with `ws`, every tracked .rs file under it. Fails closed on any error."""
    try:
        got = _removed_free_fns(ci, own, moved) if ci is not None else None
        if got is None:
            return None
        free, _ = got
        for x in nar:
            name, _, rest = x.partition(" (")
            if not rest.endswith("-> removed)") or name not in free:
                return None
        if not free:
            return None
        files: dict[Path, tuple[str, str]] = {}
        ordered = sorted(cs, key=lambda d: len(str(d["dir"])), reverse=True)

        def crate_of(f: Path) -> tuple[str, str]:
            d = next((d for d in ordered if f == d["dir"] or str(f).startswith(str(d["dir"]) + "/")), None)
            return (d["name"], f.relative_to(d["dir"]).as_posix()) if d else (f"?{f}", f.name)

        why = proc_macro_reach(cs, ws)
        if why is not None:
            print(f"affected: removal bound: {why}", file=sys.stderr)
            return None
        for d in cs:
            for f in rust_files(d["dir"]):
                files[f.resolve()] = crate_of(f)
        if ws is not None:
            for _, f in tree_rust_files(ws):
                files.setdefault(f.resolve(), crate_of(f.resolve()))
        names = {c["name"].replace("-", "_")}
        rename = rf'(?m)^\s*([A-Za-z0-9_-]+)\s*=\s*\{{[^}}\n]*package\s*=\s*"{re.escape(c["name"])}"'
        for m in [d["dir"] / "Cargo.toml" for d in cs] + ([ws / "Cargo.toml"] if ws is not None else []):
            if m.is_file():
                text = m.read_text()
                got = re.findall(rename, text)
                if len(got) != len(re.findall(rf'\bpackage\s*=\s*"{re.escape(c["name"])}"', text)):
                    print(f"affected: removal bound: {m}: a rename of {c['name']} this reader cannot place",
                          file=sys.stderr)
                    return None
                names |= {k.replace("-", "_") for k in got}
        srcs = [(crate, f"{crate}/{sub}" if not crate.startswith("?") else crate[1:],
                 f.read_text(encoding="utf-8", errors="replace")) for f, (crate, sub) in sorted(files.items())]
        refs = remaining_references(ci, srcs, c["name"], names, free)
        if refs:
            for k, v in sorted(refs.items()):
                print(f"affected: removal bound: {k if k != '*' else 'undecided'}: {'; '.join(v[:5])}"
                      f"{' ..' if len(v) > 5 else ''}", file=sys.stderr)
            return None
        ordered_rel = sorted(cs, key=lambda d: len(d["rel"]), reverse=True)
        namers: set[str] = set()
        for path in changed:
            rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
            if rel is None or not rel.endswith(".rs"):
                continue
            d = next((o for o in ordered_rel if rel.startswith(o["rel"] + "/")), None)
            if d is None or d["name"] in namers:
                continue
            base = texts(path)[0]
            if base is not None and any(re.search(rf"\b{re.escape(n)}\b", base) for n in free):
                namers.add(d["name"])
        return set(free), namers
    except Exception as e:  # noqa: BLE001 -- fail closed
        print(f"affected: removal bound failed ({e}): every verified dependent", file=sys.stderr)
        return None


# --- Rustdoc dependents (doc_dependents): which reverse dependencies of an edited crate need rustdoc again.
#
# `cargo doc --no-deps` of a dependent D, warnings denied, can only change result through D's own doc text: its
# intra-doc links resolve into its dependencies, so an edited crate X that adds, removes, renames, hides or changes the
# kind of an item can break (or make ambiguous) a link in D. A compile error of D is not rustdoc's to catch:
# coral-main-quick's workspace clippy finds it. Docs X's re-exports inline into D are X's own text, documented
# with X. So D needs rustdoc only when a word inside one of its doc links (link_names) is a name X's diff touches
# (doc_change_names). A name reached through an import that the link does not spell (`use x::m::Foo;` then `[Foo]`
# after X hides `m`) breaks D's `use` too, which clippy refuses.

RUST_KEYWORDS = frozenset("as async await break const continue crate dyn else enum extern false fn for if impl in let "
                          "loop match mod move mut pub ref return self Self static struct super trait true type unsafe "
                          "use where while".split())
# Items a plain build (rustdoc's, ghost code erased) does not have: no doc link can resolve to one.
GHOST_KINDS = frozenset({"spec", "closed-spec", "proof", "group", "assume", "global"})
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Doc text: `///` and `//!` lines (not `////`), `/** .. */` and `/*! .. */` blocks, `#[doc = "literal"]`.
DOC_COMMENT = re.compile(r"^[ \t]*//[/!](?!/)([^\n]*)$|/\*[*!](?![*/])(.*?)\*/", re.M | re.S)
DOC_ATTR = re.compile(r"#!?\[\s*doc\s*=")
DOC_ATTR_STR = re.compile(r'#!?\[\s*doc\s*=\s*(?:r(#*)"(.*?)"\1|"((?:\\.|[^"\\])*)")\s*\]', re.S)
DOC_CFG_ATTR = re.compile(r"cfg_attr\s*\([^\]]*\bdoc\s*=")
# A link's text, its target, and a reference definition (`[x]: path`).
LINK_PART = re.compile(r"\[([^\[\]\n]*)\](?:\(([^()\s]*)\)|:[ \t]*(\S+))?")
# What rustdoc resolves as an intra-doc link (a link's text or target, backticks allowed): a path with an optional
# disambiguator (`fn@`), generics and `()` or `!`. Other bracketed text (`[0, n)`, `[i]` of a slice) is prose or code.
LINK_PATH = re.compile(r"`?(?:[a-z]+@)?(?:crate|self|super|[A-Za-z_]\w*)(?:::[A-Za-z_]\w*)*(?:<[^<>]*>)?(?:\(\)|!)?`?")
# Words a changed header's neighbourhood often holds that name no item of the edited crate (primitives, the prelude,
# common attribute words): a link spelling one resolves outside the crate. An item of that name is still a name.
PRELUDE = frozenset("bool char str u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64 Option Some None "
                    "Result Ok Err Vec String Box Clone Copy Debug Default Eq PartialEq Ord PartialOrd Hash Send Sync "
                    "Sized Drop Fn FnMut FnOnce Iterator IntoIterator From Into AsRef AsMut ToString ToOwned derive "
                    "allow cfg verifier inline must_use doc test".split())
STR_LIT = re.compile(r'"((?:\\.|[^"\\])*)"')


def _idents(words) -> set[str]:
    return {w for t in words for w in IDENT_RE.findall(t) if w not in RUST_KEYWORDS}


def doc_texts(text: str) -> list[str] | None:
    """The doc text of one source file, comment by comment, or None when it cannot be read from the source: a doc set by `cfg_attr` or from `include_str!`, or a non-literal
    `#[doc = ..]` (a macro's `concat!` or argument) with a string piece whose brackets do not pair (a link split around an argument). A file with other non-literal doc
    attributes adds all its string literals (a doc macro's pieces and its callers' arguments are literals in the same file)."""
    if DOC_CFG_ATTR.search(text):
        return None
    docs = [m.group(1) or m.group(2) or "" for m in DOC_COMMENT.finditer(text)]
    docs += [m.group(2) or m.group(3) or "" for m in DOC_ATTR_STR.finditer(text)]
    if len(DOC_ATTR.findall(text)) != len(DOC_ATTR_STR.findall(text)):
        for m in DOC_ATTR.finditer(text):
            if DOC_ATTR_STR.match(text, m.start()):
                continue  # a literal, read above
            eol = text.find("\n", m.end())
            attr = text[m.end():eol if eol >= 0 else len(text)]
            if "include_str" in attr or any(lit.count("[") != lit.count("]") for lit in STR_LIT.findall(attr)):
                return None  # a link split around a macro argument cannot be read
        docs += STR_LIT.findall(text)
    return docs


def link_names(text: str) -> set[str] | None:
    """The words inside the doc links of one source file (link text and target), or None when its doc text cannot be read from the source (doc_texts)."""
    docs = doc_texts(text)
    return None if docs is None else _idents(p for d in docs for m in LINK_PART.finditer(d) for p in m.groups() if p and LINK_PATH.fullmatch(p))


def _mod_heads(toks) -> list[tuple[str, tuple[str, ...]]]:
    """Each `mod NAME ;` or `mod NAME {` with what precedes it back to the previous item boundary (its attributes and
    visibility), sorted: contract_items' parser keys a module's items by the module path and records neither a
    `mod x;` line nor a module's own attributes, so `#[cfg(..)]` or `pub` on a module is read here."""
    out, text = [], [t for t, _ in toks]
    for i, t in enumerate(text):
        if t == "mod" and i + 2 < len(text) and IDENT_RE.fullmatch(text[i + 1]) and text[i + 2] in (";", "{"):
            s = i
            while s > 0 and text[s - 1] not in (";", "{", "}"):
                s -= 1
            out.append((text[i + 1], tuple(text[s:i + 2])))
    return sorted(out)


def _inner_attrs(ci, toks) -> list[tuple[str, ...]]:
    """The file's inner attributes (`#![..]`), in order: one such as `#![cfg(..)]` hides every item of the file."""
    out, i, text = [], 0, [t for t, _ in toks]
    while i + 2 < len(text):
        if text[i] == "#" and text[i + 1] == "!" and text[i + 2] == "[":
            k = ci._match(toks, i + 2)
            out.append(tuple(text[i:k + 1]))
            i = k + 1
        else:
            i += 1
    return out


HEADER_DIFF_MAX_CELLS = 4_000_000  # middles longer than this, multiplied, are not token-diffed (see _header_diff)


def _header_diff(a: tuple[str, ...], b: tuple[str, ...], ctx: int = 2) -> set[str]:
    """The words of two token sequences near where they differ (each changed span and `ctx` tokens either side): a
    field made private (`pub a: u32` to `a: u32`) names `a`, a new variant names itself. The common prefix and suffix
    are cut first; when the two middles are still large (a generated table's `const`: 180k tokens), every word of both
    middles counts instead of a token diff, whose time grows with the product of the lengths (30 min on such a table).
    That is a superset of the diff's words, so it can only document more dependents, never fewer."""
    p, n = 0, min(len(a), len(b))
    while p < n and a[p] == b[p]:
        p += 1
    s = 0
    while s < n - p and a[-1 - s] == b[-1 - s]:
        s += 1
    lo, ea, eb = max(0, p - ctx), len(a) - s, len(b) - s
    if ea - p == 0 and eb - p == 0:
        return set()
    if (ea - p) * (eb - p) > HEADER_DIFF_MAX_CELLS:
        return (_idents(a[lo:ea + ctx]) | _idents(b[lo:eb + ctx])) - PRELUDE
    out: set[str] = set()
    sm = difflib.SequenceMatcher(None, a[p:ea], b[p:eb], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            out |= _idents(a[max(0, p + i1 - ctx):p + i2 + ctx]) | _idents(b[max(0, p + j1 - ctx):p + j2 + ctx])
    return out - PRELUDE


def doc_change_names(old: str | None, new: str | None, ci) -> set[str] | None:
    """The names a doc link in a dependent crate could spell whose meaning one file's diff can change (`old`, `new`:
    the two sides, None where the file does not exist; `ci`: the contract_items module, whose parser this reuses): every
    item added, removed or with a changed header (visibility, attributes, kind, signature, a struct's fields, an
    enum's variants, a `use` list), every module whose declaration changed, every word of a changed impl header and its
    attributes. Not names: the body of an exec fn, and spec, proof and other ghost items (a plain build erases them).
    None (every dependent) when a side does not parse, a macro invocation other than `verus!` changed (it can make any
    item), or the file's inner attributes changed."""
    try:
        ta = ci.tokens(old) if old is not None else []
        tb = ci.tokens(new) if new is not None else []
        a, b = ci.items(ta), ci.items(tb)
        ma, mb_ = _mod_heads(ta), _mod_heads(tb)
        if old is not None and new is not None and _inner_attrs(ci, ta) != _inner_attrs(ci, tb):
            return None
    except (ci.ParseError, IndexError, RecursionError):
        return None
    names = {n for n, _ in set(ma) ^ set(mb_)}
    groups: dict[tuple, list[list]] = {}
    for side, its in ((0, a), (1, b)):
        for it in its:
            groups.setdefault(it.key, [[], []])[side].append(it)
    for olds, news in groups.values():
        for k in range(max(len(olds), len(news))):
            o = olds[k] if k < len(olds) else None
            n = news[k] if k < len(news) else None
            both = [x for x in (o, n) if x is not None]
            if o is not None and n is not None and o.header == n.header and o.body == n.body and o.attrs == n.attrs:
                continue
            if all(x.kind in GHOST_KINDS for x in both):
                continue
            if any(x.opaque for x in both):
                return None
            if o is None or n is None:  # added or removed: a link reaching it or anything inside it spells its name
                x = n or o
                names |= _idents(x.name.split()) if x.name else set()
                continue
            if o.header == n.header and o.attrs == n.attrs and o.kind in ("exec", "impl-header"):
                continue  # only an exec fn's body changed (or an impl's items, judged one by one)
            names |= _idents(n.name.split()) if n.name else set()
            names |= _header_diff(tuple(o.attrs) + o.header, tuple(n.attrs) + n.header)
    return names


def doc_dependents(cs: list[dict], ws_rel: str, changed: list[str], seeds: list[str], wide: list[str], texts,
                   loader=None) -> tuple[set[str], list[str]]:
    """The crates rustdoc must document for a change: the `seeds` (crates whose sources the
    diff edits) and those of their reverse dependencies whose doc links spell a name the seeds' diffs touch
    (doc_change_names, link_names); for a `wide` seed (a manifest edit that reaches the crate and its
    dependents) every reverse dependency. (the crates, one reason per kept dependent.) Fails closed per seed: a
    build.rs edit, a file it cannot read or judge, or a contract_items module that does not load keeps every reverse
    dependency of that seed; a dependent whose doc text cannot be read from its sources is kept. Raises KeyError for
    a seed that is not a workspace crate."""
    by_name = {c["name"]: c for c in cs}
    for s in list(seeds) + list(wide):
        if s not in by_name:
            raise KeyError(s)
    try:
        ci = (loader or _contract_items)()
    except Exception as e:  # noqa: BLE001 -- a missing parser keeps every dependent
        print(f"affected: contract_items unavailable ({e}): rustdoc of every dependent of an edited crate",
              file=sys.stderr)
        ci = None
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)
    keep: set[str] = set(seeds) | set(wide)
    why: list[str] = []
    links: dict[str, set[str] | None] = {}

    def link_set(d: str) -> set[str] | None:
        if d not in links:
            acc: set[str] | None = set()
            for f in lib_files(by_name[d]):
                got = link_names(f.read_text(encoding="utf-8", errors="replace"))
                if got is None:
                    acc = None
                    break
                acc |= got
            links[d] = acc
        return links[d]

    for s in sorted(set(seeds) | set(wide)):
        c = by_name[s]
        rdeps = sorted(reverse_dependencies(cs, {s}))
        if not rdeps:
            continue
        names: set[str] | None = None if s in wide or ci is None else set()
        reason = "its manifest edit" if s in wide else "contract_items unavailable"
        for path in changed if names is not None else ():
            rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
            if rel is None or next((o for o in ordered if rel.startswith(o["rel"] + "/")), None) is not c:
                continue
            sub = rel[len(c["rel"]) + 1:]
            if sub == "build.rs":
                names, reason = None, f"{path} (a build script) changed"
                break
            if not sub.endswith(".rs") or sub.split("/", 1)[0] in ("tests", "benches", "examples"):
                continue
            try:
                got = doc_change_names(*texts(path), ci)
            except Exception as e:  # noqa: BLE001 -- fail closed
                print(f"affected: reading {path} failed ({e})", file=sys.stderr)
                got = None
            if got is None:
                names, reason = None, f"{path}: a change the item reader cannot judge"
                break
            names |= got
        for d in rdeps:
            if names is None:
                keep.add(d)
                why.append(f"{d}: every dependent of {s} ({reason})")
                continue
            ln = link_set(d)
            if ln is None:
                keep.add(d)
                why.append(f"{d}: its doc text is not all in its sources (a non-literal #[doc = ..])")
            elif ln & names:
                keep.add(d)
                why.append(f"{d}: links {' '.join(sorted(ln & names)[:5])} ({s} changes them)")
    return keep, why


DOC_MARK = re.compile(r"\[|<|://")  # what rustdoc can refuse in a doc text: a link, a tag, a bare address


def doc_edited(cs: list[dict], ws_rel: str, changed: list[str], seeds: list[str], texts, loader=None) -> list[str]:
    """Those of the `seeds` (crates whose sources the diff edits) in which the edit can make rustdoc refuse a doc text, for tools/bar.sh: a doc text with a link, a tag or an address is new or changed, or a link
    of the crate says a name that the edit adds, removes or changes (doc_change_names). Not asked: a doc text that only moves within its file, into another module say. All edited crates took up to two minutes; the others are main's to document. Fails closed: what cannot be read or judged
    keeps its crate. Raises KeyError for a seed that is not a workspace crate."""
    by_name = {c["name"]: c for c in cs}
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)
    ci = (loader or _contract_items)()
    keep = []
    for s in sorted(set(seeds)):
        c, names, ask = by_name[s], set(), False
        for path in changed:
            rel = path[len(ws_rel) + 1:] if path.startswith(ws_rel + "/") else None
            if rel is None or next((o for o in ordered if rel.startswith(o["rel"] + "/")), None) is not c:
                continue
            sub = rel[len(c["rel"]) + 1:]
            if sub != "build.rs" and (not sub.endswith(".rs") or sub.split("/", 1)[0] in ("tests", "benches", "examples")):
                continue
            old, new = texts(path)
            docs, got = doc_texts(new or ""), doc_change_names(old, new, ci)
            if sub == "build.rs" or docs is None or got is None or any(DOC_MARK.search(d) for d in set(docs) - set(doc_texts(old or "") or ())):
                ask = True
                break
            names |= got
        if ask or names and any((links := link_names(f.read_text(encoding="utf-8", errors="replace"))) is None or links & names for f in lib_files(c)):
            keep.append(s)
    return keep


def dep_order(sel: list[dict]) -> list[dict]:
    """`sel` with every crate after the selected crates it depends on (stable otherwise)."""
    names = {c["name"] for c in sel}
    done: set[str] = set()
    out: list[dict] = []
    by_name = {c["name"]: c for c in sel}

    def visit(c: dict, stack: set[str]) -> None:
        if c["name"] in done or c["name"] in stack:
            return
        stack.add(c["name"])
        for d in c["deps"]:
            if d in names:
                visit(by_name[d], stack)
        stack.discard(c["name"])
        done.add(c["name"])
        out.append(c)

    for c in sel:
        visit(c, set())
    return out


PARKED_TOOL = Path(__file__).resolve().parent / "parked.py"


def parked_dirs(ws: Path, environ=os.environ, tool: Path = PARKED_TOOL) -> list[str]:
    """The parked crates' directories (coral/parked.list, read by tools/parked.py), or [] when CORAL_PARKED=1, or when
    the tree predates parked.py or the list (then nothing is parked: more is selected, never less)."""
    if not tool.is_file():
        return []
    spec = importlib.util.spec_from_file_location("parked", tool)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parked_dirs(ws) if mod.parked_enabled(environ) else []


def without_parked(cs: list[dict], dirs: list[str], edits: list[str]) -> tuple[list[dict], list[str]]:
    """(cs less the parked crates the diff does not edit, the names left out). A parked crate (in `dirs`) stays only
    when one of `edits` (workspace-relative changed paths) is its own file (a nested crate owns its own files); its
    reverse dependencies are not added back, so only its own checks run."""
    ordered = sorted(cs, key=lambda c: len(c["rel"]), reverse=True)
    edited = {o["name"] for o in (next((c for c in ordered if p.startswith(c["rel"] + "/")), None) for p in edits)
              if o is not None}
    drop = {c["name"] for c in cs if c["rel"] in set(dirs) and c["name"] not in edited}
    return [c for c in cs if c["name"] not in drop], sorted(drop)


# The output lines --build-scope shares with the full selection: one writer each, so the two cannot differ in form.
def verus_line(sel: list[dict]) -> str:
    return f"verus_packages={' '.join(c['name'] for c in sel if has_verus(c))}"


def verus_code_line(sel: list[dict]) -> str:
    return f"verus_code={' '.join(c['name'] for c in sel if c['verify'] and has_verus_macro(c))}"


def packages_line(sel: list[dict]) -> str:
    return f"packages={' '.join(c['name'] for c in sel)}"


def package_dirs_line(sel: list[dict]) -> str:
    return f"package_dirs={' '.join(c['name'] + '=' + c['rel'] for c in sel)}"


def contract_lines(items: list[str], deps: list[dict]) -> list[str]:
    return [f"contract_items={', '.join(items)}",
            f"contract_dependents={' '.join(c['name'] + '=' + c['rel'] for c in deps)}"]


def compile_lines(full: bool, deps: list[dict], by: str) -> list[str]:
    return [f"compile_full={'true' if full else 'false'}", f"compile_dependents={' '.join(c['name'] for c in deps)}",
            f"compile_full_by={by}"]


# The rules of a selection, one function each, in the order main() calls them: a new rule is a new function, one call
# and its output line.
def _parked_scope(a, cs, parked, parked_out, workspace, ws):
    """parked.list: the crates left out of the universe unless the diff edits them."""
    if parked:  # parked.list: out of the universe and of reverse dependencies unless the diff edits them
        edits: list[str] = []
        if a.base and not a.all:
            top = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, cwd=ws,
                                      check=True).stdout.strip()).resolve()
            wrel = ws.relative_to(top).as_posix()
            edits = [p[len(wrel) + 1:] for p in changed_files(a.base, a.head) if p.startswith(wrel + "/")]
        cs, skipped = without_parked(workspace, parked, edits)
        parked_out = set(skipped)
        if skipped:
            print(f"affected: parked crates left out (parked.list; CORAL_PARKED=1 keeps them): {' '.join(skipped)}",
                  file=sys.stderr)
    return cs, parked_out


def _mutants_change(a, changed, lanes, mutants, mutants_gone, mutants_ids, ws_rel):
    """What the diff changes of the planted controls' configuration (MUTANTS_CONFIG and the files of MUTANTS_DIR)."""
    if f"{ws_rel}/{MUTANTS_CONFIG}" in changed and not lanes:
        m = mutants_config_change(*root_manifest_texts(f"{ws_rel}/{MUTANTS_CONFIG}", a.base, a.head))
        if isinstance(m, str):
            mutants = "wide"
            print(f"affected: {MUTANTS_CONFIG} edit reaches every control: {m}", file=sys.stderr)
        else:
            mutants, (mutants_ids, mutants_gone) = "entries", m
            print(f"affected: {MUTANTS_CONFIG} edit adds or changes {' '.join(sorted(mutants_ids)) or 'no entry'},"
                  f" removes {' '.join(sorted(mutants_gone)) or 'no entry'}", file=sys.stderr)
    # The control files (MUTANTS_DIR): each one's entries, as if its edit were an entry edit of MUTANTS_CONFIG.
    # One that only moved holds the same entries.
    rows = [] if lanes else control_files(ws_rel, sorted({*changed} - moved_whole(a.base, a.head)))
    fids, fgone, mutants_crates, fwide = mutants_files_change(ws_rel, rows, many_texts(rows, a.base, a.head).get) if rows else (set(), set(), set(), "")
    if fwide:
        mutants = "wide"
        print(f"affected: {MUTANTS_DIR} edit reaches every control: {fwide}", file=sys.stderr)
    elif mutants != "wide" and (fids or fgone or mutants_crates):
        mutants = "entries"
        mutants_ids, mutants_gone = mutants_ids | fids, mutants_gone | fgone
        print(f"affected: {MUTANTS_DIR} edit adds or changes {' '.join(sorted(fids)) or 'no entry'},"
              f" removes {' '.join(sorted(fgone)) or 'no entry'}", file=sys.stderr)
    return mutants, mutants_crates, mutants_ids, mutants_gone


def _reader_crates(a, changed, cs, exec_rows, full, gone, readers, root, sel, ws_rel):
    """readers=: the selected crates that own no changed file."""
    if a.edited and not full:
        # readers=: the selected crates that own no changed file but read one at run time (declared
        # `[package.metadata.coral] reads`): their code is unchanged, so tools/bar.sh leaves their tests to
        # coral-main-tests and does not verify, lint or feature-check them.
        _, own = select([dict(c, reads=()) for c in cs], ws_rel, changed, gone, dependents=False, root=root,
                    exec_data=exec_rows)
        owned = {c["name"] for c in own}
        readers = [c["name"] for c in sel if c["name"] not in owned]
    return readers


def _module_scopes(a, changed, cs, full, mscope, readers, sel, workspace, ws_rel):
    """module_scope= and modules=: the module-scoped crates and what of each is checked."""
    if a.edited and not full and not a.build_scope:
        for c in sel:
            # A crate Verus does not verify (a plain test crate) is module-scoped for its tests only.
            if c.get("verify_scope") != "modules" or c["name"] in readers:
                continue
            verified = has_verus(c) and c["verify"]
            sc, why = module_scope(c, ws_rel, changed, lambda p: root_manifest_texts(p, a.base, a.head),
                                   verified=verified, dep_dirs=() if verified else dependency_dirs(cs, c),
                                   crates=workspace)
            if sc is None:
                print(f"affected: module-scoped {c['name']} checked whole: {why}", file=sys.stderr)
            else:
                mscope[c["name"]] = sc
                print(f"affected: module-scoped {c['name']}: {why}", file=sys.stderr)


def _contract_change(a, cdeps, changed, citems, cs, full, lanes, narrowed, readers, sel, ws, ws_rel):
    """contract_items= and contract_dependents=. A crate of readers= is one of these dependents: it owns no changed file, and the bar does not verify it for having read one."""
    if a.edited and not full and not lanes:
        citems, cdeps = contract_dependents(cs, ws_rel, changed, [c for c in sel if c["name"] not in readers],
                                            lambda p: root_manifest_texts(p, a.base, a.head), narrowed=narrowed,
                                            ws=ws)
        if cdeps:
            print(f"affected: contract changes ({', '.join(citems)}) reach verified dependents: "
                  f"{' '.join(c['name'] for c in cdeps)}", file=sys.stderr)
    return citems, cdeps


def _shape_change(a, changed, cs, ftargets, full, lanes, sdeps, sel, sitems, ws_rel):
    """shape_items=, shape_dependents= and feature_targets=."""
    if a.edited and not full and not lanes:
        sitems, sdeps = shape_dependents(cs, ws_rel, changed, sel,
                                         lambda p: root_manifest_texts(p, a.base, a.head))
        if sdeps:
            print(f"affected: pub item shape changes ({', '.join(sitems)}) reach direct dependents: "
                  f"{' '.join(c['name'] for c in sdeps)}", file=sys.stderr)
        ftargets = feature_targets(cs, sel, sitems)
        for r, t, hit in ftargets:
            print(f"affected: feature-gated target {r}/{t['name']} ({t['kind']}, features "
                  f"{','.join(t['features'])}) names a changed pub item: {hit!r}", file=sys.stderr)
    return ftargets, sitems, sdeps


def _controls(a, cdeps, changed, cs, ctl_est, ctl_left, ctl_mods, ctl_reach, ctl_run, ctl_sites, full,
              lanes, mutants_ids, readers, sel, test_only, ws, ws_rel):
    """controls_*=: the planted controls the change can move, within the budget."""
    if a.edited and not lanes:
        # The planted controls the change can move: their expected site's
        # file changed, or their crate is edited or a contract dependent (select_controls), within the budget.
        index = control_index(ws)
        reached = set() if full else {c["name"] for c in sel} | {c["name"] for c in cdeps}
        ctl_sites, ctl_reach = select_controls(index, ws_rel, changed, reached)
        # The crates the bar's verus step verifies (verus_dirs= less the readers and the test-only crates): their
        # controls skip the baseline.
        verified = {c["name"] for c in sel if has_verus(c) and c["verify"]} - set(readers) - set(test_only)
        if not skips_verified_baselines(ws):
            verified = set()
        ctl_run, ctl_left, ctl_est = plan_controls(
            [ctl_sites, ctl_reach], {i: c for i, (c, _) in index.items()},
            load_control_costs(a.controls_costs, a.controls_secs), a.controls_budget, a.controls_unknown,
            always=sorted(i[len("expect:"):] for i in mutants_ids if i.startswith("expect:")), verified=verified)
        ctl_mods = control_modules(index, ctl_run, cs)
        print(f"affected: planted controls: {len(ctl_sites)} with a changed expected site, {len(ctl_reach)} more "
              f"in the edited crates and contract dependents; {len(ctl_run)} fit (estimated {ctl_est:.0f} s), "
              f"{len(ctl_left)} left", file=sys.stderr)
    return ctl_sites, ctl_reach, ctl_run, ctl_left, ctl_est, ctl_mods


def _reader_suites(a, changed, exec_rows, full, gone, lanes, names, parked_out, reader_run,
                   readers, workspace, ws, ws_rel):
    """reader_tests=: the readers whose whole suite runs before the merge."""
    if a.edited and not full and not lanes:
        # reader_tests=: the readers (declared reads), the parked readers and the [exec_data] crates of a changed
        # file whose whole suite is cheap run before the merge (reader_suites)
        cands = readers + parked_readers([c for c in workspace if c["name"] in parked_out], ws_rel, changed, gone)
        cands += sorted(set(consumer_tests(exec_rows, changed)) - names)
        costs = crate_test_secs(Path(ws).resolve().parent / "ci" / "main_test_costs.tsv")
        reader_run, reader_left = reader_suites(cands, costs)
        # a cheap reader whose code names neither a changed file nor its directory (a manifest reader on a
        # declaration edit) is left out: its build would be most of the +100 s a decl edit costs
        wpaths = [p[len(ws_rel) + 1:] for p in changed if p.startswith(ws_rel + "/")]
        by_name = {c["name"]: c for c in workspace}
        kinds = [r for r in reader_run if names_changed_kind(by_name[r], wpaths)]
        for r in reader_run:
            if r not in kinds:
                print(f"affected: reader {r}: its code names no changed file or its directory; suite left to "
                      f"coral-main-tests", file=sys.stderr)
        reader_run = kinds
        for r in reader_run:
            rec = "no record" if costs is None or r not in costs else f"{costs[r]:g} s"
            print(f"affected: reader tests {r}: reads a changed file; whole suite before the merge ({rec} on "
                  f"coral-main-tests, at most {READER_SUITE_S:g} s){' (parked)' if r in parked_out else ''}",
                  file=sys.stderr)
        # A costlier reader of changed data (data_reads: a file it reads that is not code or a doc) whose code
        # names the data's kind is named to run whole too, its heavy tests skipped
        data_run = data_reader_suites([r for r, _ in reader_left if r not in parked_out], by_name, wpaths)
        for r in data_run:
            d = data_reads(by_name[r], wpaths)
            print(f"affected: reader tests {r}: reads changed data ({d[0]}{f' and {len(d) - 1} more' if len(d) > 1 else ''})"
                  f"; whole suite before the merge, heavy tests skipped", file=sys.stderr)
        reader_run += data_run
        reader_left = [(r, sec) for r, sec in reader_left if r not in data_run]
        for r, sec in reader_left:
            why = "ci/main_test_costs.tsv unreadable" if costs is None else f"{sec:g} s > {READER_SUITE_S:g} s"
            print(f"affected: reader {r}: suite left to coral-main-tests ({why}); its [premerge] items run",
                  file=sys.stderr)
    return reader_run


def _premerge_items(a, changed, cs, full, lanes, mscope, names, parked_out, premerge, pverus,
                    pverus_absent, reader_run, readers, table, workspace, ws, ws_rel):
    """premerge_tests= and premerge_verus=: the config/consumers rows a changed path matches, and the named-file tests."""
    if table is not None and not lanes:
        # a reader (declared read, not edited) keeps its item, unless reader_tests= names its whole suite
        premerge = premerge_tests(table["[premerge]"], changed, names - set(readers) | set(reader_run),
                                  parked_out)
        if a.edited and not full:
            # the tests of a source file naming a changed file (named_file_tests), for the crates whose whole
            # suite does not run: their items join premerge_tests=
            root_ci = Path(ws).resolve().parent / "ci"
            whole = (names - set(readers)) | set(reader_run)
            named = named_file_tests(cs + [c for c in workspace if c["name"] in parked_out], ws_rel, changed,
                                     whole, heavy_tests(root_ci / "main_test_costs.tsv",
                                                        root_ci / "bar_test_costs.tsv"))
            for c, items in sorted(named.items()):
                print(f"affected: named-file tests {c}: {len(items)} tests of files naming a changed file",
                      file=sys.stderr)
                premerge += [i for i in items if i not in premerge]
        if a.edited and not full and mscope:
            gone_items = scoped_out_premerge(table["[premerge]"], changed, premerge, mscope,
                                             {c["name"]: c["rel"] for c in workspace}, ws_rel)
            for t in gone_items:
                print(f"affected: pre-merge consumer test {t} left out: its crate's own edit, module-scoped, does "
                      f"not reach its module (scoped_out_premerge)", file=sys.stderr)
            premerge = [t for t in premerge if t not in gone_items]
        for t in premerge:
            print(f"affected: pre-merge consumer test {t} (config/consumers [premerge])", file=sys.stderr)
        pverus, pverus_absent = premerge_verus(table["[premerge_verus]"], changed, parked_out,
                                               {c["name"]: Path(c["dir"]) for c in workspace})
        for t in pverus:
            print(f"affected: pre-merge Verus module {t} (config/consumers [premerge_verus])", file=sys.stderr)
        for t in pverus_absent:
            print(f"affected: pre-merge Verus module {t} skipped: no such module in this tree", file=sys.stderr)
    return premerge, pverus, pverus_absent


def _symbol_dependents(a, changed, citems, cs, full, lanes, names, premerge, reader_run,
                       readers, sel, sitems, ssel, ws, ws_rel):
    """symbol_*=: the dependent modules and tests that name a changed item; its tests join premerge_tests=."""
    if a.edited and not full and not lanes and (sitems or sel):
        # symbol-level dependents (symbol_dependents): the dependent modules and tests that name a changed pub
        # item, or match on an enum whose new variant the diff produces; their tests join premerge_tests=
        root_ci = Path(ws).resolve().parent / "ci"
        ssel = symbol_dependents(cs, ws_rel, changed, [c for c in sel if c["name"] not in readers],
                                 lambda p: root_manifest_texts(p, a.base, a.head), sitems,
                                 heavy_tests(root_ci / "main_test_costs.tsv", root_ci / "bar_test_costs.tsv"),
                                 (names - set(readers)) | set(reader_run),
                                 _secs_table(root_ci / "main_verus_crate_secs.tsv"),
                                 _secs_table(root_ci / "main_test_costs.tsv", "crate"), citems=citems)
        for k in ssel.verus:
            print(f"affected: symbol Verus module {k}: names {ssel.why[k]}", file=sys.stderr)
        for c in dict.fromkeys(premerge_crate(t) for t in ssel.tests):
            n = sum(premerge_crate(t) == c for t in ssel.tests)
            print(f"affected: symbol tests {c}: {n} tests of files naming {ssel.why.get(c, '?')}", file=sys.stderr)
        if ssel.verus_left or ssel.tests_left:
            print(f"affected: symbol dependents capped (at most {SYMBOL_MAX_VERUS_MODULES} modules of "
                  f"{SYMBOL_MAX_VERUS_CRATES} crates, {SYMBOL_MAX_TESTS} tests of {SYMBOL_MAX_TEST_CRATES} crates): "
                  f"left to the post-merge sweeps: modules {' '.join(ssel.verus_left) or 'none'}; "
                  f"{len(ssel.tests_left)} tests", file=sys.stderr)
        if ssel.unjudged:
            print(f"affected: symbol dependents: a change the judge cannot read in {' '.join(ssel.unjudged)}; "
                  f"its dependents are left to the post-merge sweeps", file=sys.stderr)
        premerge += [t for t in ssel.tests if t not in premerge]
    return premerge, ssel


def _reader_dependents(a, changed, cs, extra, full, lanes, sel, ws_rel):
    """The dependents that may read an edited crate's files at run time join extra_tests=."""
    if a.edited and not full and not lanes:
        for c in reader_dependents(cs, sel, changed=[p[len(ws_rel) + 1:] for p in changed
                                                     if p.startswith(ws_rel + "/")]):
            if c["name"] not in extra:
                extra[c["name"]] = []
                print(f"affected: dependent tests {c['name']} (depends on an edited crate and may read its files "
                      f"at run time)", file=sys.stderr)


def _lane_tests(a, changed, full, lane_left, lane_run, parked_out, readers, sel, table, top, workspace, ws, ws_rel):
    """lane_tests=: the named tests the bar's test lane runs, and those it leaves to main."""
    if a.edited and not full:
        # lane_tests=: the request's own files that need a feature and the [claim] items; the golden registry's rows, the [premerge] items and
        # the tests of the unedited crates that name a changed file by path are named as left to main
        root_ci = Path(ws).resolve().parent / "ci"
        by_path = named_file_tests(workspace, ws_rel, changed, {c["name"] for c in sel if c["name"] not in readers},
                                   heavy_tests(root_ci / "main_test_costs.tsv", root_ci / "bar_test_costs.tsv"))
        edited = {c["name"] for c in sel if c["name"] not in readers}
        folder_run, folder_left = folder_reader_tests(workspace, ws_rel, changed, test_secs(root_ci / "main_test_costs.tsv"), edited)
        lane_run, lane_left = lane_items(top, a.head, changed, [] if table is None else table["[premerge]"],
                                         parked_out, {c["name"]: Path(c["dir"]) for c in workspace},
                                         named=[*(i for v in by_path.values() for i in v), *(i for i, _ in folder_left)],
                                         gated=gated_file_tests(workspace, ws_rel, changed),
                                         claim=[*premerge_tests([] if table is None else table["[claim]"], changed, set(), parked_out),
                                                *(card_row_tests(workspace, changed, lambda ps: many_texts(ps, a.base, a.head), root_ci / "main_test_costs.tsv") if a.base else []),
                                                *declared_source_tests(workspace, ws_rel, changed), *folder_run])
    return lane_run, lane_left


def _tree_errors(exec_rows, rows, table, workspace, ws):
    """The completeness and table checks of the whole tree (lint.sh's complete gate)."""
    errs = verify_errors(workspace)
    known = {c["name"] for c in workspace}
    pre_rows = [] if table is None else table["[premerge]"] + table["[claim]"]
    pv_rows = [] if table is None else table["[premerge_verus]"]
    errs += [f"config/consumers names {c}, which is not a workspace crate"
             for c in sorted(({c for _, names in (rows or []) + exec_rows for c in names}
                              | {premerge_crate(i) for _, items in pre_rows for i in items if "=" in i}
                              | {i.split("::", 1)[0] for _, items in pv_rows for i in items if "::" in i}) - known)]
    errs += premerge_item_errors(pre_rows, {c["name"]: Path(c["dir"]) for c in workspace},
                                 {c["name"]: c for c in workspace})
    errs += gate_test_errors(Path(ws).resolve().parent / "ci" / "bar_gate_tests.tsv",
                             {c["name"]: Path(c["dir"]) for c in workspace}, {c["name"]: c for c in workspace})
    errs += heavy_premerge_items(pre_rows, Path(ws).resolve().parent / "ci" / "main_test_costs.tsv")
    errs += heavy_premerge_items(pre_rows, Path(ws).resolve().parent / "ci" / "bar_test_costs.tsv", {})
    errs += premerge_verus_item_errors(pv_rows, Path(ws).resolve().parent / "ci" / "main_verus_crate_secs.tsv")
    if table is not None and not CONSUMERS_FROM_MAIN:  # main's copy describes main's tree, not this one
        errs += table_errors(ws, table)
    return errs


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--base")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--only-files", type=Path, metavar="LIST", help="of the files changed since --base those alone that this list names, one a line")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--edited", action="store_true", help="only the crates owning a changed file")
    ap.add_argument("--lanes", action="store_true",
                    help="with --edited: only what tools/bar.sh's four pre-merge lanes read (the edited crates, their "
                         "module scope and test-only scope); no dependents, consumers, controls, "
                         "contract or shape analysis and no completeness checks (those run after merge)")
    ap.add_argument("--metadata", type=Path, metavar="JSON",
                    help="`cargo metadata --no-deps --format-version 1` output to read instead of running it")
    ap.add_argument("--output")
    ap.add_argument("--controls-budget", type=float, metavar="S",
                    help="with --edited: controls_run= holds the selected controls that fit S estimated seconds")
    ap.add_argument("--controls-costs", type=Path, metavar="TSV", help="recorded per-crate control costs "
                    "(ci/main_verus_costs.tsv)")
    ap.add_argument("--controls-secs", type=Path, metavar="DIR", help="this build slot's per-crate control seconds")
    ap.add_argument("--controls-unknown", type=float, default=CONTROL_UNRECORDED_S, metavar="S",
                    help=f"seconds per control of a crate with no record (default {CONTROL_UNRECORDED_S})")
    ap.add_argument("--compile-dependents", action="store_true",
                    help="with --base: also print compile_full= and compile_dependents=, the crates whose build the "
                         "diff can change other than the crates it edits (compile_dependents)")
    ap.add_argument("--build-scope", action="store_true",
                    help="with --edited and --base: print only packages=, package_dirs=, compile_full=, "
                         "compile_dependents=, compile_full_by= and contract_items=, each as --compile-dependents "
                         "prints it, and contract_dependents= only when an item is `crate:*` (a change that cannot be "
                         "judged: the one case the lander's train reads it in); compute nothing else")
    ap.add_argument("--build-inputs", action="store_true",
                    help="with --base: only the crates with a changed file that a build of them, or of a crate below them, can see "
                         "(select(build=True): no script, workflow or lint table of tools/ selects every crate); prints full=, packages=, "
                         "verus_packages= and verus_code= and computes nothing else")
    ap.add_argument("--doc-dependents", action="store_true",
                    help="only print doc_packages=: the --doc-seed crates and the dependents rustdoc must document "
                         "(doc_dependents); needs --base")
    ap.add_argument("--doc-edited", action="store_true", help="only print doc_packages=: those of the --doc-seed crates in which the edit can break a doc link (doc_edited); needs --base")
    ap.add_argument("--doc-seed", action="append", default=[], metavar="CRATE",
                    help="with --doc-dependents: a crate whose sources the diff edits (repeatable)")
    ap.add_argument("--doc-wide-seed", action="append", default=[], metavar="CRATE",
                    help="with --doc-dependents: a crate whose every dependent is documented (repeatable)")
    a = ap.parse_args(argv)
    ws = Path(a.workspace).resolve()
    if a.lanes and not a.edited:
        print("affected: --lanes needs --edited", file=sys.stderr)
        return 2
    if a.build_scope and (a.lanes or a.all or not (a.edited and a.base)):
        print("affected: --build-scope needs --edited and --base, without --lanes or --all", file=sys.stderr)
        return 2
    if a.build_inputs and (a.edited or a.all or not a.base):
        print("affected: --build-inputs needs --base, without --edited or --all", file=sys.stderr)
        return 2
    if a.only_files and not (a.edited or a.doc_edited):
        print("affected: --only-files needs --edited or --doc-edited", file=sys.stderr)
        return 2
    only = set(a.only_files.read_text().splitlines()) if a.only_files else None
    of_those = lambda files: files if only is None else [f for f in files if f in only]  # noqa: E731
    lanes = a.lanes
    workspace = crates(ws, a.metadata)  # the completeness checks below cover parked crates too
    cs = workspace
    parked_out: set[str] = set()
    parked = parked_dirs(ws)
    cs, parked_out = _parked_scope(a, cs, parked, parked_out, workspace, ws)
    if a.doc_dependents or a.doc_edited:
        if not a.base:
            print("affected: --doc-dependents and --doc-edited need --base", file=sys.stderr)
            return 2
        top = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, cwd=ws,
                                  check=True).stdout.strip()).resolve()
        texts = lambda p: root_manifest_texts(p, a.base, a.head)
        try:
            if a.doc_edited:
                keep, why = doc_edited(cs, ws.relative_to(top).as_posix(), of_those(changed_files(a.base, a.head)), a.doc_seed, texts), []
            else:
                keep, why = doc_dependents(cs, ws.relative_to(top).as_posix(), changed_files(a.base, a.head), a.doc_seed, a.doc_wide_seed, texts)
        except KeyError as e:
            print(f"affected: --doc-seed names no workspace crate: {e.args[0]}", file=sys.stderr)
            return 1
        for w in why:
            print(f"affected: rustdoc {w}", file=sys.stderr)
        print(f"doc_packages={' '.join(sorted(keep))}")
        return 0
    if DECLARED_READS_MISSING:
        print("affected: config/lint-rules/declared-reads.toml is absent here and on origin/main: selecting every crate",
              file=sys.stderr)
    elif DECLARED_READS_FROM_MAIN:
        print("affected: this tree predates config/lint-rules/declared-reads.toml; using origin/main's workspace_inputs",
              file=sys.stderr)
    root_manifest, root, extra = "unchanged", None, {}
    premerge: list[str] = []
    pverus: list[str] = []
    pverus_absent: list[str] = []
    readers: list[str] = []
    reader_run: list[str] = []
    ftargets: list[tuple[str, dict, str]] = []
    citems: list[str] = []
    cdeps: list[dict] = []
    narrowed: list[tuple[str, list[str], list[str]]] = []
    sitems: list[str] = []
    sdeps: list[dict] = []
    mutants, mutants_ids, mutants_gone, mutants_crates = "unchanged", set(), set(), set()
    ctl_sites: list[str] = []
    ctl_reach: list[str] = []
    ctl_run: list[str] = []
    ctl_left: list[tuple[str, float]] = []
    ctl_est = 0.0
    ctl_mods: list[str] = []
    ssel = SymbolSel()
    test_only: list[str] = []
    plain_verus: list[str] = []
    mscope: dict[str, dict] = {}  # module-scoped crates checked per module (module_scope), by name
    lane_run: list[tuple[str, str]] = []  # lane_tests= (lane_items)
    lane_left: list[tuple[str, float | None, str]] = []
    table = _consumer_table()
    if table is not None:
        costs, asked = Path(ws).resolve().parent / "ci", changed_files(a.base, a.head) if a.base else []
        for section in ("[premerge]", "[claim]"):
            table[section] = whole_crate_rows(table[section], workspace, heavy_tests(costs / "main_test_costs.tsv", costs / "bar_test_costs.tsv"), changed=asked)
    rows = None if table is None else table["[consumers]"]
    exec_rows = [] if table is None else table["[exec_data]"]  # exec-only data: the readers' tests, no Verus
    if rows is None:
        print("affected: config/consumers/ is absent here and on origin/main: no consumer tests", file=sys.stderr)
    cfull, cdeps_build, cfull_by = True, cs, "every crate asked for"
    outside = None if a.edited or a.base and not a.all else outside_verus(ws, workspace, "", None)
    if a.all or not a.base:
        full, sel, manifests = True, cs, True
    else:
        top = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, cwd=ws,
                                  check=True).stdout.strip()).resolve()
        ws_rel, changed = ws.relative_to(top).as_posix(), changed_files(a.base, a.head)
        changed = of_those(changed)
        if f"{ws_rel}/Cargo.toml" in changed:
            root = root_manifest_scope(*root_manifest_texts(f"{ws_rel}/Cargo.toml", a.base, a.head), cs)
            root_manifest = "wide" if root is None else "scoped"
            print(f"affected: root Cargo.toml edit {'scoped to: ' + ' '.join(sorted(root)) if root is not None else 'is workspace-wide'}",
                  file=sys.stderr)
        mutants, mutants_crates, mutants_ids, mutants_gone = _mutants_change(a, changed, lanes, mutants,
            mutants_gone, mutants_ids, ws_rel)
        deleted = of_those(changed_files(a.base, a.head, deleted=True))
        gone = deleted_crates(ws_rel, deleted)
        if a.build_inputs:
            for env in (f"{ws_rel}/{f}" for f in BUILD_ENV):
                if env in changed and (sides := [build_pins(t) for t in root_manifest_texts(env, a.base, a.head)])[0] == sides[1] \
                        and not any(env == f"{ws_rel}/{f}" for c in cs for f in included_files(c)):  # a crate that compiles the file in reads every line of it
                    changed = [f for f in changed if f != env]  # a pin of 63 landings a week, which would owe every crate a proof
            full, sel = select(cs, ws_rel, changed, gone, root=root, build=True, exec_data=exec_rows)
            print("\n".join([f"full={'true' if full else 'false'}", packages_line(sel), verus_line(sel), verus_code_line(sel)]))
            return 0
        full, sel = select(cs, ws_rel, changed, gone, dependents=not a.edited, root=root, exec_data=exec_rows)
        if not a.edited:
            # what a crate reads at run time changes no proof of it, nor of what stands on it
            _, own = select([dict(c, reads=()) for c in workspace], ws_rel, changed, gone, dependents=False, root=root, exec_data=exec_rows)
            outside = outside_verus(ws, workspace, ws_rel, None if full else changed, [c["name"] for c in own])
        readers = _reader_crates(a, changed, cs, exec_rows, full, gone, readers, root, sel, ws_rel)
        _module_scopes(a, changed, cs, full, mscope, readers, sel, workspace, ws_rel)
        if a.compile_dependents or a.build_scope:
            # every crate, parked ones included: main compiles them (CORAL_PARKED=1), so a build a change breaks there is
            # compiled before merge; a build-wide input still gives compile_full (whose consumers keep parking)
            cfull, cdeps_build = compile_dependents(workspace, ws_rel, changed, gone, root, exec_rows)
            cfull_by = compile_full_cause(cs, ws_rel, changed, gone, root) if cfull else ""
            print(f"affected: compile dependents: {'every crate (a build-wide input changed)' if cfull else ' '.join(c['name'] for c in cdeps_build) or 'none'}",
                  file=sys.stderr)
        if a.build_scope:
            texts = lambda p: root_manifest_texts(p, a.base, a.head)  # noqa: E731
            edited = [c for c in sel if c["name"] not in readers]  # as in _contract_change: a reader owns no changed file
            citems, _ = ([], []) if full else contract_dependents(cs, ws_rel, changed, edited, texts, ws=ws, items_only=True)
            lines = [packages_line(sel), package_dirs_line(sel), *compile_lines(cfull, cdeps_build, cfull_by)]
            if any(i.endswith(":*") for i in citems):
                lines += contract_lines(*contract_dependents(cs, ws_rel, changed, edited, texts, ws=ws))
            else:
                lines += contract_lines(citems, [])[:1]
            print("\n".join(lines))
            return 0
        citems, cdeps = _contract_change(a, cdeps, changed, citems, cs, full, lanes, narrowed, readers, sel, ws, ws_rel)
        ftargets, sitems, sdeps = _shape_change(a, changed, cs, ftargets, full, lanes, sdeps, sel, sitems, ws_rel)
        if a.edited:
            test_only = test_only_crates(sel, ws_rel, changed, readers)
            plain_verus = [] if full else plain_verus_crates(cs, ws_rel, changed)
        ctl_sites, ctl_reach, ctl_run, ctl_left, ctl_est, ctl_mods = _controls(a, cdeps, changed, cs,
            ctl_est, ctl_left, ctl_mods, ctl_reach, ctl_run, ctl_sites, full, lanes, mutants_ids, readers, sel,
            test_only, ws, ws_rel)
        manifests = any(p.rsplit("/", 1)[-1] in ("Cargo.toml", "Cargo.lock") for p in changed)
        names = {c["name"] for c in sel}
        derived = [] if table is None or CONSUMERS_FROM_MAIN or lanes else derived_consumers(ws, table, changed)
        extra, cdropped = ({}, []) if lanes else consumer_extra((rows or []) + derived + exec_rows, changed, names,
                                                               parked_out)
        if cdropped:
            print(f"affected: consumer tests of parked crates left out: {' '.join(cdropped)}", file=sys.stderr)
        reader_run = _reader_suites(a, changed, exec_rows, full, gone, lanes, names, parked_out,
            reader_run, readers, workspace, ws, ws_rel)
        premerge, pverus, pverus_absent = _premerge_items(a, changed, cs, full, lanes, mscope, names,
            parked_out, premerge, pverus, pverus_absent, reader_run, readers, table, workspace, ws, ws_rel)
        premerge, ssel = _symbol_dependents(a, changed, citems, cs, full, lanes, names, premerge,
            reader_run, readers, sel, sitems, ssel, ws, ws_rel)
        for c, g in sorted(extra.items()):
            print(f"affected: consumer tests {c} (config/consumers: {' '.join(g)})", file=sys.stderr)
        _reader_dependents(a, changed, cs, extra, full, lanes, sel, ws_rel)
        lane_run, lane_left = _lane_tests(a, changed, full, lane_left, lane_run, parked_out, readers, sel,
            table, top, workspace, ws, ws_rel)
    # removed_data=: the tool data files naming Rust code the diff removes (removed_names, removed_data); bar.sh's
    # tool controls read it.
    rdata: dict[str, list[str]] = {}
    if a.base and not a.all:
        rnames = removed_names(a.base, a.head, ws.relative_to(top).as_posix(), workspace)
        rdata = removed_data(top, rnames)
        for f, ns in sorted(rdata.items()):
            print(f"affected: {f} names removed code: " + "; ".join(f"{n} ({rnames[n]})" for n in ns), file=sys.stderr)
    ftarget_items = [f"{r}/{t['kind']}/{t['name']}/{','.join(t['features'])}" for r, t, _ in ftargets]
    lines = [f"full={'true' if full else 'false'}",
             packages_line(sel),
             verus_line(sel),
             f"verus_dirs={' '.join(c['name'] + '=' + c['rel'] for c in dep_order(sel) if has_verus(c) and c['verify'])}",
             verus_code_line(sel),
             f"verus_test_only={' '.join(test_only)}",
             # beside a crate that Verus judges from this change on, those that build on it: bar.sh verifies them in the same run
             f"newly_verified_users={' '.join(newly_verified_users(workspace, ws.relative_to(top).as_posix(), changed_files(a.base, a.head), lambda p: root_manifest_texts(p, a.base, a.head))) if a.base and a.edited else ''}",
             f"verus_plain={' '.join(plain_verus)}",
             f"run={'true' if sel else 'false'}",
             f"manifests={'true' if manifests else 'false'}",
             package_dirs_line(sel),
             f"root_manifest={root_manifest}",
             f"root_scope={' '.join(sorted(root or ()))}",
             f"extra_tests={' '.join(sorted(extra))}",
             f"mutants_config={mutants}",
             f"mutants_entries={' '.join(sorted(mutants_ids))}",
             f"mutants_removed={' '.join(sorted(mutants_gone))}",
             f"mutants_crates={' '.join(sorted(mutants_crates))}",
             *contract_lines(citems, cdeps),
             f"contract_code={' '.join(c['name'] for c in cdeps if has_verus_macro(c))}",
             f"shape_items={', '.join(sitems)}",
             f"shape_dependents={' '.join(c['name'] for c in sdeps)}",
             f"leaf_crates={' '.join(leaf_crates(cs, sel)) if a.edited and not full else ''}",
             f"shape_reach={shape_reach(cs, sel, sitems)}",
             f"visibility_narrowed={'; '.join(f'{c}:{x}' for c, xs, _ in narrowed for x in xs)}",
             f"visibility_dependents={' '.join(sorted({d for _, _, ds in narrowed for d in ds}))}",
             f"controls_sites={' '.join(ctl_sites)}",
             f"controls_reach={' '.join(ctl_reach)}",
             f"controls_run={' '.join(ctl_run)}",
             f"controls_left={' '.join(f'{i}:{t:.0f}s' for i, t in ctl_left)}",
             f"controls_est={ctl_est:.0f}",
             # module-scoped crates' controls: <id>=<top-level modules of its sites>, empty when unmapped
             f"controls_modules={' '.join(ctl_mods)}",
             f"readers={' '.join(readers)}",
             # the test lane's named tests (lane_items): the request's own gated files and the [claim] items
             f"lane_tests={' '.join(i for i, _ in lane_run)}",
             f"removed_data={' '.join(sorted(rdata))}",
             f"lane_tests_left={' '.join(f'{i}:' + ('features' if s is None else f'{s:.0f}s') for i, s, _ in lane_left)}",
             f"reader_tests={' '.join(reader_run)}",
             # feature-gated targets to cargo check: crate/kind/target/feat1,feat2
             f"feature_targets={' '.join(ftarget_items)}",
             f"premerge_tests={' '.join(premerge)}",
             f"premerge_verus={' '.join(pverus)}",
             f"premerge_verus_absent={' '.join(pverus_absent)}",
             # symbol-level dependents (symbol_dependents): modules to verify, one
             # module-scoped Verus run per crate; their tests are also in premerge_tests=; the cap's leftovers
             f"symbol_verus={' '.join(ssel.verus)}",
             f"symbol_tests={' '.join(ssel.tests)}",
             f"symbol_left={' '.join(ssel.verus_left)}{' ' if ssel.verus_left and ssel.tests_left else ''}"
             f"{f'tests:{len(ssel.tests_left)}' if ssel.tests_left else ''}",
             # module-scoped crates (module_scope): checked per top-level module, not whole, by tools/bar.sh pre-merge
             f"module_scope={' '.join(sorted(mscope))}",
             f"modules={' '.join(f'{c}::{m}' for c, sc in sorted(mscope.items()) for m in sc['modules'])}",
             f"module_roots={' '.join(c for c, sc in sorted(mscope.items()) if sc['root_verus'])}",
             f"modules_gone={' '.join(f'{c}::{m}' for c, sc in sorted(mscope.items()) for m in sc['gone'])}",
             f"modules_gated={' '.join(f'{c}::{m}' for c, sc in sorted(mscope.items()) for m in sc['gated'])}",
             # the features a module-scoped crate's focus run turns on (module_scope: a test-support module selected)
             f"module_features={' '.join(f'{c}/{x}' for c, sc in sorted(mscope.items()) for x in sc.get('features', []))}",
             f"module_tests={';'.join(c + ':' + ('*' if sc['root'] or sc['all_tests'] else ','.join(sc['filters'])) for c, sc in sorted(mscope.items()))}",
             f"module_test_targets={';'.join(c + ':' + ('*' if sc['tests'] is None else ','.join(sc['tests'])) for c, sc in sorted(mscope.items()))}"]
    if outside is not None:  # absent, not empty, where nobody looked: --edited, or a Python that cannot read the manifests
        lines.append(f"external_verus_dirs={' '.join(c['name'] + '=' + c['rel'] for c in outside)}")
    if a.compile_dependents:
        lines += compile_lines(cfull, cdeps_build, cfull_by)
    print("\n".join(lines))
    if a.output:
        with open(a.output, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    if lanes:  # the completeness and table checks: lint.sh's complete gate (coral-main-quick, every push to main)
        return 0
    errs = _tree_errors(exec_rows, rows, table, workspace, ws)
    for e in errs:
        print(f"affected: {e}", file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
