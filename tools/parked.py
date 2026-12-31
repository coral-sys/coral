#!/usr/bin/env python3
"""Parked crates: features kept in the tree but out of per-change CI (Python 3 standard library).

A parked crate is a workspace member listed in coral/parked.list (one crate directory per line, relative to coral/,
sorted; `#` starts a comment). It stays a member (cargo still resolves it, and `-p <crate>` and `--workspace` still
build it), but tools/affected.py leaves it out of its universe (`--all`) and of reverse-dependency selection, unless
the diff edits a file of that crate (then that crate's own checks run). CORAL_PARKED=1 turns this off.

Usage:
  parked.py [--workspace WS] --check     findings: parked.list names no member, is unsorted or repeats a line; a crate
                                         outside parked.list depends (normal, dev or build, any target) on a parked
                                         crate. Exit 1 on a finding (lint.sh step `parked`, under a second).
  parked.py [--workspace WS] --names     the parked crates' package names, one per line (for tools)
  parked.py [--workspace WS] --cargo-excludes
                                         `--exclude NAME` for each parked crate, on one line, for a workspace-wide
                                         cargo command in per-change CI: `cargo clippy --workspace $(python3
                                         coral/tools/parked.py --cargo-excludes)`. Prints nothing when CORAL_PARKED=1
                                         (the post-merge and scheduled jobs that check parked crates set it).

parked_dirs(), parked_names() and cargo_workspace_args() read only plain text (no tomllib), so affected.py and
ci/fresh_main_check.py, which CI also runs on a Python 3.10 host, can import this module. Per-change CI builds the
whole workspace only through cargo_workspace_args or --cargo-excludes (ci/test_workflow_parked.py checks that).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import posixpath
import re
import sys
from pathlib import Path

LIST = "parked.list"
DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")


def parse_parked(text: str) -> list[str]:
    """The crate directories of a parked.list text, in file order: one per line, `#` comments and blanks skipped."""
    out = []
    for line in text.splitlines():
        entry = line.split("#", 1)[0].strip().rstrip("/")
        if entry:
            out.append(entry)
    return out


def parked_dirs(ws: Path) -> list[str]:
    """parked.list's entries; [] when the file is absent (a tree that predates it: nothing is parked)."""
    p = ws / LIST
    return parse_parked(p.read_text(encoding="utf-8")) if p.is_file() else []


def parked_enabled(environ=os.environ) -> bool:
    """Whether parking applies: CORAL_PARKED=1 selects every crate, parked or not."""
    return environ.get("CORAL_PARKED", "") != "1"


def package_name(manifest_text: str) -> str | None:
    """The `name` of a Cargo.toml's [package] table, read as plain text (single-line `name = "..."`)."""
    section = None
    for line in manifest_text.splitlines():
        s = line.split("#", 1)[0].strip()
        if s.startswith("["):
            section = s
        elif section == "[package]":
            m = re.match(r'name\s*=\s*"([^"]+)"\s*$', s)
            if m:
                return m.group(1)
    return None


def parked_names(ws: Path, environ=os.environ) -> list[str]:
    """The parked crates' package names, in parked.list order; [] when CORAL_PARKED=1 or nothing is parked. A listed
    directory without a readable [package] name is skipped (parked.py --check reports it as not a member)."""
    if not parked_enabled(environ):
        return []
    out = []
    for d in parked_dirs(ws):
        m = ws / d / "Cargo.toml"
        name = package_name(m.read_text(encoding="utf-8")) if m.is_file() else None
        if name:
            out.append(name)
    return out


def cargo_workspace_args(ws: Path, environ=os.environ) -> list[str]:
    """The selection of a workspace-wide cargo command: `--workspace` and `--exclude NAME` for each parked crate (none
    when CORAL_PARKED=1)."""
    return ["--workspace"] + [x for n in parked_names(ws, environ) for x in ("--exclude", n)]


def _hygiene():
    spec = importlib.util.spec_from_file_location("hygiene", Path(__file__).resolve().parent / "hygiene.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _toml(path: Path) -> dict:
    import tomllib  # here, not at the top: affected.py imports this module on Python 3.10
    return tomllib.loads(path.read_text(encoding="utf-8"))


def members(ws: Path) -> dict[str, str]:
    """{crate directory: package name} of every workspace member (hygiene.py's workspace_crates: members globs minus
    exclude)."""
    return {path: name for path, name, _ in _hygiene().workspace_crates(ws)}


def _dep_entries(manifest: dict):
    """(kind, key, value) of every dependency entry of a crate manifest, target-specific tables included."""
    tables = [manifest] + list((manifest.get("target") or {}).values())
    for t in tables:
        for kind in DEP_TABLES:
            for key, value in (t.get(kind) or {}).items():
                yield kind, key, value


def dependencies(ws: Path, crates: dict[str, str]) -> dict[str, list[tuple[str, str]]]:
    """{crate directory: [(kind, member directory it depends on)]}: path dependencies, direct or through a
    `workspace = true` entry of the root `[workspace.dependencies]`."""
    root = (_toml(ws / "Cargo.toml").get("workspace") or {}).get("dependencies") or {}
    out: dict[str, list[tuple[str, str]]] = {}
    for rel in crates:
        edges = []
        for kind, key, value in _dep_entries(_toml(ws / rel / "Cargo.toml")):
            if not isinstance(value, dict):
                continue
            if value.get("workspace") is True:
                w = root.get(key)
                target = w.get("path") if isinstance(w, dict) else None
            elif "path" in value:
                target = posixpath.normpath(posixpath.join(rel, value["path"]))
            else:
                target = None
            if target is not None and target.rstrip("/") in crates:
                edges.append((kind, target.rstrip("/")))
        out[rel] = edges
    return out


def findings(ws: Path) -> list[str]:
    crates = members(ws)
    raw = (ws / LIST).read_text(encoding="utf-8") if (ws / LIST).is_file() else ""
    parked = parse_parked(raw)
    errs = []
    for d in sorted({d for d in parked if d not in crates}):
        errs.append(f"parked: {LIST} names `{d}`, which is not a workspace member crate directory")
    for d in sorted({d for d in parked if parked.count(d) > 1}):
        errs.append(f"parked: {LIST} lists `{d}` more than once")
    if parked != sorted(parked):
        errs.append(f"parked: {LIST} entries are not sorted (one per line, sorted, so two edits conflict only when "
                    "neighbors)")
    on = set(parked) & set(crates)
    for rel, edges in sorted(dependencies(ws, crates).items()):
        if rel in on:
            continue
        for kind, dep in edges:
            if dep in on:
                errs.append(f"parked: {rel} (`{crates[rel]}`, not parked) depends on parked crate {dep} "
                            f"(`{crates[dep]}`) in [{kind}]: unpark {dep}, park {rel} too, or drop the dependency")
    return errs


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--names", action="store_true")
    g.add_argument("--cargo-excludes", action="store_true")
    a = ap.parse_args(argv)
    ws = a.workspace.resolve()
    if a.cargo_excludes:
        print(" ".join(cargo_workspace_args(ws)[1:]))
        return 0
    if a.names:
        crates = members(ws)
        print("\n".join(sorted(crates[d] for d in parked_dirs(ws) if d in crates)))
        return 0
    errs = findings(ws)
    for e in errs:
        print(f"error[parked]: {e.split(':', 1)[1].lstrip()}", file=sys.stderr)
    if errs:
        print(f"parked: {len(errs)} finding(s)", file=sys.stderr)
        return 1
    parked = parked_dirs(ws)
    print(f"parked: ok ({len(parked)} parked crate(s); no unparked crate depends on one)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
