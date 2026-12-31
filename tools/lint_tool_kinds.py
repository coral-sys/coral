#!/usr/bin/env python3
"""Which kinds of rule another version of verus-lint can judge otherwise: by the files that differ between the two commits of the tool.

  lint_tool_kinds.py GIT_URL OLD_REV NEW_REV     prints the kinds, one a line, or `any: WHY` when it can be every rule

A new version of the tool asked every control of every rule in the request's check: 1,051 s, twice in two days, while eight of thirteen versions had changed one to three rules. In the tool each kind of rule stands in a file of
its own (crates/ast/src/rules/<kind>.rs, or a folder of that name) and one line of rules/mod.rs names it. So of a version that changes nothing but such files, their lines in rules/mod.rs, its own version number, tests and
pages, the kinds are those of the files, and each kind whose file uses a changed one, however far. Any other file (the parser, the runner, a dependency) is under every rule: `any`. So is what cannot be read. The controls of
these kinds, and the unchanged tree under every rule, are what the check then asks (test_lint.py plan()); main asks all of them."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

SRC, RULES = "crates/ast/src/", "crates/ast/src/rules/"
KIND = re.compile(rf"{RULES}(\w+?)(?:\.rs|/.*)")
NO_RULE = re.compile(r"(?:.*\.md|\.github/.*|(?:.*/)?tests/.*|crates/impls/.*)")  # of the tool's own repository; crates/impls is another program, with a pin of its own
VERSION = re.compile(r'[+-]version = "[^"]*"')
# A line of rules/mod.rs that names a kind, or belongs to such a row without naming one.
NAMES = re.compile(r"[+-]\s*(?:pub(?:\([^)]*\))? )?(?:mod (\w+);|(\w+)::\w+,)\s*")
ROW = re.compile(r"[+-]\s*(?:\(|\),|&\[\],|let all: \[BuiltIn; \d+\] = \[)?\s*")


def git(repo: str, *a: str) -> str:
    p = subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True, errors="replace", timeout=90, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if p.returncode != 0:
        raise OSError(f"git {a[0]}: {p.stderr.strip()[-200:]}")
    return p.stdout


def edits(repo: str, old: str, new: str, path: str) -> list[str]:
    """The lines that the change takes away or adds in one file, with their sign."""
    return [ln for ln in git(repo, "diff", "-U0", "--no-color", "--no-ext-diff", "--no-renames", old, new, "--", path).splitlines()[4:] if ln[:1] in ("+", "-")]


def kinds(repo: str, old: str, new: str) -> set[str] | str:
    """The kinds, or why it can be every rule. `repo` holds both commits."""
    found: set[str] = set()
    for f in git(repo, "diff", "--name-only", "--no-renames", old, new).splitlines():
        if f == f"{RULES}mod.rs":
            for ln in edits(repo, old, new, f):
                if m := NAMES.fullmatch(ln):
                    found.add(m[1] or m[2])
                elif not ROW.fullmatch(ln):
                    return f"{f}: {ln[:120]}"
        elif m := KIND.fullmatch(f):
            found.add(m[1])
        elif f in ("Cargo.lock", "Cargo.toml", "crates/ast/Cargo.toml"):
            if len(got := edits(repo, old, new, f)) != 2 or not all(VERSION.fullmatch(ln) for ln in got):
                return f"{f} changes more than one version"
            if f == "Cargo.lock" and sorted(got) != sorted(edits(repo, old, new, "crates/ast/Cargo.toml")):
                return f"{f}: the version of another package"
        elif not NO_RULE.fullmatch(f):
            return f"{f} is under every rule"
    source = {f: git(repo, "show", f"{new}:{f}") for f in git(repo, "ls-tree", "-r", "--name-only", new, "--", SRC).splitlines() if f.endswith(".rs") and f != f"{RULES}mod.rs"}
    for kind in found:
        for f in (f"{RULES}{kind}.rs", f"{RULES}{kind}/mod.rs"):
            if (m := re.search(r'\bconst ID: &str = "([^"]*)"', source.get(f, ""))) and m[1] != kind:
                return f"{f} holds the kind {m[1]}"
    todo = [*found]
    while todo:
        kind = todo.pop()
        for f, text in source.items():
            if not re.search(rf"\b{kind}\b\s*(?:::|,|\}}|;)", text) or (m := KIND.fullmatch(f)) and m[1] in found:
                continue
            if m is None:
                return f"{f} uses {kind}"
            found.add(m[1])
            todo.append(m[1])
    return found


def changed(url: str, old: str, new: str) -> set[str] | str:
    """kinds() of two commits of the repository at `url`; without an answer from there, why."""
    with tempfile.TemporaryDirectory(prefix="lint-tool-") as d:
        try:
            git(d, "init", "-q", "--bare")
            git(d, "fetch", "-q", "--depth", "1", "--no-tags", url, old, new)
            return kinds(d, old, new)
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"the two versions cannot be compared: {str(e)[:300]}"


def main(argv: list[str]) -> int:
    got = changed(*argv)
    print(f"any: {got}" if isinstance(got, str) else "\n".join(sorted(got)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
