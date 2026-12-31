#!/usr/bin/env python3
"""red_tests.py ROOT < TEXT: what the `red-test:` lines of a red-fix's text name, for its check to run, one a line:

  rust CRATE/PROGRAM::TEST     a test of a Rust program (`CRATE/CRATE_NAME::TEST` of a library)
                               A library's test may be written without the library's name, as main's log prints it: `CRATE/some_module::tests::x`
  refused WORDS                a Rust test whose first word is neither a program of its crate nor a module of its library that has tests, with the programs that there are: the check ends at once
  tool SUITE ID...             tests of a Python suite, from the repository's root; no ID: all of them
  none said                    the text says that it cures no test
  check WORDS                  no red-test line, but a `check-red: WORDS`: the red is in what a check says beside its tests (Verus, clippy, a lint), and that part of the check judges the cure. WORDS begin with the crate, if it is one's
  unread WORDS                 a line that names neither, with the file and class of a tool test of that name when there is one: the check of a red-fix ends at once

red_tests.py --before METADATA LANE_TESTS < ITEMS: what an earlier check of the same request showed red (CORAL_PR_RED_BEFORE of bar.sh), each item CRATE/PROGRAM=TEST as that check's summary names the program, `::` for all of its tests, joined by `+`.
Of each item one line or more, with tabs between:

  ask CRATE TARGET TEST ITEM NAMED   a program of that name that the workspace has (TARGET `-`: the library) and its name among the named tests, with the features that it needs. A library and a binary can have one name: a line for each
  gone ITEM                          the crate, or the program, is not there any more
  cannot ITEM WHY                    it is there, and no run of cargo here asks it

A Python test is named by its file, with `::Class.test`, `::Class` or nothing behind it, and with or without `coral/` in front. A file of a split suite (coral/tools/lint_tests/, beside coral/tools/test_lint.py) runs through its suite."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

LINE = re.compile(r"^[ \t>*`-]*red-test:[ \t]*(.*)$", re.M)
CHECK = re.compile(r"^[ \t>*`-]*check-red:[ \t]*(\S.*)$", re.M)
RUST = re.compile(r"[\w-]+/[\w-]+::\w+(?:::\w+)*")
PYTHON = re.compile(r"((?:coral/)?(?:ci|tools)/[\w/-]+\.py)(?:::(\w+(?:\.\w+)?))?")


def classes(text: str) -> dict[str, tuple[str, list[str]]]:
    """Each class of a Python file that has tests: the name under which its suite runs it (`PART_OF`, where the suite puts its classes together), and its tests."""
    out = {}
    for c in ast.parse(text).body:
        if isinstance(c, ast.ClassDef):
            tests = [f.name for f in c.body if isinstance(f, ast.FunctionDef) and f.name.startswith("test")]
            part = [a.value.value for a in c.body if isinstance(a, ast.Assign) and isinstance(a.value, ast.Constant) and [getattr(t, "id", "") for t in a.targets] == ["PART_OF"]]
            if tests:
                out[c.name] = (part[0] if part else c.name, tests)
    return out


def tool(root: Path, path: str, test: str | None) -> list[str] | None:
    """[suite, id..] of a Python file's tests, None when no tracked file is meant or it has no such test."""
    tracked = [p for p in (path, f"coral/{path}") if subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--", p], capture_output=True).returncode == 0]
    if not tracked:
        return None
    file = root / tracked[0]
    whole = file.parent.parent / f"test_{file.parent.name.removesuffix('_tests')}.py"
    if not file.parent.name.endswith("_tests") or not whole.is_file():
        return [tracked[0], *([test] if test else [])]
    known, (cls, _, name) = classes(file.read_text(encoding="utf-8")), (test or "").partition(".")
    # By the class of the file, or as the suite's log prints it (`Bar.test_x` of a class with PART_OF = "Bar").
    ids = [f"{of}.{t}" for c, (of, tests) in known.items() if cls in ("", c, of) for t in tests if name in ("", t)]
    return [whole.relative_to(root).as_posix(), *ids] if ids else None


def packages(root: Path) -> list[dict]:
    """The crates of the checkout's workspace with their targets, as cargo names them; none where cargo gives no answer."""
    r = subprocess.run(["cargo", "metadata", "--manifest-path", str(root / "coral/Cargo.toml"), "--no-deps", "--format-version", "1", "--offline"], capture_output=True, text=True)
    return json.loads(r.stdout)["packages"] if r.returncode == 0 else []


def rust(root: Path, name: str) -> tuple[str, str]:
    """("rust", CRATE/PROGRAM::TEST) of a Rust test's name, or ("refused", why). A crate that the workspace has not is cargo's to refuse, as every name is where cargo gives no answer."""
    crate, _, rest = name.partition("/")
    program = rest.partition("::")[0]
    package = next((p for p in packages(root) if p["name"] == crate), None)
    targets = (package or {}).get("targets", [])
    if not targets or program in {t["name"] for t in targets} | {t["name"].replace("-", "_") for t in targets if "lib" in t["kind"]}:
        return "rust", name
    for lib in (t for t in targets if "lib" in t["kind"]):
        import affected  # noqa: PLC0415 (its reader of a library's tests)
        d = Path(package["manifest_path"]).parent
        if any(t.split("::")[0] == program for t in affected.target_test_names({"dir": str(d), "lib_root": os.path.relpath(lib["src_path"], d)}, None)):
            return "rust", f"{crate}/{lib['name'].replace('-', '_')}::{rest}"
    names = sorted({t["name"] for t in targets if "custom-build" not in t["kind"]})
    return "refused", f"{name}: {crate} has no program `{program}`, and its library no module of that name with tests; its programs: {', '.join(names[:12])}{f' (+{len(names) - 12} more)' if len(names) > 12 else ''}"


def meant(root: Path, words: str) -> str:
    """` (is it FILE::Class.test?)` for words that end in the name of a tool test, "" when no file or several have one."""
    test = re.search(r"\btest_\w+$", words)
    if not test:
        return ""
    files = subprocess.run(["git", "-C", str(root), "grep", "-lE", rf"^ +def {test[0]}\(", "--", "ci/test_*.py", "coral/tools/test_*.py", "coral/tools/*_tests/test_*.py"], capture_output=True, text=True).stdout.splitlines()
    named = [f"{f}::{c}.{test[0]}" for f in files for c, (_, tests) in classes((root / f).read_text(encoding="utf-8")).items() if test[0] in tests]
    return f" (is it {named[0]}?)" if len(named) == 1 else ""


def read(root: Path, text: str) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    text = text.replace("\r", "")
    if not LINE.search(text) and (red := CHECK.search(text)):
        return [("check", red[1].strip())]
    for line in LINE.findall(text):
        words = line.strip().strip("`").strip()
        if re.match(r"none\b", words):
            out.append(("none", "said"))
            continue
        for at, w in enumerate(x.strip().strip("`") for x in words.split(",")):
            w = w.split()[0].strip("`") if w else ""  # what stands behind a name is said to people
            m = PYTHON.fullmatch(w)
            if RUST.fullmatch(w):
                out.append(rust(root, w))
            elif m and (got := tool(root, m[1], m[2])):
                out.append(("tool", *got))
            elif w and ("/" in w or not at):  # a word behind a comma that is no path belongs to the sentence
                out.append(("unread", w + meant(root, w)))
    return list(dict.fromkeys(out))


BEFORE = re.compile(r"([\w-]+)/([\w-]+)=([\w:]+)")


def before(there: list[dict], lane: str, items: str) -> list[tuple[str, ...]]:
    """The lines of `--before`. there: cargo's packages; lane: affected.py's lane_tests, which knows the features that a file asks for inside."""
    out: list[tuple[str, ...]] = []
    named = {(m[1], m[3], m[4]): m[2] for m in re.finditer(r"([\w-]+)\[([^\]]+)\](?:/([\w:-]+))?=(\S+)", lane)}
    for item in dict.fromkeys(items.split("+")) if items.strip() else ():
        m = BEFORE.fullmatch(item.strip())
        if not m:
            out.append(("cannot", item, "this check cannot read the name"))
            continue
        crate, program, test = m.groups()
        targets = next((p["targets"] for p in there if p["name"] == crate), [])
        found = False
        for t in targets:
            kind = next((k for k in ("test", "bin", "example") if k in t["kind"]), "lib" if any("lib" in k or k == "proc-macro" for k in t["kind"]) else "")
            if not kind or t["name"].replace("-", "_") != program.replace("-", "_"):  # rustc writes a program's file with `_`
                continue
            found = True
            needs = t.get("required-features") or []
            if "only-by-run-sh" in needs:
                out.append(("cannot", item, "the fake-driver step alone starts this program now"))
                continue
            at = {"lib": "", "test": t["name"]}.get(kind, f"{kind}:{t['name']}")
            features = ",".join(needs) or named.get((crate, at or None, test), "")
            out.append(("ask", crate, "-" if kind == "lib" else t["name"], test, item, f"{crate}{f'[{features}]' if features else ''}{f'/{at}' if at else ''}={test}"))
        if not found:
            out.append(("gone", item))
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "--before":
        for x in before(json.loads(Path(argv[1]).read_text(encoding="utf-8"))["packages"], argv[2], sys.stdin.read().strip()):
            print("\t".join(x))
        return 0
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    for x in read(Path(argv[0]).resolve(), sys.stdin.read()):
        print(" ".join(x))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
