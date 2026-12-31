"""Lint controls: class NoRustInPython (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from lint_harness import HERE


# coral/tools/*.py lint scripts may not read Rust source: a Rust/Verus source rule is a verus-lint rule instance
# (config/lint-rules/), parsed as Rust, never a Python text scan. The named exceptions:
RUST_READER_EXCEPTIONS = {
    # Build selection, not a lint: maps changed files to the crates whose Verus and tests must run, which needs each
    # crate's own `.rs` files and whether they hold `verus!` code (owned by the Velocity lead).
    "affected.py",
    # Build selection, as affected.py: which checked roots a request can break, by the contracts that contract_items.py says it changes. It refuses nothing (owned by the Velocity lead).
    "checked_roots.py",
    # Build selection, as affected.py: which crates outside a request say a public name whose form it changes, compared between two git sides, so that its check compiles them. It refuses nothing (owned by the Velocity lead).
    "callers.py",
    # Build selection, as affected.py: which rules another version of verus-lint judges by other code, by the files of the tool's own repository that differ between two of its commits. It reads no Rust of
    # this workspace, checks nothing in it and refuses nothing (owned by the Velocity lead).
    "lint_tool_kinds.py",
    # Whose a compiler's error is, main's or the request's, not a source rule: the names in the error against those that the request changes, between two git sides. It refuses nothing itself (owned by the Velocity lead).
    "lost_names_of_main.py",
    # What waits for a sign (needs_sign.py's block and the lander's hold), not a source rule: which definitions that the claim assumes, which contracts of kernels and which judges of their tests a change says otherwise.
    "assumed_changes.py",
    # The pull request size limit (lint.sh gate prsize), not a source rule: it counts the lines git's diff --numstat
    # reports per path and picks the .rs/.py paths by suffix; it reads no Rust text and checks nothing in Rust source
    # (owned by the Velocity lead).
    "pr_size.py",
    # The stop list (lint.sh gate stoplist): a closed enum's variants, `calls_<kind>_held` clause names, world-1 guards
    # and names, and new boot item_ files, each compared between the merge base and the head (the landing delta), with
    # a pull request body override. verus-lint has no base comparison and no enum variant rule, so the rule cannot
    # live there (owned by the Velocity lead). It reads Rust by rust_items.py.
    "stop_list.py",
    "rust_items.py",
    # What a request that grows the trusted code says of it in its text, not a source rule: it counts the added lines of the trusted files, and those of them inside a `verus!`,
    # to print them beside the line for whoever signs. It refuses nothing by what it reads there. verus-lint has no base comparison.
    "could_be_proved.py",
    # What a move takes from a rule or gives a crate (lint.sh gate rights): the path lists of config/lint-rules/, strata.toml and the tools, each asked
    # about a moved file's old path at the base and its new one at the head, and the layers of both. It reads the paths of Rust files and no Rust
    # text; verus-lint has no base comparison and does not know the other tools' lists (owned by the Velocity lead).
    "move_rights.py",
    # bar.sh's main-drift judge (a pre-merge race check, not a source rule): which identifiers main's added .rs lines
    # name, in code only (comments and strings dropped by contract_items.tokens), against the items this diff
    # redeclares; it compares two git sides and checks nothing in Rust source itself (owned by the Velocity lead).
    "main_drift.py",
    # What a lead must sign (for its author; the lander asks assumed_changes.py), not a source rule: which spec fns
    # the release claim assumes or concludes (claim_roots.toml, followed across the crates by claim_reach.py) a change adds or redefines,
    # and which of its floor rows, compared between two git sides. verus-lint has no base comparison
    # and the lander reads commits, not a checkout (owned by the Velocity lead).
    "needs_sign.py",
    "claim_reach.py",
    # Whether a sign of the Deputy still says what a request changes (the lander's question), not a source rule: two git sides of the request's own lines,
    # where the order of Rust's `use` lines says nothing. It refuses nothing (owned by the Velocity lead).
    "sign_same.py",
    # The formatter (fmt_check.sh and the push hook call it), not a source rule: it hands each file to verusfmt or rustfmt and compares the text with what they give back. Its own reading
    # says only which of the two takes a file, and refuses to write what would change more than the layout. verus-lint does not lay out text (owned by the Velocity lead).
    "rust_form.py",
    # What may stand in core/spec: each definition that the release claim reads (claim_reach.py's walk from claim_roots.toml), three lemmas by name, the
    # conditions of the build that do not change what a definition says, and a `pub use` of the crate's own names, followed by the same reader. verus-lint has
    # neither the walk nor a rule that lists what may stand; it refuses the words that never may (claim-home-words). No other tool may import its reader
    # (allowed by the Velocity lead on this condition; owned by the Core lead).
    "claim_home.py",
}
# A string naming Rust source: `.rs`, a glob (`*.rs`), a path ending in `.rs` (`src/claim.rs`, `/src/lib.rs` in an
# f-string) or a bare file name (`lib.rs`). `docs.rs` is the documentation host, not a file.
RS_NAME = re.compile(r"^(\*?\.rs|.*[/*][\w.*-]*\.rs|[\w-]+\.rs)$")
NOT_RUST_FILES = {"docs.rs"}
RUST_IN_PYTHON = "Rust/Verus source checks belong in verus-lint (AST), not Python."


def rust_readers(tools_dir: Path) -> list[str]:
    """Findings of the anti-creep gate over `tools_dir`: a lint script (`*.py`, not a `test_*.py` test, which may
    write `.rs` fixtures) whose code names Rust source files (docstrings and comments excluded), unless it is in
    RUST_READER_EXCEPTIONS; and any `check_*.py` script, a name that invites one more ad-hoc gate."""
    import ast
    errs: list[str] = []
    for p in sorted(tools_dir.glob("*.py")):
        if p.name.startswith("check_"):
            errs.append(f"{p.name}: no new check_*.py gate scripts; {RUST_IN_PYTHON} Other rules go upstream into "
                        "the pinned tools (tools/lint-tools.env)")
        if p.name.startswith("test_") or p.name in RUST_READER_EXCEPTIONS:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
        docs = {id(n.body[0].value) for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if (isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
                    and RS_NAME.match(n.value.strip()) and n.value.strip() not in NOT_RUST_FILES):
                errs.append(f"{p.name}:{n.lineno}: reads Rust source ({n.value!r}). {RUST_IN_PYTHON}")
    return errs


class NoRustInPython(unittest.TestCase):
    """Anti-creep gate: Rust/Verus source rules live in verus-lint, not in coral/tools/*.py."""

    def scratch(self, files: dict[str, str]) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        for name, text in files.items():
            (Path(td.name) / name).write_text(text, encoding="utf-8")
        return Path(td.name)

    def test_real_tools_pass(self):
        self.assertEqual(rust_readers(HERE), [])

    def test_a_lint_script_reading_rust_is_refused(self):
        for code in ('for p in ws.rglob("*.rs"):\n    pass\n', 'files = walk(ws, {".rs"})\n',
                     'text = (ws / "engines" / "src/claim.rs").read_text()\n', 'p = f"{crate}/src/lib.rs"\n',
                     'ok = p.suffix == ".rs"\n'):
            with self.subTest(code=code):
                errs = rust_readers(self.scratch({"gate.py": code}))
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(RUST_IN_PYTHON, errs[0])

    def test_named_exception_tests_docs_and_whole_tree_scans_pass(self):
        d = self.scratch({
            "affected.py": 'ok = p.suffix == ".rs"\n',  # the one named exception
            "test_gate.py": '(root / "src" / "lib.rs").write_text("fn f() {}")\n',  # a test writing a fixture
            "scan.py": '"""Reads every file, `lib.rs` included."""\nfor p in walk(ws, None):\n    pass\n'
                       'URL = "https://docs.rs/x"\nHOST = "docs.rs"\n',
        })
        self.assertEqual(rust_readers(d), [])

    def test_the_exception_covers_one_name_only(self):
        errs = rust_readers(self.scratch({"affected2.py": 'ok = p.suffix == ".rs"\n'}))
        self.assertEqual(len(errs), 1, errs)

    def test_a_new_check_script_is_refused(self):
        errs = rust_readers(self.scratch({"check_names.py": "print('ok')\n"}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("no new check_*.py", errs[0])
