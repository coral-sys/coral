"""Lint controls: class FmtEveryFile (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lint_harness import COPY_IGNORE, HERE, WS, Tree, check_found, crate_path, module_of


class FmtEveryFile(unittest.TestCase):
    """tools/fmt_check.sh: it reaches modules that `cargo fmt` cannot see (declared inside declare_plan!).

    The script finds files with `find`, whatever the tree, so these run it on a copy of the planted file's crate and
    the rustfmt config alone: the whole tree takes far longer, nearly all on a few large tests/hardware files."""

    FILE = module_of("coral-collections")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Tree(Path(self._tmp.name) / "coral", copy=False)
        check_found(self.FILE)
        crate = next(d for d in Path(self.FILE).parents if (WS / d / "Cargo.toml").exists())
        shutil.copytree(WS / crate, self.t.root / crate, ignore=COPY_IGNORE)
        shutil.copy(WS / "rustfmt.toml", self.t.root / "rustfmt.toml")

    def tearDown(self):
        self._tmp.cleanup()

    def fmt(self) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(HERE / "fmt_check.sh"), str(self.t.root)], capture_output=True, text=True)

    def test_clean_crate_passes(self):
        out = self.fmt()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)

    def test_unformatted_macro_declared_module(self):
        self.t.append(self.FILE, "\nfn   fmt_plant ( ) {let x=1 ;}\n")
        out = self.fmt()
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertEqual(out.stdout.split(), [self.FILE], out.stdout)
        print(f"  [{self._testMethodName}] rejected as expected: {out.stdout.strip()}")

    def test_as_many_formatters_as_the_processors_it_may_use(self):
        """In a job's container `nproc` says the host's 92 cores, and the container has 8 of them."""
        tools, limit = Path(self._tmp.name) / "bin", Path(self._tmp.name) / "cpu.max"
        tools.mkdir()
        for name, text in (("nproc", "echo 92"), ("python3", f'echo "$*" > {tools}/asked')):
            (tools / name).write_text(f"#!/bin/sh\n{text}\n")
            (tools / name).chmod(0o755)
        for given, want in (("800000 100000", 8), ("50000 100000", 1), ("max 100000", 92), ("9600000 100000", 92), (None, 92)):
            limit.unlink(missing_ok=True)
            if given:
                limit.write_text(given + "\n")
            env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "GITHUB_ACTIONS": "true", "FMT_CPU_MAX": str(limit)}
            subprocess.run(["bash", str(HERE / "fmt_check.sh"), str(self.t.root)], env=env, check=True, capture_output=True)
            self.assertIn(f"--check -j {want} ", (tools / "asked").read_text(), given)

    def test_another_formatter_asks_every_file_wherever_the_workspace_stands(self):
        """The workspace is the whole public repository, and a folder of the private one."""
        for top, ws in ((self.t.root, "."), (self.t.root.parent, self.t.root.name)):
            with self.subTest(ws):
                git = lambda *a, top=top: subprocess.run(["git", "-C", str(top), "-c", "user.name=t", "-c", "user.email=t@example.org", *a], check=True, capture_output=True)  # noqa: E731
                pin, other = top / ws / "tools/lint-tools.env", top / ws / "tools/other.env"
                pin.parent.mkdir(exist_ok=True)
                for f in (pin, other):
                    f.write_text("A=1\n")
                git("init", "-q")
                git("add", "-A")
                git("commit", "-qm", "a")
                for f, every in ((other, False), (pin, True)):
                    f.write_text("A=2\n")
                    git("commit", "-qam", "b")
                    out = subprocess.run(["bash", str(HERE / "fmt_check.sh"), "--base", "HEAD~1", str(self.t.root)], capture_output=True, text=True)
                    self.assertEqual((out.returncode, "checking every file" in out.stdout), (0, every), out.stdout + out.stderr)
                shutil.rmtree(top / ".git")

    def test_parse_error_is_a_tool_error(self):
        self.t.append(self.FILE, "\nfn fmt_plant( {\n")
        self.assertEqual(self.fmt().returncode, 2)


class FmtVerusText(unittest.TestCase):
    """The text inside `verus! { .. }` has one form too (tools/rust_form.py), and each way to miss a file is red by its name: text that is not in its form, a file that verusfmt cannot read, no verusfmt or
    another one than the pinned, and a file that is left to rustfmt without need. The command that writes the form changes nothing but layout."""

    GOOD = "verus! {\n\nfn f(a: u8) {\n    g(a, a)\n}\n\n} // verus!\n"
    # rustfmt alone would move this block by one depth, so a file with a block is never asked of rustfmt.
    INSIDE = "mod m {\n    use super::*;\n    verus! {\n\nfn f() {\n}\n\n} // verus!\n    \n}\n"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.ws = Path(self._tmp.name) / "coral"
        (self.ws / "x").mkdir(parents=True)
        shutil.copy(WS / "rustfmt.toml", self.ws / "rustfmt.toml")

    def put(self, name: str, text: str) -> Path:
        p = self.ws / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def check(self, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(HERE / "fmt_check.sh"), str(self.ws)], capture_output=True, text=True, env={**os.environ, **env})

    def write(self, *files: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(HERE / "rust_form.py"), "--write", "--config-path", str(self.ws / "rustfmt.toml"), *map(str, files)], capture_output=True, text=True)

    def test_every_file_is_counted_under_the_one_that_judged_it(self):
        self.put("x/a.rs", self.GOOD)
        self.put("x/b.rs", "fn b() {}\n")
        out = self.check()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("2 files: 1 by verusfmt, 1 by rustfmt, 0 with a verus! block left to rustfmt, 0 not judged", out.stderr)

    def test_planted_text_inside_verus_out_of_its_form(self):
        self.put("x/a.rs", self.GOOD.replace("g(a, a)", "g(a,a)"))
        out = self.check()
        self.assertEqual((out.returncode, out.stdout.split()), (1, ["x/a.rs"]), out.stderr)

    def test_planted_plain_code_beside_a_block(self):
        self.put("x/a.rs", self.GOOD + "\nfn   h ( ) {}\n")
        out = self.check()
        self.assertEqual((out.returncode, out.stdout.split()), (1, ["x/a.rs"]), out.stderr)

    def test_a_block_inside_a_module_stands_as_it_was_written(self):
        p = self.put("x/a.rs", self.INSIDE)
        self.assertEqual(self.write(p).returncode, 0)
        self.assertEqual(self.check().returncode, 0)

    def test_planted_a_file_that_verusfmt_cannot_read(self):
        self.put("x/a.rs", "verus! {\n\nfn f() {\n    g(&raw);\n}\n\n} // verus!\n")
        self.put("x/b.rs", self.GOOD)
        out = self.check()
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
        self.assertIn("x/a.rs: ", out.stderr)
        self.assertIn("Failed to parse", out.stderr)

    def test_planted_no_verusfmt(self):
        self.put("x/a.rs", self.GOOD)
        out = self.check(VERUSFMT="/nonexistent/verusfmt")
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)

    def test_planted_another_verusfmt_than_the_pinned(self):
        tools = Path(self._tmp.name) / "tools"
        tools.mkdir()
        shutil.copy(HERE / "rust_form.py", tools)
        archive = Path(self._tmp.name) / "a.tar.xz"
        archive.write_bytes(b"not the pinned archive")
        pins = (HERE / "lint-tools.env").read_text().split("\n")
        (tools / "lint-tools.env").write_text("\n".join(f"VERUSFMT_URL={archive.as_uri()}" if x.startswith("VERUSFMT_URL=") else x for x in pins))
        p = self.put("x/a.rs", self.GOOD)
        env = {k: v for k, v in os.environ.items() if k not in ("VERUSFMT", "CI_CACHE_DIR")}
        out = subprocess.run([sys.executable, str(tools / "rust_form.py"), "--check", "--config-path", str(self.ws / "rustfmt.toml"), str(p)], capture_output=True, text=True,
                             env={**env, "XDG_CACHE_HOME": self._tmp.name})
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
        self.assertIn("is not the pinned one", out.stderr)

    def test_planted_a_file_left_to_rustfmt_without_need(self):
        import rust_form  # noqa: PLC0415 -- its own list says which files these are
        self.put(next(iter(rust_form.LEFT)), "verus! {\n\nfn f() {}\n\n} // verus!\n")
        out = self.check()
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
        self.assertIn("take it out of LEFT", out.stderr)

    def test_planted_the_writer_changes_no_type_and_no_string(self):
        one = "verus! {\nspec fn f(x: (int,)) -> int { 1 }\n}\n"
        quoted = "fn q() -> char { '\"' }\nverus! {\nfn a() {}\n}\nfn b() { let s = r#\"\nverus! {\nfn f(){}\n}\n\"#; }\n"
        a, b, c = self.put("x/a.rs", one), self.put("x/b.rs", quoted), self.put("x/c.rs", self.GOOD.replace("g(a, a)", "g(a,a)"))
        out = self.write(a, b, c)
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
        self.assertIn("x/a.rs: stays as it is, for more than its layout would change: a one-element tuple", out.stderr)
        self.assertIn("x/b.rs: stays as it is, for more than its layout would change: ", out.stderr)
        self.assertEqual((a.read_text(), b.read_text(), c.read_text()), (one, quoted, self.GOOD))

    # Two ensures as they were committed (host_transfers.rs, request_cells.rs): `old(\n self,\n )` as verusfmt writes it, edited into `final(`, which Verus and verusfmt refuse.
    BROKEN = """verus! {

impl P {
    fn f(&mut self, q: usize) -> (ok: bool)
        ensures
            forall|x: int, m: KeptMove|
                0 <= x < old(self).stores().occupied().len() && m.kind < old(self).stores().count()
                    && #[trigger] old(self).restoring_pinned(x, m) ==> final(
                    self,
                ).restoring_pinned(x, m),
            forall|d: int|
                0 <= d < old(self).stores().count() && old(self).stores().store(d).own_to(q as int)
                    < old(self).stores().store(d).tail_from(q as int) ==> #[trigger] final(
                    self,
                ).stores().store(d).own_to(q as int) == old(self).stores().store(d).own_to(q as int),
    {
        // final( self ) in a comment stays
        let s = "final(\\n self,\\n )";
    }
}

} // verus!
"""

    def test_a_line_never_ends_inside_final(self):
        p = self.put("x/a.rs", self.BROKEN)
        out = self.write(p)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        new = p.read_text()
        self.assertNotRegex(new, r"\bfinal\(\s*\n", "a line ends inside final(..)")
        self.assertIn("==> final(self).restoring_pinned(", new)
        self.assertIn("#[trigger] final(self).stores().store(d).own_to(q as int) == old(", new)
        self.assertIn("// final( self ) in a comment stays", new)
        self.assertIn('let s = "final(\\n self,\\n )";', new)
        self.assertEqual(self.check().returncode, 0)


class FmtCommentWidth(unittest.TestCase):
    """rust_form.wrap_comments: prose of `//`, `///` and `//!` stands within 100 columns, its indentation counted; all else stays as it was written. --check and --write ask for it."""

    PROSE = " ".join(f"word{k}" for k in range(40))
    LONG = "x" * 120

    def wrap(self, text: str) -> str:
        """The wrapped text, which a second pass must leave alone."""
        import rust_form  # noqa: PLC0415 -- the program under test
        once = rust_form.wrap_comments(text)
        self.assertEqual(rust_form.wrap_comments(once), once, "a second pass changes the text")
        return once

    def test_prose_is_wrapped_with_its_marker_and_indentation(self):
        for indent in ("", "    ", " " * 12):
            for mark in ("//", "///", "//!"):
                with self.subTest(mark=mark, indent=len(indent)):
                    lines = self.wrap(f"{indent}{mark} {self.PROSE}\n").splitlines()
                    self.assertGreater(len(lines), 1)
                    self.assertLessEqual(max(map(len, lines)), 100)
                    self.assertTrue(all(x.startswith(f"{indent}{mark} ") for x in lines), lines)
                    self.assertEqual(" ".join(x[len(indent) + len(mark):].strip() for x in lines), self.PROSE)

    def test_the_limit_is_100_columns_and_not_99(self):
        fits = "// " + "a" * 48 + " " + "b" * 48
        self.assertEqual(len(fits), 100)
        self.assertEqual(self.wrap(fits + "\n"), fits + "\n")
        self.assertEqual(self.wrap(fits + "b\n"), "// " + "a" * 48 + "\n// " + "b" * 49 + "\n")

    def test_what_is_no_prose_stays(self):
        kept = {
            "code": f"fn f() {{\n    let {self.LONG} = g(a, b);\n}}\n",
            "blank lines": "// one\n\n// two\n//\n// three\n\n\nfn f() {}\n",
            "hard breaks": "/// one  \n/// two\\\n/// three\nfn f() {}\n",
            "fence": f"/// ```text\n/// {self.PROSE}\n///     a   b\n/// ```\nfn f() {{}}\n",
            "tilde fence": f"//! ~~~\n//! {self.PROSE}\n//! ~~~\n",
            "table": f"/// | a | b |\n/// |---|---|\n/// | {self.PROSE} | c |\nfn f() {{}}\n",
            "url": f"// https://example.com/{self.LONG}\n",
            "generated header": f"// Generated by {self.PROSE}\nfn f() {{}}\n",
            "raw string": f'const S: &str = r#"\n// {self.PROSE}\n"quoted"\n/// {self.PROSE}\n"#;\n',
            "nested block comment": f"/* a\n/* b\n// {self.PROSE}\n*/\n// {self.PROSE}\n*/\nfn f() {{}}\n",
        }
        for name, text in kept.items():
            with self.subTest(name):
                self.assertEqual(self.wrap(text), text)

    def test_prose_behind_a_kept_part_is_wrapped(self):
        """What stays ends where it ends: a string, a block comment or a fence does not hide the rest of the file."""
        for name, head in (("raw string", 'const S: &str = r#"\n// "a\n"#;\n'), ("block comment", "/* /* a */ */\n"), ("fence", "/// ```\n/// a\n/// ```\n"),
                           ("quote character", "const C: char = '\"';\n")):
            with self.subTest(name):
                out = self.wrap(f"{head}/// {self.PROSE}\nfn f() {{}}\n")
                self.assertTrue(out.startswith(head), out)
                self.assertLessEqual(max(map(len, out.splitlines())), 100)

    def test_a_url_in_prose_stays_whole(self):
        url = "https://example.com/" + self.LONG
        out = self.wrap(f"// {self.PROSE} {url} {self.PROSE}\n")
        self.assertEqual(out.count(url), 1)
        self.assertTrue(all(len(x) <= 100 or url in x for x in out.splitlines()), out)

    def test_check_names_a_long_comment_and_write_wraps_it(self):
        texts = {"plain.rs": f"/// {self.PROSE}\nfn f() {{}}\n",
                 "block.rs": f"verus! {{\n\n/// {self.PROSE}\nfn f() {{\n    // {self.PROSE}\n    g()\n}}\n\n}} // verus!\n"}
        with tempfile.TemporaryDirectory() as tmp:
            files = {Path(tmp, name): text for name, text in texts.items()}
            for p, text in files.items():
                p.write_text(text)

            def run(how: str) -> subprocess.CompletedProcess:
                return subprocess.run([sys.executable, str(HERE / "rust_form.py"), how, "--config-path", str(WS / "rustfmt.toml"), *map(str, files)], capture_output=True, text=True)

            out = run("--check")
            self.assertEqual((out.returncode, out.stdout.split()), (1, [str(p) for p in files]), out.stderr)
            self.assertEqual([p.read_text() for p in files], list(files.values()), "--check wrote a file")
            out = run("--write")
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            for p, text in files.items():
                new = p.read_text()
                self.assertLessEqual(max(map(len, new.splitlines())), 100, new)
                self.assertEqual(*([w for w in t.split() if w not in ("//", "///")] for t in (new, text)))
            out = run("--check")
            self.assertEqual((out.returncode, out.stdout), (0, ""), out.stderr)


    def test_a_list_item_goes_on_under_its_text(self):
        for mark in ("- ", "* ", "1. ", "  - "):
            with self.subTest(mark):
                lines = self.wrap(f"/// Head:\n/// {mark}{self.PROSE}\n/// - next\nfn f() {{}}\n").splitlines()
                self.assertEqual((lines[0], lines[-2]), ("/// Head:", "/// - next"))
                self.assertTrue(lines[1].startswith(f"/// {mark}word0 "), lines)
                self.assertTrue(all(x.startswith("/// " + " " * len(mark) + "word") for x in lines[2:-2]) and len(lines) > 5, lines)

    def test_no_line_begins_with_a_word_that_would_be_a_mark(self):
        """A dash, a number or `>` in a sentence stays behind the word before it, wherever the line would end."""
        for sign in ("-", "+", "2048.", "#", ">", "|", "```", "[x]:", "==="):
            for k in range(70, 100):
                with self.subTest(sign=sign, k=k):
                    out = self.wrap(f"/// {'a' * k} {sign} {self.PROSE}\n")
                    self.assertNotIn(sign, [x[4:].split()[0] for x in out.splitlines()[1:]], out)

    def test_code_spans_and_links_stay_whole(self):
        for span in ("`a b  c d`", "[a b c](https://example.com/d)", "[`A b`]"):
            for k in range(80, 100):
                with self.subTest(span=span, k=k):
                    self.assertEqual(self.wrap(f"/// {'a' * k} {span} {self.PROSE}\n").count(span), 1)

    def test_what_a_tool_reads_stays_to_the_end_of_its_paragraph(self):
        for said in ("verus-lint: allow(bytes): ", "SAFETY: ", "Trust assumption `cuda-open`. ", "could-be-proved: 0 lines, why not: "):
            with self.subTest(said):
                kept = f"// {said}{self.PROSE}\n// {self.PROSE}\n"
                self.assertEqual(self.wrap(kept + "fn f() {}\n"), kept + "fn f() {}\n")
                self.assertTrue(self.wrap(f"{kept}//\n// {self.PROSE}\nfn f() {{}}\n").startswith(kept + "//\n// word0 "))
                self.assertGreater(self.wrap(f"{kept}//\n// {self.PROSE}\nfn f() {{}}\n").count("\n"), 6)

    def test_only_the_long_paragraph_is_wrapped_from_its_long_line_on(self):
        short = "// a\n// b\n//\n// c\n"
        out = self.wrap(f"{short}// {self.PROSE}\n// d\n//\n// e\n// f\n")
        self.assertTrue(out.startswith(short + "// word0 ") and out.endswith("word39 d\n//\n// e\n// f\n"), out)

    def test_a_comments_kind_its_words_and_its_paragraphs_are_no_layout(self):
        import rust_form  # noqa: PLC0415
        old = "/// a b\n/// c\n///\n/// d\nfn f() {}\n"
        self.assertEqual(rust_form.more_than_layout(old, "/// a\n/// b c\n///\n/// d\nfn f() {}\n"), "")
        for new in ("/// a b\n///\n/// d\nfn f() {}\n", "/// a b\n/// c d\nfn f() {}\n", "// a b\n// c\n//\n// d\nfn f() {}\n", "/// a b\n// c\n///\n/// d\nfn f() {}\n"):
            with self.subTest(new):
                self.assertEqual(rust_form.more_than_layout(old, new), "a comment")

    def test_a_text_with_a_committed_digest_stays(self):
        """The list of such files is that of the pretend kernels' code.rs, which has the digests."""
        import re  # noqa: PLC0415
        import rust_form  # noqa: PLC0415
        crates = [crate_path("coral-cpu-kernels"), crate_path("coral-operator-values")]
        src, digested = WS / crates[0] / "src", set()
        for m in re.finditer(r'code!\(\s*"([^"]+)",\s*\[([^\]]*)\]', (src / "code.rs").read_text()):
            digested |= {(src / f"{name}.rs").resolve().relative_to(WS.resolve()).as_posix() for name in (m[1], *re.findall(r'"([^"]+)"', m[2]))}
        self.assertGreater(len(digested), 40)
        near = [f.relative_to(WS).as_posix() for d in crates for f in (WS / d).rglob("*.rs")]
        self.assertEqual({f for f in near if rust_form.DIGESTED.search(f)}, digested)
        text, form = f"// {self.PROSE}\nfn f() {{}}\n", rust_form.Form(WS / "rustfmt.toml")
        self.assertEqual(form.of(text, min(digested))[0], text)
        self.assertNotEqual(form.of(text, f"{crates[0]}/src/lib.rs")[0], text)

    def test_a_planted_control_goes_along_with_the_text_that_it_replaces(self):
        import rust_form  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as tmp:
            controls, src = Path(tmp, rust_form.CONTROLS), Path(tmp, "a/src/lib.rs")
            controls.mkdir(parents=True)
            src.parent.mkdir(parents=True)
            src.write_text(f"fn f() -> u8 {{\n    g();\n    // {self.PROSE}\n    h()\n}}\n")
            for name, file in (("one", "a/src/lib.rs"), ("other", "b/src/lib.rs")):
                (controls / f"{name}.toml").write_text(f"file = \"{file}\"\nreplace = '''\ng();\n    // {self.PROSE}\n    h()'''\nwith = 'h()'\n")
            other = (controls / "other.toml").read_text()
            out = subprocess.run([sys.executable, str(HERE / "rust_form.py"), "--write", "--config-path", str(WS / "rustfmt.toml"), str(src)], capture_output=True, text=True)
            self.assertEqual((out.returncode, out.stdout.split()), (0, [str(src), str(controls / "one.toml")]), out.stderr)
            now = (controls / "one.toml").read_text().split("'''")[1].lstrip("\n")
            self.assertEqual((src.read_text().count(now), now.split()[0], now.split()[-1]), (1, "g();", "h()"))
            self.assertEqual((controls / "other.toml").read_text(), other)

    def test_planted_each_fault_is_seen(self):
        """A program with one fault fails the test that is there for it."""
        import re  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415
        import rust_form  # noqa: PLC0415
        whole, never = rust_form.pieces, re.compile(r"(?!)")
        for fault, name, planted, seen_by in (
                ("a wrap inside a string", "PIECE", re.compile(r"//[^\n]*"), "test_what_is_no_prose_stays"),
                ("a wrap inside a fence", "FENCE", never, "test_what_is_no_prose_stays"),
                ("a lost word", "pieces", lambda said: whole(said)[:-1] or [said], "test_prose_is_wrapped_with_its_marker_and_indentation"),
                ("a limit of 101", "WIDTH", 101, "test_the_limit_is_100_columns_and_not_99"),
                ("a line that begins as a list", "STARTS", never, "test_no_line_begins_with_a_word_that_would_be_a_mark"),
                ("a wrapped allow line", "TOOL", never, "test_what_a_tool_reads_stays_to_the_end_of_its_paragraph")):
            with self.subTest(fault):
                clean, broken = unittest.TestResult(), unittest.TestResult()
                type(self)(seen_by).run(clean)
                with mock.patch.object(rust_form, name, planted):
                    type(self)(seen_by).run(broken)
                self.assertTrue(clean.wasSuccessful())
                self.assertTrue(broken.failures and not broken.errors, (broken.failures, broken.errors))
        with mock.patch.object(rust_form, "pieces", lambda said: whole(said)[:-1] or [said]):
            form = rust_form.Form(WS / "rustfmt.toml")
            with self.assertRaisesRegex(rust_form.NoForm, "wrapping its comments would change more"):
                form.of(f"// {self.PROSE}\nfn f() {{}}\n")


class FmtChangedFiles(unittest.TestCase):
    """tools/fmt_check.sh run by hand in a branch checks what the branch changes, committed or not, and nothing less;
    main, --all and a changed rustfmt.toml check every file."""

    BAD = "fn   f ( ) { }\n"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.top = Path(self._tmp.name)
        (self.top / "coral/x").mkdir(parents=True)
        shutil.copy(WS / "rustfmt.toml", self.top / "coral/rustfmt.toml")
        self.put("x/on_main.rs", self.BAD)  # main holds a badly formatted file, so a run that names it checked every file
        self.put("x/a.rs", "fn a() {}\n")
        self.git("init", "-q", "-b", "main")
        self.commit()
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")

    def put(self, name: str, text: str) -> None:
        (self.top / "coral" / name).write_text(text)

    def git(self, *args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.hooksPath=/dev/null", *args], cwd=self.top, check=True)

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def named(self, *args: str) -> list[str]:
        """The files the check names, sorted."""
        r = subprocess.run(["bash", str(HERE / "fmt_check.sh"), *args, str(self.top / "coral")], capture_output=True, text=True)
        out = [line.strip() for line in r.stdout.splitlines() if line.startswith("  ")]
        self.assertEqual(r.returncode, 1 if out else 0, r.stdout + r.stderr)
        return sorted(out)

    def test_main_itself_is_checked_whole(self):
        self.assertEqual(self.named(), ["x/on_main.rs"])
        self.put("build.log", "left by a step\n")  # not a branch: nothing of its own but a file that is no .rs
        self.assertEqual(self.named(), ["x/on_main.rs"])
        self.put("rustfmt.toml", (WS / "rustfmt.toml").read_text() + "# x\n")
        self.assertEqual(self.named(), ["x/on_main.rs"])

    def test_a_branch_without_a_rust_change_checks_none(self):
        self.put("README.md", "x\n")
        self.commit()
        self.assertEqual(self.named(), [])

    def test_a_git_setting_does_not_hide_a_file(self):
        self.git("config", "diff.relative", "true")
        self.put("x/a.rs", self.BAD)
        self.assertEqual(self.named(), ["x/a.rs"])

    def test_a_branch_is_checked_where_it_differs(self):
        self.put("x/a.rs", "fn a() {}\n\nfn b() {}\n")
        self.assertEqual(self.named(), [])  # not committed, well formatted: main's own fault is not this branch's
        self.commit()
        self.assertEqual(self.named(), [])
        self.put("x/a.rs", self.BAD)
        self.assertEqual(self.named(), ["x/a.rs"])  # not committed
        self.commit()
        self.assertEqual(self.named(), ["x/a.rs"])
        self.put("x/new.rs", self.BAD)
        self.assertEqual(self.named(), ["x/a.rs", "x/new.rs"])  # not even added
        (self.top / "coral/x/a.rs").unlink()
        self.assertEqual(self.named(), ["x/new.rs"])

    def test_all_and_a_changed_configuration_check_every_file(self):
        self.put("x/a.rs", "fn a() {}\n\nfn b() {}\n")
        self.assertEqual(self.named("--all"), ["x/on_main.rs"])
        self.put("rustfmt.toml", (WS / "rustfmt.toml").read_text() + "# x\n")
        self.assertEqual(self.named(), ["x/on_main.rs"])

    def test_a_name_that_git_quotes_does_not_hide_a_file(self):
        self.put("x/\N{LATIN SMALL LETTER E WITH ACUTE}.rs", self.BAD)
        self.assertEqual(len(self.named()), 2)

    def test_the_bar_still_compares_commits(self):
        self.put("x/a.rs", self.BAD)
        self.assertEqual(self.named("--base", "origin/main"), [])
