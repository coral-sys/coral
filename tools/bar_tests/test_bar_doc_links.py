class BarDocLinks:
    """The clippy lane asks rustdoc of the crates in which the edit can break a doc link: else a link that names nothing passes the check and is found
    only after the merge. Rustdoc of every edited crate takes minutes."""

    PART_OF = "Bar"

    DOC = "\n/// The way in: [`f`].\npub fn g() {}\n"
    NO_LINK = "error: unresolved link to `gone`\nerror: could not document `alpha`\n"

    def doc_tool(self, out: str = "ok\n", rc: int = 0, sleep: int = 0) -> None:
        """A tools/publish.py that says `out` and exits `rc`."""
        (self.ws / "tools" / "publish.py").write_text(
            f"import os, sys, time\nwith open(os.environ['STUB_DIR'] + '/rustdoc.args', 'a') as f: f.write(' '.join(sys.argv[1:]) + ' dir=' + os.environ['CARGO_TARGET_DIR'] + '\\n')\n"
            f"with open(os.environ['STUB_DIR'] + '/rustdoc.env', 'w') as f: f.write(os.environ.get('RUSTC_WORKSPACE_WRAPPER', '-') + ' ' + os.environ.get('CLIPPY_ARGS', '-'))\n"
            f"time.sleep({sleep})\nsys.stdout.write({out!r})\nraise SystemExit({rc})\n")

    def lib_edit(self, text: str, file: str = "alpha/src/lib.rs") -> None:
        self.commit(file, text, "an edit")

    def test_a_broken_link_fails_the_bar_by_the_crates_name(self):
        self.doc_tool(self.NO_LINK, 1)
        self.lib_edit("\n/// The way in: [`gone`].\npub fn g() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertRegex(self.args("rustdoc"), r"^--workspace \S+ --no-metadata --doc-package alpha dir=\S+/target/clippy\n$")
        self.assertRegex(self.row(out, "clippy"), r"rustdoc of alpha: exit 1 in \S+ s \(FAILED")
        self.assertIn("  clippy: rustdoc of `alpha`", out)

    def test_it_is_said_while_the_others_run(self):
        """29 December: rustdoc's red of 2 s was told behind the planted faults, minutes later, and its author had pushed again by then."""
        self.doc_tool("error: public documentation for `g` links to private item `f`\n   --> alpha/src/lib.rs:2:18\n  |\nerror: could not document `alpha`\n", 1)
        verus = self.stub / "bin" / "cargo-verus"
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", "#!/bin/bash\nsleep 8\n", 1))
        self.lib_edit(self.DOC)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        said = "RED-NOW: clippy: rustdoc: public documentation for `g` links to private item `f` (alpha/src/lib.rs:2:18)\n"
        self.assertEqual(out.count("RED-NOW: clippy: rustdoc"), 1, out)
        self.assertLess(out.index(said), out.index("== lane verus: ended"), out)

    def test_a_good_one_is_told(self):
        self.doc_tool()
        self.lib_edit(self.DOC)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.row(out, "clippy"), r"rustdoc of alpha: exit 0 in ")

    def test_it_finds_what_clippy_has_built(self):  # else cargo checks anew what main has moved under the asked crate since the last rustdoc, and one run in four was stopped at its 60 s
        for name, exits, want in (("there", 0, "{0}/clippy-driver -D__CLIPPY_HACKERY__warnings__CLIPPY_HACKERY__"), ("a host without rustup", 1, "- -")):
            with self.subTest(name):
                self.setUp()
                self.doc_tool()
                for f, text in (("clippy-driver", "exit 0"), ("rustup", f'[ "$*" = "which clippy-driver" ] || exit 9\necho "$STUB_DIR/bin/clippy-driver"\nexit {exits}')):
                    (self.stub / "bin" / f).write_text(f"#!/bin/bash\n{text}\n")
                    (self.stub / "bin" / f).chmod(0o755)
                self.lib_edit(self.DOC)
                rc, out = self.bar()
                self.assertEqual((rc, (self.stub / "rustdoc.env").read_text()), (0, want.format(self.stub / "bin")), out)

    def test_an_edit_that_can_break_none_asks_nothing(self):
        self.doc_tool()
        self.lib_edit("\n/// The way in.\npub fn g() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.args("rustdoc"), "rustdoc" in self.row(out, "clippy")), ("", False))

    def test_over_its_time_it_is_left_to_main_and_a_red_by_then_counts(self):
        for out_, want in (("Documenting alpha\n", 0), (self.NO_LINK, 1)):
            with self.subTest(want):
                self.setUp()
                self.doc_tool(out_.replace("ok", ""), sleep=0)
                tool = self.ws / "tools" / "publish.py"
                tool.write_text(tool.read_text().replace("raise SystemExit(0)", "sys.stdout.flush()\ntime.sleep(30)"))
                self.lib_edit(self.DOC)
                bar = self.ws / "tools" / "bar.sh"
                bar.write_text(bar.read_text().replace("DOC_LINKS_S=60", "DOC_LINKS_S=1"))
                rc, out = self.bar(STUB_REAL_TIMEOUT="publish.py")
                self.assertEqual(rc, want, out)
                self.assertIn("left to coral-main-quick, not done after 1 s" if want == 0 else "FAILED", self.row(out, "clippy"))

    def test_one_that_had_to_be_killed_at_its_limit_is_left_to_main_too(self):
        self.doc_tool("Documenting alpha\n", 137)
        self.lib_edit(self.DOC)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("left to coral-main-quick, not done after 60 s", self.row(out, "clippy"))

    def test_when_the_edit_cannot_be_read_it_is_red(self):
        self.doc_tool()
        tool = self.ws / "tools" / "affected.py"
        tool.write_text(tool.read_text().replace("    if a.doc_dependents or a.doc_edited:\n", "    if a.doc_edited:\n        return 3\n    if a.doc_dependents:\n"))
        self.lib_edit(self.DOC)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("  clippy: affected.py --doc-edited gave no answer", out)
