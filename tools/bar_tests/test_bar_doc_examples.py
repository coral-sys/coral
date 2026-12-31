import json
import re
import subprocess
import sys


class BarDocExamples:
    """The test lane runs a crate's doc examples when the diff changes a line inside one that rustdoc runs: else a
    compile_fail example that comes to fail for another reason passes the bar and turns main red."""

    PART_OF = "Bar"

    EXAMPLE = ("\n/// What it is.\n///\n/// ```%s\n/// use alpha::plugin::Library;\n/// use alpha::verify::Deployment;\n"
               "/// fn past(l: &Library) {}\n/// ```\npub fn f() {}\n")
    # The planted line: two paths in one `use`, which is no Rust.
    WRONG = ("/// use alpha::plugin::Library;\n/// use alpha::verify::Deployment;\n", "/// use alpha::plugin::Library, alpha::verify::Deployment;\n")
    RED = ("test alpha/src/lib.rs - f (line 5) - compile fail ... FAILED\n\n"
           "Some expected error codes were not found: [\"E0624\"]\ntest result: FAILED. 3 passed; 1 failed; 0 ignored;\n")

    def doc_cargo(self, out: str = "test result: ok. 4 passed; 0 failed; 0 ignored;\n", rc: int = 0, sleep: int = 0) -> None:
        """A cargo whose `test --doc` says `out` and exits `rc`."""
        (self.stub / "doc.out").write_text(out)
        stub = self.stub / "bin" / "cargo"
        stub.write_text(stub.read_text().replace("#!/bin/bash\n", (
            "#!/bin/bash\nif [ \"$1 $2\" = 'test --doc' ]; then\n  echo \"$* dir=$CARGO_TARGET_DIR\" >> \"$STUB_DIR/doc.args\"; cp \"$RUSTDOC\" \"$STUB_DIR/doc.rustdoc\"\n"
            f"  sleep {sleep}; cat \"$STUB_DIR/doc.out\"; exit {rc}\nfi\n"), 1))

    def example_edit(self, old: str, new: str, tag: str = "compile_fail,E0624") -> None:
        """alpha holds an example at the merge base; the head changes `old` in the file to `new`."""
        lib = self.ws / "alpha" / "src" / "lib.rs"
        self.commit("alpha/src/lib.rs", self.EXAMPLE % tag, "an example")
        text = lib.read_text()
        self.assertIn(old, text)
        lib.write_text(text.replace(old, new))
        self.commit("alpha/src/lib.rs", "", "the edit")

    def test_an_edited_example_that_fails_fails_the_bar_by_name(self):
        self.doc_cargo(self.RED, 101)
        self.example_edit(*self.WRONG)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertRegex(self.args("doc"), r"^test --doc --no-fail-fast --manifest-path \S+ -p alpha dir=\S+/target\n$")
        # a stable rustdoc reads the error code of a compile_fail example only so; without it that line passes
        self.assertIn("RUSTC_BOOTSTRAP=1 exec rustdoc", (self.stub / "doc.rustdoc").read_text())
        self.assertIn("doc examples of alpha FAILED", self.row(out, "test"))
        self.assertIn("  test: doc example: alpha/src/lib.rs - f (line 5) - compile fail", out)

    def test_an_edited_example_that_passes_is_counted(self):
        self.doc_cargo()
        self.example_edit(*self.WRONG)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("doc examples of alpha: 4 passed in", self.row(out, "test"))

    def test_an_edit_outside_an_example_runs_none(self):  # the words above it, the code below it, and a block that rustdoc does not run
        for old, new, tag in (("What it is.", "What this is.", "compile_fail,E0624"), ("pub fn f() {}", "pub fn f() { }", "compile_fail,E0624"), (*self.WRONG, "text")):
            with self.subTest(old=old, tag=tag):
                self.setUp()
                self.doc_cargo(self.RED, 101)
                self.example_edit(old, new, tag)
                rc, out = self.bar()
                self.assertEqual(rc, 0, out)
                self.assertEqual(self.args("doc"), "")
                self.assertNotIn("doc examples", self.row(out, "test"))

    def test_the_words_after_the_fence_say_whether_rustdoc_runs_it(self):
        for tag, ran in (("", True), ("rust", True), ("no_run", True), ("should_panic", True), ("rust,of_ours", True), ("ignore", False), ("rust,ignore", False), ("sh", False)):
            with self.subTest(tag=tag):
                self.setUp()
                self.doc_cargo()
                self.example_edit("fn past(l: &Library) {}", "fn past(k: &Library) {}", tag)
                self.assertEqual(self.bar()[0], 0)
                self.assertEqual(self.args("doc") != "", ran)

    def test_a_crate_without_a_library_has_none(self):  # `cargo test --doc` ends 101 on it: the bar would be red for nothing
        meta = json.loads((self.stub / "metadata.json").read_text())
        for p in meta["packages"]:
            p["targets"] = [t | {"kind": ["bin"]} if p["name"] == "alpha" and "lib" in t["kind"] else t for t in p["targets"]]
        diff = "+++ b/alpha/src/lib.rs\n@@ -1 +4 @@\n"
        self.commit("alpha/src/lib.rs", self.EXAMPLE % "", "an example")
        code = re.search(r"\ndoc_crates_py='\n(.*?)\n'\n", (self.ws / "tools" / "bar.sh").read_text(), re.S)[1]
        text = (self.ws / "alpha/src/lib.rs").read_text().splitlines()
        diff = diff.replace("+4", f"+{next(i for i, x in enumerate(text, 1) if 'fn past' in x)}")
        for now, want in ((json.loads((self.stub / "metadata.json").read_text()), "alpha\n"), (meta, "\n")):
            (self.stub / "m.json").write_text(json.dumps(now))
            got = subprocess.run([sys.executable, "-c", code, str(self.ws), "", str(self.stub / "m.json")], input=diff, capture_output=True, text=True, check=True).stdout
            self.assertEqual(got, want)

    def test_an_example_that_says_a_name_which_the_request_takes_away_is_asked(self):
        """A field got another name, and the example of another type, in a file that the request did not touch, said the old one: main was red."""
        code = re.search(r"\ndoc_crates_py='\n(.*?)\n'\n", (self.ws / "tools" / "bar.sh").read_text(), re.S)[1]
        lib = self.ws / "alpha/src/lib.rs"
        def asked(said: str, *lines: str, tag: str = "compile_fail,E0308", of: str = "") -> bool:
            lib.write_text(f"/// The pages.\n/// ```{tag}\n/// fn f(s: &alpha::Schema) -> u32 {{\n///     {said}\n/// }}\n/// ```\npub struct Id;\npub fn body() {{ s.pages; Gone::new() }}\n")
            diff = f"+++ b/beta/src/other.rs\n@@ -1 +1 @@ {of}\n" + "\n".join(lines) + "\n"
            return subprocess.run([sys.executable, "-c", code, str(self.ws), "", str(self.stub / "metadata.json")], input=diff, capture_output=True, text=True, check=True).stdout == "alpha\n"
        field = ("-    pub pages: u32,", "+    pub max_units: u32,")
        for said, lines in (("s.pages", field), ("Schema { pages: 1 }", field), ("Gone(1)", ("-pub struct Gone(u32);",)), ("s.look()", ("-    pub fn look(&self) {}",)), ("look::<u8>(s)", ("-pub const fn look<T>() {}",))):
            self.assertTrue(asked(said, *lines), (said, lines))
        for said, lines, tag in (("s.max", field, "rust"),  # the code below the example says it, the example does not
                                 ("s.pages", field, "text"),  # rustdoc runs no such block
                                 ("s.pages()", field, "rust"), ("pages(s)", field, "rust"),  # a function of that name
                                 ("s.pages", ("-    pub pages: u32,", "+    pub pages: u64,"), "rust"),  # it stays
                                 ("s.pages", ("-    pages: u32,",), "rust"), ("s.look", ("-    pub(crate) fn look() {}",), "rust")):  # no example can say it
            self.assertFalse(asked(said, *lines, tag=tag), (said, lines, tag))
        for of, says in (("pub struct Schema {", True), ("impl<T: Copy> Rows<T> for beta::Schema {", True), ("impl Schema {", True), ("pub struct Other {", False), ("impl Schema for Other {", False)):
            for said, line in (("s.pages", field[0]), ("s.look()", "    pub fn look(&self) {}".replace(" ", "-", 1))):
                self.assertEqual(asked(said, line, of=of), says, (of, said))  # a field or a method of a type that the example does not say is another one

    def test_over_their_time_they_are_left_to_main(self):
        self.doc_cargo(sleep=30)
        bar = self.ws / "tools" / "bar.sh"
        self.example_edit(*self.WRONG)
        bar.write_text(bar.read_text().replace("DOC_S=60", "DOC_S=1"))
        rc, out = self.bar(STUB_REAL_TIMEOUT="test --doc")
        self.assertEqual(rc, 0, out)
        self.assertIn("doc examples of alpha: left to coral-main-tests, not done after 1 s", self.row(out, "test"))
