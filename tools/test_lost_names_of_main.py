"""lost_names_of_main.py: which compiler errors are main's own."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lost_names_of_main as own  # noqa: E402

LOST = "error[E0425]: cannot find function `holds` in this scope\n    --> tests/a/tests/x/../y/probe.rs:9:5\n     |\n9    |         holds(0),\n"
LIVES = ("error[E0309]: the parameter type `B` may not live long enough\n   --> tests/a/run.rs:249:23\n    |\n197 | impl<'a, B: Backend> Run<'a, B> {\n    |      -- the parameter type\n...\n"
         "249 |         let started = VerifiedStartup::open(target)?;\n    |                       ^^^^\n\n")
CALL = "error[E0061]: this function takes 2 arguments but 1 argument was supplied\n --> tests/a/b.rs:3:5\n  |\n3 |     begin(gpu);\n  |     ^^^^^\nnote: function defined here\n --> src/start.rs:7:8\n  |\n7 | pub fn begin(gpu: u32, host: u32) {}\n"
SUM = 'error: could not compile `a` (test "x") due to 1 previous error\n'
OPEN = "pub struct VerifiedStartup;\n\nimpl VerifiedStartup {\n    /// Opens.\n    pub fn open<'p, T>(\n        target: T,\n        plans: &'p Plans,\n    ) -> bool {\n        true\n    }\n\n    pub fn close(&self) {\n        end()\n    }\n}\n"


class Mains(unittest.TestCase):
    def mains(self, log: str, touched: tuple[str, ...] = ("src/b.rs",), names: tuple[str, ...] = ("other", "old")):
        return own.mains(log, set(touched), set(names))

    def test_what_the_request_neither_says_nor_edits_is_mains(self):
        self.assertEqual(self.mains(LOST + LOST + SUM), ["holds at tests/a/tests/y/probe.rs:9"])  # once
        self.assertEqual(self.mains("error[E0432]: unresolved import `core::units::Held`\n --> src/a.rs:1:5\n"), ["Held at src/a.rs:1"])
        self.assertEqual(self.mains(LIVES + CALL + "warning: unused `old`\n --> src/b.rs:1:1\n" + SUM), ["E0309 at tests/a/run.rs:249", "E0061 at tests/a/b.rs:3"])  # a warning is no error

    def test_every_other_error_is_the_requests(self):  # planted: none of these is excused
        for name, log, kw in (("the name is gone", LOST, dict(names=("holds",))), ("it edits the file", LOST, dict(touched=("tests/a/tests/y/probe.rs",))), ("the function that is called is changed", LIVES, dict(names=("open",))),
                              ("the note points into a file that it edits", CALL, dict(touched=("src/start.rs",))), ("one of two", LOST + CALL, dict(names=("begin",)))):
            with self.subTest(name):
                self.assertIsNone(self.mains(log, **kw))
        for name, log in (("no code", "error: expected `;`\n --> src/a.rs:1:5\n"), ("no place", "error[E0425]: cannot find function `holds` in this scope\n"), ("no name", "error[E0308]: mismatched types\n --> src/a.rs:1:5\n"),
                          ("no error", SUM), ("a killed run", "")):
            with self.subTest(name):
                self.assertIsNone(self.mains(log))

    def test_a_field_that_verus_reads_by_an_accessor_is_the_changed_one(self):
        """`x->rows` in a file that the request does not edit, after it renamed the field `rows`: the compiler says `arrow_rows`, which no diff has."""
        for accessor, changed in (("arrow_rows", "rows"), ("arrow_Fed_0", "Fed")):
            log = f"error[E0599]: no method named `{accessor}` found for enum `take::LinkInputs<'t>` in the current scope\n --> src/link_proof.rs:588:63\n"
            self.assertIsNone(self.mains(log, names=(changed,)))
            self.assertEqual(self.mains(log), [f"{accessor} at src/link_proof.rs:588"])  # control

    def test_a_change_says_the_names_that_differ_and_the_head_that_it_stands_in(self):
        old = OPEN.replace("&'p Plans", "&Plans")
        at = lambda line, minus, plus: f"--- a/src/start.rs\n+++ b/src/start.rs\n@@ -{line} +{line} @@ x\n-{minus}\n+{plus}\n"  # noqa: E731
        names = lambda diff: own.changed(diff, lambda f: old, lambda f: OPEN)  # noqa: E731
        head = names(at(7, "        plans: &Plans,", "        plans: &'p Plans,"))  # a head over several lines: `open` is on none of the changed ones
        self.assertEqual(head, {"open"})
        self.assertIsNone(self.mains(LIVES, names=tuple(head)))  # so the caller that it breaks is its own
        body = names(at(13, "        end(open)", "        ended(open)"))  # a body, in which another name is new: no caller sees it
        self.assertEqual(body, {"end", "ended"})
        self.assertEqual(self.mains(LIVES, names=tuple(body)), ["E0309 at tests/a/run.rs:249"])
        self.assertEqual(names(at(1, "pub struct Verified;", "pub struct VerifiedStartup;")), {"Verified", "VerifiedStartup"})
        fields = "pub struct Kept {\n    /// One.\n    pub one: u8,\n    pub two: u8,\n}\n\nuse a::b;\n"
        self.assertEqual(own.changed("+++ b/k.rs\n@@ -3 +3 @@\n-    pub one: u16,\n+    pub one: u8,\n", lambda f: fields, lambda f: fields), {"u16", "Kept"})  # a type's body is what callers see
        self.assertEqual(own.changed("+++ b/k.rs\n@@ -7 +7 @@\n-use a::c;\n+use a::bb;\n", lambda f: fields, lambda f: fields), {"bb"})  # below it, in no item

    def test_a_file_that_is_no_rust_says_its_lines_alone(self):
        self.assertEqual(own.changed("--- a/x.toml\n+++ b/x.toml\n@@ -1 +1 @@\n-lost = 1\n+kept = 1\n", lambda f: "", lambda f: ""), {"lost", "kept"})


if __name__ == "__main__":
    unittest.main()
