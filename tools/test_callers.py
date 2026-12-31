"""callers.py: which crates a change of something public can break."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import callers  # noqa: E402

LIB = "pub struct Held {\n    pub one: u8,\n}\n\npub fn open(\n    a: u8,\n) -> u8 {\n    inner(a)\n}\n\nfn inner(a: u8) -> u8 {\n    a\n}\n"
FILES = {"low/src/lib.rs": LIB, "mid/src/lib.rs": "pub fn f() {\n    low::open(1);\n}\n", "top/tests/t.rs": "fn t() { low::open(1); }\n", "quiet/src/lib.rs": "pub fn g() {}\n", "far/src/lib.rs": "fn open() {}\n",
         "fake/tests/p.rs": "fn p() { low::Held { one: 1 }; }\n"}
CRATES = {"low": [], "mid": ["low"], "top": ["mid"], "quiet": ["low"], "far": [], "coral-fake-driver": ["quiet"]}


class Callers(unittest.TestCase):
    def said(self, change: dict[str, str | None], *more: str) -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            ws, git = Path(d) / "coral", lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.com", *a], capture_output=True, text=True, check=True).stdout.strip()
            git("init", "-q")
            for files in (FILES, change):
                for f, text in files.items():
                    (ws / f).parent.mkdir(parents=True, exist_ok=True)
                    (ws / f).unlink() if text is None else (ws / f).write_text(text)
                git("add", "-A")
                git("commit", "-qm", "x")
            meta = Path(d) / "metadata.json"
            meta.write_text(json.dumps({"packages": [{"name": n, "source": None, "manifest_path": str(ws / ("fake" if "fake" in n else n) / "Cargo.toml"), "dependencies": [{"name": x} for x in deps]} for n, deps in CRATES.items()]}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(callers.main([str(meta), str(ws), git("rev-parse", "HEAD~1"), *more]), 0)
            return out.getvalue().splitlines()

    def test_a_changed_head_asks_the_crates_that_say_it_near_and_far(self):
        self.assertEqual(self.said({"low/src/lib.rs": LIB.replace("    a: u8,\n) ->", "    a: u16,\n) ->")}), ["names open", "crate mid", "crate top"])  # not `far`, which says it and depends on nothing

    def test_a_field_and_a_name_that_is_gone(self):
        self.assertEqual(self.said({"low/src/lib.rs": LIB.replace("one: u8", "one: u16")}), ["names Held", "pretend"])
        self.assertEqual(self.said({"low/src/lib.rs": LIB.replace("open", "opened")}), ["names open", "crate mid", "crate top"])
        self.assertEqual(self.said({"low/src/lib.rs": None}), ["names Held open", "crate mid", "crate top", "pretend"])

    def test_what_no_other_crate_sees_asks_nothing(self):  # control
        for name, text in (("a body", LIB.replace("inner(a)\n", "inner(a) + 1\n")), ("a private head", LIB.replace("fn inner(a: u8)", "fn inner(a: u16)")), ("something new", LIB + "\npub fn more() {}\n"), ("a comment", "//! x\n" + LIB)):
            with self.subTest(name):
                self.assertEqual(self.said({"low/src/lib.rs": text}), [])
        self.assertEqual(self.said({"low/src/tests.rs": "pub fn open() {}\n", "top/tests/t.rs": "fn t() {}\n"}), [])

    def test_a_name_that_moves_within_its_crate_and_what_a_proof_says_ask_nothing(self):  # a file cut in two asked four crates, 147 s, for lemmas and types that had only moved
        head, rest = LIB.split("pub fn open", 1)
        self.assertEqual(self.said({"low/src/lib.rs": "pub mod held;\npub fn open" + rest, "low/src/held.rs": head}), [])
        self.assertEqual(self.said({"low/src/lib.rs": "pub mod held;\npub fn open" + rest, "low/src/held.rs": head.replace("one: u8", "one: u16")}), ["names Held", "pretend"])  # moved, and another
        ghost = LIB + "pub proof fn open_ends(a: nat)\n    ensures a >= 0,\n{\n}\npub open spec fn opens(a: nat) -> bool {\n    true\n}\n"
        with unittest.mock.patch.dict(FILES, {"low/src/lib.rs": ghost, "mid/src/lib.rs": "fn f() { open_ends(1); opens(2) }\n"}):
            self.assertEqual(self.said({"low/src/lib.rs": ghost.replace("a: nat", "a: int")}), [])

    def test_the_planted_faults_that_call_it_or_copy_its_head(self):
        def fault(n: str, file: str, replace: str, with_: str) -> dict[str, str]:
            return {f"config/planted-faults/{n}.toml": f"[planted_features.expect.\"{n}\"]\nsite = 'x'\n[[planted_features.expect.\"{n}\".edit]]\nfile = \"{file}\"\nreplace = '{replace}'\nwith = '{with_}'\n"}
        planted = {**fault("PF-calls", "mid/src/lib.rs", "a()", "a(); low::open(1)"), **fault("PF-inner", "low/src/other.rs", "a()", "inner(1)"), **fault("PF-field", "mid/src/lib.rs", "a()", "x.one"), **fault("PF-there", "low/src/lib.rs", "a()", "b()"),
                   **fault("PF-other", "mid/src/lib.rs", "a()", "b()"), "config/planted-faults/PF-in-source.toml": "[planted_features.expect]\n\"PF-in-source\" = \"open\"\n"}
        with unittest.mock.patch.dict(FILES, planted):
            for change, want in ((LIB.replace("    a: u8,\n) ->", "    a: u16,\n) ->"), ["PF-calls"]), (LIB.replace("inner", "within"), ["PF-inner"]), (LIB.replace("one: u8", "two: u8"), ["PF-field"]), (LIB.replace("inner(a)\n", "inner(a + 1)\n"), [])):
                self.assertEqual([x for x in self.said({"low/src/lib.rs": change}) if x[:6] in ("fault ", "beside")], [*(f"fault {w}" for w in want), "beside PF-there"])  # the last only stands in the edited file
            self.assertEqual(self.said({"far/src/lib.rs": "fn other() {}\n"}), [])  # `open` is gone there, and no fault's crate depends on it
        with unittest.mock.patch.dict(FILES, {**fault("PF-inner-far", "mid/src/lib.rs", "a()", "inner(1)"), **fault("PF-word", "mid/src/lib.rs", "a()", "let one = 1;")}):  # another crate's `inner`; the word, and no field
            self.assertEqual([x for x in self.said({"low/src/lib.rs": LIB.replace("inner", "within").replace("one: u8", "two: u8")}) if "PF" in x], [])

    def test_with_ghost_what_a_proof_alone_says_counts_for_the_faults(self):  # 29 December: four faults said a name in a proof block that a rename had taken away, and no check before main's whole run read it
        ghost = LIB + "pub proof fn open_ends(a: nat)\n    ensures a >= 0,\n{\n}\npub open spec fn opens(a: nat) -> bool {\n    true\n}\n"
        n, m = "PF-coral-mid.mut-lemma", "PF-coral-mid.mut-other"
        fault = lambda n, text: f"[planted_features.expect.\"{n}\"]\nsite = 'x'\n[[planted_features.expect.\"{n}\".edit]]\nfile = \"mid/src/lib.rs\"\nreplace = 'a()'\nwith = '{text}'\n"
        planted = {"low/src/lib.rs": ghost, f"config/planted-faults/{n}.toml": fault(n, "proof { open_ends(1); }"), f"config/planted-faults/{m}.toml": fault(m, "proof { assert(true); }")}
        with unittest.mock.patch.dict(FILES, planted):
            change = {"low/src/lib.rs": ghost.replace("open_ends", "open_stops")}
            self.assertEqual((self.said(change, "--ghost"), self.said(change)), ([f"fault {n}"], []))
            self.assertEqual(self.said({"low/src/lib.rs": LIB.replace("one: u8", "one: u16")}, "--ghost"), [f"fault {n}"])  # the lemma is gone; no `names` and no `crate` line
            self.assertEqual(self.said({"low/src/lib.rs": ghost.replace("ensures a >= 0,\n{\n}", "ensures a >= 0,\n{\n    assert(true);\n}")}, "--ghost"), [])  # control: a proof's body

    def test_with_ghost_the_smallest_crate_comes_first(self):  # 29 December, the look's first check: coral-runtime-execution's faults took 115 s of its 150, and five of coral-runtime-serving were not read
        fault = lambda n, file: {f"config/planted-faults/{n}.toml": f"[planted_features.expect.\"{n}\"]\nsite = 'x'\n[[planted_features.expect.\"{n}\".edit]]\nfile = \"{file}\"\nreplace = 'a()'\nwith = 'low::open(1)'\n"}
        planted = {**fault("PF-low.mut-a", "low/src/lib.rs"), **fault("PF-mid.mut-b", "mid/src/lib.rs"), **fault("PF-quiet.mut-c", "quiet/src/lib.rs")}
        change = {"low/src/lib.rs": LIB.replace("    a: u8,\n) ->", "    a: u16,\n) ->")}
        order = lambda: [x.split()[1] for x in self.said(change, "--ghost")]
        with unittest.mock.patch.dict(FILES, planted):
            self.assertEqual(order(), ["PF-quiet.mut-c", "PF-mid.mut-b", "PF-low.mut-a"])
        with unittest.mock.patch.dict(FILES, {**planted, "quiet/src/more.rs": "// much\n" * 99}):  # control: by its size, not by its name
            self.assertEqual(order(), ["PF-mid.mut-b", "PF-low.mut-a", "PF-quiet.mut-c"])

    def test_the_manual_faults_that_it_edits_or_can_break(self):  # 29 December: a field went, two manual faults said it, and main's run was the first to compile them
        def rows(*faults: tuple[str, str, str]) -> dict[str, str]:
            return {".verus-mutants.toml": "".join(f"[[manual_mutant]]\nid = '{n}'\nfile = '{file}'\nreplace = 'a()'\nwith = '{text}'\n" for n, file, text in faults)}
        held = [("M-field", "mid/src/lib.rs", "x.one"), ("M-calls", "mid/src/lib.rs", "a(); low::open(1)"), ("M-there", "low/src/lib.rs", "b()"), ("M-other", "mid/src/lib.rs", "let one = 1;"), ("M-far", "far/src/lib.rs", "open()")]
        asked = lambda change: [x.removeprefix("manual ") for x in self.said(change, "--manual")]  # noqa: E731
        with unittest.mock.patch.dict(FILES, rows(*held)):
            self.assertEqual(asked({"low/src/lib.rs": LIB.replace("one: u8", "two: u8")}), ["M-field", "M-there"])  # M-other says the word and no field
            self.assertEqual(asked({"low/src/lib.rs": LIB.replace("open", "opened")}), ["M-calls", "M-there"])  # and not M-far, whose crate does not depend on it
            self.assertEqual(asked({"quiet/src/lib.rs": "pub fn h() {}\n"}), [])  # control
            self.assertEqual(asked(rows(*held[:2], ("M-there", "low/src/lib.rs", "c()"), *held[3:], ("M-new", "far/src/lib.rs", "b()"))), ["M-there", "M-new"])  # no Rust file changes
        self.assertEqual(asked({"low/src/lib.rs": LIB.replace("open", "opened")}), [])  # a tree without such faults

    def test_a_field_by_the_forms_in_which_it_is_said(self):
        for text, want in (("x.one", True), ("Held { one: 1 }", True), ("Held { one, two }", True), ("Kind::one", True), ("let one = 1", False), ("one(1)", False), ("one::two", False), ("done: 1", False)):
            with self.subTest(text):
                self.assertEqual(callers.says_field(text, "one"), want)

    def test_a_crate_that_the_request_edits_is_not_asked_again(self):
        self.assertEqual(self.said({"low/src/lib.rs": LIB.replace("open", "opened"), "mid/src/lib.rs": "pub fn f() {\n    low::opened(1);\n}\n"}), ["names open", "crate top"])


if __name__ == "__main__":
    unittest.main()
