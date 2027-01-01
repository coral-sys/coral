"""Lint controls: class UnreadMod (run by tools/test_lint.py; shared harness in lint_harness.py). A module file the lint does not
read, and a file no crate root leads to, are refused in every crate: config/lint-rules/unread-mod.toml. The rule's own tests hold every
form of `mod`; here one plant for each way a file goes unread or uncompiled, in crates of every kind."""

from __future__ import annotations

import os
from pathlib import Path

from lint_harness import ENGINE, MEMORY, PLUGIN, Base, crate_path, rule_config

RULE = "unread-mod"
NEW = "std/policy/planted"  # a crate no list names
HIDDEN = "#[verifier::external_body]\npub proof fn planted() ensures false {}\n"
COPY = crate_path("coral-emitter-as-listed", "src/lib.rs")  # a test's: the lowering's own sources with one line changed, which its build script writes
KEPT = crate_path("coral-server-command", "src/unverified.rs")  # the one file of a server that keeps an `include!`
FAULTS = crate_path("coral-test-planted-texts", "src/lib.rs")  # a test's: the contracts' texts, each with one planted fault, which cannot stand in the tree as code
MARKERS = ("tcb-external-body", "tcb-markers")


class UnreadMod(Base):
    def plant(self, lib: str, text: str, file: str) -> str:
        """Declare a module in `lib` and hide its code in `file` (beside `lib`); its workspace path."""
        at = os.path.normpath(f"{lib.rsplit('/', 1)[0]}/{file}")
        if lib.startswith(NEW):
            self.t.new_crate(NEW, "coral-planted-policy", files={"src/lib.rs": text + "\n"})
        else:
            self.t.append(lib, text + "\n")
        self.t.write(at, "vstd::prelude::verus! {\n" + HIDDEN + "}\n")
        return at

    def test_each_way_a_file_goes_unread_is_refused(self):
        for lib, text, file, why in self.cases((
                (ENGINE, "#[path = \"target/planted.rs\"]\nmod planted;", "target/planted.rs", "is a directory the lint does not enter"),
                (MEMORY, "#[path = \"planted.inc\"]\nmod planted;", "planted.inc", "its name does not end in `.rs`"),
                (PLUGIN, "#[cfg(test)]\n#[path = \"target/planted.rs\"]\nmod planted;", "target/planted.rs", "is a directory the lint does not enter"),
                (f"{NEW}/src/lib.rs", "mod target;", "target/mod.rs", "is a directory the lint does not enter"),
        )):
            with self.subTest(lib=lib, why=why):
                at = self.plant(lib, text, file)
                self.assertEqual(self.new_findings(MARKERS), [], "a rule read the hidden file: this control shows nothing")
                self.only_vla(RULE, f"the lint did not read its file `{at}`: ")
                self.assertTrue(any(why in e for e in self.t.vla(rules=(RULE,))))

    def test_a_crate_of_its_own_is_refused(self):
        at = self.plant(f"{NEW}/src/lib.rs", "mod own;", "own/mod.rs")
        self.t.write(f"{NEW}/src/own/Cargo.toml", '[package]\nname = "own"\n')
        self.only_vla(RULE, f"`{at}`: `{NEW}/src/own` has a `Cargo.toml` of its own")

    def test_a_symlink_is_refused(self):
        self.t.whole = True  # the partial tree is made of plain files
        at = self.plant(f"{NEW}/src/lib.rs", "mod own;", "target/own.rs")
        link = f"{NEW}/src/own.rs"
        (self.t.root / link).symlink_to("target/own.rs")
        self.assertNotEqual(at, link)
        self.only_vla(RULE, f"`{link}` is a symlink")

    def test_a_module_that_does_not_parse_is_refused(self):
        self.t.new_crate(NEW, "coral-planted-policy", files={"src/lib.rs": "mod own;\n", "src/own.rs": "pub fn planted( {}\n"})
        found = self.new_findings((RULE,))
        self.assertTrue(any(f"[{RULE}]" in e and f"its file `{NEW}/src/own.rs` does not parse" in e for e in found), found)

    def test_a_module_without_a_file_or_in_a_macro_is_refused(self):
        for text, says in self.cases((
                ("mod own;", "`mod own`: no file at"),
                ("macro_rules! planted { ($n:ident) => { mod $n; } }", "`mod` inside a macro"))):
            with self.subTest(says):
                self.t.new_crate(NEW, "coral-planted-policy", files={"src/lib.rs": text + "\n"})
                self.only_vla(RULE, says)

    def test_an_include_is_refused(self):
        self.t.append(ENGINE, 'include!("planted.inc");\n')
        self.only_vla(RULE, "`include!` brings in code that no rule reads")

    def lost(self, rel: str, declares: str) -> None:
        """File `rel` is refused as not compiled, and the finding says where its `mod` line is missing."""
        found = self.t.vla(rules=(RULE,))
        name = Path(rel).parent.name if rel.endswith("/mod.rs") else Path(rel).stem
        want = f"{rel}:1:1: no crate root leads to this file, so it is not compiled: no `mod {name};` in "
        self.assertEqual(len(found), 1, found)
        self.assertIn(want, found[0])
        self.assertIn(f"`{declares}`", found[0].split(want)[1])

    def test_a_file_whose_mod_line_is_lost_is_refused(self):
        """A merge that loses a `mod` line: a crate of main, a crate no list names, and a test's helper."""
        self.t.whole = True  # which files a root leads to is a fact of the whole tree
        for lib, file in self.cases((
                (ENGINE, "planted_lemmas.rs"),
                (f"{NEW}/src/lib.rs", "own/mod.rs"),
                (f"{NEW}/tests/dir/main.rs", "planted_cases.rs"),
        )):
            with self.subTest(lib=lib):
                at = f"{lib.rsplit('/', 1)[0]}/{file}"
                name = Path(at).parent.name if at.endswith("/mod.rs") else Path(at).stem
                if lib.startswith(NEW):
                    self.t.new_crate(NEW, "coral-planted-policy", files={"src/lib.rs": "", lib.removeprefix(f"{NEW}/"): f"mod {name};\n"})
                else:
                    self.t.append(lib, f"mod {name};\n")
                self.t.write(at, "#[test]\nfn planted() {}\n")
                self.assertEqual(self.t.vla(rules=(RULE,)), [], "with its `mod` line the file passes")
                self.t.edit(lib, f"mod {name};\n", "")
                self.lost(at, lib)

    def test_a_module_folder_that_comes_back_is_refused(self):
        """What the merge of an old branch brings back into a crate that lives: a folder of modules under its earlier name, which nothing there declares."""
        self.t.whole = True
        at = crate_path("coral-runtime-session", "src/held_session/planted.rs")
        self.t.write(at, "pub fn planted() {}\n")
        found = self.t.vla(rules=(RULE,))
        self.assertEqual(len(found), 1, found)
        self.assertIn(f"{at}:1:1: no crate root leads to this file, so it is not compiled", found[0])

    def test_a_renamed_file_is_refused_at_both_ends(self):
        self.t.new_crate(NEW, "coral-planted-policy", files={"src/lib.rs": "mod own;\n", "src/renamed.rs": ""})
        found = "\n".join(self.t.vla(rules=(RULE,)))
        self.assertIn("`mod own`: no file at", found)
        self.assertIn(f"{NEW}/src/renamed.rs:1:1: no crate root leads to this file", found)

    def test_the_rule_is_pinned(self):
        """Every key but its words: test code and every crate are judged, and nothing is let pass but one `include!` in each of three files. A lead
        signs an edit here."""
        rule = {k: v for k, v in rule_config(RULE).items() if k != "help"}
        self.assertEqual(rule, {"kind": "unread_mod", "level": "deny", "tests": True, "includes": [COPY, FAULTS, KEPT]})

    def test_the_file_that_keeps_one_include_takes_no_second(self):
        self.t.append(KEPT, 'include!("planted.inc");\n')
        self.only_vla(RULE, f"{KEPT}:{len((self.t.root / KEPT).read_text().splitlines())}:")

    def test_the_forms_main_uses_pass(self):  # positive control: a gated module, a test file beside its module, another crate's file
        self.t.new_crate(NEW, "coral-planted-policy", files={
            "src/lib.rs": '#[cfg(feature = "mut-planted")]\npub mod gated;\npub mod rows { pub mod inner; }\n',
            "src/gated.rs": '#[cfg(test)]\n#[path = "gated_tests.rs"]\nmod tests;\n',
            "src/gated_tests.rs": '#[path = "../../planted-b/src/shared.rs"]\nmod shared;\n',
            "src/rows/inner.rs": "",
            "tests/it.rs": "mod support;\n",
            "tests/support/mod.rs": "",
        })
        self.t.new_crate("std/policy/planted-b", "coral-planted-b", files={"src/lib.rs": "pub mod shared;\n", "src/shared.rs": ""})
        self.assertEqual(self.t.vla(rules=(RULE,)), [])
