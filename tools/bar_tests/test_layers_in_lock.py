"""tools/needs_sign.py: a change of the crate layers asks where it gives a proved or trusted crate a right that it had not, or drops a check, and at no other edit.
Run by tools/test_bar.py.

Main edits its layer files many times a day. A sign that is asked for each of them is given unread, so the guard reads what an edit adds (`layer_asks`). Each case is
one edit of a small repository with a crate of each class; the cases that must not ask are beside those that must."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import needs_sign

# Built, not written out: a config's name in a test makes the bar run the whole file at each edit of it.
DIR = "config/" + "layers"
TOP, CLASSES = "coral/stra" + "ta.toml", needs_sign.CLASSES


def crate(name: str, proved: bool = True) -> str:
    return f'[package]\nname = "{name}"\n[package.metadata.verus]\nverify = {str(proved).lower()}\n[lints]\nworkspace = true\n'


def layer(at: str, *uses: str, more: str = 'external_allow = ["vstd"]\nexternal_build = true\n') -> str:
    return f'[[layer]]\nname = "{at}"\ndir = "{at}"\nmay_depend_on = [{", ".join(repr(x) for x in (at, *uses))}]\n{more}'


CRATES = {"core/words": True, "core/proofs": True, "core/bytes": True, "std/engine": True, "std/shapes": False, "std/shell": False, "std/unsaid": False, "tests/tries": True, "tests/simulated-driver": True}
FILE = {at: f"coral/{DIR}/{n}-{at.replace('/', '-')}.toml" for n, at in enumerate(CRATES, 100)}
BASE = {
    TOP: 'report_unused_edges = true\ncheck_dev = true\nrequire_layer = true\ninclude = ["LAYERS"]\n[[crate]]\nname = "*"\ndeny_reach = ["tries", "fakes"]\n[[crate]]\nname = "*"\ndir = "std/*"\nexclude_dirs = ["std/shell"]\n'
         'deny_reach = ["engine"]\n[[crate]]\nname = "bytes"\nallow = ["words"]\n[[group]]\nname = "core"\ndir = "core"\n[[workspace]]\ndir = "."\npath_deps = []\n'.replace("LAYERS", DIR),
    CLASSES: '[ast.rules.crate-classes]\nproposer = ["std/shapes"]\ntrusted = ["core/bytes"]\nshell = ["std/shell"]\n',
    **{f"coral/{at}/Cargo.toml": crate(at.rpartition("/")[2], proved) for at, proved in CRATES.items()},
    **{FILE[at]: layer(at) for at in CRATES},
    FILE["std/engine"]: "# the engine\n" + layer("std/engine", "core/words", more='external_allow = ["vstd"]\nexternal_build = true\nexclude_dirs = ["std/engine/apart"]\n'),
}


class LayersInLock(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="layers-in-lock."))
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        self.base = self.commit(BASE)

    def commit(self, files: dict[str, str | None]) -> str:
        """A commit of BASE with `files` in place of its own; None: the file is not there."""
        for path in self.d.iterdir():
            if path.name != ".git":
                shutil.rmtree(path)
        for f, text in {**BASE, **files}.items():
            if text is not None:
                (self.d / f).parent.mkdir(parents=True, exist_ok=True)
                (self.d / f).write_text(text)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "c", "--allow-empty"], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def said(self, files: dict[str, str | None]) -> dict[str, str]:
        """{each layer file that asks: why}, through the lock as the lander reads it."""
        head = self.commit(files)
        changed = needs_sign.changed_files(self.d, self.base, head)
        self.assertEqual({f for f in changed if not needs_sign.PREMISE_PATHS.search(f)}, set(), "the lander would not measure this change")
        asks, listed = needs_sign.lock_changes(self.d, self.base, head, changed)
        self.assertEqual([f for f in listed if needs_sign.LAYERS.search(f)], [])
        return {f: needs_sign.input_why(self.d, self.base, head, f) for f in asks if needs_sign.LAYERS.search(f)}

    def test_a_crate_of_tests_that_holds_trusted_code_asks(self):  # and another one of tests/ does not: test_an_edit_that_gives_nothing_asks_nothing
        self.assertEqual(set(self.said(self.edit(FILE["tests/simulated-driver"], "'tests/simulated-driver']", "'tests/simulated-driver', 'std/shell']"))), {FILE["tests/simulated-driver"]})

    def edit(self, f: str, a: str, b: str) -> dict[str, str]:
        self.assertIn(a, BASE[f])
        return {f: BASE[f].replace(a, b, 1)}

    def test_a_right_more_of_a_proved_or_trusted_crate_asks(self):
        engine, words = FILE["std/engine"], "'core/words']"
        for f, a, b, why in ((engine, words, "'core/words', 'core/bytes']", "`may_depend_on` has core/bytes"), (engine, words, "'core/words', 'std/shapes']", "has std/shapes"), (engine, words, "'core/words', 'std/shell']", "has std/shell"),
                             (engine, words, "'core/words', 'std/unsaid']", "has std/unsaid"), (engine, words, "'core/words', 'std/nowhere']", "has std/nowhere"), (engine, words, "'core/words', 'tests/tries']", "has tests/tries"),
                             (FILE["core/bytes"], "'core/bytes']", "'core/bytes', 'std/shell']", "layer core/bytes: `may_depend_on` has std/shell"), (engine, '["vstd"]', '["vstd", "libc"]', "`external_allow` has libc"),
                             (engine, 'external_allow = ["vstd"]\n', "", "no `external_allow`: everything may be used"), (engine, "may_depend_on = ['std/engine', 'core/words']\n", "", "no `may_depend_on`"),
                             (engine, "external_build = true\n", "", "`external_build` is not true any more"), (engine, "external_build = true", "external_build = false", "`external_build` is not true"),
                             (engine, 'dir = "std/engine"', 'dir = "std"', "`dir` is another one"), (engine, '["std/engine/apart"]', "[]", "`exclude_dirs` has std/engine/apart no more"),
                             (engine, "external_build", "report_unused = false\nexternal_build", "`report_unused` is another one"), (engine, "external_build", 'what_comes_next = 1\nexternal_build', "`what_comes_next` is another one")):
            with self.subTest(f, edit=a, to=b):
                got = self.said(self.edit(f, a, b))
                self.assertEqual([*got], [f])
                self.assertIn(why, got[f])

    def test_control_what_adds_no_right_asks_nothing(self):
        engine, words = FILE["std/engine"], "'core/words']"
        cases = {"to a proved crate": self.edit(engine, words, "'core/words', 'core/proofs']"), "a line goes": self.edit(engine, ", 'core/words'", ""), "Verus's own": self.edit(engine, '["vstd"]', '["vstd", "verus_builtin"]'),
                 "a comment": self.edit(engine, "# the engine", "# the whole engine"), "a layer of a proposer": self.edit(FILE["std/shapes"], "'std/shapes']", "'std/shapes', 'std/shell']"),
                 "of the shell": self.edit(FILE["std/shell"], '["vstd"]', '["vstd", "tokio"]'), "of tests": self.edit(FILE["tests/tries"], "'tests/tries']", "'tests/tries', 'std/shell']"),
                 "a carve-out more": self.edit(engine, '["std/engine/apart"]', '["std/engine/apart", "std/engine/far"]'), "a narrower folder": self.edit(engine, 'dir = "std/engine"', 'dir = "std/engine/x"'),
                 "it may be empty": self.edit(engine, "external_build", "allow_empty = true\nexternal_build"), "another file, the same layer": {engine: None, f"coral/{DIR}/900-engine.toml": BASE[engine]},
                 "a check more": self.edit(TOP, "check_dev = true\n", "check_dev = true\ncheck_build = true\n"), "a crate that nobody may reach": self.edit(TOP, '["engine"]', '["engine", "bytes"]'),
                 "a new layer on proved crates": {"coral/std/new/Cargo.toml": crate("new"), f"coral/{DIR}/900-new.toml": layer("std/new", "core/words", "core/proofs")},
                 "a layer that goes with its crate": {"coral/core/proofs/Cargo.toml": None, FILE["core/proofs"]: None}}
        for what, files in cases.items():
            with self.subTest(what):
                self.assertEqual(self.said(files), {})

    def test_a_new_layer_a_layer_that_goes_and_the_rules_of_all_ask(self):
        new = f"coral/{DIR}/900-new.toml"
        with_crate = lambda text, proved=True: {"coral/std/new/Cargo.toml": crate("new", proved), new: text}  # noqa: E731
        for what, files, f, why in (("a new layer on trusted code", with_crate(layer("std/new", "core/bytes")), new, "layer std/new, new: `may_depend_on` has core/bytes"), ("with an outside crate", with_crate(layer("std/new", more='external_allow = ["libc"]\nexternal_build = true\n')), new, "has libc"),
                                    ("with every outside crate", with_crate(layer("std/new", more="")), new, "no `external_allow`"), ("whose build is not judged", with_crate(layer("std/new", more="external_allow = []\n")), new, "`external_build` is not true"),
                                    ("before its crate", {new: layer("std/new", "std/shell")}, new, "has std/shell"),
                                    ("a layer goes, its crate stays", {FILE["core/proofs"]: None}, FILE["core/proofs"], "layer core/proofs is gone"), ("no TOML", {FILE["core/proofs"]: "[[layer\n"}, FILE["core/proofs"], "cannot be read as TOML"),
                                    ("a check off", self.edit(TOP, "check_dev = true", "check_dev = false"), TOP, "`check_dev` is another one"), ("a check gone", self.edit(TOP, "require_layer = true\n", ""), TOP, "`require_layer`"),
                                    ("the folder of the layers", self.edit(TOP, f'["{DIR}"]', "[]"), TOP, "`include` is another one"), ("a switch that is new", "allow_unknown_names = true\n" + BASE[TOP], TOP, "`allow_unknown_names`"),
                                    ("a crate may be reached", self.edit(TOP, '["tries", "fakes"]', '["tries"]'), TOP, "`deny_reach` has fakes no more"), ("a place is spared", self.edit(TOP, '["std/shell"]', '["std/shell", "std/engine"]'), TOP, "`exclude_dirs` has std/engine"),
                                    ("a rule goes", self.edit(TOP, '[[crate]]\nname = "bytes"\nallow = ["words"]\n', ""), TOP, "crate bytes is gone"), ("one name more", self.edit(TOP, 'allow = ["words"]', 'allow = ["words", "shell"]'), TOP, "`allow` has shell"),
                                    ("a zone moves", self.edit(TOP, 'name = "core"\ndir = "core"', 'name = "core"\ndir = "core/words"'), TOP, "group core: `dir` is another one"), ("a path out of it", self.edit(TOP, "path_deps = []", 'path_deps = ["../x"]'), TOP, "`path_deps` has ../x")):
            with self.subTest(what):
                got = self.said(files if isinstance(files, dict) else {f: files})
                self.assertIn(f, got)
                self.assertIn(why, got[f])

    def test_a_crate_that_is_proved_no_more_makes_the_use_of_it_a_right(self):
        """Its class or its manifest changes in the same pull request that uses it."""
        use = self.edit(FILE["std/engine"], "'core/words']", "'core/words', 'core/proofs']")
        for what, more in (("its manifest", {"coral/core/proofs/Cargo.toml": crate("proofs", False)}), ("its class", self.edit(CLASSES, '["core/bytes"]', '["core/bytes", "core/proofs"]'))):
            with self.subTest(what):
                self.assertEqual([*self.said(use | more)], [FILE["std/engine"]])

    def test_verify_in_another_table_is_no_proof(self):
        """Verus reads [package.metadata.verus] alone."""
        use, new = self.edit(FILE["std/engine"], "'core/words']", "'core/words', 'std/new']"), {f"coral/{DIR}/900-new.toml": layer("std/new")}
        for what, manifest, asks in (("another table", crate("new").replace("metadata.verus", "metadata.other"), True), ("a text", '[package]\nname = "new"\ndescription = """\nverify = true\n"""\n', True),
                                     ("control: its own", crate("new"), False), ("control: on one line", '[package]\nname = "new"\nmetadata.verus.verify = true\n', False)):
            with self.subTest(what):
                self.assertEqual([*self.said(use | new | {"coral/std/new/Cargo.toml": manifest})], [FILE["std/engine"]] if asks else [])

    def test_a_crate_that_is_proved_no_more_asks_where_its_old_uses_stay(self):
        """No layer file changes, so none of them asks: the crate's own manifest does, by MANIFEST_SAYS, and the list of the classes does, whole."""
        manifest = "coral/core/words/Cargo.toml"  # std/engine uses it
        for f, files in ((manifest, {manifest: crate("words", False)}), (manifest, self.edit(manifest, "[package.metadata.verus]\nverify = true\n", "")), (CLASSES, self.edit(CLASSES, '["core/bytes"]', '["core/bytes", "core/words"]')),
                         (CLASSES, self.edit(CLASSES, '["std/shell"]', '["std/shell", "core/words"]'))):
            with self.subTest(f, to=files[f]):
                head = self.commit(files)
                self.assertEqual([*needs_sign.lock_changes(self.d, self.base, head, needs_sign.changed_files(self.d, self.base, head))[0]], [f])

    def test_a_change_of_layers_alone_is_judged_without_the_claim(self):
        """This repository has no claim at all: its read would be a fault. The block names the right."""
        engine = FILE["std/engine"]
        for files, asks in ((self.edit(engine, "'core/words']", "'core/words', 'core/bytes']"), [engine]), (self.edit(engine, "# the engine", "# the whole engine"), [])):
            got, listed, read = needs_sign.measure(self.d, self.base, self.commit(files))
            self.assertEqual(([*got], listed), (asks, []))
            self.assertEqual(f"{engine}: layer std/engine: `may_depend_on` has core/bytes" in read, bool(asks))
        with self.assertRaisesRegex(RuntimeError, "not read whole"):  # with a file of the claim beside it, the claim is read
            needs_sign.measure(self.d, self.base, self.commit(self.edit(engine, "# the engine", "# it") | {"coral/std/engine/src/lib.rs": "fn f() {}\n"}))
