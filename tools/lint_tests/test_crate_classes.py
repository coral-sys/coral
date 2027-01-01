"""Lint controls: class CrateClasses (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import functools
import tomllib

from collections import Counter
from pathlib import Path

from lint_harness import WS, Base, Tree, beyond, crate_path, pristine

RULE = "crate-classes"
CONFIG = f"config/lint-rules/{RULE}.toml"
CRATE, NAME = "std/policy/planted", "coral-planted-policy"  # a crate of the controls' own
VERIFY = "\n[package.metadata.verus]\nverify = true\n"
# One crate of the tree for each class that a verified, or only an unproved, crate may use, and a package from outside.
TRUSTED, ASSEMBLY = crate_path("coral-driver-ffi"), crate_path("coral-simulated-backend")
PROPOSER, SHELL = crate_path("coral-model-llama31"), crate_path("coral-server-worker")
VERIFIED, DATA, SERVING = crate_path("coral-spec"), crate_path("coral-runtime-requests"), crate_path("coral-runtime-serving")


def said(tree: Tree) -> list[str]:
    """What the rule says of `tree`, whole: the rule relates its lists to every crate."""
    out = tree.vla_run(rules=(RULE,))
    found = [ln for ln in out.stdout.splitlines() if ln.startswith(f"error[{RULE}]")]
    assert out.returncode == (1 if found else 0), out.stdout
    return found


@functools.cache
def of_the_tree() -> Counter[str]:
    """What it says with nothing planted. A breach that the tree has is the tree's, and only the control that asks the tree is red by it."""
    return Counter(said(Tree(pristine(), copy=False)))


class CrateClasses(Base):
    """config/lint-rules/crate-classes.toml (kind crate_classes): every workspace crate is verified (its manifest says so),
    a proposer, trusted or shell, and never two of them. Its `tiers` table: a verified crate uses verified, ground
    and data crates and holds no trusted item; a trusted or an assembly crate uses no proposer, no shell and no outside
    package but those listed for it; an exception covers one breach and goes with it."""

    def crate(self, verified: bool = False) -> None:
        self.t.new_crate(CRATE, NAME, files={"src/lib.rs": "verus! {}\n" if verified else "pub fn planted() {}\n"})
        if verified:
            self.t.append(f"{CRATE}/Cargo.toml", VERIFY)

    def list_it(self, key: str, entry: str = CRATE) -> None:
        self.t.edit(CONFIG, f"\n{key} = [\n", f'\n{key} = [\n  "{entry}",\n')

    def lines(self) -> list[str]:
        """What the rule says of the plant: all but what it says of the tree without it."""
        return beyond(said(self.t), of_the_tree)

    def assert_one(self, *needles: str) -> None:
        found = self.lines()
        self.assertEqual(len(found), 1, "\n".join(found))
        for needle in needles:
            self.assertIn(needle, found[0])

    def test_every_crate_of_the_tree_has_one_class(self):
        self.assertEqual(said(self.t), [])

    def test_each_entry_names_one_crate(self):
        # A glob would give a new crate a class that nobody chose.
        rule = tomllib.loads((WS / CONFIG).read_text())["ast"]["rules"][RULE]
        entries = [e for key in ("proposer", "trusted", "shell", "trusted_verified") for e in rule[key]]
        self.assertEqual([e for e in entries if not (WS / e / "Cargo.toml").is_file()], [])

    def test_a_crate_with_no_class_is_named(self):
        self.crate()
        self.assert_one(f"{CRATE}: crate `{NAME}` is in no class")

    def test_a_planted_crate_with_no_class_is_no_finding_of_another_control(self):
        # Tree.vla leaves it out for a crate the plant brings, and for that alone: a crate of the tree that loses its class stays.
        self.crate()
        self.assertEqual([e for e in self.t.vla(rules=(RULE,)) if CRATE in e], [])
        self.t.edit(CONFIG, f'  "{SHELL}",\n', "")
        self.assertTrue(any(f"{SHELL}: crate " in e and "is in no class" in e for e in self.t.vla(rules=(RULE,))))
        self.assertEqual(len([ln for ln in self.lines() if "is in no class" in ln]), 2)

    def test_a_verified_crate_needs_no_line(self):
        # Must pass: the manifest gives the class.
        self.crate(verified=True)
        self.assertEqual(self.lines(), [])

    def test_a_crate_in_two_classes_is_named(self):
        # A proposer that is verified, a trusted crate that is and that trusted_verified does not name, and a crate on
        # two lists.
        for verified, keys, classes in self.cases(((True, ("proposer",), "verified (its manifest sets verify = true), proposer"),
                                                   (True, ("trusted",), "verified (its manifest sets verify = true), trusted"),
                                                   (False, ("proposer", "trusted"), "proposer, trusted"),
                                                   (False, ("trusted", "shell"), "trusted, shell"))):
            with self.subTest(classes=classes):
                self.crate(verified)
                for key in keys:
                    self.list_it(key)
                self.assert_one(f"{CRATE}: crate `{NAME}` is in 2 classes: {classes}")

    def test_a_trusted_crate_with_verified_files_is_named_once(self):
        # Must pass: trusted_verified keeps its class trusted.
        self.crate(verified=True)
        self.list_it("trusted")
        self.list_it("trusted_verified")
        self.assertEqual(self.lines(), [])

    def test_an_entry_that_decides_nothing_is_named(self):
        for key in self.cases(("proposer", "trusted", "shell", "trusted_verified")):
            with self.subTest(key=key):
                self.list_it(key, "std/policy/planted-gone")
                self.assert_one(f"{key} entry `std/policy/planted-gone`")

    # The tiers. The plants are crates of their own, and the tree's own crates where a plant is about them.

    def user(self, crate: str, of: str, manifest: str = "", files: dict[str, str] | None = None) -> str:
        """A crate of class `of` whose manifest ends with `manifest` (its first lines may be entries of [dependencies])."""
        self.t.new_crate(crate, "coral-" + crate.replace("/", "-"), deps=[TRUSTED] if of == "assembly" else [],
                         files=files or {"src/lib.rs": "verus! {}\n"})
        self.t.append(f"{crate}/Cargo.toml", manifest + (VERIFY if of in ("verified", "assembly") else ""))
        if of != "verified":
            self.list_it(of, crate)
        return crate

    def path_to(self, crate: str, to: str) -> str:
        return "/".join([".."] * len(Path(crate).parts)) + f"/{to}"

    def test_each_forbidden_pair_is_refused_in_every_form(self):
        # One lint run: a crate for each pair and form, so each must have a finding of its own.
        pairs = [("verified", TRUSTED, "a trusted crate"), ("verified", ASSEMBLY, "an assembly crate"),
                 *((of, to, says) for of in ("verified", "assembly", "trusted")
                   for to, says in ((PROPOSER, "a proposer"), (SHELL, "a shell")))]
        want = {}
        for to in (TRUSTED, ASSEMBLY, PROPOSER, SHELL):
            self.t.edit("Cargo.toml", "[workspace.dependencies]\n",
                        f'[workspace.dependencies]\n{self.t.package(to)} = {{ path = "{to}" }}\n')
        for n, (of, to, says) in enumerate(pairs):
            name = self.t.package(to)
            for form in ("plain", "renamed", "workspace", "target", "build"):
                crate = f"std/policy/planted-{n}-{form}"
                path = self.path_to(crate, to)
                line, at = {
                    "plain": (f'{name} = {{ path = "{path}" }}\n', f"[dependencies] `{name}`"),
                    "renamed": (f'other = {{ path = "{path}", package = "{name}" }}\n', "[dependencies] `other`"),
                    "workspace": (f"{name}.workspace = true\n", f"[dependencies] `{name}`"),
                    "target": (f"[target.'cfg(unix)'.dependencies]\n{name} = {{ path = \"{path}\" }}\n",
                               f"[target.cfg(unix).dependencies] `{name}`"),
                    "build": (f'[build-dependencies]\n{name} = {{ path = "{path}" }}\n', f"[build-dependencies] `{name}`"),
                }[form]
                self.user(crate, of, line)
                want[crate] = f"and uses `{to}`, {says} ({at})"
        found = self.lines()
        self.assertEqual(len(found), len(want), "\n".join(found))
        for crate, says in want.items():
            with self.subTest(crate=crate, says=says):
                self.assertEqual([says in ln for ln in found if f" {crate}/Cargo.toml: " in ln], [True], "\n".join(found))

    def test_what_each_class_may_use_passes(self):
        # Must pass: a verified crate on verified, ground and data crates, a trusted one on a trusted one too, the unproved
        # ones on anything, and whatever only the tests of a crate use.
        def on(crate: str, *to: str) -> str:
            return "".join(f'{self.t.package(d)} = {{ path = "{self.path_to(crate, d)}" }}\n' for d in to)
        a, b, c, d, e = (f"std/policy/planted-{n}" for n in "abcde")
        self.user(a, "verified", "vstd.workspace = true\n" + on(a, VERIFIED, DATA)
                  + "[dev-dependencies]\n" + on(a, TRUSTED, PROPOSER, SHELL) + 'serde = "1"\n')
        self.user(b, "trusted", on(b, VERIFIED, DATA, TRUSTED, ASSEMBLY))
        self.user(c, "assembly", on(c, VERIFIED, ASSEMBLY))
        self.user(d, "proposer", 'serde = "1"\n' + on(d, VERIFIED, TRUSTED, SHELL))
        self.user(e, "shell", on(e, TRUSTED, PROPOSER, ASSEMBLY, d))
        self.assertEqual(self.lines(), [])

    def test_a_verified_crate_holds_no_trusted_item(self):
        body = "verus! {{ pub {}fn planted_raw() -> u64 {{ {} }} }}\n"
        external = "verus! {\n#[verifier::external_body]\npub fn planted_raw() -> u64 { 0 }\n}\n"
        for of, word, text in self.cases((("verified", "external_body", external),
                                          ("verified", "unsafe", body.format("unsafe ", "0")),
                                          ("assembly", "external_body", external))):
            with self.subTest(of=of, word=word):
                self.user(CRATE, of, files={"src/lib.rs": text})
                self.assert_one(f"{CRATE}/src/lib.rs:", f"`{word}` at `planted_raw`", f"a{'n' if of == 'assembly' else ''} {of} crate")

    def test_a_file_of_a_trusted_crate_mounted_by_path_is_an_edge(self):
        # No line of the manifest says so.
        self.user(CRATE, "verified", files={"src/lib.rs": f'#[path = "../../../../{TRUSTED}/src/mem.rs"]\nmod mem;\n'})
        self.assert_one(f"{CRATE}/Cargo.toml: ", f"uses `{TRUSTED}`, a trusted crate (`#[path]` at {CRATE}/src/lib.rs:2)")

    def test_a_program_whose_file_is_a_trusted_crates_is_an_edge(self):
        self.user(CRATE, "verified", f'[[bin]]\nname = "planted"\npath = "../../../{TRUSTED}/src/mem.rs"\n')
        self.assert_one(f"{CRATE}/Cargo.toml: ", f"uses `{TRUSTED}`, a trusted crate (`[[bin]] path`)")

    def excepted(self) -> str:
        """A verified crate with one trusted item, which an exception covers: its file."""
        lib = f"{CRATE}/src/lib.rs"
        self.user(CRATE, "verified", files={"src/lib.rs": "verus! {\n#[verifier::external_body] fn planted_held() -> u64 {\n    0\n}\n}\n"})
        self.t.edit(CONFIG, "exceptions = [\n", f'exceptions = [\n  {{ item = "{lib}::planted_held", has = "external_body", lines = 3, until = "T" }},\n')
        return lib

    def test_an_exception_covers_its_item(self):
        # Must pass: the entry names the one breach.
        self.excepted()
        self.assertEqual(self.lines(), [])

    def test_an_exception_covers_no_second_item(self):
        # The file has an excepted item; one more in it is a breach of its own.
        lib = self.excepted()
        self.t.append(lib, "verus! {\n#[verifier::external_body]\nfn planted_raw() -> u64 { 0 }\n}\n")
        self.assert_one(f"{lib}:", "`external_body` at `planted_raw`")

    def test_an_outside_package_is_refused_unless_it_is_listed(self):
        for crate, says in self.cases(((TRUSTED, "that `outside` does not list for it"), (VERIFIED, "uses `serde`, an outside package"))):
            with self.subTest(crate=crate):
                self.t.dep_line(crate, 'serde = "1"')
                self.assert_one(f"{crate}/Cargo.toml: ", "uses `serde`, an outside package", says)

    def test_an_assembly_crate_picks_a_trusted_one(self):
        self.user(CRATE, "verified")
        self.list_it("assembly")
        self.assert_one(f"assembly entry `{CRATE}`: uses no trusted crate")

    def test_an_exception_that_breaks_nothing_is_refused(self):
        self.t.edit(CONFIG, "exceptions = [\n", f'exceptions = [\n  {{ crate = "{CRATE}", uses = "{TRUSTED}", until = "T" }},\n')
        self.user(CRATE, "verified")
        self.assert_one(f"exception `{CRATE}` uses `{TRUSTED}`: breaks the rule no longer")

    def test_an_exception_whose_breach_was_mended_is_refused(self):
        # The change that mends it deletes the line.
        lib = self.excepted()
        self.t.edit(lib, "#[verifier::external_body] ", "")
        found = self.lines()
        self.assertEqual(len(found), 1, "\n".join(found))
        self.assertRegex(found[0], rf"exception `{lib}::planted_held` has `external_body`: breaks the rule no longer")

    def test_an_excepted_body_is_trusted_with_so_many_lines_and_no_more(self):
        # What it runs outside `verus!` counts with it: a function of three lines, and the line that calls it.
        lib = self.excepted()
        self.t.edit(lib, "u64 {\n", "u64 {\n    planted_more();\n")
        self.t.append(lib, "fn planted_more() {\n    // No code.\n    let _ = 0;\n}\n")
        self.assert_one(f"exception `{lib}::planted_held` has `lines = 3`, and 7 code lines", "planted_more 3")

    def test_an_excepted_body_says_its_number_and_no_larger_one(self):
        # One more than there are would let one grow back.
        lib = f"{CRATE}/src/lib.rs"
        for text, says in self.cases((("lines = 4, ", "has `lines = 4`"), ("", "has no `lines`"))):
            with self.subTest(says=says):
                self.excepted()
                self.t.edit(CONFIG, "lines = 3, ", text)
                self.assert_one(f"exception `{lib}::planted_held` {says}, and 3 code lines are trusted there: planted_held ")

    def test_an_exception_is_no_glob(self):
        # It covers nothing: the breach it covered stands, and the entry is refused beside it.
        crate = SERVING
        self.t.edit(CONFIG, f'{{ crate = "{crate}", uses', '{ crate = "runtime/*", uses')
        found = self.lines()
        self.assertEqual(len(found), 2, "\n".join(found))
        self.assertTrue(any(f"{crate}/Cargo.toml: " in ln and f"uses `{crate_path('coral-tcb')}`, a trusted crate" in ln for ln in found), "\n".join(found))
        self.assertTrue(any(f"exception `runtime/*` uses `{crate_path('coral-tcb')}`: a glob" in ln for ln in found), "\n".join(found))

    def test_a_data_crate_is_what_the_other_rule_says(self):
        # One list: without that rule's file the wire's crates are a shell and a trusted one again.
        self.t.edit(CONFIG, 'data = "config/lint-rules/wire-data-only.toml"\n', "")
        found = self.lines()
        self.assertTrue(any(f"uses `{crate_path('coral-plan-schema')}`, a trusted crate" in ln for ln in found), "\n".join(found))
        self.assertTrue(any(f"uses `{DATA}`, a shell" in ln for ln in found), "\n".join(found))
