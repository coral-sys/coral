"""Lint controls: class ShippedCode (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import itertools

from lint_harness import ENGINE, MEMORY, PLUGIN, Base, pristine_all, rule_of


class ShippedCode(Base):
    """What Verus checks is what ships: no item Verus skips, and no code only one of Verus and plain cargo compiles
    (private machine paths are refused in every file by tools/hygiene.py, tested in tools/test_hygiene.py)."""

    def test_verifier_external_anywhere(self):
        probe = "tests/verify/planted-probe/src/lib.rs"  # a crate written from scratch: no deletion on main removes it
        for rel, attr in self.cases(itertools.product((ENGINE, PLUGIN, MEMORY, probe),
                                                      ("#[verifier::external]", "#[verifier(external)]"))):
            with self.subTest(rel=rel, attr=attr):
                text = f"verus! {{\n{attr}\npub fn planted() {{}}\n}}\n"
                if rel == probe:
                    self.t.new_crate("tests/verify/planted-probe", "coral-planted-probe",
                                     files={"src/lib.rs": "//! Planted.\n" + text})
                else:
                    self.t.append(rel, text)
                self.only_vla("no-verifier-external", "verifier")

    def test_no_code_takes_itself_out_of_the_check(self):
        """`verus::trusted` in every spelling that Verus 0.2026.12.27 obeys, and beside them three that it does not obey: `trusted(spec)`, a path from the root, another name for the tool."""
        fn = "pub fn planted() {}\n"
        plants = {
            "in verus!": "verus! {\n#[verus::trusted]\n%s}\n" % fn,
            "of the promise alone": "verus! {\n#[verus::trusted(spec)]\n%s}\n" % fn,
            "with spaces": "verus! {\n#[ verus :: trusted ]\n%s}\n" % fn,
            "with comments inside": "verus! {\n#[verus /* a */ :: // b\ntrusted]\n%s}\n" % fn,
            "with a path from the root": "verus! {\n#[::verus::trusted]\n%s}\n" % fn,
            "under another name": "use verus as planted_tool;\nverus! {\n#[planted_tool::trusted]\n%s}\n" % fn,
            "with raw names": "verus! {\n#[r#verus::r#trusted]\n%s}\n" % fn,
            "on a module": "#[verus::trusted]\nmod planted {\n%s}\n" % fn,
            "inside a module": "mod planted {\n#![verus::trusted]\n%s}\n" % fn,
            "by cfg_attr": "verus! {\n#[cfg_attr(verus_keep_ghost, verus::trusted)]\n%s}\n" % fn,
            "by a macro that is given the first word": "macro_rules! planted { ($a:ident) => { #[$a::trusted] %s } }\nplanted!(verus);\n" % fn.strip(),
            "by a macro that is given the second": "macro_rules! planted { ($b:ident) => { #[verus::$b] %s } }\nplanted!(trusted);\n" % fn.strip(),
            "in test code": "#[cfg(test)]\nmod planted {\n#[verus::trusted]\n%s}\n" % fn,
        }
        places = (ENGINE, PLUGIN, MEMORY)
        for k, (what, text) in enumerate(self.cases(plants.items())):
            with self.subTest(what):
                self.t.append(places[k % len(places)], text)
                self.only_vla("no-self-trust", "`trusted` as code")

    def test_no_attribute_assumes_what_no_row_says(self):
        """The ways of Verus 0.2026.12.27 to take something as given that are no `external_body` and no axiom: each by its name, and one in the spellings that hide a name best."""
        body, impl = "pub fn planted() {}\n", "pub struct Planted;\n%simpl Clone for Planted { fn clone(&self) -> Self { Planted } }\n"
        plants = {
            "an impl that is not read": "verus! {\n" + impl % "#[verifier::assume_external_impl]\n" + "}\n",
            "a method that its trait's specification leaves out": "verus! {\n#[verifier::assume_compatibility_with_trait_spec]\n%s}\n" % body,
            "an attribute that Verus does not know": "verus! {\n#[verifier::assume_unsupported_attributes]\n%s}\n" % body,
            "derived code": "verus! {\n#[derive(PartialEq)]\n#[verifier::external_derive]\npub struct Planted(pub u8);\n}\n",
            "derived code of one trait": "verus! {\n#[derive(PartialEq)]\n#[verifier::external_derive(PartialEq)]\npub struct Planted(pub u8);\n}\n",
            "a call without a specification": "verus! {\n#[verifier::externals_available_without_declaration]\n%s}\n" % body,
            "the old spelling": "verus! {\n#[verifier(external_derive)]\npub struct Planted(pub u8);\n}\n",
            "with odd spaces": "verus! {\n#[ verifier /* a */ ::\n  assume_compatibility_with_trait_spec ]\n%s}\n" % body,
            "by cfg_attr": "verus! {\n#[cfg_attr(verus_keep_ghost, verifier::assume_unsupported_attributes)]\n%s}\n" % body,
            "by a macro that is given the word": "macro_rules! planted { ($b:ident) => { #[verifier::$b] %s } }\nplanted!(assume_unsupported_attributes);\n" % body.strip(),
        }
        places = (ENGINE, PLUGIN, MEMORY)
        for k, (what, text) in enumerate(self.cases(plants.items())):
            with self.subTest(what):
                self.t.append(places[k % len(places)], text)
                self.only_vla("no-self-trust", "as code")

    def test_the_word_in_a_comment_or_a_string_is_no_code(self):  # control
        self.t.append(ENGINE, "/// What is trusted has a row.\npub const PLANTED: &str = \"verus::trusted\";\n")
        self.assertEqual([e for e in self.t.vla() if e not in pristine_all() and rule_of(e) == "no-self-trust"], [])

    def test_an_impl_that_verus_reads_may_be_derived(self):  # control
        self.t.append(ENGINE, "/// Not by `external_derive`.\n#[derive(Clone, Copy)]\npub struct Planted(pub u8);\n")
        self.assertEqual([e for e in self.t.vla() if e not in pristine_all() and rule_of(e) == "no-self-trust"], [])

    GHOST = ("ghost-cfg", "outside the allowed shapes")
    SELECT = ("cfg-select", "cfg")

    def test_ghost_cfg_divergence(self):
        # Each plant: the rules that must refuse it (ghost-cfg judges every use of the flag; cfg-select bans `cfg!`
        # and composite `cfg_attr` whatever they test).
        g, c = self.GHOST, self.SELECT
        plants = {
            "an item only plain cargo builds": ("#[cfg(not(verus_keep_ghost))]\npub fn pick() -> u64 { 1 }\n", [g]),
            "a cfg! branch on the flag": ("pub fn pick() -> bool { cfg!(verus_keep_ghost) }\n", [g, c]),
            "a cfg! branch on another flag": ("pub fn pick() -> bool { cfg!(test) }\n", [c]),
            "a guard hiding an item": ('#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\nfn hidden() {}\n', [g]),
            "a guard with the flag first": ('#[cfg(all(not(verus_keep_ghost), feature = "x"))]\nfn hidden() {}\n', [g]),
            "a guard on an unqualified compile_error": ('#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n'
                                                       'compile_error!("x");\n', [g]),
            "a guard on a feature that is not a control": ('#[cfg(all(feature = "default", not(verus_keep_ghost)))]\n'
                                                           '::core::compile_error!("x");\n', [g]),
            "a statement only Verus sees": ("pub fn g(mut x: u64) -> u64 {\n    #[cfg(verus_keep_ghost)]\n    {\n"
                                            "        x += 1;\n    }\n    x\n}\n", [g]),
            "a ghost-only function": ("#[cfg(verus_keep_ghost)]\npub fn ghost_only() {}\n", [g]),
            "the body flag": ("#[cfg(verus_keep_ghost_body)]\nuse std::fmt::Debug;\n", [g]),
            "a code-selecting cfg_attr": ("#[cfg_attr(verus_keep_ghost, derive(Clone))]\npub struct PlantedS;\n", [g]),
            "a composite cfg_attr on the flag": ("#[cfg_attr(all(test, not(verus_keep_ghost)), allow(dead_code))]\n"
                                                 "pub struct PlantedS;\n", [g, c]),
            "a composite cfg_attr on other flags": ("#[cfg_attr(any(test, feature = \"x\"), allow(dead_code))]\n"
                                                    "pub struct PlantedS;\n", [c]),
            "a shadowed compile_error": ("macro_rules! compile_error { ($($t:tt)*) => {}; }\n",
                                         [("ghost-cfg", "shadowing `compile_error`")]),
        }
        for what, (src, want) in self.cases(plants.items()):
            with self.subTest(what=what):
                self.t.append(ENGINE, src)
                errs = [e for e in self.t.vla() if e not in pristine_all()]
                self.assertEqual({rule_of(e) for e in errs}, {r for r, _ in want}, "\n".join(errs))
                for rule, needle in want:
                    self.assertTrue(any(f"[{rule}]" in e and needle in e for e in errs), "\n".join(errs))
                print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_benign_ghost_cfg_passes(self):
        self.t.append(ENGINE, '#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n::core::compile_error!("planted");\n'
                              "#[cfg(verus_keep_ghost)]\nuse std::fmt::Debug;\n"
                              '#[cfg(all(verus_keep_ghost, not(feature = "mutant")))]\nuse std::fmt::Display;\n'
                              "#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = \"read by specs\"))]\nconst Z: u8 = 0;\n")
        self.clean_vla()
