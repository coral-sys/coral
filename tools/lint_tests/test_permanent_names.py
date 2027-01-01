"""Lint controls: class PermanentNames (run by tools/test_lint.py; shared harness in lint_harness.py).

verus-lint's permanent-names (crate_hygiene): no era token (proto-v11, v2, v5, legacy, new, clean) as a word of a crate,
module, file, type or trait name, and no name ending in bridge, adapter or compat. One planted name per token and per
kind of name; function names stay free. And a trial's made-up operator, by its id."""

from __future__ import annotations

from lint_harness import Base

PLUGIN = "std/planted-kind/planted-plugin"
TOKENS_SNAKE = ("proto_v11", "protov11", "v2", "v5", "legacy", "new", "clean")


class PermanentNames(Base):
    def plant(self, files: dict[str, str], name: str = "coral-planted-plugin", rel: str = PLUGIN) -> None:
        self.t.new_crate(rel, name, files=files)
        self.t.edit("Cargo.toml", "members = [\n", f'members = [\n    "{rel}",\n')

    def test_an_era_token_in_a_module_name(self):
        for tok in self.cases(TOKENS_SNAKE):
            with self.subTest(tok=tok):
                self.plant({"src/lib.rs": f"pub mod {tok}_store {{}}\n"})
                self.only_vla("permanent-names", f"{tok}_store")

    def test_an_era_token_in_a_type_or_trait_name(self):
        forms = {"pub struct PlantedProtoV11Plan;": "PlantedProtoV11Plan", "pub struct PlantedV2Plan;": "PlantedV2Plan",
                 "pub struct PlantedV5Plan;": "PlantedV5Plan", "pub struct PlantedLegacyPlan;": "PlantedLegacyPlan",
                 "pub struct PlantedNewPlan;": "PlantedNewPlan", "pub struct PlantedCleanPlan;": "PlantedCleanPlan",
                 "pub enum PlantedModeLegacy { A }": "PlantedModeLegacy",
                 "pub trait PlantedNewBackend {}": "PlantedNewBackend",
                 "pub type PlantedLegacyId = u8;": "PlantedLegacyId", "pub struct PlantedPlanBridge;": "PlantedPlanBridge"}
        for form in self.cases(forms):
            with self.subTest(form=form):
                self.plant({"src/lib.rs": form + "\n"})
                self.only_vla("permanent-names", forms[form])

    def test_a_file_named_for_a_bridge_adapter_or_compat(self):
        for stem in self.cases(("plan_bridge", "store_adapter", "layout_compat")):
            with self.subTest(stem=stem):
                self.plant({"src/lib.rs": f"mod {stem};\n", f"src/{stem}.rs": "pub fn f() {}\n"})
                errs = [e for e in self.t.vla(rules=("crate_hygiene",)) if "permanent-names" in e]
                self.assertEqual(len(errs), 2, "\n".join(errs))  # the file's stem and its `mod` line
                self.assertTrue(any(f"in file `{stem}`" in e for e in errs), errs)
                self.assertTrue(any(f"in module `{stem}`" in e for e in errs), errs)

    def test_an_era_token_in_a_crate_name(self):
        for name in self.cases(("coral-legacy-store", "coral-new-engine", "coral-clean-boot", "coral-proto-v11-core",
                                "coral-v5-plan", "coral-plan-bridge")):
            with self.subTest(name=name):
                self.plant({"src/lib.rs": ""}, name=name)
                self.only_vla("permanent-names", name)

    def test_the_operator_of_a_trial_is_refused_as_a_string(self):
        self.plant({"src/lib.rs": 'pub const PLANTED: &str = "coral/believed";\n'})
        self.only_vla("permanent-names", "coral/believed")

    def test_other_operators_and_the_word_itself_pass(self):
        self.plant({"src/lib.rs": 'pub const PLANTED: [&str; 2] = ["coral/add", "it is believed of the text"];\n'})
        self.assertFalse([e for e in self.t.vla(rules=("crate_hygiene",)) if "permanent-names" in e])

    def test_function_names_and_words_inside_words_pass(self):
        # Positive control: `fn new`, a field or local named `legacy_count`, and words inside words (`Newton`,
        # `renewal`, `Bridging`).
        self.plant({"src/lib.rs": "pub struct PlantedNewton { pub legacy_count: u8 }\nimpl PlantedNewton { pub fn new() "
                                  "-> Self { PlantedNewton { legacy_count: 0 } } }\npub mod renewal {}\n"
                                  "pub trait PlantedBridging {}\n"})
        self.assertFalse([e for e in self.t.vla(rules=("crate_hygiene",)) if "permanent-names" in e])
