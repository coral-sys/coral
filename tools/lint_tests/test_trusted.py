"""Lint controls: class Trusted (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import (
    DRIVER, ENGINE, MEMORY, MINT, PLUGIN, Base, crate_path, ledger_dir, listed_file, pristine_all, rule_of, siblings,
)

CORE_LIB = crate_path("coral-spec", "src/lib.rs")


UNSAFE = "fn bad() { unsafe { std::ptr::null::<u8>().read() }; }\n"
# Crate roots the controls write from scratch (a crate main does not have, a member the plant adds), so no deletion on main can take a control's plant site away: a hardware harness and a
# tests/verify probe. verus-lint reads only crates, so each is written with its Cargo.toml.
HW_RUN = "tests/hardware/planted-run/src/lib.rs"
PROBE = "tests/verify/planted-probe/src/lib.rs"
WRITTEN = {HW_RUN: "coral-planted-run", PROBE: "coral-planted-probe"}


class Trusted(Base):
    def test_unsafe_in_lib(self):
        self.t.append(MEMORY, UNSAFE)
        self.only_vla("tcb-unsafe", "`unsafe` outside the trusted crates of support/")

    def test_unsafe_in_tcb_non_ffi(self):
        self.t.append(crate_path("coral-tcb", "src/lib.rs"), UNSAFE)
        errs = [e for e in self.t.vla() if e not in pristine_all()]
        self.assertIn("tcb-unsafe", {rule_of(e) for e in errs}, errs)
        self.assertTrue({rule_of(e) for e in errs} <= {"tcb-unsafe", "tcb-inventory"}, errs)  # the ledger also drifts

    def plant(self, rel: str, text: str) -> None:
        """Write a WRITTEN crate from scratch with `text` in its root; append to any other file (a live file the rule
        covers)."""
        if rel in WRITTEN:
            self.t.new_crate(rel.removesuffix("/src/lib.rs"), WRITTEN[rel], files={"src/lib.rs": "//! Planted.\n" + text})
        else:
            self.t.append(rel, text)

    def test_unsafe_in_plugins_and_tests(self):
        for rel in self.cases((PLUGIN, HW_RUN, PROBE)):
            with self.subTest(rel=rel):
                self.plant(rel, UNSAFE)
                self.only_vla("tcb-unsafe", rel)

    def test_trust_markers_in_engines(self):
        for marker in self.cases(("verus! { proof fn p() { assume(false); } }", "verus! { proof fn p() { admit(); } }",
                                  "verus! { #[verifier::external_fn_specification] fn f() {} }",
                                  "verus! { pub assume_specification[ f ](x: u8) -> u8; }",
                                  "verus! { #[verifier::accept_recursive_types(T)] pub struct PlantedRec<T>(T); }")):
            with self.subTest(marker=marker):
                self.t.append(ENGINE, marker + "\n")
                self.only_vla("tcb-markers", "outside the trusted crates of support/")

    def test_trust_markers_in_mint_crate_and_tests_verify(self):
        for rel, marker in self.cases(((MEMORY, "verus! { proof fn p() { assume(false); } }"),
                                       (PLUGIN, "verus! { #[verifier::external_trait_specification] pub trait PlantedTrait {} }"),
                                       (PROBE, "verus! { proof fn p() { admit(); } }"),
                                       (HW_RUN, "verus! { proof fn p() { assume(false); } }"))):
            with self.subTest(rel=rel):
                self.plant(rel, marker + "\n")
                self.only_vla("tcb-markers", rel)

    def test_a_type_specification_outside_its_files_is_refused(self):
        for rel in self.cases((CORE_LIB, ENGINE, crate_path("coral-plan-verifier", "src/verify.rs"),
                               crate_path("coral-runtime-serving", "src/convert.rs"))):
            with self.subTest(rel=rel):
                self.t.append(rel, "verus! { #[verifier::external_type_specification] struct PlantedSpec(u8); }\n")
                self.only_vla("tcb-type-specs", rel)

    def test_the_wire_type_file_refuses_the_opaque_form(self):
        for rel in self.cases([crate_path(c, "src/wire_specs.rs") for c in ("coral-runtime-executor", "coral-runtime-serving")]):
            with self.subTest(rel=rel):
                self.t.append(rel, "verus! { #[verifier::external_type_specification] #[verifier::external_body] pub struct PlantedOpaque(coral_runtime_requests::PlanLimits); }\n")
                self.only_vla("tcb-external-body", rel)

    def test_the_model_and_plan_type_files_refuse_the_opaque_form(self):
        for rel, wire in self.cases([(crate_path("coral-plan-verifier", f"src/{f}"), w) for f, w in (("model_wire.rs", "ModelWire"), ("from_wire.rs", "DeploymentWire"))]):
            with self.subTest(rel=rel):
                self.t.append(rel, f"verus! {{ #[verifier::external_type_specification] #[verifier::external_body] pub struct PlantedOpaque({wire}); }}\n")
                self.only_vla("tcb-external-body", rel)

    def test_a_trusted_function_in_the_plan_type_file_is_refused(self):
        # Negative control: the plan's conversion is proved, so no function there may be taken on faith, even with a real row's tag.
        rel = crate_path("coral-plan-verifier", "src/from_wire.rs")
        self.t.append(rel, "verus! {\n// Trust assumption `simt-launch`.\n#[verifier::external_body]\npub fn planted_of(plan: DeploymentWire) -> DeploymentData { loop {} }\n}\n")
        self.only_vla("tcb-external-body", rel)

    def test_a_file_with_type_specifications_assumes_nothing(self):
        # tcb-type-specs lists these files, and tcb-markers must not: a merge can put one back there with the lint green.
        files = [crate_path("coral-plan-verifier", f"src/{f}") for f in ("model_wire.rs", "from_wire.rs")]
        files += [crate_path(c, "src/wire_specs.rs") for c in ("coral-runtime-executor", "coral-runtime-serving")]
        markers = ("proof fn p() { assume(false); }", "proof fn p() { admit(); }", "pub assume_specification[ f ](x: u8) -> u8;")
        for rel, marker in self.cases([(rel, m) for rel in files for m in markers]):
            with self.subTest(rel=rel, marker=marker):
                self.t.append(rel, f"verus! {{ {marker} }}\n")
                self.only_vla("tcb-markers", rel)

    def test_a_transparent_type_specification_passes_in_the_model_type_file(self):  # positive control
        self.t.append(crate_path("coral-plan-verifier", "src/model_wire.rs"),
                      "verus! { #[verifier::external_type_specification] pub struct PlantedSpec(ModelWire); }\n")
        self.clean_vla(rule="tcb-type-specs")

    def test_an_axiom_outside_the_real_functions_is_refused(self):
        # The engine, a plugin and the rest of support/sha256: only the real functions' file may state a fact with no proof.
        for rel in self.cases((ENGINE, PLUGIN, CORE_LIB, MINT)):
            with self.subTest(rel=rel):
                self.t.append(rel, "verus! { pub broadcast axiom fn planted(x: int) ensures x == x + 1; }\n")
                self.only_vla("axioms-at-home", rel)

    def test_an_axiom_beside_the_real_functions_passes(self):
        self.t.append(listed_file("axioms-at-home", "coral-real-axioms"), "verus! { pub axiom fn planted_pos(x: real) ensures x * x >= 0real; }\n")
        self.assertEqual(self.new_findings(rules=siblings("axioms-at-home")), [])

    def test_admit_with_arguments_is_not_admit(self):
        self.t.append(ENGINE, "fn admit_all(x: u8) -> u8 { x }\nfn g() { admit_all(1); }\n")
        self.clean_vla()

    def test_external_body_outside_tcb_and_mint_crates(self):
        for rel in self.cases((ENGINE, PLUGIN, CORE_LIB, MINT)):
            with self.subTest(rel=rel):
                self.t.append(rel, "verus! { #[verifier::external_body] fn f() {} }\n")
                self.only_vla("tcb-external-body", rel)

    def test_tagged_mint_passes(self):
        self.list_trusted_item("pinned-code", DRIVER)
        self.t.append(DRIVER, "verus! {\n/// Trust assumption `pinned-code`\n#[verifier::external_body]\nfn planted() {}\n}\n")
        self.clean_vla()

    PLANTED_ROW = "| Name | File | Function | Authorized call sites | Premise |\n| --- | --- | --- | --- | --- |\n" \
                  "| `planted-row` | `x.rs` | `planted` | none | p |\n"

    def test_tag_of_a_row_with_its_file_passes(self):
        # The same tag is refused without the row's file and passes with it. In a test file: trust-catalog judges it and no-assume-new does not. (Not in
        # the drivers' folders: the rules on tags leave them out, so there it passes with no row at all.)
        self.t.plants_only = True  # the new row names the plant alone; over the whole tree this takes up to 44 s
        self.t.write(crate_path("coral-frontend-openai", "tests/planted.rs"), "use vstd::prelude::*;\nverus! {\n/// Trust assumption `planted-row`\n"
                     "proof fn planted() { let tracked t = Tracked::<int>::assume_new(); }\n}\n")
        self.only_vla("trust-catalog", "planted-row")
        self.t.write(f"{ledger_dir()}/planted-row.md", self.PLANTED_ROW)
        self.clean_vla()

    def test_external_body_in_a_hardware_run(self):
        # The hardware harnesses are plain Rust that claim nothing: even a tagged external_body there is refused.
        self.plant(HW_RUN, "verus! {\n/// Trust assumption `code-pin`\n#[verifier::external_body]\nfn planted() {}\n}\n")
        self.only_vla("tcb-external-body", HW_RUN)

    def test_tracked_assume_new_in_engine(self):
        """Two rules say it: trust-catalog wants a trust assumption for a token out of nothing, test code included, and no-assume-new has none outside the trusted folders, tag or not."""
        self.t.append(ENGINE, "verus! { proof fn p() { let t = Tracked::assume_new(); } }\n")
        errs = [e for e in self.new_findings(rules=("trust-catalog", "no-assume-new")) if "Tracked::assume_new" in e]
        self.assertEqual({rule_of(e) for e in errs}, {"trust-catalog", "no-assume-new"}, "\n".join(errs))

    # trust-catalog's Tracked::assume_new pattern does not match Ghost::assume_new. Planted in an engine's test file:
    # trust-catalog judges test code (tests = true), no-assume-new (which refuses Ghost::assume_new in non-test
    # code) does not, so the plant isolates trust-catalog.
    def test_ghost_assume_new_is_not_a_mint(self):
        self.t.write(crate_path("coral-frontend-openai", "tests/planted.rs"),
                     "use vstd::prelude::*;\nverus! { proof fn p() { let g: Ghost<int> = Ghost::assume_new(); } }\n")
        self.clean_vla()
