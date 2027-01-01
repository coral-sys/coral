"""Lint controls: class Soundness (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import (
    DRIVER, ENGINE, MINT, ONE_NAME, PLUGIN, SPEC, STATE, WS, Base, crate_path, listed_file, module_of, pristine_all, rule_of,
    siblings,
)

CORE_LIB = crate_path("coral-spec", "src/lib.rs")
SERVER = crate_path("coral-server-command", "src/lib.rs")


FFI_NODE = module_of("coral-driver-ffi", "_ => Err(UnknownNodeKind(code)),")
# Crates the controls write from scratch, each under a workspace glob inside its rule's scope, so no deletion on main
# removes the plant site.
PLANTED_HW = "tests/hardware/planted-hw"  # engine-no-sockets: tests/hardware/**


class Soundness(Base):
    """verus-lint 0.4 spec-soundness and architecture rules. Rules still at warn are checked with `only_new`, which
    holds at either level."""

    def test_a_trusted_statement_may_not_ensure_the_claim(self):
        # Refused: a conclusion of the end-to-end theorem in the ensures of each kind of code nobody checks.
        for text, who in self.cases((
            ("#[verifier::external_body]\nfn planted(x: u64) -> (r: bool)\n    ensures r ==> serve_holds(x),\n{ true }\n",
             "`#[verifier::external_body]` fn `planted`"),
            ("pub axiom fn planted(x: u64)\n    ensures serve_holds(x);\n", "`axiom fn planted`"),
            ("pub assume_specification[ vendor::run ](x: u64) -> (r: bool)\n    ensures r ==> serve_holds(x);\n",
             "`assume_specification[vendor::run]`"))):
            with self.subTest(who):
                self.list_trusted_item("pinned-code", DRIVER)
                self.t.append(DRIVER, "verus! {\n/// Trust assumption `pinned-code`\n" + text + "}\n")
                self.only_vla("trusted-ensures", f"{who} ensures `serve_holds`")

    def test_external_body_may_state_its_effect(self):
        self.list_trusted_item("pinned-code", DRIVER)
        self.t.append(DRIVER, "verus! {\n/// Trust assumption `pinned-code`\n#[verifier::external_body]\n"
                              "fn planted(x: u64) -> (r: u64)\n    ensures r == x,\n{ x }\n}\n")
        self.clean_vla()

    def test_ghost_assume_new_outside_test_code(self):
        # Refused at deny: in plain code, and under a feature (a normal build may enable it), alone or beside `test`; and in every spelling of the path: with a turbofish (one or
        # two nested generic arguments) and as a qualified path's self type. Only the plain spelling is the pattern's
        # consecutive tokens; verus-lint 0.8.49 skips generic arguments between path segments.
        def plant(call):
            return f"fn planted() -> u8 {{\n    let _g: Ghost<u8> = {call}();\n    0\n}}\n"
        texts = ["\n" + plant("Ghost::assume_new"),
                 "\n" + plant("Ghost::<u8>::assume_new"),
                 "\n" + plant("Ghost::<Seq<(u8, u64)>>::assume_new"),
                 "\n" + plant("<Ghost<u8>>::assume_new"),
                 f"\n#[cfg(feature = \"planted\")]\n{plant('Ghost::assume_new')}",
                 f"\n#[cfg(any(test, feature = \"planted\"))]\n{plant('Ghost::assume_new')}"]
        for text in self.cases(texts):
            with self.subTest(text):
                self.t.append(STATE, text)
                self.only_new("no-assume-new", "`Ghost::assume_new` in non-test code")
                self.assertTrue(all(e.startswith("error[") for e in self.new_findings()), "no-assume-new is deny")

    def test_ghost_assume_new_in_the_simulated_cpu_device_is_refused(self):
        # A trusted crate outside the trusted crates of support/: it may state its assumptions' premises, and assumes no ghost value.
        self.t.append(crate_path("coral-simulated-driver", "src/device.rs"),
                      "\nfn planted() -> u8 {\n    let _g: Ghost<u8> = Ghost::assume_new();\n    0\n}\n")
        self.only_new("no-assume-new", "`Ghost::assume_new` in non-test code")

    def test_a_value_from_nothing_in_the_sha256_is_refused(self):
        # Trusted by its definition alone: its code is checked and not counted, so nothing there may come from nothing.
        files = [crate_path("coral-tcb", f"src/digest/{f}.rs") for f in ("compute", "compute/lanes")]
        for word, rel in self.cases((("Ghost", files[0]), ("Tracked", files[0]), ("Ghost", files[1]))):
            with self.subTest(word, rel=rel):
                self.t.append(rel, f"\nverus! {{\nfn planted() {{\n    let _g: {word}<u8> = {word}::assume_new();\n}}\n}}\n")
                # A token without a tag is refused by rule trust-catalog too.
                said = [e for e in self.new_findings(rules=siblings("no-assume-new")) if rule_of(e) == "no-assume-new" and e.startswith("error[")]
                self.assertEqual(len(said), 1, said)
                self.assertIn(f"`{word}::assume_new` in non-test code", said[0])

    def test_tracked_assume_new_in_a_runtime_crate_is_refused(self):
        # Refused at deny in non-test code of a crate that publishes into coral-runtime or coral-spec, tagged or not, in
        # both spellings: the plain path and the turbofish. So it is in the drivers' shared crate, whose checked files nobody counts.
        def plant(call):
            return ("verus! {\n/// Trust assumption `pinned-code`\nfn planted() {\n"
                    f"    let Tracked(_t): Tracked<u8> = {call}();\n}}\n}}\n")
        for rel, call in self.cases([(STATE, "Tracked::<u8>::assume_new"), (SPEC, "Tracked::<u8>::assume_new"),
                                     (STATE, "Tracked::assume_new"), (SPEC, "Tracked::assume_new"),
                                     (MINT, "Tracked::<u8>::assume_new")]):
            with self.subTest(rel=rel, call=call):
                self.t.append(rel, "\n" + plant(call))
                self.assertTrue(any(rule_of(e) == "no-assume-new" and e.startswith("error[")
                                    for e in self.new_findings(rules=siblings("no-assume-new"))))

    def test_assume_new_through_a_rename_alias_or_macro_is_refused(self):
        # Refused in every spelling that hides the type's name (verus-lint 0.8.52; 0.8.49 matched none of them): a
        # renamed import, a type alias, a chain of both, an exported alias in another file of the workspace, and a
        # macro that builds the path from its argument. A macro's `$t` may stand for either type, so it trips both
        # rules (and the tag rule): the control asks only that the rule under test refuses it.
        ghost = "fn planted() -> u8 {\n    let _g = G::assume_new();\n    0\n}\n"
        tracked = "fn planted() {\n    let Tracked(_t) = T::<u8>::assume_new();\n}\n"
        macro = "macro_rules! planted_mint {\n    ($t:ident) => { $t::assume_new() };\n}\n"
        other = crate_path("coral-kernel-manifest", "src/planted_alias.rs")
        cases = [
            ("no-assume-new", STATE, "\nuse vstd::prelude::Ghost as G;\n" + ghost, None),
            ("no-assume-new", STATE, "\ntype G = Ghost<u8>;\n" + ghost, None),
            ("no-assume-new", STATE, "\nuse vstd::prelude::Ghost as H;\ntype G = H<u8>;\n" + ghost, None),
            ("no-assume-new", STATE, "\nmod planted_alias;\nuse crate::planted_alias::PlantedGhost;\n" + ghost.replace("G::", "PlantedGhost::"),
             "pub type PlantedGhost = vstd::prelude::Ghost<u8>;\n"),
            ("no-assume-new", STATE, "\n" + macro, None),
            ("no-assume-new", SPEC, "\nverus! {\nuse vstd::prelude::Tracked as T;\n" + tracked + "}\n", None),
            ("no-assume-new", SPEC, "\nverus! {\ntype T<A> = Tracked<A>;\n" + tracked + "}\n", None),
            ("no-assume-new", SPEC, "\n" + macro, None),
        ]
        for rule, rel, text, other_text in self.cases(cases):
            with self.subTest(rule=rule, text=text):
                self.t.append(rel, text)
                if other_text:
                    self.t.write(other, other_text)
                self.assertTrue(any(rule_of(e) == rule and e.startswith("error[")
                                    for e in self.new_findings(rules=siblings(rule))), f"{rule} missed {text!r}")

    def test_tracked_assume_new_in_the_tcb_or_test_code_passes_the_runtime_rule(self):
        plant = "fn planted() {\n    let Tracked(_t) = Tracked::<u8>::assume_new();\n}\n"
        for rel, text in self.cases([(crate_path("coral-driver-cuda", "src/lib.rs"), "\nverus! {\n" + plant + "}\n"),
                                     (DRIVER, "\nverus! {\n" + plant + "}\n"),
                                     (STATE, f"\n#[cfg(test)]\nmod planted_t {{\n    use super::*;\n    {plant}}}\n")]):
            with self.subTest(rel):
                self.t.append(rel, text)
                self.assertFalse(any(rule_of(e) == "no-assume-new"
                                     for e in self.new_findings(rules=siblings("no-assume-new"))))

    def test_a_loop_that_need_not_end_is_refused(self):
        """In code and in tests; and one more in a file whose one such function the rule counts."""
        lock, loop = crate_path("coral-collections", "src/try_lock.rs"), "#[verifier::exec_allows_no_decreases_clause]\nfn planted() -> (r: u64)\n    ensures r != r,\n{\n    loop {}\n}\n"
        for rel, text in self.cases([(STATE, f"\nverus! {{\n{loop}}}\n"), (STATE, f"\n#[cfg(test)]\nmod planted_t {{\nverus! {{\n{loop}}}\n}}\n"), (lock, f"\nverus! {{\n{loop}}}\n")]):
            with self.subTest(rel=rel, text=text):
                self.t.append(rel, text)
                self.only_new("ends", rel)

    def test_ghost_assume_new_in_test_code_or_the_tcb_passes(self):
        plant = "fn planted() -> u8 {\n    let _g: Ghost<u8> = Ghost::assume_new();\n    0\n}\n"
        for rel, text in self.cases([(STATE, f"\n#[cfg(test)]\nmod planted_t {{\n    use super::*;\n    {plant}}}\n"),
                                     (crate_path("coral-kernel-manifest", "src/tests.rs"), plant),
                                     (DRIVER, "\n" + plant)]):
            with self.subTest(rel):
                if (self.t.root / rel).exists():
                    self.t.append(rel, text)
                else:
                    self.t.new_module(rel, text)
                self.no_new()

    def test_literal_tautology_in_a_clause(self):
        # Refused at deny: a `|| true` disjunct (the clause says nothing) or a `&& false` conjunct (the clause is
        # unsatisfiable), in a requires, an ensures, a loop invariant and an assert.
        for text, pat in self.cases([
            ("verus! {\nfn planted(x: u8)\n    requires\n        x > 0 || true,\n{\n}\n}\n", "|| true"),
            ("verus! {\nfn planted(x: u8) -> (r: u8)\n    ensures\n        r == x && false,\n{\n    x\n}\n}\n", "&& false"),
            ("verus! {\nfn planted() {\n    let mut i: u8 = 0;\n    while i < 3\n        invariant\n            i <= 3 || true,\n"
             "        decreases 3 - i,\n    {\n        i += 1;\n    }\n}\n}\n", "|| true"),
            ("verus! {\nproof fn planted(x: int) {\n    assert(x == x && false);\n}\n}\n", "&& false"),
        ]):
            with self.subTest(text):
                self.t.append(STATE, "\n" + text)
                self.only_new("no-literal-tautology", pat)
                self.assertTrue(all(e.startswith("error[") for e in self.new_findings()), "no-literal-tautology is deny")

    def test_a_disjunct_of_real_conditions_passes(self):
        # Only the literal is refused: `x > 0 || y` states a condition. (The listed planted controls pass on the whole
        # tree, which every control's baseline run checks.)
        self.t.append(STATE, "\nverus! {\nfn planted(x: u8, y: bool)\n    requires\n        x > 0 || y,\n{\n}\n}\n")
        self.no_new()

    def test_spinoff_prover_needs_a_cost_justification(self):
        plant = "verus! {\n#[verifier::spinoff_prover]\nproof fn planted() {}\n}\n"
        self.t.append(STATE, "\n" + plant)
        self.only_new("spinoff-prover-cap", "forbidden attribute `verifier::spinoff_prover`")

    def test_spinoff_prover_with_its_cost_line_passes(self):
        self.t.append(STATE, "\nverus! {\n// verus-lint: allow(spinoff-prover-cap): rlimit 2.1M -> 640k with the spinoff; the "
                             "split needs the whole frame\n#[verifier::spinoff_prover]\nproof fn planted() {}\n}\n")
        self.no_new()

    def test_a_spinoff_in_core_spec_is_refused_even_with_a_cost_line(self):
        # core/spec's count only drops: the cost line that excuses a spinoff elsewhere (spinoff-prover-cap) does not.
        self.t.append(CORE_LIB,
                      "\nverus! {\n// verus-lint: allow(spinoff-prover-cap): rlimit 2.1M -> 640k with the spinoff; the split "
                      "needs the whole frame\n#[verifier::spinoff_prover]\nproof fn planted() {}\n}\n")
        self.only_new("spinoff-prover-core", "forbidden attribute `verifier::spinoff_prover`")

    def test_spec_variant_tag_passes(self):
        self.t.append(SPEC, "verus! {\npub enum Planted { A { x: int }, B }\n"
                            "pub open spec fn planted(p: Planted) -> int { match p { Planted::A { .. } => 1, Planted::B => 2 } }\n}\n")
        self.no_new()

    def test_an_identity_closure_passes(self):
        self.t.append(SPEC, "verus! {\n// verus-lint: allow(spec-placeholder): the identity is the definition\n"
                            "pub open spec fn planted() -> spec_fn(int) -> int { |x: int| x }\n}\n")
        self.no_new()

    def test_ffi_decoder_catch_all(self):
        # In place: the decoder's catch-all maps unknown codes to a variant.
        self.t.edit(FFI_NODE, "            _ => Err(UnknownNodeKind(code)),", "            _ => Ok(NodeKind::Memcpy),")
        self.only_vla("ffi-fail-closed", "NodeKind::Memcpy")

    def test_a_decoder_of_the_tpus_binding_with_a_catch_all(self):
        self.t.append(crate_path("coral-driver-pjrt", "src/lib.rs"), "enum PlantedCode { Known, Other }\nfn planted(code: i32) -> PlantedCode { match code { 0 => PlantedCode::Known, _ => PlantedCode::Other } }\n")
        self.only_vla("ffi-fail-closed", "PlantedCode::Other")

    def test_ffi_decoder_failing_closed_passes(self):
        self.assertIn("_ => Err(UnknownNodeKind(code)),", (self.t.root / FFI_NODE).read_text())  # class Clean lints it

    def test_nested_vec_outside_the_containers_crate(self):
        self.t.append(STATE, "pub fn planted(rows: Vec<Vec<u64>>) {}\n")
        self.only_new("no-nested-vec", "`Vec<Vec<_>>` in the signature of `planted`")

    def test_nested_vec_behind_mut_ref(self):
        self.t.append(STATE, "pub fn planted(rows: &mut Vec<Vec<i64>>) {}\n")
        self.only_new("no-nested-vec", "`Vec<Vec<_>>`")

    def test_nested_vec_in_a_trait_method_declaration(self):
        self.t.append(STATE, "pub trait Planted { fn planted(&self) -> Vec<Vec<u8>>; }\n")
        self.only_new("no-nested-vec", "`Vec<Vec<_>>`")

    def test_boxed_slice_of_vecs_in_a_struct_field(self):
        self.t.append(STATE, "pub struct Planted { rows: Box<[Vec<u8>]> }\n")
        self.only_new("no-nested-vec", "`[Vec<_>]`")

    def test_array_of_vecs_in_a_struct_field(self):
        self.t.append(STATE, "pub struct Planted { rows: [Vec<u8>; 2] }\n")
        self.only_new("no-nested-vec", "`[Vec<_>; _]`")

    def test_flat_vec_behind_mut_ref_passes(self):
        self.t.append(STATE, "pub fn planted(row: &mut Vec<u8>) {}\n")
        self.no_new()

    def test_nested_vec_inside_the_containers_crate_passes(self):
        self.t.new_module(crate_path("coral-collections", "src/planted.rs"), "pub fn planted(rows: Vec<Vec<u64>>) {}\n")
        self.no_new()

    def test_nested_vec_in_a_cfg_test_module_file_passes(self):
        self.t.append(STATE, "#[cfg(test)]\nmod planted_tests;\n")
        self.t.write(crate_path("coral-kernel-manifest", "src/planted_tests.rs"), "fn planted(rows: Vec<Vec<u64>>) {}\n")
        self.no_new()

    def test_integer_code_digest(self):
        self.t.append(STATE, "pub fn planted(\n    n: usize,\n    code_sha256: u64,\n) {}\n")
        self.only_new("code-digest-not-integer", "`u64`")

    def test_code_digest_newtype_passes(self):
        self.t.append(STATE, "pub fn planted(code_sha256: CodeDigest) {}\n")
        self.no_new()

    def test_engine_opens_a_socket(self):
        self.t.append(ENGINE, "use std::net::TcpStream;\n")
        self.only_vla("engine-no-sockets", "`use std::net::TcpStream`")

    def test_the_shared_server_opens_a_socket(self):
        self.t.append(SERVER, "use std::net::TcpListener;\n")
        self.only_vla("engine-no-sockets", SERVER)

    def test_a_glob_of_std_that_brings_the_sockets_in_is_refused(self):
        self.t.append(SERVER, "use std::*;\nfn planted() { let _ = net::TcpListener::bind(\"0.0.0.0:0\"); }\n")
        self.only_vla("engine-no-sockets", "`use std::*`")

    def test_hardware_test_names_std_net_inline(self):
        self.t.new_crate(PLANTED_HW, "coral-planted-hw",
                         files={"src/lib.rs": "fn planted() { let _ = std::net::TcpListener::bind(\"0.0.0.0:0\"); }\n"})
        self.only_vla("engine-no-sockets", "`std::net` named here")

    def test_public_type_name_in_two_crates(self):
        self.t.append(STATE, "pub struct PlantedName { pub x: u64, pub y: u64 }\n")
        self.t.append(PLUGIN, "pub enum PlantedName { A }\n")
        self.only_new("one-name-one-type", "`pub struct PlantedName` is also defined in")

    def test_type_name_repeated_in_one_crate_or_privately_passes(self):
        self.t.append(STATE, "pub struct PlantedName { pub x: u64, pub y: u64 }\n")
        self.t.new_module(crate_path("coral-kernel-manifest", "src/planted.rs"), "pub type PlantedName2 = u8;\n")
        self.t.append(PLUGIN, "struct PlantedName;\npub(crate) enum PlantedName2 { A }\n")
        self.no_new()

    # Shipped code calls the cfg-on-ghost controls' `planted`, so no rule about unused code speaks of it. A method of an impl of a trait outside the workspace is an entry point.
    SHIPPED_CALLER = ('struct Run;\nimpl Default for Run {\n    fn default() -> Self {\n'
                      '        let _ = planted(1);\n        Run\n    }\n}\n')

    def test_cfg_on_a_proof_block(self):
        # A planted control written so passes vacuously: Verus ignores the cfg, so the proof still runs
        # with the feature on.
        self.t.append(STATE, 'verus! {\nfn planted(x: u64) {\n    #[cfg(not(feature = "mutant"))]\n'
                             '    proof {\n        assert(x == x);\n    }\n}\n}\n')
        self.only_vla("cfg-on-ghost-stmt", "on a `proof { }`: Verus ignores it")

    def test_cfg_on_let_ghost_twins(self):
        # Both twins stay in the normal build, and the mutant one shadows the real one.
        self.t.append(STATE, 'verus! {\nfn planted(x: u64) {\n    #[cfg(not(feature = "mutant"))]\n'
                             '    let ghost g = x;\n    #[cfg(feature = "mutant")]\n    let ghost g = x + 1;\n'
                             '    proof {\n        assert(g == x);\n    }\n}\n' + self.SHIPPED_CALLER + '}\n')
        self.only_vla("cfg-on-ghost-stmt", "on a `let ghost`: Verus ignores it")
        twins = [e for e in self.t.vla() if f"{STATE}:" in e and e not in pristine_all()]
        self.assertEqual(len(twins), 2, "\n".join(twins))  # each twin is refused

    def test_cfg_on_a_lemma_twin_or_an_exec_let_passes(self):
        self.t.append(STATE, 'verus! {\n#[cfg(not(feature = "mutant"))]\nproof fn lemma_planted(x: u64) {\n'
                             '    assert(x == x);\n}\n#[cfg(feature = "mutant")]\nproof fn lemma_planted(x: u64) {}\n'
                             'fn planted(x: u64) -> u64 {\n    proof {\n        lemma_planted(x);\n    }\n'
                             '    #[cfg(not(feature = "mutant"))]\n    let y = x;\n'
                             '    #[cfg(feature = "mutant")]\n    let y = 0;\n    y\n}\n' + self.SHIPPED_CALLER + '}\n')
        self.clean_vla()

    def test_module_level_broadcast_use_in_core(self):
        # Every function of the module would carry the group's lemmas, read or not.
        self.t.append(STATE, 'verus! {\nbroadcast use vstd::set::group_set_lemmas;\n}\n')
        self.only_vla("no-module-broadcast-use", "module-level `broadcast use vstd::set::group_set_lemmas`")

    def test_module_level_broadcast_use_in_std(self):
        # The rule covers the plugins (std) as well as Core.
        for rel in self.cases((ENGINE, PLUGIN)):
            with self.subTest(rel=rel):
                self.t.append(rel, '\nverus! {\nbroadcast use vstd::set::group_set_lemmas;\n}\n')
                self.only_vla("no-module-broadcast-use", "module-level `broadcast use vstd::set::group_set_lemmas`")

    def test_broadcast_use_inside_a_proof_passes(self):
        self.t.append(STATE, 'verus! {\nproof fn lemma_planted(s: Set<int>) {\n'
                             '    broadcast use vstd::set::group_set_lemmas;\n}\n}\n')
        self.clean_vla()

    def test_reserved_planted_name(self):
        # A real crate that takes a name the controls plant (`Planted*`) is refused by the plain lint run, so it
        # cannot land and turn the next lint-touching PR red. The tree copy drops the reservation (unreserve); put
        # the real rule file back: the unchanged tree passes it, and a unique `pub struct PlantedCollision` does not.
        self.t.write(ONE_NAME, (WS / ONE_NAME).read_text())
        self.clean_vla(rule="one-name-one-type")
        self.t.append(STATE, "pub struct PlantedCollision;\n")
        self.only_vla("one-name-one-type", "`pub struct PlantedCollision` matches reserved pattern `Planted*`")

    def test_scalar_newtype_outside_the_vocabulary(self):
        self.t.append(STATE, "pub struct PlantedId(pub u32);\n")
        self.only_new("newtypes-at-home", "public newtype `PlantedId(u32)`")

    def test_scalar_newtype_in_its_core_module_passes(self):
        self.t.append(listed_file("newtypes-at-home", "coral-spec"), "pub struct PlantedId(pub u32);\n")
        self.t.new_crate(crate_path("coral-plan-ir"), "coral-plan-ir",
                         files={"src/lib.rs": "pub mod ids;\n", "src/ids.rs": "pub struct PlantedIx(pub usize);\n"})
        self.t.new_crate(crate_path("coral-runtime-session-tables"), "coral-runtime-session-tables",
                         files={"src/lib.rs": "pub mod ids;\n", "src/ids.rs": "pub struct PlantedNo(pub u32);\n"})
        self.assertEqual(self.new_findings(rules=("newtypes-at-home",)), [])
        self.t.write(crate_path("coral-spec", "src/graph/part.rs"), "pub struct PlantedId(pub u32);\n")
        self.only_new("newtypes-at-home", crate_path("coral-spec", "src/graph/part.rs"))

    def test_scalar_newtype_beside_the_engine_ids_is_refused(self):
        self.t.new_crate(crate_path("coral-runtime-session-tables"), "coral-runtime-session-tables",
                         files={"src/lib.rs": "pub mod other;\n", "src/other.rs": "pub struct PlantedNo(pub u32);\n"})
        self.only_new("newtypes-at-home", crate_path("coral-runtime-session-tables", "src/other.rs"))

    def test_scalar_newtype_among_the_names_of_a_session_passes_and_one_file_further_is_refused(self):
        self.t.append(crate_path("coral-runtime-requests", "src/id.rs"), "pub struct PlantedSlot(pub u16);\n")
        self.assertEqual(self.new_findings(rules=("newtypes-at-home",)), [])
        self.t.append(crate_path("coral-runtime-requests", "src/call.rs"), "pub struct PlantedPlace(pub u16);\n")
        self.only_new("newtypes-at-home", crate_path("coral-runtime-requests", "src/call.rs"))

    def test_scalar_newtype_among_the_kernels_is_refused(self):
        for crate in self.cases(("coral-kernel-host", "coral-kernel-h100-rows")):
            with self.subTest(crate):
                self.t.append(crate_path(crate, "src/lib.rs"), "pub struct PlantedId(pub u32);\n")
                self.only_new("newtypes-at-home", crate_path(crate, "src/lib.rs"))

    def test_scalar_newtype_allow_needs_a_reason(self):
        self.t.append(STATE, "// verus-lint: allow(newtypes-at-home)\npub struct PlantedId(pub u32);\n")
        self.only_new("newtypes-at-home", "gives no reason")

    def test_scalar_newtype_in_a_vendor_crate_passes(self):
        self.t.append(FFI_NODE, "pub struct PlantedHandle(pub u64);\n")
        self.no_new()
