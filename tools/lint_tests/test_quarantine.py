"""Lint controls: class Quarantine (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import MEMORY, STATE, Base, crate_path, listed_file, module_of

SPEC = module_of("coral-collections", "spec fn")


CONTRACTS = crate_path("coral-spec", "src/lib.rs")


class Quarantine(Base):
    def test_seq_u8_split_over_lines(self):
        self.t.write(crate_path("coral-kernel-manifest", "src/bytes.rs"), "verus! {\npub open spec fn raw(\n    b: Seq< u8 >,\n) -> bool { true }\n}\n")
        self.only_vla("bytes", crate_path("coral-kernel-manifest", "src/bytes.rs:2"))

    def test_seq_u8_return_type(self):
        self.t.append(SPEC, "verus! { pub closed spec fn enc(x: nat) -> Seq<u8> { seq![x as u8] } }\n")
        self.only_vla("bytes", "spec fn enc")

    def test_seq_u8_allowed_in_byte_boundary_crate(self):
        self.t.append(crate_path("coral-kernel-manifest", "src/lib.rs"), "verus! { pub open spec fn raw(b: Seq<u8>) -> bool { true } }\n")
        self.clean_vla()

    def test_seq_u8_in_a_new_file_of_a_listed_crate(self):
        # The allowlist names files, not crates: a new file in a byte-boundary crate needs its own reviewed entry.
        self.t.write(crate_path("coral-kernel-manifest", "src/planted.rs"), "verus! { pub open spec fn raw(b: Seq<u8>) -> bool { true } }\n")
        self.only_vla("bytes", crate_path("coral-kernel-manifest", "src/planted.rs"))

    def test_seq_u8_in_its_homes(self):
        raw = "verus! { pub open spec fn raw(b: Seq<u8>) -> bool { true } }\n"
        self.t.append(listed_file("bytes", "coral-spec"), raw)
        self.assertEqual(self.new_findings(rules=("bytes",)), [])
        self.t.write(crate_path("coral-spec", "src/planted.rs"), raw)  # the same text one file further is refused
        self.only_vla("bytes", crate_path("coral-spec", "src/planted.rs"))

    def test_seq_u8_by_layer(self):
        # A policy is a home by layer; the same text is refused in every other layer (an engine
        # root holds no spec fn at all: engines-no-proof).
        raw = "verus! { pub open spec fn raw(b: Seq<u8>) -> bool { true } }\n"
        self.t.new_crate("std/policies/planted", "coral-planted-policy", files={"src/lib.rs": raw})
        self.assertEqual(self.new_findings(rules=("bytes",)), [])
        for layer in ("core", "runtime", "std/ops", "std/rewrites", "std/decode", "std/drafters", "std/models", "server/frontends",
                      "std/kernels", "std/backends"):
            with self.subTest(layer):
                self.t.reset()
                self.t.new_crate(f"{layer}/planted", "coral-planted-layer", files={"src/lib.rs": raw})
                self.only_vla("bytes", f"{layer}/planted/src/lib.rs")

    def test_choose_in_a_spec_fn(self):
        self.t.append(MEMORY, "verus! { spec fn w() -> int { choose |x: int| x == 1 } }\n")
        self.only_vla("choose", MEMORY)

    def test_choose_in_an_exec_fn(self):
        self.t.append(MEMORY, "verus! { fn w() { proof { let x = choose |x: int| x == 1; } } }\n")
        self.only_vla("choose", MEMORY)

    def test_choose_in_a_proof_fn_passes(self):
        self.t.append(MEMORY, "verus! { proof fn w() { let x = choose |x: int| x == 1; } }\n")
        self.assertEqual(self.new_findings(rules=("choose",)), [])

    def test_nonlinear_arith_outside_math(self):
        self.t.append(CONTRACTS, "verus! { proof fn p(a: int, b: int) by (nonlinear_arith) {} }\n")
        self.only_vla("nlarith", "nonlinear_arith")

    def test_nonlinear_arith_in_coral_math_passes(self):
        nl = "verus! { proof fn p(a: int, b: int) by (nonlinear_arith) {} }\n"
        self.t.new_crate(crate_path("coral-math"), "coral-math", files={"src/lib.rs": nl})
        self.assertEqual(self.new_findings(rules=("nlarith",)), [])
        self.t.new_crate("core/mathlike", "coral-mathlike", files={"src/lib.rs": nl})
        self.only_vla("nlarith", "core/mathlike/src/lib.rs")

    def test_integer_ring_is_refused(self):
        self.t.write(crate_path("coral-collections", "src/planted_ring.rs"), "verus! { proof fn q(a: int) by (integer_ring) {} }\n")
        self.only_vla("one-solver", "integer_ring")

    def test_comments_and_strings_are_not_code(self):
        self.t.append(STATE, "// Seq<u8>, choose|x| and nonlinear_arith in a comment\n"
                             "pub const S: &str = \"spec fn f(x: Seq<u8>) choose|y| integer_ring unsafe\";\n")
        self.clean_vla()
