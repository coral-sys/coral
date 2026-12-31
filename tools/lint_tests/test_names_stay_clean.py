"""Lint controls (run by tools/test_lint.py; shared harness in lint_harness.py): the rules that keep a finished cleanup of names, fn-ending-unexplained, type-ending-unexplained, tuple-as-data and tuple-in-signature."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

PLAIN = crate_path("coral-frontend-openai", "src/lib.rs")
CHECKED = crate_path("coral-runtime-serving", "src/lib.rs")
FNS, TYPES, DATA, SIGNATURE = "fn-ending-unexplained", "type-ending-unexplained", "tuple-as-data", "tuple-in-signature"


def verus(src: str) -> str:
    return "verus! {\n" + src + "}\n"


class NamesStayClean(Base):
    def free(self, rule: str, path: str, src: str) -> None:
        self.t.append(path, src)
        self.assertEqual(self.new_findings(rules=siblings(rule)), [])

    def test_a_function_with_an_unexplained_ending_is_found(self):
        for name, path, src in self.cases([
                ("planted_places_x", PLAIN, "fn planted_places_x() {}\n"),
                ("planted_canon_x", CHECKED, verus("fn planted_canon_x() {}\n")),
                ("planted_kept_v", CHECKED, verus("spec fn planted_kept_v() -> int { 0 }\n")),
                ("lemma_planted_prefix_b", CHECKED, verus("proof fn lemma_planted_prefix_b() {}\n")),
                ("planted_side_x", CHECKED, verus("trait PlantedSide { fn planted_side_x(&self); }\n"))]):
            with self.subTest(name):
                self.t.append(path, src)
                self.only_new(FNS, name)

    def test_notation_twins_and_names_that_a_trait_gives_pass(self):
        for name, src in self.cases([
                ("notation", "spec fn planted_n_x(x: int) -> int { x }\nspec fn planted_dense_q(q: int) -> int { q }\n"),
                ("axis", "fn planted_x_of() {}\nfn planted_max() {}\nfn planted_top_k() {}\n"),
                ("twin", "fn planted_fits_exec() {}\n"),
                ("number", "fn planted_u32() {}\nfn planted_v4() {}\nproof fn lemma_planted_sum_3() {}\n"),
                ("given", "struct PlantedSide;\nimpl coral_elsewhere::Side for PlantedSide { fn left_x(&self) {} }\n")]):
            with self.subTest(name):
                self.free(FNS, CHECKED, verus(src))

    def test_a_type_a_module_and_a_file_with_such_an_ending_are_found(self):
        for name, src in self.cases([
                ("PlantedRowsX", "struct PlantedRowsX;\n"), ("PlantedLinksV", "enum PlantedLinksV { A }\n"),
                ("planted_kept_x", "mod planted_kept_x {}\n"), ("planted_prefix_a", "mod planted_prefix_a {}\n")]):
            with self.subTest(name):
                self.t.append(CHECKED, verus(src))
                self.only_new(TYPES, name)
        for _ in self.cases(["file"]):
            self.t.new_module(crate_path("coral-runtime-serving", "src/planted_way_c.rs"), "fn planted() {}\n")
            self.only_new(TYPES, "planted_way_c")

    def test_versions_formats_and_verus_types_pass(self):
        for name, src in self.cases([
                ("numbers", "struct PlantedU32;\nstruct PlantedFp8E4m3;\nmod planted_v4 {}\n"),
                ("words", "struct PlantedIx;\nstruct PlantedKV;\nstruct ExPlantedVec;\nstruct PlantedMax;\n")]):
            with self.subTest(name):
                self.free(TYPES, CHECKED, verus(src))

    def test_a_long_tuple_as_data_is_found(self):
        for name, path, src in self.cases([
                ("PlantedCopyUse", PLAIN, "type PlantedCopyUse = (u64, u64, Option<u64>, u64, u64);\n"),
                ("PlantedAt", CHECKED, verus("struct PlantedAt { at: Seq<(int, int, int, int)> }\n")),
                ("PlantedKind", PLAIN, "enum PlantedKind { Copy((bool, (u32, u32, u32, u32))) }\n")]):
            with self.subTest(name):
                self.t.append(path, src)
                self.only_new(DATA, name)

    def test_a_long_tuple_in_a_signature_is_found(self):
        for name, path, src in self.cases([
                ("planted_columns", PLAIN, "fn planted_columns() -> Option<(i64, i64, i64, i64, i64)> { None }\n"),
                ("planted_place", CHECKED, verus("spec fn planted_place(at: (int, int, int, int, int)) -> bool { true }\n"))]):
            with self.subTest(name):
                self.t.append(path, src)
                self.only_new(SIGNATURE, name)

    def test_short_and_mixed_tuples_and_structs_pass(self):
        for name, src in self.cases([
                ("axes", "type PlantedDims = (u32, u32, u32);\nstruct PlantedShape { of: (u64, u64) }\n"),
                ("mixed", "type PlantedStep = (u64, u32, u64, u32, u64);\ntype PlantedPairs = ((u64, u64), (u64, u64));\n"),
                ("a place", "spec fn planted_read(at: (int, int, int, int)) -> bool { true }\n"),
                ("named", "struct PlantedCopy { from: u64, to: u64, rank: u64, input: u64, sub: u64 }\n")]):
            with self.subTest(name):
                self.free(DATA, CHECKED, verus(src))
