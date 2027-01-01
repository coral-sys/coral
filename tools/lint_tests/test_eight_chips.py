"""Lint controls: class EightChips (run by tools/test_lint.py; shared harness in lint_harness.py).

The contracts of the TPU's eight chips that std/kernels/tpu/make_eight.py writes from the part of one chip are what it writes:
a chip's text changed by hand is red here, and so is a shared part of the H100 that changed under them."""

from __future__ import annotations

import contextlib
import importlib.util
import io

from lint_harness import Base, crate_path

TOOL, TABLE, PARTS, CONTRACTS = (crate_path("coral-kernel-tpu", f) for f in (
    "make_eight.py", "src/contracts/ranks/v4_rows.toml", "src/contracts/ranks/parts/v4_rows.rs", "src/contracts/ranks/v4_rows.rs"))
STORES, MAKERS, SEARCH = (crate_path("coral-kernel-tpu", f"src/contracts/ranks/{f}.toml") for f in ("v4_stores", "v4_entries", "v4_search"))
STORE_PARTS, MAKER_PARTS, MAKER_CONTRACTS, SEARCH_PARTS = (crate_path("coral-kernel-tpu", f"src/contracts/ranks/{f}.rs") for f in (
    "parts/v4_stores", "parts/v4_entries", "v4_entries", "parts/v4_search"))
SHARED = crate_path("coral-kernel-contract-parts", "src/hyper.rs")


class EightChips(Base):
    def said(self) -> tuple[int, str]:
        """The script's exit code and words, by its own `main`."""
        spec = importlib.util.spec_from_file_location("make_eight", self.t.root / TOOL)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                return tool.main(["--check", *(str(self.t.root / t) for t in (TABLE, STORES, MAKERS, SEARCH))]), out.getvalue()
            except SystemExit as refused:
                return 1, str(refused)

    def test_the_files_are_what_the_script_writes(self):
        self.assertEqual(self.said(), (0, ""))

    def test_a_text_that_the_script_does_not_write_is_refused(self):
        for path, old, new, why in self.cases([
                (PARTS, "0 * COUNT", "1 * COUNT", "v4_rows.rs is not what"),
                (PARTS, "[logits5, chosen]", "[logits4, chosen]", "v4_rows.rs is not what"),
                (CONTRACTS, "bias6: &flat(io.bias6, ROWS)", "bias6: &flat(io.bias7, ROWS)", "v4_rows.rs is not what"),
                (STORE_PARTS, "raw6[size(f32)", "raw5[size(f32)", "v4_stores.rs is not what"),
                (MAKER_PARTS, "[made, weight3]", "[made, weight2]", "v4_entries.rs is not what"),
                (MAKER_CONTRACTS, "raw4: io.raw4", "raw4: io.raw3", "v4_entries.rs is not what"),
                (MAKERS, 'kept = ["table_2"]', 'kept = ["tables_2"]', "no buffer is called"),
                (MAKERS, 'names = { closed_4 =', 'names = { closed_5 =', "has no buffer"),
                (MAKERS, 'like = "all_entry_rows"', 'like = "all_entry_row"', "no contract with a text of its own"),
                (SEARCH_PARTS, "list4,", "list5,", "v4_search.rs is not what"),
                (SEARCH_PARTS, "RANKS, 6, PLACES", "RANKS, 5, PLACES", "v4_search.rs is not what"),
                (SEARCH, "of_all![list]", "of_all![lists]", "is not one a chip"),
                (STORES, 'pages = "pages" }', 'page = "pages" }', "a name for each of"),
                (SHARED, "[WIDTH, 0, WIDTH, COPIES]", "[WIDTH, 1, WIDTH, COPIES]", "v4_rows.rs is not what"),
                (TABLE, 'handed = { table = "i64" }', 'handed = { tables = "i64" }', "no buffer is called"),
                (TABLE, "chips![part];\n    let sum = over(\"coral/add\", [HIDDEN", "chips![parts];\n    let sum = over(\"coral/add\", [HIDDEN", "is not one a chip"),
        ]):
            with self.subTest(path, planted=new):
                self.t.edit(path, old, new)
                code, said = self.said()
                self.assertEqual(code, 1, said)
                self.assertIn(why, said)
