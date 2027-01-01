"""Lint controls: class TpuTables (run by tools/test_lint.py; shared harness in lint_harness.py).

The tables of the TPU's programs are written by std/devices/tpu-vendor/make_wires.py and by nobody else: what it prints from
their own rows is the file, byte for byte. So a hand's edit, a formatter's, or a head that the script writes otherwise is red
here, without the emitter's texts, which are not in the repository. The forms for v6e have three files a model
and the parts of its rows, beside the three of v5e."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import tempfile

from lint_harness import HERE, Base, crate_path

TOOL, WIRES = (crate_path("coral-device-tpu-vendor", f) for f in ("make_wires.py", "src/wires.rs"))
DIGESTS, ROWS = (crate_path("coral-kernel-tpu", f) for f in ("src/launch_digests.rs", "src/programs/rows.rs"))
WIRES_V6E = crate_path("coral-device-tpu-vendor", "src/wires_v6e/llama31.rs")
PART_V6E = crate_path("coral-device-tpu-vendor", "src/wires_v6e/llama31/part_2.rs")
# A program of over 2,000 arrays, which stand two a line.
LONG_V6E = crate_path("coral-device-tpu-vendor", "src/wires_v6e/deepseek4/part_2.rs")
DIGESTS_V6E = crate_path("coral-kernel-tpu", "src/v6e/llama31_digests.rs")
# The folder whole, so that an edit of any model's part asks this suite, and not one of the files above alone.
PARTS_V6E = crate_path("coral-device-tpu-vendor", "src/wires_v6e/")
# An edit of the formatter asks it too.
FORM = "tools/rust_form.py"


class TpuTables(Base):
    def said(self) -> tuple[int, str]:
        p = subprocess.run([sys.executable, "-B", self.t.root / TOOL, "--same"], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_each_table_is_what_the_script_writes(self):
        code, said = self.said()
        self.assertEqual(code, 0, said)
        parts = list((self.t.root / PARTS_V6E).glob("*/part_*.rs"))
        models = list((self.t.root / PARTS_V6E).glob("*.rs"))
        self.assertGreater(len(parts), 1)
        self.assertIn(f"{3 + 3 * len(models) + len(parts)} files, ", said)

    def test_the_formatter_leaves_each_table_as_it_is(self):
        """Script and formatter have to agree, or whoever formats the tree writes a table that the script does not: the one line of a head that was over 100 columns was broken in two so, for the model with the longest name."""
        root = self.t.root
        files = [*(root / PARTS_V6E).rglob("*.rs"), *(root / DIGESTS_V6E).parent.glob("*_digests.rs"), *(root / DIGESTS_V6E).parent.glob("*_rows.rs")]
        self.assertGreater(len(files), 20)

        def formed():
            p = subprocess.run([sys.executable, "-B", HERE.parent / FORM, "--check", *files], capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr

        code, said = formed()
        self.assertEqual(code, 0, said)
        self.t.edit(LONG_V6E, "not edited by\n//! hand.", "not edited by hand.")
        code, said = formed()
        self.assertEqual(code, 1, said)
        self.assertIn(LONG_V6E, said)

    def test_a_part_that_no_list_names_is_refused(self):
        self.t.write(WIRES_V6E.removesuffix(".rs") + "/part_9.rs", "")
        code, said = self.said()
        self.assertEqual(code, 1, said)
        self.assertIn("llama31: no part ", said)

    def test_a_table_that_the_script_does_not_write_is_refused(self):
        for path, old, new, why in self.cases([
                (WIRES, "the emitter's own\n//! words", "the emitter's\n//! own words", "wires.rs: it does not begin or end"),
                (WIRES, ", lies: OnEach", ", lies:  OnEach", "wires.rs: not a row"),
                (WIRES, 'Row { name: "merged_', 'Row { name: "merged_0', "a program without a row"),
                (DIGESTS, "writes it for the plans of", "writes it for plans of", "launch_digests.rs: it does not begin or end"),
                (DIGESTS, '_bf16", "0', '_bf16", "1', f"not as made: {DIGESTS}"),
                (ROWS, '", "merged_', '",  "merged_', "rows.rs: not a row"),
                (ROWS, '\n    ("merged_', '\n    ("merged_0', f"not as made: {ROWS}"),
                (WIRES_V6E, "emitter's own words", "emitter's words", f"not as made: {WIRES_V6E}"),
                (WIRES_V6E, "part_1::PROGRAMS, ", "", f"not as made: {WIRES_V6E}"),
                (PART_V6E, "not edited by hand", "edited by hand", "llama31/part_2.rs: it does not begin or end"),
                (PART_V6E, ", lies: OnEach", ", lies:  OnEach", "llama31/part_2.rs: not a row"),
                (LONG_V6E, "}, Takes { slot:", "},  Takes { slot:", "deepseek4/part_2.rs: not a row"),
                (LONG_V6E, "}, Takes { slot:", "},\n            Takes { slot:", f"not as made: {LONG_V6E}"),
                (DIGESTS_V6E, '_bf16", "', '_bf16",  "', "llama31_digests.rs: not a row")]):
            with self.subTest(path, planted=new):
                self.t.edit(path, old, new)
                code, said = self.said()
                self.assertEqual(code, 1, said)
                self.assertIn(why, said)

    def test_a_folder_of_two_kinds_of_chip_is_refused(self):
        """What the start reads of each compiled file, asked when the pin of the folder is written: one text may be compiled for both kinds, and its digest is the same."""
        spec = importlib.util.spec_from_file_location("make_wires", self.t.root / TOOL)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)

        def made(*meshes):
            """A folder with a manifest for each, which says that its program is for these chips."""
            folder = pathlib.Path(tempfile.mkdtemp(dir=self.t.root))
            (folder / "manifests").mkdir()
            for n, said in enumerate(meshes):
                lines = "".join(f' "mesh": "{m}",\n' for m in said)
                (folder / "manifests" / f"p{n}.manifest").write_text(f"{'0' * 64} {'1' * 64}\n{{\n{lines} \"code_bytes\": 1\n}}\n")
            return folder

        self.assertEqual(tool.one_kind(made(["v5e-8"], ["v5e-8"])), "v5e-8")
        self.assertEqual(tool.one_kind(made(["v6e-8"])), "v6e-8")
        for meshes, why in self.cases([
                ((["v5e-8"], ["v6e-8"]), "for the chips v5e-8 (p0.manifest), v6e-8 (p1.manifest)"),
                ((["v5e-8", "v6e-8"],), "p0.manifest: it says 2 times"),
                ((["v5e-8"], []), "p1.manifest: it says 0 times"),
                ((["v6e-4"],), "for v6e-4, not 8 chips"),
                ((), "of nobody")]):
            with self.subTest(meshes):
                with self.assertRaises(tool.Refused) as refused:
                    tool.one_kind(made(*meshes))
                self.assertIn(why, str(refused.exception))
