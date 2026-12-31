"""Tests for struct_witness.py on small manifests and struct tables written here, and the witness itself with its planted
faults over every manifest below `std/kernels/h100/kernels` and `std/kernels/mi210/kernels`. The model kernel images in
`std/kernels/h100/images` are outside it.

Run: python3 coral/tools/kbuild/test_struct_witness.py
"""
# bar-reads: coral/std/kernels/h100/kernels coral/std/kernels/mi210/kernels
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_witness as w  # noqa: E402

H100, MI210 = (Path(__file__).resolve().parents[2] / "std" / "kernels" / d / "kernels" for d in ("h100", "mi210"))
MANIFEST = """coral-code-object 1
param p b256 128
param x ptr
param n i32
abi 0 256
abi 256 8
abi 264 4
"""
# A nested struct ends at 192 (its last member at 184), then the whole, aligned to 128, ends at 256.
TABLE = """# e: its by-value Params struct, 256 bytes, aligned to 128: ..
field p 0 tmap_unread a.map
field p 128 ptr a.ptr
field p 136 bool a.flag
pad p 137 3
field p 140 i32 a.n
field p 144 i64 a.stride
pad p 152 32
field p 184 ptr b.ptr
pad p 192 64
"""
MAP = ("param t tmap 16\nparam m u32 1\nfamily carry rows in m 0\n"
       "family tmap t u8 dims 2048 rows strides packed box 128 64 swizzle 128b l2 256b read\nabi 0 128\nabi 128 4\n")
# A struct with a tensor map in it, of the one element type the symbol names.
EMBEDDED = MANIFEST + ("symbol _ZN1kIN7cutlass10bfloat16_tELi1EE\n"
                       "family carry rows in p 140\n"
                       "family tmap a.map bf16 dims 256 rows strides packed box 64 64 swizzle 128b l2 128b in p 0 write\n")
WITH_MAP = TABLE.replace("tmap_unread", "tmap")


def codes(manifest=MANIFEST, table=TABLE) -> list:
    return [c for c, _ in w.problems(manifest, table)]


class Fields(unittest.TestCase):
    def test_a_whole_table_has_no_finding(self):
        self.assertEqual(w.problems(MANIFEST, TABLE), [])

    def test_each_fault_of_a_table_is_refused(self):
        for old, new in (("field p 144 i64 a.stride\n", ""), ("pad p 137 3\n", ""), ("field p 140 i32 a.n\n", ""), ("pad p 152 32\n", ""), ("pad p 192 64\n", ""),
                         ("field p 184 ptr b.ptr\n", ""),
                         ("pad p 192 64", "pad p 192 72"), ("pad p 192 64", "pad p 192 56"),  # a wrong count of bytes
                         ("pad p 152 32", "pad p 152 40"), ("pad p 152 32", "pad p 152 24"), ("pad p 192 64", "pad p 184 72"),
                         ("pad p 152 32\n", "pad p 152 0\npad p 152 32\n"),
                         ("field p 140 i32", "field p 142 i32"), ("field p 140 i32", "field p 136 i32"),
                         ("field p 140 i32", "field p 140 i64"), ("field p 0 tmap", "field p 64 tmap"),
                         ("field p 140 i32", "field p 140 i128"),
                         ("field p 136 bool", "field p 136 u8"),  # a byte that is a number: the server refuses it
                         ("pad p 152 32", "padding p 152 32")):
            self.assertIn(old, TABLE)
            self.assertIn("FIELDS", codes(table=TABLE.replace(old, new)), (old, new))

    def test_a_pad_longer_than_the_alignment_is_refused(self):
        text = "# e: its by-value S struct, 32 bytes, aligned to 8: ..\nfield p 0 ptr a\npad p 8 {}\n"
        man = "param p b32 8\nabi 0 32\n"
        self.assertEqual([y for _, y in w.problems(man, text.format(24))],
                         ["p: a pad of 24 bytes at 8, the struct is aligned to 8"])

    def test_size(self):
        self.assertEqual(codes(table=TABLE.replace("256 bytes", "248 bytes")), ["SIZE"])
        self.assertEqual(codes(table=TABLE + "field q 0 ptr q\n"), ["SIZE"])

    def test_every_stated_size(self):
        """Each size of the head is held against a struct parameter of its own, wherever the line ends."""
        why = "the table says {} bytes, no struct parameter left in the object has that size"
        for more, n in ((", 248 bytes", 248), (",\n# 248 bytes", 248), (", 256 bytes", 256), (" (248 bytes)", 248)):
            table = TABLE.replace("256 bytes", "256 bytes" + more)
            self.assertEqual(w.problems(MANIFEST, table), [("SIZE", why.format(n))], more)
        two = "param p b8 8\nparam q b8 8\nabi 0 8\nabi 8 8\n"
        head = "# e: its by-value S parameters, 8 bytes, and 8 bytes\nfield p 0 ptr a\nfield q 0 ptr b\n"
        self.assertEqual(w.problems(two, head), [])
        self.assertEqual(w.problems(two, head.replace("and 8", "and, 4")), [("SIZE", why.format(4))])

    def test_a_struct_that_is_never_read(self):
        """Pads alone are whole words of at most 8 bytes, and they cover every byte."""
        words = [f"pad p {at} 8\n" for at in range(0, 256, 8)]
        self.assertEqual(w.problems(MANIFEST, "".join(words)), [])
        for table, why in ((words[0], "p: bytes 8 to 256 are in no line"), ("".join(words[:3] + words[4:]), "p: bytes 24 to 32 are in no line"),
                           ("pad p 0 256\n", "p: a pad of 256 bytes at 0, the struct is aligned to 8")):
            self.assertEqual(w.problems(MANIFEST, table), [("FIELDS", why)])

    def test_a_struct_without_a_line_is_refused(self):
        why = [("FIELDS", "p: a struct of 256 bytes with no field line and no opaque line")]
        for table in (None, "", "# e: its by-value Params struct, 256 bytes\n"):
            self.assertEqual(w.problems(MANIFEST, table), why, table)
        family = MANIFEST.replace("param ", "family param ").replace("b256 128", "blob 256")
        self.assertEqual(w.problems(family, None), why)

    def test_opaque(self):
        self.assertEqual(w.problems(MANIFEST, "opaque p 256\n"), [])
        self.assertEqual(w.problems(MANIFEST, "opaque p 248\n"), [("SIZE", "p: opaque, 248 bytes, the object's parameter 256")])
        beside = [("FIELDS", "p: an opaque line beside another line of the parameter")]
        for table in ("opaque p 256\nopaque p 256\n", "opaque p 256\nfield p 0 ptr a\n", "opaque p 256\npad p 0 8\n"):
            self.assertEqual(w.problems(MANIFEST, table), beside, table)
        self.assertEqual(codes(table="opaque p 256\nopaque n 4\n"), ["SIZE"])  # n is no struct
        for line in ("opaque p", "opaque p all", "opaque p 256 bytes", "opaque"):
            self.assertEqual(codes(table=line + "\n"), ["FIELDS"], line)

    def test_only_an_entry_without_parameters_may_have_no_abi_line(self):
        self.assertEqual(w.problems("entry e\nvendor-lib l.so\n", None), [])
        self.assertEqual(w.problems(MANIFEST.split("abi")[0], TABLE), [("KIND", "3 parameters, 0 abi lines")])

    def test_kind(self):
        self.assertEqual(codes(MANIFEST.replace("param n i32", "param n i64")), ["KIND"])
        self.assertEqual(codes(MANIFEST.replace("param n i32\n", "")), ["KIND"])
        self.assertEqual(codes(MANIFEST.replace("param n i32", "param n i128")), ["KIND"])


class Maps(unittest.TestCase):
    def test_a_map_of_its_parameter(self):
        self.assertEqual(w.problems(MAP, None), [])

    def test_each_fault_of_a_map_is_refused(self):
        for old, new in (("tmap 16", "tmap 1"), ("box 128 64", "box 128"), ("box 128 64", "box 256 64"),
                         ("box 128 64", "box 120 64"), ("box 128 64", "box 128 0"), ("box 128 64", "box 128 min(64,cols)"),
                         ("t u8", "t i4"), ("128b l2", "512b l2"), ("tmap t u8", "tmap s u8"), ("dims 2048", "dims 64"),
                         ("strides", "stride"), ("256b read", "256b"), ("256b read", "256b reads"), ("256b read", "256b read write")):
            self.assertIn(old, MAP)
            self.assertIn("TMAP", codes(MAP.replace(old, new), None), (old, new))

    def test_the_premise_on_the_edge_is_for_stores_alone(self):
        past = MAP.replace("dims 2048", "dims 64") + "provenance premise t: a store writes nothing past the edge of the tensor\n"
        self.assertEqual(codes(past, None), ["TMAP"])
        self.assertEqual(codes(past.replace("256b read", "256b write"), None), [])

    def test_a_map_inside_a_struct_has_the_element_of_the_symbol(self):
        self.assertEqual(w.problems(EMBEDDED, WITH_MAP), [])
        self.assertEqual(w.problems(EMBEDDED.replace("a.map bf16", "a.map u8"), WITH_MAP),
                         [("TMAP", "a.map: declared bf16, the map's element u8")])
        self.assertEqual(w.problems(EMBEDDED.replace("10bfloat16_t", "13float8_e5m2_t"), WITH_MAP),
                         [("TMAP", "a.map: declared fp8e5m2, the map's element bf16")])
        for symbol, n in (("f", 0), ("10bfloat16_tN7cutlass13float8_e4m3_t", 2)):
            self.assertEqual(w.problems(EMBEDDED.replace("10bfloat16_t", symbol), WITH_MAP),
                             [("TMAP", f"a.map: the symbol names {n} element types, not one")])

    def test_every_map_has_its_line_and_every_line_its_map(self):
        self.assertEqual(w.problems(MANIFEST, WITH_MAP),
                         [("TMAP", "a.map: a tensor map at byte 0 of p without its family tmap line")])
        self.assertEqual(w.problems(EMBEDDED, TABLE), [("TMAP", "a.map: no tensor-map field at byte 0 of p")])
        self.assertEqual(w.problems("param t tmap 16\nabi 0 128\n", None),
                         [("TMAP", "t: a tensor map without its family tmap line")])
        for words in ("", " 1", " 16 range32"):
            self.assertEqual(w.problems(MAP.replace("tmap 16", "tmap" + words), None),
                             [("TMAP", f"t: the parameter's line says{words or ' '}, a map's address is a multiple of 16")], words)

    def test_a_map_in_a_struct_says_its_use_behind_its_place(self):
        for use in ("", " writes", " write 0", " read write"):
            self.assertEqual(w.problems(EMBEDDED.replace("in p 0 write", "in p 0" + use), WITH_MAP),
                             [("TMAP", "a.map: a line this reader does not know")], use)

    def test_one_argument_holds_each_size(self):
        self.assertEqual(w.problems(EMBEDDED.replace("in p 140", "in n 0"), WITH_MAP), [])  # another parameter than the map's
        for text, table, old, new, why in (
                (MAP, None, "family carry rows in m 0\n", "", "rows: a size of a map, and no line says which argument holds it"),
                (MAP, None, "in m 0\n", "in m 0\nfamily carry rows in m 0\n", "rows: 2 carry lines"),
                (MAP, None, "in m 0", "in m 4", "rows: no integer at byte 4 of m"),
                (MAP, None, "in m 0", "in t 0", "rows: no integer at byte 0 of t"),
                (MAP, None, "in m 0", "m 0", "a line this reader does not know: family carry rows m 0"),
                (EMBEDDED, WITH_MAP, "in p 140", "in p 128", "rows: no integer at byte 128 of p"),
                (EMBEDDED, WITH_MAP, "in p 140", "in x 0", "rows: no integer at byte 0 of x")):
            got = w.problems(text.replace(old, new), table)
            self.assertIn(("CARRY", why), got, why)
            self.assertEqual({c for c, _ in got}, {"CARRY"}, why)

    def test_a_name_has_one_line(self):
        line = MAP.splitlines(keepends=True)[3]
        for first in (line, line.replace("2048", "4096"), "family tmap t of a form not known\n"):
            self.assertEqual(w.problems(MAP.replace(line, first + line), None),
                             [("TMAP", "t: more than one family tmap line")], first)

    def test_a_name_is_a_parameters_or_a_fields(self):
        """One line `in p 0` does not state the parameter's own map of that name."""
        both = EMBEDDED + "param a.map tmap 16\nabi 268 128\n"
        self.assertEqual(w.problems(both, WITH_MAP),
                         [("TMAP", "a.map: a parameter's own map and a map inside p have this name")])
        self.assertEqual(w.problems(both.replace("param a.map", "param b.map"), WITH_MAP),
                         [("TMAP", "b.map: a tensor map without its family tmap line")])


class Run(unittest.TestCase):
    def run_main(self, *argv) -> tuple[int, str]:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = w.main([str(x) for x in argv])
        return code, out.getvalue()

    def tree(self, d: str, table: str) -> Path:
        k = Path(d) / "set"
        for sub in ("manifests", "structs"):
            (k / sub).mkdir(parents=True)
        (k / "manifests" / "e.manifest").write_text(MANIFEST)
        (k / "structs" / "e.fields").write_text(table)
        return k

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            k = self.tree(d, TABLE)
            self.assertEqual(self.run_main(k)[0], 0)
            (k / "structs" / "e.fields").write_text(TABLE.replace("pad p 192 64\n", ""))
            code, out = self.run_main(k)
            self.assertEqual(code, 1)
            self.assertIn(f"FAIL {k}/manifests/e.manifest: FIELDS: p: bytes 192 to 256 are in no line", out)
            self.assertEqual(self.run_main(Path(d) / "none")[0], 1)  # nothing read is not a pass

    def test_the_last_line_counts_the_opaque_structs(self):
        with tempfile.TemporaryDirectory() as d:
            k = self.tree(d, "opaque p 256\n")
            code, out = self.run_main(k)
            self.assertEqual((code, out), (0, "struct_witness: 1 entries, 0 fields, 1 opaque structs, 0 tensor maps, "
                                              "0 findings, 0 controls refused, 0 void\n"))
            (k / "structs" / "e.fields").unlink()
            code, out = self.run_main(k)
            self.assertEqual(code, 1)
            self.assertIn(f"FAIL {k}/manifests/e.manifest: FIELDS: p: a struct of 256 bytes with no field line and no opaque line", out)

    def test_a_control_without_its_entry_is_void(self):
        with tempfile.TemporaryDirectory() as d:
            code, out = self.run_main(self.tree(d, TABLE), "--controls")
        self.assertEqual(code, 1)
        self.assertEqual(out.count("VOID "), len(w.PLANTED))

    def test_a_control_on_an_entry_with_a_finding_is_void(self):
        """A planted fault next to a real one proves nothing: the entry was refused before the fault."""
        k = H100 / "sm90-flashmla"
        text = (k / "manifests" / f"{w.MLA}.manifest").read_text()
        table = (k / "structs" / f"{w.MLA}.fields").read_text()
        refused = {n for n, _, e, ok in w.planted({Path(w.MLA): (text, table)}) if ok}
        self.assertEqual(refused, {n for n, _, e, *_ in w.PLANTED if e == w.MLA})
        broken = {n for n, _, e, ok in w.planted({Path(w.MLA): (text, table.replace("params.b\n", "params.b\nfield params 0 i32 again\n", 1))}) if ok}
        self.assertEqual(broken, set())

    def test_every_committed_entry_of_both_devices(self):
        code, out = self.run_main(H100, MI210, "--controls")
        self.assertEqual(code, 0, "\n".join(x for x in out.splitlines() if not x.startswith("CONTROL ")))
        for k in (H100, MI210):  # neither folder is passed over
            self.assertEqual(self.run_main(k)[0], 0, k)

    def test_a_name_on_both_devices_is_no_control(self):
        """A fault is planted in one known file, so an entry that two manifests name is void, not the last one read."""
        k = MI210 / "gfx90a"
        t = (k / "manifests" / f"{w.CAR}.manifest").read_text(), (k / "structs" / f"{w.CAR}.fields").read_text()
        one, two = ({n for n, _, e, ok in w.planted({Path(d) / w.CAR: t for d in ds}) if ok} for ds in ("a", "ab"))
        self.assertEqual((one, two), ({n for n, _, e, *_ in w.PLANTED if e == w.CAR}, set()))

    def test_a_manifest_in_any_folder_is_read(self):
        with tempfile.TemporaryDirectory() as d:
            k = self.tree(d, TABLE)
            deep = k / "own" / "x" / "e.manifest"
            deep.parent.mkdir(parents=True)
            deep.write_text(MANIFEST)  # its table is k/structs/e.fields
            code, out = self.run_main(k)
            self.assertEqual((code, out.split(",")[0]), (0, "struct_witness: 2 entries"))
            deep.rename(deep.with_name("f.manifest"))  # no table
            code, out = self.run_main(k)
            self.assertEqual(code, 1)
            self.assertIn(f"FAIL {deep.with_name('f.manifest')}: FIELDS: p: a struct of 256 bytes", out)

    def test_an_mi210_struct_whose_table_is_taken_away_fails_by_name(self):
        k = MI210 / "gfx90a"
        text, table = (k / "manifests" / f"{w.CAR}.manifest").read_text(), (k / "structs" / f"{w.CAR}.fields").read_text()
        self.assertEqual(w.problems(text, table), [])
        with tempfile.TemporaryDirectory() as d:
            tree = self.tree(d, table)
            (tree / "manifests" / "e.manifest").rename(tree / "manifests" / f"{w.CAR}.manifest")
            (tree / "manifests" / f"{w.CAR}.manifest").write_text(text)
            code, out = self.run_main(tree)
        self.assertEqual(code, 1)
        self.assertIn(f"FAIL {tree}/manifests/{w.CAR}.manifest: FIELDS: sg: a struct of 128 bytes with no field line and no opaque line\n", out)


if __name__ == "__main__":
    unittest.main()
