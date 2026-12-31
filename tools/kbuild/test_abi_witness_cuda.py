"""Tests for abi_witness_cuda.py over a synthetic cuobjdump dump and a synthetic cubin's section headers (no CUDA
toolkit needed). The end-to-end check over real cubins is the witness run itself.

Run: python3 coral/tools/kbuild/test_abi_witness_cuda.py
"""
import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abi_witness_cuda as w  # noqa: E402

SYM = "wv_kernel"
PARAMS = [(0, 8), (8, 8), (16, 4), (20, 4)]


def dump(params=PARAMS, sym=SYM) -> str:
    """A `cuobjdump -elf` excerpt: another entry's info section, then `sym`'s, records in reverse order as cuobjdump
    prints them, with a non-parameter attribute between."""
    rec = []
    for n, (o, s) in enumerate(reversed(params)):
        rec += [f"\t<{n + 2:#x}>", "\tAttribute:\tEIATTR_KPARAM_INFO", "\tFormat:\tEIFMT_SVAL",
                f"\tValue:\tIndex : 0x0\tOrdinal : {len(params) - 1 - n:#x}\tOffset  : {o:#x}\tSize    : {s:#x}",
                "\t\tPointee's logAlignment : 0x0\tSpace : 0x0\tcbank : 0x1f\tParameter Space : CBANK\t"]
    other = [".nv.info.other", "\t<0x1>", "\tAttribute:\tEIATTR_KPARAM_INFO", "\tFormat:\tEIFMT_SVAL",
             "\tValue:\tIndex : 0x0\tOrdinal : 0x0\tOffset  : 0x0\tSize    : 0x40", ""]
    mine = [f".nv.info.{sym}", "\t<0x1>", "\tAttribute:\tEIATTR_CUDA_API_VERSION", "\tFormat:\tEIFMT_SVAL",
            "\tValue:\t0x83 "] + rec + ["\t<0x9>", "\tAttribute:\tEIATTR_MAXREG_COUNT", "\tFormat:\tEIFMT_HVAL",
                                       "\tValue:\t0x40", "", ".nv.constant0." + sym, "0x00000000"]
    return "\n".join(other + mine) + "\n"


def cubin(bank=0x210 + 24, sm=90, abi=8) -> bytes:
    """A 64-bit ELF whose section headers name `.nv.constant0.<SYM>` (PROGBITS, size `bank`), e_flags naming `sm`."""
    shstr = b"\0.shstrtab\0.nv.constant0." + SYM.encode() + b"\0"
    body = shstr + bytes(-len(shstr) % 8)
    shoff = 64 + len(body)
    flags = (sm << 8) if abi >= 8 else sm
    hdr = bytearray(64)
    hdr[:8] = b"\x7fELF\x02\x01\x01\x33"
    hdr[8] = abi
    struct.pack_into("<Q", hdr, 0x28, shoff)
    struct.pack_into("<I", hdr, 0x30, flags)
    struct.pack_into("<HHH", hdr, 0x3A, 64, 3, 1)
    null = bytes(64)
    strsec = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, 64, len(shstr), 0, 0, 1, 0)
    banksec = struct.pack("<IIQQQQIIQQ", 11, 1, 2, 0, 64, bank, 0, 0, 4, 0)
    return bytes(hdr) + body + null + strsec + banksec


class Readers(unittest.TestCase):
    def test_cuobjdump_records_of_the_entry_sorted_by_offset(self):
        self.assertEqual(w.cuobjdump_params(dump(), SYM), PARAMS)

    def test_cuobjdump_refuses_an_absent_entry_or_no_records(self):
        with self.assertRaises(w.Refused):
            w.cuobjdump_params(dump(), "missing")
        with self.assertRaises(w.Refused):
            w.cuobjdump_params(dump(params=[]), SYM)

    def test_bank_bytes_less_the_sm90_base(self):
        self.assertEqual(w.bank_bytes(cubin(), SYM), 24)
        self.assertEqual(w.param_base(cubin(sm=80)), 0x160)
        self.assertEqual(w.param_base(cubin(sm=90, abi=7)), 0x210)  # ABI 7 keeps the SM in the low byte

    def test_a_cubin_without_the_bank_section_is_refused(self):
        with self.assertRaises(w.Refused):
            w.bank_section(cubin(), "missing")


class Compare(unittest.TestCase):
    def test_agreeing_readings_pass(self):
        w.compare(SYM, PARAMS, PARAMS, 24)
        w.compare(SYM, PARAMS, PARAMS, 28)  # 4 bytes of padding

    def test_each_disagreement_has_its_reason(self):
        for b, bank, code in ((w.plant_note(PARAMS), 24, "NOTE_MISMATCH"), (PARAMS, 16, "CBANK_SIZE"),
                              (PARAMS, 32, "CBANK_SIZE")):
            with self.assertRaises(w.Refused) as e:
                w.compare(SYM, PARAMS, b, bank)
            self.assertEqual(e.exception.code, code)

    def test_planted_bank_is_8_bytes_short_and_refused(self):
        planted = w.plant_bank(cubin(), SYM, PARAMS)
        self.assertEqual(w.bank_bytes(planted, SYM), 16)
        self.assertEqual(len(planted), len(cubin()))
        with self.assertRaises(w.Refused) as e:
            w.compare(SYM, PARAMS, PARAMS, w.bank_bytes(planted, SYM))
        self.assertEqual(e.exception.code, "CBANK_SIZE")

    def test_a_control_that_passes_voids_the_run(self):
        lines = w.run_controls("e", [("note", "NOTE_MISMATCH", lambda: w.compare(SYM, PARAMS, PARAMS, 24))])
        self.assertTrue(lines[0].startswith("VOID"), lines)


class Run(unittest.TestCase):
    def test_a_manifest_without_its_cubin_fails_the_run(self):
        """Two manifests, both entries PASS when both cubins are there: exit 0. Without the second cubin: exit 1."""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(w, "witness", lambda m, *_: [f"PASS {m.stem}: ok"]):
            k, objects = Path(d) / "manifests", Path(d) / "objects"
            k.mkdir()
            objects.mkdir()
            for name in ("a", "b"):
                (objects / name).write_text(name)
                sha = w.hashlib.sha256(name.encode()).hexdigest()
                (k / f"{name}.manifest").write_text(f"symbol s\ncode-sha256 {sha}\nabi 0 8\n")
            argv = ["--manifests", str(k), "--objects", str(objects), "--cuobjdump", "none"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(w.main(argv), 0)
            (objects / "b").unlink()
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(w.main(argv), 1)
        self.assertIn("MISSING b: no object", out.getvalue())


if __name__ == "__main__":
    unittest.main()
