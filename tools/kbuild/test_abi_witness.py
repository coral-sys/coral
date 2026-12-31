"""Tests for abi_witness.py over a synthetic AMDGPU code object and a synthetic LLVM note dump (no ROCm needed).

Run: python3 coral/tools/kbuild/test_abi_witness.py
"""
import contextlib
import hashlib
import io
import json
import os
import stat
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abi_witness as w  # noqa: E402

SYM = "wv_kernel"
ARGS = [(0, 4), (8, 8), (16, 8), (24, 4)]
HIDDEN = [(32, 4)]
KERNARG = 288
P, V = w.POINTER, w.VALUE
KINDS = [V, P, P, V]
FULL = [(o, s, k) for (o, s), k in zip(ARGS, KINDS)]
NOTE_WORD = {P: "global_buffer", V: "by_value"}
PARAMS = ["param n i32 1", "param x ptr 16", "param y null 1", "param s f32 1"]


def mp(v) -> bytes:
    """The msgpack encoding of `v` (maps, lists, strings, non-negative ints below 2**32)."""
    if isinstance(v, dict):
        return bytes([0xDE]) + struct.pack(">H", len(v)) + b"".join(mp(k) + mp(x) for k, x in v.items())
    if isinstance(v, list):
        return bytes([0xDC]) + struct.pack(">H", len(v)) + b"".join(mp(x) for x in v)
    if isinstance(v, str):
        b = v.encode()
        return bytes([0xD9, len(b)]) + b
    return bytes([0xCE]) + struct.pack(">I", v)


def metadata(args=ARGS) -> dict:
    a = [{".offset": o, ".size": s, ".value_kind": "by_value" if s == 4 else "global_buffer"} for o, s in args]
    a += [{".offset": o, ".size": s, ".value_kind": "hidden_block_count_x"} for o, s in HIDDEN]
    k = {".args": a, ".kernarg_segment_size": KERNARG, ".max_flat_workgroup_size": 1024, ".name": SYM,
         ".symbol": SYM + ".kd"}
    return {"amdhsa.kernels": [k], "amdhsa.version": [1, 2]}


def code_object(kernarg=KERNARG, addr=0x1000, args=ARGS) -> bytes:
    """A 64-bit AMDGPU ELF with one metadata note, a `.rodata` holding `<SYM>.kd` (kernarg_size at byte 8, the section
    at address `addr`) and its symbol table."""
    desc = mp(metadata(args))
    note = struct.pack("<III", 7, len(desc), 32) + b"AMDGPU\0\0" + desc + bytes(-len(desc) % 4)
    kd = bytearray(64)
    kd[8:12] = struct.pack("<I", kernarg)
    strtab = b"\0" + (SYM + ".kd").encode() + b"\0"
    symtab = bytes(24) + struct.pack("<IBBHQQ", 1, 0x11, 0, 2, addr, 64)
    shstr = b"\0.note\0.rodata\0.symtab\0.strtab\0.shstrtab\0"
    bodies = [note, bytes(kd), symtab, strtab, shstr]
    offs, at = [], 64
    for b in bodies:
        at += -at % 8
        offs.append(at)
        at += len(b)
    shoff = at + (-at % 8)
    out = bytearray(shoff)
    for o, b in zip(offs, bodies):
        out[o:o + len(b)] = b
    #       name type flags addr offset size link info align entsize
    hdrs = [(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (1, 7, 0, 0, offs[0], len(note), 0, 0, 4, 0),
            (7, 1, 2, addr, offs[1], 64, 0, 0, 64, 0),
            (15, 2, 0, 0, offs[2], len(symtab), 4, 1, 8, 24),
            (23, 3, 0, 0, offs[3], len(strtab), 0, 0, 1, 0),
            (31, 3, 0, 0, offs[4], len(shstr), 0, 0, 1, 0)]
    for h in hdrs:
        out += struct.pack("<IIQQQQIIQQ", *h)
    ident = b"\x7fELF" + bytes([2, 1, 1, 0x40, 2]) + bytes(7)
    out[0:64] = ident + struct.pack("<HHIQQQIHHHHHH", 3, 224, 1, 0, 0, shoff, 0x30, 64, 0, 0, 64, len(hdrs), 5)
    return bytes(out)


def note_dump(args=FULL, seg=KERNARG, words=NOTE_WORD) -> str:
    """`llvm-readobj --notes` style output: the YAML document, indented as a block inside the dump."""
    lines = ["Notes [", "  NoteSection {", "    Note {", "      Owner: AMDGPU",
             "      Type: NT_AMDGPU_METADATA (AMDGPU Metadata)", "      AMDGPU Metadata: ---",
             "amdhsa.kernels:", "  - .args:"]
    for o, s, k in args:
        lines += [f"      - .name:           a{o}", f"        .offset:         {o}", f"        .size:           {s}",
                  f"        .value_kind:     {words[k]}"]
    for o, s in HIDDEN:
        lines += [f"      - .offset:         {o}", f"        .size:           {s}",
                  "        .value_kind:     hidden_block_count_x"]
    lines += [f"    .kernarg_segment_size: {seg}", "    .max_flat_workgroup_size: 1024", f"    .name:           {SYM}",
              f"    .symbol:         {SYM}.kd", "    .reqd_workgroup_size:", "      - 64", "      - 16", "      - 1",
              "amdhsa.target:   'amdgcn-amd-amdhsa--gfx90a'", "amdhsa.version:", "  - 1", "  - 2", "...",
              "    }", "  }", "]"]
    return "\n".join(lines) + "\n"


def manifest(obj: bytes, args=ARGS, params=PARAMS) -> str:
    return "\n".join(["coral-code-object 1", f"entry {SYM}", f"symbol {SYM}", "target hip:gfx90a:64",
                      f"code-sha256 {hashlib.sha256(obj).hexdigest()}"] + params
                     + [f"abi {o} {s}" for o, s in args]) + "\n"


def flipped(n: int) -> list:
    """The arguments with number `n` read as the other kind."""
    o, s, k = FULL[n]
    return FULL[:n] + [(o, s, V if k == P else P)] + FULL[n + 1:]


class Readings(unittest.TestCase):
    def test_notes_args_reads_explicit_args_and_segment(self):
        self.assertEqual(w.notes_args(note_dump(), SYM), (FULL, KERNARG))

    def test_notes_args_refuses_a_value_kind_it_does_not_know(self):
        with self.assertRaises(w.Refused) as c:
            w.notes_args(note_dump(words={P: "dynamic_shared_pointer", V: "by_value"}), SYM)
        self.assertEqual(c.exception.code, "NOTES")
        self.assertIn("dynamic_shared_pointer", str(c.exception))

    def test_notes_args_refuses_an_absent_kernel(self):
        with self.assertRaises(w.Refused) as c:
            w.notes_args(note_dump(), "other")
        self.assertEqual(c.exception.code, "NOTES")

    def test_kd_reads_kernarg_size_through_the_section_address(self):
        for addr in (0, 0x1000, 0x7F000):
            self.assertEqual(w.kd_kernarg_size(code_object(addr=addr), SYM)[0], KERNARG)

    def test_kd_refuses_a_missing_descriptor(self):
        with self.assertRaises(w.Refused) as c:
            w.kd_kernarg_size(code_object(), "other")
        self.assertEqual(c.exception.code, "KD")

    def test_manifest_abi(self):
        obj = code_object()
        self.assertEqual(w.manifest_abi(manifest(obj)), (SYM, hashlib.sha256(obj).hexdigest(), ARGS))
        self.assertEqual(w.manifest_args(manifest(obj)), (SYM, hashlib.sha256(obj).hexdigest(), FULL))

    def test_every_parameter_word_has_its_kind(self):
        for word, kind in [("ptr 16 range32", P), ("null 1", P), ("i32 1", V), ("i64 1", V), ("f32 1", V),
                           ("b128 16", V)]:
            self.assertEqual(w.manifest_kinds(f"param x {word}\n"), [kind], word)
        for word, kind in [("buf read bf16 contiguous rows", P), ("opt read bf16 contiguous rows", P), ("null", P),
                           ("given32", V), ("i64 rows", V)]:
            self.assertEqual(w.manifest_kinds(f"family param x {word}\n"), [kind], word)

    def test_parameters_that_give_no_kinds_are_refused(self):
        obj = code_object()
        for params, why in [([], "not one of the two"), (PARAMS + ["family param n i32 rows"], "not one of the two"),
                            (PARAMS[:-1], "3 parameters but 4 abi lines"), (PARAMS[:-1] + ["param s tag"], "neither"),
                            (PARAMS[:-1] + ["param s b0 1"], "neither"), (PARAMS[:-1] + ["param s"], "neither")]:
            with self.assertRaises(w.Refused) as c:
                w.manifest_args(manifest(obj, params=params))
            self.assertEqual(c.exception.code, "MANIFEST", params)
            self.assertIn(why, str(c.exception), params)


class Compare(unittest.TestCase):
    def test_agreeing_readings_pass(self):
        w.compare(SYM, FULL, FULL, KERNARG, KERNARG)

    def test_each_disagreement_has_its_reason(self):
        cases = [
            (FULL, FULL[:-1], KERNARG, KERNARG, "NOTE_MISMATCH"),
            (FULL, w.plant_note(FULL), KERNARG, KERNARG, "NOTE_MISMATCH"),
            (FULL, FULL, KERNARG, 24, "KD_KERNARG"),
            (FULL, FULL, KERNARG, KERNARG - 8, "KD_KERNARG"),
            *((FULL, flipped(n), KERNARG, KERNARG, "KIND_MISMATCH") for n in range(len(FULL))),
        ]
        for a, b, seg, kd, code in cases:
            with self.assertRaises(w.Refused) as c:
                w.compare(SYM, a, b, seg, kd)
            self.assertEqual(c.exception.code, code, (b, kd))

    def test_a_planted_kind_changes_that_kind_alone(self):
        self.assertEqual(w.plant_kind(FULL, P), flipped(1))
        self.assertEqual(w.plant_kind(FULL, V), flipped(0))

    def test_planted_kd_lowers_the_descriptor_only(self):
        obj = code_object()
        bad = w.plant_kd(obj, SYM, FULL)
        self.assertEqual(len(bad), len(obj))
        self.assertEqual(w.kd_kernarg_size(bad, SYM)[0], 24)
        self.assertEqual(sum(x != y for x, y in zip(obj, bad)), 2)


class EndToEnd(unittest.TestCase):
    """witness() over files, with a stand-in for llvm-readobj that prints the note dump."""

    def run_witness(self, obj: bytes, dump: str, man: str, controls=True):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "o.co").write_bytes(obj)
            (d / f"{SYM}.manifest").write_text(man)
            (d / "dump.txt").write_text(dump)
            ro = d / "readobj"
            ro.write_text(f"#!/bin/sh\ncat {d / 'dump.txt'}\n")
            ro.chmod(ro.stat().st_mode | stat.S_IXUSR)
            (d / "pairs").write_text(f"{d / (SYM + '.manifest')} {d / 'o.co'}\n")
            lines = w.witness(d / f"{SYM}.manifest", d / "o.co", str(ro), controls)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = w.main(["--pairs", str(d / "pairs"), "--readobj", str(ro)] + (["--controls"] if controls else []))
        self.printed = out.getvalue().splitlines()
        return lines, rc

    def test_a_good_object_passes_and_every_control_is_refused(self):
        obj = code_object()
        lines, rc = self.run_witness(obj, note_dump(), manifest(obj))
        self.assertEqual([x.split()[0] for x in lines], ["PASS"] + ["CONTROL"] * 4, lines)
        for line, code in zip(lines[1:], ["NOTE_MISMATCH", "KIND_MISMATCH", "KIND_MISMATCH", "KD_KERNARG"]):
            self.assertIn(code, line)
        self.assertEqual(rc, 0)
        # The run record's lines, the summary last.
        stem = f"{SYM}"
        self.assertIn(f"witness: control note:{stem} REFUSED", self.printed)
        self.assertIn(f"witness: control kind-pointer:{stem} REFUSED", self.printed)
        self.assertIn(f"witness: control kind-value:{stem} REFUSED", self.printed)
        self.assertIn(f"witness: control kd:{stem} REFUSED", self.printed)
        self.assertIn("witness: result 1/1 objects PASS, 0 manifests with no object, 0 of them served", self.printed)
        self.assertTrue(self.printed[-1].startswith("abi_witness: 1/1 objects PASS"), self.printed[-1])

    def test_the_pass_line_names_each_struct_it_does_not_open(self):
        obj = code_object()
        plain, _ = self.run_witness(obj, note_dump(), manifest(obj), controls=False)
        self.assertEqual(plain, [f"PASS {SYM}: 4 args, kernarg_size {KERNARG}"])
        params = PARAMS[:3] + ["param sg b4 4"]
        lines, rc = self.run_witness(obj, note_dump(), manifest(obj, params=params), controls=False)
        self.assertEqual(lines, [f"{plain[0]}; struct sg read as one value, struct_witness.py opens it"])
        self.assertEqual(rc, 0)

    def test_a_note_that_disagrees_fails(self):
        obj = code_object()
        lines, rc = self.run_witness(obj, note_dump(seg=KERNARG + 8), manifest(obj))
        self.assertTrue(lines[0].startswith("FAIL") and "KD_KERNARG" in lines[0], lines)
        self.assertEqual(rc, 1)

    def test_a_pointer_that_the_object_takes_as_a_value_fails(self):
        obj = code_object()
        lines, rc = self.run_witness(obj, note_dump(flipped(1)), manifest(obj))
        self.assertIn("KIND_MISMATCH", lines[0])
        self.assertIn("argument 1 at offset 8 is a pointer in the manifest, a value in the object", lines[0])
        self.assertEqual((lines[0].split()[0], rc), ("FAIL", 1))

    def test_a_value_that_the_object_takes_as_a_pointer_fails(self):
        obj = code_object()
        lines, rc = self.run_witness(obj, note_dump(flipped(3)), manifest(obj))
        self.assertIn("KIND_MISMATCH", lines[0])
        self.assertIn("argument 3 at offset 24 is a value in the manifest, a pointer in the object", lines[0])
        self.assertEqual((lines[0].split()[0], rc), ("FAIL", 1))

    def test_an_object_without_a_value_has_no_control_for_one(self):
        obj = code_object(args=ARGS[1:3])
        lines, rc = self.run_witness(obj, note_dump(FULL[1:3]), manifest(obj, ARGS[1:3], PARAMS[1:3]))
        self.assertEqual([x.split()[0] for x in lines], ["PASS"] + ["CONTROL"] * 3, lines)
        self.assertNotIn("kind-value", " ".join(lines))
        self.assertEqual(rc, 0)

    def test_another_object_than_the_manifest_names_fails(self):
        obj = code_object()
        lines, rc = self.run_witness(code_object(kernarg=KERNARG + 16), note_dump(), manifest(obj))
        self.assertTrue(lines[0].startswith("FAIL") and "SHA" in lines[0], lines)
        self.assertEqual(rc, 1)

    def test_manifest_lines_the_extractor_does_not_reproduce_fail(self):
        obj = code_object()
        lines, rc = self.run_witness(obj, note_dump(), manifest(obj, ARGS[:-1], PARAMS[:-1]))
        self.assertTrue(lines[0].startswith("FAIL") and "EXTRACT" in lines[0], lines)
        self.assertEqual(rc, 1)

    def test_objects_pair_with_manifests_by_sha(self):
        obj = code_object()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "m").mkdir()
            (d / "o").mkdir()
            (d / "m" / f"{SYM}.manifest").write_text(manifest(obj))
            (d / "m" / "other.manifest").write_text(manifest(b"not here"))
            (d / "m" / "image.manifest").write_text("coral-code-object 1\nentry image\ncode-sha256 00\n")
            (d / "o" / "x.co").write_bytes(obj)
            pairs, missing = w.pairs_by_sha([d / "m"], [d / "o"])
            self.assertEqual([(m.name, o.name) for m, o in pairs], [(f"{SYM}.manifest", "x.co")])
            self.assertEqual(missing, ["other"])

    def test_a_control_that_passes_voids_the_run(self):
        self.assertEqual(w.run_controls("e", [("note", "NOTE_MISMATCH", lambda: None)])[0].split()[0], "VOID")
        wrong = w.run_controls("e", [("kd", "KD_KERNARG", lambda: w.compare(SYM, FULL, FULL[:1], 0, 0))])
        self.assertEqual(wrong[0].split()[0], "VOID", wrong)


class Served(unittest.TestCase):
    """main() over directories: one manifest has its object, `absent` has none, and the served plans' receipt keys say
    which code objects are launched."""

    LIBRARY = ("coral.simt/blaslt", "ab" * 32)

    def run_main(self, launches, more=()):
        obj = code_object()
        self.sha, self.absent = (hashlib.sha256(x).hexdigest() for x in (obj, b"not here"))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub in ("m", "o", "k"):
                (d / sub).mkdir()
            (d / "m" / f"{SYM}.manifest").write_text(manifest(obj))
            (d / "m" / "absent.manifest").write_text(manifest(b"not here"))
            (d / "o" / "x.co").write_bytes(obj)
            (d / "dump.txt").write_text(note_dump())
            ro = d / "readobj"
            ro.write_text(f"#!/bin/sh\ncat {d / 'dump.txt'}\n")
            ro.chmod(ro.stat().st_mode | stat.S_IXUSR)
            for n, key in enumerate(launches or []):
                text = key if isinstance(key, str) else json.dumps(
                    {"launches": [{"how": {"kind": k}, "code": getattr(self, c, c)} for k, c in key]})
                (d / "k" / f"{n}.key").write_text(text)
            served = [] if launches is None else ["--served", str(d / "k")]
            served += [x for name in more for x in ("--served", str(d / name))]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = w.main(["--manifests", str(d / "m"), "--objects", str(d / "o"), "--readobj", str(ro), *served])
        return out.getvalue(), rc

    def test_a_missing_object_that_no_served_plan_names_is_named_and_passes(self):
        out, rc = self.run_main([[("coral.simt/kernel-code", "sha"), self.LIBRARY]])
        self.assertEqual(rc, 0, out)
        self.assertIn("MISSING absent: no object with its code-sha256, not served\n", out)
        self.assertIn("witness: result no object and not served: absent\n", out)
        self.assertIn("1/1 objects PASS, 1 manifests with no object, 0 of them served\n", out)

    def test_a_missing_object_that_a_served_plan_names_fails(self):
        out, rc = self.run_main([[("coral.simt/kernel-code", "sha")], [("coral.simt/kernel-code", "absent")]])
        self.assertEqual(rc, 1, out)
        self.assertIn("MISSING absent: no object with its code-sha256, served\n", out)
        self.assertIn("1/1 objects PASS, 1 manifests with no object, 1 of them served\n", out)
        self.assertNotIn("not served", out)

    def test_without_keys_every_missing_object_fails(self):
        out, rc = self.run_main(None)
        self.assertEqual(rc, 1, out)
        self.assertIn("MISSING absent: no object with its code-sha256, served\n", out)

    def test_served_code_that_no_manifest_names_fails(self):
        out, rc = self.run_main([[("coral.simt/kernel-code", "sha"), ("coral.simt/kernel-code", "cd" * 32)]])
        self.assertEqual(rc, 1, out)
        self.assertIn(f"UNNAMED {'cd' * 32}: ", out)

    def test_a_served_folder_that_shows_nothing_served_fails(self):
        good = [("coral.simt/kernel-code", "sha")]
        for launches, more, why in [
            ([], [], "k is missing or holds no receipt key"),
            ([good], ["nowhere"], "nowhere is missing or holds no receipt key"),
            ([good], ["o"], "o is missing or holds no receipt key"),
            ([[self.LIBRARY]], [], "the keys of k launch no code object"),
            ([good, []], [], "1.key names no launch"),
            ([good, "{"], [], "1.key is no receipt key"),
            ([good, '{"launches": [{"code": "00"}]}'], [], "1.key is no receipt key"),
        ]:
            out, rc = self.run_main(launches, more)
            self.assertEqual(rc, 1, out)
            self.assertIn(f"abi_witness: SERVED: {why}", out)
            self.assertNotIn("PASS", out)

    def test_a_key_that_cannot_be_read_fails(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "0.key").mkdir()
            with self.assertRaises(w.Refused) as c:
                w.served_code([d])
            self.assertEqual(c.exception.code, "SERVED")
            self.assertIn("0.key is no receipt key: IsADirectoryError", str(c.exception))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
