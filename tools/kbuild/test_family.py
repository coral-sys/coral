"""Tests for family.py: the manifest a checked entry gets, and one refusal per check (stdlib only; needs `cpp`).

The compiled objects are synthetic: `cubin` and `hsaco` below write the ELF records nvcc and hipcc write (layouts
cross-checked against `cuobjdump -elf` and `llvm-readelf --notes` on real builds of the live kernels).
"""
# bar-reads: coral/std/kernels coral/tools/kbuild/fixtures/family

import ast
import glob
import hashlib
import os
import random
import re
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import family  # noqa: E402

SOURCE = r"""
#include <cuda_bf16.h>
typedef long long i64;
typedef unsigned long long u64;
#define TAG u64 tag_id, u64 tag_decl, u64 tag_launch, u64 tag_parts
#define LATENT 576
#define THREADS 256
constexpr int CHUNK = 16;
#define ENTRY_B(name, NB) \
    extern "C" __global__ void __launch_bounds__(THREADS) name##_b##NB(TAG, const float* x, i64 n) {}
ENTRY_B(k_rows, 2)
extern "C" __global__ void __launch_bounds__(128, 2) k_demo(TAG, const float* x, float* y, i64 n, float eps,
                                                            const int* __restrict__ ids, int m) {}
extern "C" __global__ void k_unbounded(TAG, float* y, i64 n) {}
"""

FAMILY = """\
# a test family
entry k_demo
dims n rows
grid ceil(n/CHUNK) rows 1
block 128
param tag tag
param x buf read f32 contiguous rows*n   # the input
param y buf readwrite f32 contiguous rows*LATENT
param n i64 n
param eps given32
param ids opt read i32 contiguous rows
param m i32 rows
rel Divides 16 n
rel In mod(n,1024) {256,512}
end

entry k_rows_b2
dims n
grid 1 1 1
block 32 4 2
param tag tag
param x buf read f32 contiguous n
param n i64 n
end
"""


# ---- Synthetic compiled objects. ----


def _elf(machine, osabi, abiversion, flags, sections, infos={}):
    """A little-endian ELF64 with `sections` [(name, type, body, link, entsize)] after the null section and
    .shstrtab (index 1); `infos` {name: the section's sh_info}, 0 for the others."""
    names = b"\0.shstrtab\0"
    offs = []
    for n, *_ in sections:
        offs.append(len(names))
        names += n.encode() + b"\0"
    allsec = [(1, 3, names, 0, 0, 0)] + [(o, t, b, l, infos.get(n, 0), e) for o, (n, t, b, l, e) in zip(offs, sections)]
    data = bytearray(64)
    headers = [bytes(64)]
    for name_off, typ, body, link, info, entsize in allsec:
        while len(data) % 8:
            data += b"\0"
        headers.append(struct.pack("<IIQQQQIIQQ", name_off, typ, 0, 0, len(data), len(body), link, info, 8, entsize))
        data += body
    while len(data) % 8:
        data += b"\0"
    shoff = len(data)
    data += b"".join(headers)
    ident = b"\x7fELF" + bytes([2, 1, 1, osabi, abiversion]) + bytes(7)
    data[0:64] = ident + struct.pack("<HHIQQQIHHHHHH", 2, machine, 1, 0, 0, shoff, flags, 64, 56, 0, 64,
                                      len(headers), 1)
    return bytes(data)


def _symtab(syms, first_section):
    """(.strtab body, .symtab body) for [(name, type, st_other, section index)]."""
    strtab, tab = b"\0", bytes(24)
    for name, typ, other, shndx in syms:
        tab += struct.pack("<IBBHQQ", len(strtab), 0x10 | typ, other, shndx + first_section, 0, 0)
        strtab += name.encode() + b"\0"
    return strtab, tab


def sval(attr, body):
    return struct.pack("<BBH", 4, attr, len(body)) + body


def hval(attr, v):
    return struct.pack("<BBH", 3, attr, v)


def offsets(sizes):
    out, end = [], 0
    for s in sizes:
        end = (end + s - 1) // s * s
        out.append(end)
        end += s
    return out, end


def kparams(sizes):
    """The KPARAM_INFO records (last ordinal first, as nvcc writes them), CBANK_PARAM_SIZE and PARAM_CBANK."""
    offs, end = offsets(sizes)
    recs = [sval(0x17, struct.pack("<IHHI", 0, o, offs[o], (sizes[o] << 18) | 0x1F000))
            for o in reversed(range(len(sizes)))]
    return b"".join(recs) + hval(0x19, end) + sval(0x0A, struct.pack("<IHH", 0, 0x210, end))


def kparams_at(recs):
    """KPARAM_INFO records at explicit (offset, size) pairs, the bank ending at the last one's end."""
    end = recs[-1][0] + recs[-1][1]
    out = [sval(0x17, struct.pack("<IHHI", 0, o, off, (size << 18) | 0x1F000))
           for o, (off, size) in reversed(list(enumerate(recs)))]
    return b"".join(out) + hval(0x19, end) + sval(0x0A, struct.pack("<IHH", 0, 0x210, end))


def max_threads(x, y=1, z=1):
    return sval(0x05, struct.pack("<III", x, y, z))


def reqntid(x, y=1, z=1):
    return sval(0x10, struct.pack("<III", x, y, z))


def cubin(kernels, sm=90, abi=8, global_info=b"", entry_flag=0x10, osabi=0x41, shared=None):
    """A cubin: per kernel name its .nv.info.<name> body, a .text.<name> and an entry symbol. CUDA ELF ABI 0x41/8 keeps
    the SM number in e_flags bits 8..15; the older 0x33/7 (Triton's bundled ptxas) in bits 0..7, with the virtual SM in
    bits 16..23. `shared` {name: bytes} adds a kernel's static shared memory, a section after the others."""
    names = list(kernels)
    # Sections after .shstrtab (index 1): .strtab 2, .symtab 3, .nv.info 4, then per kernel .nv.info.<k>, .text.<k>.
    syms = [(k, 2, entry_flag, 4 + 2 * i + 2) for i, k in enumerate(names)]
    strtab, symtab = _symtab(syms, 0)
    secs = [(".strtab", 3, strtab, 0, 0), (".symtab", 2, symtab, 2, 24), (".nv.info", 0x70000000, global_info, 3, 0)]
    for k in names:
        secs += [(f".nv.info.{k}", 0x70000000, sval(0x37, b"\x83\0\0\0") + kernels[k], 3, 0),
                 (f".text.{k}", 1, b"\0" * 16, 0, 0)]
    secs += [(f".nv.shared.{k}", 1, b"\0" * n, 0, 0) for k, n in (shared or {}).items()]
    flags = (sm << 16) | sm if (osabi, abi) == (0x33, 7) else 0x6000004 | (sm << 8)
    return _elf(190, osabi, abi, flags, secs)


def mp(v):
    """msgpack encoding of str, int (non-negative, below 2^16), list, dict, bool (arrays and maps of any length below
    2^16)."""
    if isinstance(v, bool):
        return b"\xc3" if v else b"\xc2"
    if isinstance(v, int):
        return bytes([v]) if v < 128 else b"\xcd" + struct.pack(">H", v)
    if isinstance(v, str):
        b = v.encode()
        return bytes([0xA0 | len(b)]) + b if len(b) < 32 else b"\xd9" + bytes([len(b)]) + b
    if isinstance(v, list):
        head = bytes([0x90 | len(v)]) if len(v) < 16 else b"\xdc" + struct.pack(">H", len(v))
        return head + b"".join(mp(x) for x in v)
    head = bytes([0x80 | len(v)]) if len(v) < 16 else b"\xde" + struct.pack(">H", len(v))
    return head + b"".join(mp(k) + mp(x) for k, x in v.items())


def hip_args(sizes, hidden=True):
    offs, end = offsets(sizes)
    args = [{".offset": o, ".size": s, ".value_kind": "by_value"} for o, s in zip(offs, sizes)]
    if hidden:
        args += [{".offset": (end + 7) // 8 * 8, ".size": 4, ".value_kind": "hidden_block_count_x"}]
    return args


def hsaco(kernels, abi=3, meta_bytes=None, notes=1, kd=True, reqd=None):
    """An hsaco: one NT_AMDGPU_METADATA note listing `kernels` {name: (max_flat, args)} and a <name>.kd per kernel;
    `reqd` {name: value} adds a `.reqd_workgroup_size`."""
    meta = {"amdhsa.version": [1, 2], "amdhsa.kernels": [
        {".name": k, ".symbol": f"{k}.kd", ".max_flat_workgroup_size": mf, ".args": args,
         **({".reqd_workgroup_size": reqd[k]} if reqd and k in reqd else {})}
        for k, (mf, args) in kernels.items()]}
    desc = mp(meta) if meta_bytes is None else meta_bytes
    note = struct.pack("<III", 7, len(desc), 32) + b"AMDGPU\0\0" + desc + b"\0" * (-len(desc) % 4)
    syms = [(f"{k}.kd", 1, 0, 3) for k in kernels if kd]
    strtab, symtab = _symtab(syms, 0)
    secs = [(".strtab", 3, strtab, 0, 0), (".symtab", 2, symtab, 2, 24), (".note", 7, note * notes, 0, 0),
            (".text", 1, b"\0" * 16, 0, 0)]
    return _elf(224, 0x40, abi, 0x53F, secs)


def bundle(entries):
    """An uncompressed clang offload bundle of [(triple, code object)], laid out as hipcc writes it (header, then each
    object at a 4096-aligned offset)."""
    head = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(entries))
    size = len(head) + sum(24 + len(t) for t, _ in entries)
    body, offs = b"", []
    for _, obj in entries:
        off = max(4096, (size + len(body) + 4095) // 4096 * 4096)
        body += b"\0" * (off - size - len(body)) + obj
        offs.append(off)
    for (t, obj), off in zip(entries, offs):
        head += struct.pack("<QQQ", off, len(obj), len(t)) + t.encode()
    return head + body


# Parameter word sizes of SOURCE's kernels: TAG is four u64.
DEMO = [8] * 4 + [8, 8, 8, 4, 8, 4]
ROWS = [8] * 4 + [8, 8]
UNBOUNDED = [8] * 4 + [8, 8]
CUBIN_INFO = {"k_demo": kparams(DEMO) + max_threads(128), "k_rows_b2": kparams(ROWS) + max_threads(256),
              "k_unbounded": kparams(UNBOUNDED)}
BIN = cubin(CUBIN_INFO)
HSACO_KERNELS = {"k_demo": (128, hip_args(DEMO)), "k_rows_b2": (256, hip_args(ROWS)),
                 "k_unbounded": (1024, hip_args(UNBOUNDED))}
UNBOUNDED_ENTRY = ("entry k_unbounded\ndims n\ngrid 1 1 1\nblock 64\nparam tag tag\n"
                   "param y buf write f32 contiguous n\nparam n i64 n\nend\n")


def run(family_text=FAMILY, source=SOURCE, binary=BIN):
    return family.check(family_text, source, binary, "t.family")


def refused(test, family_text=FAMILY, source=SOURCE, want="", binary=BIN):
    with test.assertRaises(family.FamilyError) as cm:
        run(family_text, source, binary)
    test.assertIn(want, str(cm.exception))


class Manifests(unittest.TestCase):
    def test_a_local_header_is_part_of_the_source(self):
        # A kernel defined in a header the source includes (`#include "h.cuh"`, beside it) is the source's: its entry
        # checks and gets its manifest, as rule_pick.cuh's entries do inside rule_pick_bench.cu.
        i = SOURCE.index('extern "C" __global__ void k_unbounded(')
        j = SOURCE.index("}", i) + 1
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "h.cuh"), "w") as f:
                f.write(SOURCE[i:j] + "\n")
            src = SOURCE[:i] + '#include "h.cuh"\n' + SOURCE[j:]
            self.assertNotIn("k_unbounded(", src)
            inlined = family.with_local_includes(src, d)
            self.assertIn("launch_bounds 1024\n", run(FAMILY + UNBOUNDED_ENTRY, source=inlined)["k_unbounded"])
            # Must fail: a quoted include with no file beside the source is refused, not dropped.
            with self.assertRaises(family.FamilyError) as cm:
                family.with_local_includes(src.replace('"h.cuh"', '"missing.cuh"'), d)
            self.assertIn('#include "missing.cuh": no such file beside the source', str(cm.exception))
            # Must fail: a header that includes itself is a cycle.
            with open(os.path.join(d, "h.cuh"), "a") as f:
                f.write('#include "h.cuh"\n')
            with self.assertRaises(family.FamilyError) as cm:
                family.with_local_includes(src, d)
            self.assertIn("an include cycle", str(cm.exception))

    def test_a_nested_include_resolves_beside_its_header(self):
        # A header in another directory that includes a sibling (`../shared/a.cuh` including `b.cuh`) finds the sibling
        # beside itself, as the compiler does, not beside the top source; a header reached twice is inlined twice.
        with tempfile.TemporaryDirectory() as d:
            src_dir, shared = os.path.join(d, "src"), os.path.join(d, "shared")
            os.makedirs(src_dir)
            os.makedirs(shared)
            with open(os.path.join(shared, "a.cuh"), "w") as f:
                f.write('// a\n#include "b.cuh"\n')
            with open(os.path.join(shared, "b.cuh"), "w") as f:
                f.write("// b\n")
            src = '#include "../shared/a.cuh"\n#include "../shared/b.cuh"\n'
            self.assertEqual(family.with_local_includes(src, src_dir), "// a\n// b\n\n\n// b\n\n")
            # Must fail: the sibling is not beside the top source, so resolving there would refuse it.
            with self.assertRaises(family.FamilyError):
                family.with_local_includes('#include "b.cuh"\n', src_dir)

    def test_a_checked_entry_gets_its_manifest(self):
        m = run()
        digest = hashlib.sha256(BIN).hexdigest()
        self.assertEqual(
            m["k_demo"],
            "coral-code-object 1\nentry k_demo\nsymbol k_demo\ntarget cuda:sm_90:32\n"
            f"code-sha256 {digest}\nblock 128x1x1\nshared 0\n"
            "family dims n rows\nfamily grid ceil(n,16) rows 1\nfamily launch_bounds 128\nfamily param tag tag\n"
            "family param x buf read f32 contiguous mul(rows,n)\nfamily param y buf readwrite f32 contiguous mul(rows,576)\n"
            "family param n i64 n\nfamily param eps given32\nfamily param ids opt read i32 contiguous rows\n"
            "family param m i32 rows\nfamily rel Divides 16 n\nfamily rel In mod(n,1024) {256,512}\nfamily end\n"
            + "".join(f"{ln}\n" for ln in family.abi_lines(BIN, "k_demo")),
        )
        self.assertIn("block 32x4x2\nshared 0\n", m["k_rows_b2"])
        self.assertIn("family launch_bounds 256\n", m["k_rows_b2"])
        self.assertIn("target hip:gfx90a:64\n", run(binary=hsaco(HSACO_KERNELS))["k_demo"])

    def test_the_cli_writes_one_manifest_per_entry(self):
        with tempfile.TemporaryDirectory() as d:
            fam, src, binary, out = (os.path.join(d, n) for n in ("t.family", "t.cu", "t.cubin", "out"))
            with open(fam, "w") as f:
                f.write(FAMILY)
            with open(src, "w") as f:
                f.write(SOURCE)
            with open(binary, "wb") as f:
                f.write(BIN)
            self.assertEqual(family.main([fam, src, binary, "--out", out]), 0)
            self.assertEqual(sorted(os.listdir(out)), ["MANIFESTS.rs", "k_demo.manifest", "k_rows_b2.manifest"])
            with open(os.path.join(out, "MANIFESTS.rs")) as f:
                self.assertIn('#[rustfmt::skip]\npub const MANIFESTS: &[&[u8]] = &[\n    include_bytes!("k_demo.manifest"),\n'
                              '    include_bytes!("k_rows_b2.manifest"),\n];\n', f.read())


    def test_a_peer_mapped_buffer_is_a_pointer_kind(self):
        m = run(FAMILY.replace("param x buf read f32 contiguous rows*n", "param x peer read f32 contiguous rows*n"))
        self.assertIn("family param x peer read f32 contiguous mul(rows,n)\n", m["k_demo"])
        refused(self, FAMILY.replace("param n i64 n\nparam eps", "param n peer read i64 contiguous n\nparam eps"),
                want="declared `i64`")

    def test_an_optional_peer_buffer_is_accepted(self):
        m = run(FAMILY.replace("param ids opt read i32 contiguous rows", "param ids peer_opt read i32 contiguous rows"))
        self.assertIn("family param ids peer_opt read i32 contiguous rows\n", m["k_demo"])

def image_manifest(binary=BIN, target="cuda:sm_90:32", prov=None):
    """An image manifest as cuda_rebuild.py writes it: the binary's pin, then its build record."""
    if prov is None:
        prov = ["provenance source t.cu 00", "provenance compiler nvcc 13.1.80 -x cu -cubin -arch=sm_90 -O3",
                "provenance image nvidia/cuda@sha256:1 module-id _00_t_cu"]
    head = ["coral-code-object 1", "entry t", f"target {target}", f"code-sha256 {hashlib.sha256(binary).hexdigest()}"]
    return "\n".join(head + prov + ["kernel k_demo 128 0"]) + "\n"


PROVENANCE = ("provenance source t.cu 00\nprovenance compiler nvcc 13.1.80 -x cu -cubin -arch=sm_90 -O3\n"
              "provenance image nvidia/cuda@sha256:1 module-id _00_t_cu\n")


class ImageProvenance(unittest.TestCase):
    """`--image-manifest`: every entry's manifest ends with the image's provenance lines, verbatim, and only the record
    of these very bytes is copied (the refusals are the negative controls)."""

    def test_every_entry_ends_with_the_images_provenance(self):
        m = family.check(FAMILY, SOURCE, BIN, "t.family", image_manifest=(image_manifest(), "t.manifest"))
        plain = run()
        for name in ("k_demo", "k_rows_b2"):
            self.assertEqual(m[name], plain[name] + PROVENANCE)

    def test_the_cli_takes_the_image_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            fam, src, binary, img, out = (os.path.join(d, n) for n in ("t.family", "t.cu", "t.cubin", "t.manifest", "o"))
            for path, text in ((fam, FAMILY), (src, SOURCE), (img, image_manifest())):
                with open(path, "w") as f:
                    f.write(text)
            with open(binary, "wb") as f:
                f.write(BIN)
            self.assertEqual(family.main([fam, src, binary, "--out", out, "--image-manifest", img]), 0)
            with open(os.path.join(out, "k_demo.manifest")) as f:
                abis = "".join(f"{ln}\n" for ln in family.abi_lines(BIN, "k_demo"))
                self.assertTrue(f.read().endswith("family end\n" + abis + PROVENANCE))

    def test_another_binarys_record_is_refused(self):
        with self.assertRaises(family.FamilyError) as cm:
            family.check(FAMILY, SOURCE, BIN, "t.family", image_manifest=(image_manifest(binary=b"other"), "t.manifest"))
        self.assertIn("is not the binary's", str(cm.exception))
        with self.assertRaises(family.FamilyError) as cm:
            family.check(FAMILY, SOURCE, BIN, "t.family",
                         image_manifest=(image_manifest(target="cuda:sm_80:32"), "t.manifest"))
        self.assertIn("target", str(cm.exception))

    def test_an_image_manifest_without_a_build_record_is_refused(self):
        # No provenance line at all, and provenance without the compiler command: both fail closed.
        for prov in ([], ["provenance source t.cu 00"]):
            with self.assertRaises(family.FamilyError) as cm:
                family.check(FAMILY, SOURCE, BIN, "t.family", image_manifest=(image_manifest(prov=prov), "t.manifest"))
            self.assertIn("no provenance compiler line", str(cm.exception))


class OutDir(unittest.TestCase):
    """`--out` owns exactly what its own MANIFESTS.rs lists, `--copies` keeps fixture copies identical, `--compare`
    writes nothing and fails on any difference (the refusals and the planted stale files are the negative controls)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.fam, self.src, self.bin = (os.path.join(d, n) for n in ("t.family", "t.cu", "t.cubin"))
        self.out, self.copies = os.path.join(d, "out"), os.path.join(d, "copies")
        for path, text in ((self.fam, FAMILY), (self.src, SOURCE)):
            with open(path, "w") as f:
                f.write(text)
        with open(self.bin, "wb") as f:
            f.write(BIN)
        os.makedirs(self.out)
        os.makedirs(self.copies)
        self.want = run()

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, path, text):
        with open(path, "w") as f:
            f.write(text)

    def read(self, path):
        with open(path) as f:
            return f.read()

    def main(self, *extra):
        return family.main([self.fam, self.src, self.bin, "--out", self.out, *extra])

    def test_out_replaces_only_its_previous_output(self):
        # An earlier run's output lists k_demo and an entry the family does not have; another tool's manifest
        # shares the directory.
        self.put(os.path.join(self.out, "MANIFESTS.rs"), family.manifests_rs(["k_demo", "k_gone"]))
        for n in ("k_demo", "k_gone", "other"):
            self.put(os.path.join(self.out, f"{n}.manifest"), "stale\n")
        self.assertEqual(self.main(), 0)
        self.assertEqual(sorted(os.listdir(self.out)),
                         ["MANIFESTS.rs", "k_demo.manifest", "k_rows_b2.manifest", "other.manifest"])
        self.assertEqual(self.read(os.path.join(self.out, "k_demo.manifest")), self.want["k_demo"])
        self.assertEqual(self.read(os.path.join(self.out, "other.manifest")), "stale\n")

    def test_compare_writes_nothing_and_fails_on_any_difference(self):
        self.assertEqual(self.main("--compare"), 1)  # nothing written yet
        self.assertEqual(os.listdir(self.out), [])
        self.assertEqual(self.main(), 0)
        self.assertEqual(self.main("--compare"), 0)
        demo = os.path.join(self.out, "k_demo.manifest")
        self.put(demo, self.want["k_demo"].replace("block 128x1x1", "block 64x1x1"))
        self.assertEqual(self.main("--compare"), 1)
        self.assertIn("block 64x1x1", self.read(demo))
        self.assertEqual(self.main(), 0)
        # A listed entry the family no longer has is a difference too.
        self.put(os.path.join(self.out, "MANIFESTS.rs"), family.manifests_rs(["k_demo", "k_rows_b2", "k_gone"]))
        self.put(os.path.join(self.out, "k_gone.manifest"), "stale\n")
        self.assertEqual(self.main("--compare"), 1)
        self.assertEqual(self.main(), 0)
        self.assertFalse(os.path.exists(os.path.join(self.out, "k_gone.manifest")))

    def test_copies_are_kept_identical(self):
        self.put(os.path.join(self.copies, "k_demo.manifest"), "stale\n")
        self.put(os.path.join(self.copies, "unrelated.manifest"), "kept\n")
        self.assertEqual(self.main("--copies", self.copies), 0)
        self.assertEqual(self.read(os.path.join(self.copies, "k_demo.manifest")), self.want["k_demo"])
        self.assertEqual(self.read(os.path.join(self.copies, "unrelated.manifest")), "kept\n")
        self.assertEqual(self.main("--copies", self.copies, "--compare"), 0)
        self.put(os.path.join(self.copies, "k_demo.manifest"), "stale\n")
        self.assertEqual(self.main("--copies", self.copies, "--compare"), 1)

    def test_a_copy_of_a_gone_entry_is_refused(self):
        self.put(os.path.join(self.out, "MANIFESTS.rs"), family.manifests_rs(["k_demo", "k_gone"]))
        self.put(os.path.join(self.out, "k_gone.manifest"), "stale\n")
        self.put(os.path.join(self.copies, "k_gone.manifest"), "stale\n")
        self.assertEqual(self.main("--copies", self.copies), 1)
        self.assertTrue(os.path.exists(os.path.join(self.out, "k_gone.manifest")))  # nothing written or deleted
        self.assertFalse(os.path.exists(os.path.join(self.out, "k_demo.manifest")))

    def test_a_foreign_manifests_rs_is_refused(self):
        # Hand-edited (or another tool's) include list: refused before anything it lists is deleted.
        rs = family.manifests_rs(["k_gone"]).replace("never edited", "edited")
        self.put(os.path.join(self.out, "MANIFESTS.rs"), rs)
        self.put(os.path.join(self.out, "k_gone.manifest"), "stale\n")
        with self.assertRaises(family.FamilyError) as cm:
            family.listed_entries(rs, "MANIFESTS.rs")
        self.assertIn("not family.py's MANIFESTS.rs form", str(cm.exception))
        self.assertEqual(self.main(), 1)
        self.assertTrue(os.path.exists(os.path.join(self.out, "k_gone.manifest")))
        self.assertEqual(self.read(os.path.join(self.out, "MANIFESTS.rs")), rs)


class Attributes(unittest.TestCase):
    def test_a_register_cap_is_not_the_kernel_name(self):
        # qwen36.cu writes `void __maxnreg__(128) q_gdn(...)`: the cap is skipped, before or after launch bounds.
        src = ('extern "C" __global__ void __maxnreg__(128) k1(int a, float* b) {}\n'
               'extern "C" __global__ void __launch_bounds__(256) __maxnreg__(64) k2(int a) {}\n')
        ks = family.kernels(src)
        self.assertEqual(sorted(ks), ["k1", "k2"])
        self.assertEqual((ks["k1"].bounds, ks["k1"].params), (None, [("int", "a"), ("float*", "b")]))
        self.assertEqual(ks["k2"].bounds, "256")

    def test_another_attribute_still_reads_as_the_name(self):  # negative control: only the two known attributes
        with self.assertRaises(family.FamilyError):
            family.kernels('extern "C" __global__ void __noinline__(1) k(int a) {}\n')


class Refusals(unittest.TestCase):
    def test_the_block_line_is_required_once_and_strict(self):
        refused(self, FAMILY.replace("block 32 4 2\n", ""), want="entry k_rows_b2 has no `block`")
        refused(self, FAMILY.replace("block 32 4 2\n", "block 32 4 2\nblock 256\n"), want="expected one `block X`")
        for bad, want in [("block", "expected one"), ("block 32 4", "expected one"), ("block 1 2 3 4", "expected one"),
                          ("block 0", "not a positive decimal"), ("block 064", "not a positive decimal"),
                          ("block +64", "not a positive decimal"), ("block THREADS", "not a positive decimal"),
                          ("block 32 0 1", "not a positive decimal")]:
            with self.subTest(bad=bad):
                refused(self, FAMILY.replace("block 32 4 2", bad), want=want)

    def test_an_unknown_directive_is_refused(self):
        refused(self, FAMILY.replace("entry k_rows_b2\n", "entry k_rows_b2\nunreachable\n"), want="'unreachable'")

    def test_an_unbound_dim_is_refused(self):
        refused(self, FAMILY.replace("rows*LATENT", "rows*width"), want="width is neither a declared dim")

    def test_a_missing_kernel_is_refused(self):
        refused(self, FAMILY.replace("k_rows_b2", "k_rows_b4"), want="no extern \"C\" __global__ k_rows_b4")

    def test_parameter_order_and_names_are_checked(self):
        swapped = FAMILY.replace("param x buf read f32 contiguous rows*n   # the input\nparam y buf readwrite f32 contiguous rows*LATENT\n",
                                 "param y buf readwrite f32 contiguous rows*LATENT\nparam x buf read f32 contiguous rows*n\n")
        refused(self, swapped, want="the kernel's parameter here is x")
        refused(self, FAMILY.replace("param m i32 rows\n", ""), want="['m'] have no `param`")
        refused(self, FAMILY.replace("param m i32 rows\n", "param m i32 rows\nparam z null\n"), want="no more parameters")

    def test_the_tag_must_be_the_four_tag_words(self):
        src = SOURCE.replace("k_demo(TAG,", "k_demo(u64 tag_id, u64 tag_decl, u64 tag_launch,")
        refused(self, FAMILY, src, want="not TAG")

    def test_kinds_must_match_pointers_and_widths(self):
        refused(self, FAMILY.replace("param n i64 n\nparam eps", "param n buf read i64 contiguous n\nparam eps"),
                want="declared `i64`")
        refused(self, FAMILY.replace("param m i32 rows", "param m i64 rows"), want="another width")

    def test_a_missing_constant_is_refused(self):
        refused(self, FAMILY, SOURCE.replace("#define LATENT 576\n", ""), want="LATENT is neither a declared dim")

    def test_an_alias_must_name_a_readwrite_buffer(self):
        src = SOURCE.replace("const int* __restrict__ ids, int m", "const int* __restrict__ ids, int m, float* r")
        refused(self, FAMILY.replace("param m i32 rows\n", "param m i32 rows\nparam r alias x\n"), src,
                want="not a readwrite buf")

    def test_mod_and_subtraction_are_for_relations_only(self):
        refused(self, FAMILY.replace("grid ceil(n/CHUNK)", "grid mod(n,CHUNK)"), want="mod is for relations only")
        refused(self, FAMILY.replace("contiguous rows*n ", "contiguous rows-n "), want="subtraction is for relations only")

    def test_an_unknown_relation_or_kind_is_refused(self):
        refused(self, FAMILY.replace("rel Divides", "rel Splits"), want="unknown relation")
        refused(self, FAMILY.replace("param eps given32", "param eps f32"), want="unknown kind")

    def test_given32_is_float_only(self):
        src = SOURCE.replace("i64 n, float eps,", "i64 n, int eps,")
        refused(self, FAMILY, src, want="param eps given32: declared `int`, another width")
        src = SOURCE.replace("i64 n, float eps,", "i64 n, unsigned eps,")
        refused(self, FAMILY, src, want="param eps given32: declared `unsigned`, another width")


class BinaryBounds(unittest.TestCase):
    """The bound comes from the compiled object; the source's __launch_bounds__, if any, must agree with it."""

    def test_a_kernel_without_source_bounds_gets_the_binary_bound(self):
        m = run(FAMILY + UNBOUNDED_ENTRY)
        self.assertIn("launch_bounds 1024\n", m["k_unbounded"])  # no EIATTR_MAX_THREADS: the sm_90 maximum
        info = dict(CUBIN_INFO, k_unbounded=kparams(UNBOUNDED) + max_threads(512))
        self.assertIn("launch_bounds 512\n", run(FAMILY + UNBOUNDED_ENTRY, binary=cubin(info))["k_unbounded"])
        m = run(FAMILY + UNBOUNDED_ENTRY, binary=cubin(CUBIN_INFO, sm=121))
        self.assertIn("launch_bounds 1024\n", m["k_unbounded"])

    def test_an_hsaco_bound_is_its_max_flat_workgroup_size(self):
        m = run(FAMILY + UNBOUNDED_ENTRY, binary=hsaco(HSACO_KERNELS))
        self.assertIn("launch_bounds 128\n", m["k_demo"])
        self.assertIn("launch_bounds 1024\n", m["k_unbounded"])
        k = dict(HSACO_KERNELS, k_unbounded=(64, hip_args(UNBOUNDED)))
        self.assertIn("launch_bounds 64\n", run(FAMILY + UNBOUNDED_ENTRY, binary=hsaco(k))["k_unbounded"])

    def test_a_source_bound_that_disagrees_with_the_binary_is_refused(self):
        refused(self, binary=cubin(dict(CUBIN_INFO, k_demo=kparams(DEMO) + max_threads(256))),
                want="__launch_bounds__(128, 2) = 128 in the source, but the binary's bound (EIATTR_MAX_THREADS) "
                     "is 256")
        refused(self, binary=cubin(dict(CUBIN_INFO, k_demo=kparams(DEMO))), want="(sm_90 maximum) is 1024")
        refused(self, binary=hsaco(dict(HSACO_KERNELS, k_rows_b2=(1024, hip_args(ROWS)))),
                want="(.max_flat_workgroup_size) is 1024")


class AbiLines(unittest.TestCase):
    """`abi_lines`: a binary's explicit parameters as manifest `abi <offset> <size>` lines, read from the binary."""

    def test_cubin_kparams_become_abi_lines(self):
        b = cubin({"k": max_threads(128) + kparams([8, 4, 1, 8])})
        self.assertEqual(family.abi_lines(b, "k"), ["abi 0 8", "abi 8 4", "abi 12 1", "abi 16 8"])

    def test_a_by_value_struct_at_its_4_byte_alignment_is_read(self):
        """A 12-byte by-value struct (cutlass::FastDivmod: three 32-bit fields) sits at a 4-byte boundary, not an
        8-byte one (fa3_prepare_varlen's at offset 84)."""
        b = cubin({"k": max_threads(128) + kparams_at([(0, 8), (8, 4), (12, 12), (24, 12), (40, 8)])})
        self.assertEqual(family.abi_lines(b, "k"), ["abi 0 8", "abi 8 4", "abi 12 12", "abi 24 12", "abi 40 8"])

    def test_negative_control_a_misaligned_parameter_is_refused(self):
        # A 12-byte struct off a 4-byte boundary, an 8-byte word off an 8-byte one, a 4-byte word off a 4-byte one.
        for recs in ([(0, 4), (6, 12)], [(0, 4), (4, 8)], [(0, 1), (2, 4)]):
            b = cubin({"k": max_threads(128) + kparams_at(recs)})
            with self.assertRaisesRegex(family.FamilyError, "overlaps or is misaligned"):
                family.abi_lines(b, "k")

    def test_an_hsaco_by_value_struct_at_its_4_byte_alignment_is_read(self):
        args = [{".offset": o, ".size": z, ".value_kind": "by_value"} for o, z in [(0, 4), (4, 12), (16, 8)]]
        self.assertEqual(family.abi_lines(hsaco({"k": (256, args)}), "k"), ["abi 0 4", "abi 4 12", "abi 16 8"])
        # Negative control: the same struct off a 4-byte boundary.
        bad = [{".offset": o, ".size": z, ".value_kind": "by_value"} for o, z in [(0, 2), (2, 12)]]
        with self.assertRaisesRegex(family.FamilyError, "overlaps or is misaligned"):
            family.abi_lines(hsaco({"k": (256, bad)}), "k")

    def test_hsaco_explicit_args_become_abi_lines(self):
        b = hsaco({"k": (256, hip_args([8, 4, 8]))})
        self.assertEqual(family.abi_lines(b, "k"), ["abi 0 8", "abi 8 4", "abi 16 8"])

    def test_a_missing_entry_or_a_non_elf_is_refused(self):
        with self.assertRaises(family.FamilyError):
            family.abi_lines(cubin({"k": max_threads(128) + kparams([8])}), "other")
        with self.assertRaises(family.FamilyError):
            family.abi_lines(b"not an object", "k")


class BinaryParams(unittest.TestCase):
    """The compiled kernel's parameter words must be the declared words, in count and in size."""

    SRC = SOURCE.replace("i64 n) {}\nENTRY_B", "i64 n, int extra) {}\nENTRY_B")
    FAM = FAMILY.replace("param n i64 n\nend\n", "param n i64 n\nparam extra i32 n\nend\n")

    def test_one_extra_declared_word_is_refused(self):
        want = "(k_rows_b2): the binary kernel takes 6 parameter words, the entry declares 7"
        refused(self, self.FAM, self.SRC, want=want)
        refused(self, self.FAM, self.SRC, binary=hsaco(HSACO_KERNELS), want=want)
        # The control's control: the binary built with the extra word passes.
        rebuilt = cubin(dict(CUBIN_INFO, k_rows_b2=kparams(ROWS + [4]) + max_threads(256)))
        self.assertIn("param extra i32 n\n", run(self.FAM, self.SRC, rebuilt)["k_rows_b2"])

    def test_a_word_of_another_size_is_refused(self):
        refused(self, binary=cubin(dict(CUBIN_INFO, k_rows_b2=kparams([8] * 5 + [4]) + max_threads(256))),
                want="parameter word 5 is 4 bytes in the binary, 8 as declared")

    def test_hidden_hsaco_arguments_are_not_words(self):
        k = dict(HSACO_KERNELS, k_rows_b2=(256, hip_args(ROWS, hidden=False)))
        self.assertIn("k_rows_b2", run(binary=hsaco(k)))


def corrupt_info(test, info, want, kernel="k_rows_b2"):
    refused(test, binary=cubin(dict(CUBIN_INFO, **{kernel: info})), want=want)


class ModuleMemory(unittest.TestCase):
    """A kernel that may store to a variable of its own module is refused. The instructions are nvcc's (CUDA 13.1, sm_90)."""

    # LDC.64 R2, c[0x4][RZ]; @P0 ATOMG.E.ADD.STRONG.GPU PT, R3, desc[UR4][R2.64], R9: a kernel that counts in a variable.
    WRITES = [(0x01000000FF027B82, 0x000E620000000A00), (0x00000009020309A8, 0x002EE200081EE1C4)]
    # ULDC.64 UR4, c[0x4][0x0]; IADD3 R4, P0, R0, UR4, RZ; ...; LDG.E.CONSTANT R5: one that reads a table of its module.
    READS = [(0x0100000000047AB9, 0x000FC80000000A00), (0x0000000400047C10, 0x000FCA000FF1E0FF),
             (0x0000000404057981, 0x000EA2000C1E9900)]
    # LDC.64 R12, c[0x4][0x68]; MOV R8; ULDC.64 UR4, c[0x4][0x60]; MOV R4, UR4; STL [R1+0x8], R0; LDC.64 R8, c[0x4][R8];
    # LEPC R20; CALL.ABS.NOINC R8; BPT.TRAP 0x1: an assertion that failed, in vLLM's combining kernel.
    ASSERTS = [(0x01001A00FF0C7B82, 0x000E220000000A00), (0x0000000000087802, 0x000FE20000000F00),
               (0x0100180000047AB9, 0x000FE40000000A00), (0x0000000400047C02, 0x000FE20008000F00),
               (0x0000080001007387, 0x0003E20000100800), (0x0100000008087B82, 0x000EE20000000A00),
               (0x000000001014794E, 0x000FCE0000000000), (0x0000000008007343, 0x00AFEA0003C00000)]
    TRAP = (0x000000040000795C, 0x000FE20000300000)
    # STG.E desc[UR4][R2.64], R7, and BAR.SYNC with bits 54..58 at 4, though it names no constant.
    STORE, SYNC = (0x0000000702007986, 0x000FE2000C10E904), (0x0100000000007B1D, 0x000FE20000000000)
    # ULDC.64 UR4, c[0x0][0x208]: the bank that every kernel has.
    OWN = (0x0000820000047AB9, 0x000FCA0000000A00)

    def taken(self, code, symbol="counted", kernel="k", more=(), table=None):
        """The code of kernel `k`, a function that it may call and a second kernel, with a relocation of k's code by `symbol`.
        `table`: the variables that the module's table of addresses names, of two addresses."""
        text = lambda c: b"".join(struct.pack("<QQ", *w) for w in c)  # noqa: E731
        syms = [("k", 2, 0x10, 5), ("called", 2, 0, 6), ("other", 2, 0x10, 7), ("counted", 1, 0, 8)]
        syms += [("__cudart_i2opi_f", 1, 0, 8), ("__cudart_i2opi_d", 1, 0, 8)]
        strtab, symtab = _symtab(syms, 0)
        by = [n for n, *_ in syms].index(symbol) + 1
        rel = struct.pack("<QQ", 0, by << 32 | 1) if more == "relocated" else b""
        bodies = {"k": code, "called": [], "other": [], **(more if isinstance(more, dict) else {})}
        secs = [(".strtab", 3, strtab, 0, 0), (".symtab", 2, symtab, 2, 24), (".rel.text.k", 9, rel, 3, 16)]
        secs += [(f".text.{n}", 1, text(c), 0, 0) for n, c in bodies.items()] + [(".nv.global.init", 1, b"\0" * 4, 0, 0)]
        infos = {".rel.text.k": 5}
        if table is not None:
            at = [[n for n, *_ in syms].index(n) + 1 for n in table]
            secs += [(".nv.constant4", 1, b"\0" * 16, 0, 0),
                     (".rel.nv.constant4", 9, b"".join(struct.pack("<QQ", 8 * i, s << 32 | 2) for i, s in enumerate(at)), 3, 16)]
            infos[".rel.nv.constant4"] = 9
        data = _elf(190, 0x41, 8, 0x6000004 | 90 << 8, secs, infos)
        family.module_memory(family.Elf(data, "o"), kernel)

    def refused(self, why, *args, **kw):
        with self.assertRaises(family.FamilyError) as cm:
            self.taken(*args, **kw)
        self.assertIn(why, str(cm.exception))

    def test_a_kernel_without_the_address_of_a_variable_is_taken(self):
        self.taken([self.OWN, self.STORE, self.SYNC])

    def test_a_store_to_a_variable_is_refused(self):  # negctl
        self.refused("o: k: the instruction at 0x10 takes the address of a variable", [self.OWN, *self.WRITES])

    def test_an_address_that_is_not_followed_is_refused(self):  # negctl
        self.refused("o: k: the instruction at 0x0 takes the address of a variable", self.READS)

    def test_the_digits_of_cudas_own_sine_are_read_alone(self):  # negctl
        digits = ["__cudart_i2opi_f", "__cudart_i2opi_d"]
        self.taken([self.OWN, *self.READS], table=digits)
        first = "the instruction at 0x10 takes the address of a variable"
        self.refused(first, [self.OWN, *self.READS], table=[digits[0], "counted"])
        self.refused(first, [self.OWN, *self.READS], table=digits[:1])  # the second address has no name
        self.refused(first, [self.OWN, *self.READS], table=[])
        self.refused("its code holds the address of a variable", [self.OWN], symbol=digits[0], more="relocated", table=digits)

    def test_a_failed_assertion_is_taken_only_as_it_goes_to_its_trap(self):  # negctl
        self.taken([self.OWN, *self.ASSERTS, self.TRAP, self.STORE])
        first = "the instruction at 0x0 takes the address of a variable"
        self.refused(first, self.ASSERTS)
        self.refused(first, [*self.ASSERTS[:4], self.STORE, *self.ASSERTS[4:], self.TRAP])
        under_p0 = (self.TRAP[0] & ~0xF000, self.TRAP[1])
        self.refused(first, [*self.ASSERTS, under_p0])
        pause = (self.TRAP[0], self.TRAP[1] & ~0x700000)
        self.refused(first, [*self.ASSERTS, pause])

    def test_a_relocation_of_the_code_by_a_variable_is_refused(self):  # negctl
        self.refused("o: k: its code holds the address of a variable", [self.OWN], more="relocated")
        self.taken([self.OWN], symbol="called", more="relocated")

    def test_a_called_function_is_judged_and_another_kernel_is_not(self):  # negctl
        self.refused("o: k, by called: the instruction at 0x0 takes", [self.OWN], more={"called": self.WRITES})
        self.taken([self.OWN], more={"other": self.WRITES})
        self.refused("o: other: the instruction at 0x0 takes", [self.OWN], kernel="other", more={"other": self.WRITES})

    def test_the_reader_of_a_cubin_asks_it(self):  # negctl
        data = cubin({"k": kparams(ROWS)})
        family.cuda_kernel(family.Elf(data, "o"), "k")
        at = family.Elf(data, "o")
        k = at.names.index(".text.k")
        first = struct.pack("<QQ", *self.READS[0])
        planted = data[:at.sections[k][2]] + first + data[at.sections[k][2] + 16:]
        with self.assertRaises(family.FamilyError) as cm:
            family.cuda_kernel(family.Elf(planted, "o"), "k")
        self.assertIn("takes the address of a variable", str(cm.exception))


class CorruptCubin(unittest.TestCase):
    """A malformed or missing record is refused, never defaulted; only an absent EIATTR_MAX_THREADS has a default."""

    def test_malformed_records_are_refused(self):
        p = kparams(ROWS)
        corrupt_info(self, p + b"\x09\x05\0\0", "unknown record format 9")
        corrupt_info(self, p + b"\x04\x05\x0c\0\0\0", "runs past the section")
        corrupt_info(self, p + b"\x03\x05", "truncated record")
        corrupt_info(self, p + sval(0x05, b"\0" * 8), "EIATTR_MAX_THREADS of 8 bytes, not 12")
        corrupt_info(self, p + sval(0x17, b"\0" * 8), "EIATTR_KPARAM_INFO of 8 bytes")

    def test_bad_attribute_values_are_refused(self):
        p = kparams(ROWS)
        corrupt_info(self, p + max_threads(256) + max_threads(256), "EIATTR_MAX_THREADS x2")
        corrupt_info(self, p + max_threads(128, 2), "is not (N, 1, 1)")
        corrupt_info(self, p + max_threads(2048), "is not (N, 1, 1)")
        corrupt_info(self, p + max_threads(0), "is not (N, 1, 1)")
        corrupt_info(self, p + reqntid(32, 4, 2) + reqntid(32, 4, 2), "EIATTR_REQNTID x2")
        corrupt_info(self, p + sval(0x10, b"\0" * 8), "EIATTR_REQNTID of 8 bytes, not 12")
        corrupt_info(self, p + reqntid(0, 4, 2), "EIATTR_REQNTID (0, 4, 2) has a zero extent")

    def test_parameter_records_must_tile_the_bank(self):
        recs = kparams(ROWS)
        corrupt_info(self, recs.replace(hval(0x19, 48), b""), "EIATTR_CBANK_PARAM_SIZE x0")
        corrupt_info(self, recs.replace(hval(0x19, 48), hval(0x19, 56)), "parameters end at 48, but the parameter "
                     "bank is 56/48")
        first = sval(0x17, struct.pack("<IHHI", 0, 5, 40, (8 << 18) | 0x1F000))
        # A dropped record.
        corrupt_info(self, recs.replace(first, b""), "parameters end at 40, but the parameter bank is 48/48")
        gap = recs.replace(first, sval(0x17, struct.pack("<IHHI", 0, 6, 40, (8 << 18) | 0x1F000)))
        corrupt_info(self, gap, "ordinals [0, 1, 2, 3, 4, 6]")
        overlap = recs.replace(first, sval(0x17, struct.pack("<IHHI", 0, 5, 36, (8 << 18) | 0x1F000)))
        corrupt_info(self, overlap, "overlaps or is misaligned")

    def test_a_missing_section_or_symbol_is_refused(self):
        b = BIN.replace(b".nv.info.k_rows_b2\0", b".nv.info.k_rows_bX\0")
        refused(self, binary=b, want="0 .nv.info.k_rows_b2 sections")
        refused(self, binary=cubin(CUBIN_INFO, entry_flag=0), want="no kernel entry symbol")
        refused(self, binary=cubin({"k_demo": CUBIN_INFO["k_demo"]}), want="k_rows_b2: no kernel entry symbol")

    def test_per_kernel_attributes_in_the_module_info_are_refused(self):
        refused(self, binary=cubin(CUBIN_INFO, global_info=max_threads(64)),
                want=".nv.info carries a per-kernel attribute")

    def test_the_object_itself_must_be_known(self):
        refused(self, binary=cubin(CUBIN_INFO, sm=70), want="sm_70 has no known threads-per-block maximum")
        refused(self, binary=cubin(CUBIN_INFO, abi=7), want="CUDA ELF ABI 0x41/7")
        # Negative controls: an unknown ABI byte, and each known ABI byte with the other's version, are refused.
        refused(self, binary=cubin(CUBIN_INFO, osabi=0x99, abi=7), want="CUDA ELF ABI 0x99/7")
        refused(self, binary=cubin(CUBIN_INFO, osabi=0x33, abi=8), want="CUDA ELF ABI 0x33/8")

    def test_the_older_cuda_elf_abi_triton_emits_is_read(self):
        """Triton's bundled ptxas writes CUDA ELF ABI 0x33/7, with the SM number in e_flags bits 0..7: the same kernel
        reads the same bound and parameter words, and the code object's target is its SM."""
        old = cubin(CUBIN_INFO, osabi=0x33, abi=7)
        self.assertEqual(family.code_of(old).target, "cuda:sm_90:32")
        new_k = family.binary_kernels(cubin(CUBIN_INFO), list(CUBIN_INFO))
        old_k = family.binary_kernels(old, list(CUBIN_INFO))
        for name in CUBIN_INFO:
            self.assertNotIsInstance(old_k[name], family.FamilyError, name)
            self.assertEqual((old_k[name].bound, old_k[name].param_sizes), (new_k[name].bound, new_k[name].param_sizes))
        refused(self, binary=b"\x7fELF" + bytes(60), want="not a little-endian ELF64")
        refused(self, binary=b"not an elf", want="not an ELF file")
        refused(self, binary=BIN[:200], want="truncated")
        refused(self, binary=BIN[:18] + struct.pack("<H", 62) + BIN[20:], want="e_machine 62")


class CorruptHsaco(unittest.TestCase):
    def test_a_missing_or_malformed_metadata_is_refused(self):
        refused(self, binary=hsaco(HSACO_KERNELS, notes=0), want="0 AMDGPU metadata notes")
        refused(self, binary=hsaco(HSACO_KERNELS, notes=2), want="2 AMDGPU metadata notes")
        good = mp({"amdhsa.version": [1, 2], "amdhsa.kernels": []})
        refused(self, binary=hsaco(HSACO_KERNELS, meta_bytes=good + b"\xc0"), want="1 bytes after the metadata")
        refused(self, binary=hsaco(HSACO_KERNELS, meta_bytes=good[:-1]), want="metadata truncated")
        refused(self, binary=hsaco(HSACO_KERNELS, meta_bytes=b"\xca\0\0\0\0"), want="metadata byte 0xca")
        refused(self, binary=hsaco(HSACO_KERNELS, meta_bytes=mp({"amdhsa.version": [1, 2]})), want="no amdhsa.kernels")
        refused(self, binary=hsaco(HSACO_KERNELS, abi=1), want="AMDGPU ELF ABI 0x40/1")

    def test_a_missing_or_bad_bound_is_refused(self):
        for mf in (None, 0, 2048, "256"):
            with self.subTest(max_flat=mf):
                k = dict(HSACO_KERNELS, k_rows_b2=(mf, hip_args(ROWS)))
                if mf is None:
                    meta = {"amdhsa.version": [1, 2], "amdhsa.kernels": [
                        {".name": n, ".symbol": f"{n}.kd", ".args": a} if n == "k_rows_b2" else
                        {".name": n, ".symbol": f"{n}.kd", ".max_flat_workgroup_size": f, ".args": a}
                        for n, (f, a) in HSACO_KERNELS.items()]}
                    b = hsaco(HSACO_KERNELS, meta_bytes=mp(meta))
                else:
                    b = hsaco(k)
                refused(self, binary=b, want="(k_rows_b2): <binary>: k_rows_b2: .max_flat_workgroup_size")

    def test_bad_arguments_and_symbols_are_refused(self):
        args = hip_args(ROWS)
        def rows(a):
            return hsaco(dict(HSACO_KERNELS, k_rows_b2=(256, a)))

        refused(self, binary=rows(args[-1:] + args[:-1]), want="overlaps or is misaligned")
        late = args + [{".offset": 64, ".size": 8, ".value_kind": "by_value"}]
        refused(self, binary=rows(late), want="explicit .args[7] after a hidden argument")
        refused(self, binary=rows([{".offset": 0, ".size": 8}]), want="lacks an integer")
        refused(self, binary=hsaco(HSACO_KERNELS, kd=False), want="no kernel descriptor symbol k_demo.kd")
        refused(self, binary=hsaco({"k_demo": HSACO_KERNELS["k_demo"]}), want="k_rows_b2: 0 metadata kernels")


class Blocks(unittest.TestCase):
    """The declared block fits the binary's bound and equals any exact block the binary requires."""

    def test_a_block_above_the_bound_is_refused(self):
        refused(self, FAMILY.replace("block 128\n", "block 129\n"),
                want="(k_demo): block 129 1 1 is 129 threads, above the binary's bound (EIATTR_MAX_THREADS) 128")
        refused(self, FAMILY.replace("block 32 4 2", "block 32 4 4"), want="block 32 4 4 is 512 threads, above")
        refused(self, FAMILY + UNBOUNDED_ENTRY.replace("block 64", "block 1025"),
                want="above the binary's bound (sm_90 maximum) 1024")
        refused(self, FAMILY.replace("block 128\n", "block 256\n"), binary=hsaco(HSACO_KERNELS),
                want="above the binary's bound (.max_flat_workgroup_size) 128")
        # The control's control: the bound itself is admitted.
        m = run(FAMILY + UNBOUNDED_ENTRY.replace("block 64", "block 1024"))
        self.assertIn("block 1024x1x1\n", m["k_unbounded"])

    def test_a_required_block_must_be_the_declared_one(self):
        info = dict(CUBIN_INFO, k_rows_b2=kparams(ROWS) + max_threads(256) + reqntid(32, 4, 2))
        self.assertIn("block 32x4x2\n", run(binary=cubin(info))["k_rows_b2"])
        info = dict(CUBIN_INFO, k_rows_b2=kparams(ROWS) + max_threads(256) + reqntid(256))
        refused(self, binary=cubin(info), want="block 32 4 2, but the binary requires exactly 256 1 1 (EIATTR_REQNTID)")
        info = dict(CUBIN_INFO, k_unbounded=kparams(UNBOUNDED) + reqntid(64))
        m = run(FAMILY + UNBOUNDED_ENTRY, binary=cubin(info))
        self.assertIn("block 64x1x1\n", m["k_unbounded"])
        self.assertIn("family launch_bounds 1024\n", m["k_unbounded"])
        self.assertIn("k_rows_b2", run(binary=hsaco(HSACO_KERNELS, reqd={"k_rows_b2": [32, 4, 2]})))
        refused(self, binary=hsaco(HSACO_KERNELS, reqd={"k_rows_b2": [64, 2, 2]}),
                want="the binary requires exactly 64 2 2 (.reqd_workgroup_size)")
        refused(self, binary=hsaco(HSACO_KERNELS, reqd={"k_rows_b2": [64, 2]}), want="is not three positive integers")


class AliasOpt(unittest.TestCase):
    """`alias_opt TARGET`: null or TARGET itself; TARGET an earlier readwrite buf or opt."""

    SRC = SOURCE.replace("const int* __restrict__ ids, int m", "const int* __restrict__ ids, int m, float* r")

    def fam(self, line):
        return FAMILY.replace("param m i32 rows\n", f"param m i32 rows\n{line}\n")

    def binary(self):
        return cubin(dict(CUBIN_INFO, k_demo=kparams(DEMO + [8]) + max_threads(128)))

    def test_an_optional_alias_of_an_earlier_readwrite_buffer_is_its_own_kind(self):
        m = run(self.fam("param r alias_opt y"), self.SRC, self.binary())
        self.assertIn("family param m i32 rows\nfamily param r alias_opt y\nfamily rel", m["k_demo"])
        src = self.SRC.replace("const int* __restrict__ ids", "int* __restrict__ ids")
        fam = self.fam("param r alias_opt ids").replace("param ids opt read", "param ids opt readwrite")
        self.assertIn("family param r alias_opt ids\n", run(fam, src, self.binary())["k_demo"])

    def test_an_unknown_or_later_target_is_refused(self):
        refused(self, self.fam("param r alias_opt zz"), self.SRC, binary=self.binary(),
                want="param r alias_opt zz: not an earlier parameter")
        src = self.SRC.replace("float* y, i64 n", "float* r, float* y, i64 n").replace(", int m, float* r", ", int m")
        fam = FAMILY.replace("param y buf", "param r alias_opt y\nparam y buf")
        refused(self, fam, src, binary=self.binary(), want="param r alias_opt y: not an earlier parameter")

    def test_a_non_buffer_or_read_only_target_is_refused(self):
        refused(self, self.fam("param r alias_opt n"), self.SRC, binary=self.binary(),
                want="param r alias_opt n: a i64, not a buf or opt")
        refused(self, self.fam("param r alias_opt eps"), self.SRC, binary=self.binary(), want="a given32, not a buf")
        refused(self, self.fam("param r alias_opt x"), self.SRC, binary=self.binary(),
                want="param r alias_opt x: not a readwrite buf")
        refused(self, self.fam("param r alias_opt"), self.SRC, binary=self.binary(), want="expected 1 more fields")
        refused(self, self.fam("param r alias_opt y"), SOURCE.replace("const int* __restrict__ ids, int m",
                "const int* __restrict__ ids, int m, int r"), binary=self.binary(), want="declared `int`")


class Derive(unittest.TestCase):
    """`derive DIM page_stride WORD`: DIM a declared dim, derived once; WORD a paged_kv buf; after the rels."""

    PAGED = FAMILY.replace("param x buf read f32 contiguous rows*n", "param x buf read f32 paged_kv rows*n")

    def fam(self, line):
        return self.PAGED.replace("rel In mod(n,1024) {256,512}\n", f"rel In mod(n,1024) {{256,512}}\n{line}\n")

    def test_a_derived_dim_is_emitted_after_the_rels(self):
        m = run(self.fam("derive rows page_stride x"))
        self.assertIn("family rel In mod(n,1024) {256,512}\nfamily derive rows page_stride x\nfamily end\n",
                      m["k_demo"])

    def test_one_dim_may_stride_a_k_and_a_v_word(self):
        fam = self.fam("derive rows page_stride x\nderive rows page_stride y").replace(
            "param y buf readwrite f32 contiguous", "param y buf readwrite f32 paged_kv")
        m = run(fam)
        self.assertIn("family derive rows page_stride x\nfamily derive rows page_stride y\nfamily end\n", m["k_demo"])

    def test_a_malformed_derive_is_refused(self):
        refused(self, self.fam("derive zz page_stride x"), want="derive zz: not a declared dim")
        refused(self, self.fam("derive rows page_stride y"), want="y is not a paged_kv buf parameter")
        refused(self, self.fam("derive rows page_stride ids"), want="ids is not a paged_kv buf parameter")
        refused(self, self.fam("derive rows page_stride zz"), want="zz is not a paged_kv buf parameter")
        refused(self, self.fam("derive rows page_stride x\nderive rows page_stride x"),
                want="derive rows page_stride x: given twice")
        refused(self, self.fam("derive rows row_stride x"), want="expected `derive DIM page_stride WORD`")
        refused(self, self.fam("derive rows page_stride"), want="expected `derive DIM page_stride WORD`")
        refused(self, self.fam("derive rows page_stride x\nrel Less n 9"),
                want="`rel` lines come before the `derive` lines")


class SharedFixture(unittest.TestCase):
    """fixtures/family/*.family: each is accepted or refused as its name says."""

    DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "family")
    SRC = SOURCE + r"""
extern "C" __global__ void __launch_bounds__(256) fx_gemv(TAG, const __nv_bfloat16* w, const float* x, float* y,
                                                          float* res, i64 cols) {}
extern "C" __global__ void fx_tile(TAG, float* x, float* out, i64 n) {}
"""
    # refused_alias_opt_later.family declares fx_tile's out before x, so its source does too.
    SRC_LATER = SRC.replace("fx_tile(TAG, float* x, float* out, i64 n)", "fx_tile(TAG, float* out, float* x, i64 n)")
    BIN = cubin({"fx_gemv": kparams([8] * 4 + [8] * 5) + max_threads(256), "fx_tile": kparams([8] * 4 + [8] * 3)})

    def text(self, name):
        with open(os.path.join(self.DIR, name)) as f:
            return f.read()

    def test_the_accepted_fixture_is_accepted(self):
        m = run(self.text("accepted.family"), self.SRC, self.BIN)
        self.assertIn("block 256x1x1\n", m["fx_gemv"])
        self.assertIn("family launch_bounds 256\n", m["fx_gemv"])
        self.assertIn("family param res alias_opt y\n", m["fx_gemv"])
        self.assertIn("block 32x4x2\n", m["fx_tile"])
        self.assertIn("family launch_bounds 1024\n", m["fx_tile"])
        self.assertIn("family param out alias_opt x\n", m["fx_tile"])

    def test_the_committed_fixture_manifests_are_the_emitters(self):
        # fixtures/family/manifests/*.manifest are generated from accepted.family (never edited): the Rust binder's
        # test binds each of them, so the emitter and the verified reader agree on the same bytes. Regenerate with
        # `python3 -I test_family.py --regenerate-fixtures`.
        m = run(self.text("accepted.family"), self.SRC, self.BIN)
        out = os.path.join(self.DIR, "manifests")
        self.assertEqual(sorted(os.listdir(out)), sorted(f"{n}.manifest" for n in m))
        for name, text in m.items():
            with open(os.path.join(out, f"{name}.manifest")) as f:
                self.assertEqual(f.read(), text, f"{name}: regenerate the fixture manifests")

    def test_the_refused_fixtures_are_refused(self):
        refused(self, self.text("refused_block.family"), self.SRC, want="expected one `block X`", binary=self.BIN)
        refused(self, self.text("refused_alias_opt.family"), self.SRC, want="alias_opt z: not an earlier parameter",
                binary=self.BIN)
        refused(self, self.text("refused_alias_opt_later.family"), self.SRC_LATER,
                want="param out alias_opt x: not an earlier parameter", binary=self.BIN)


class OffloadBundle(unittest.TestCase):
    """hipcc's ROCm 7 output is read as is: the bundle's one gfx90a code object."""

    GFX = "hipv4-amdgcn-amd-amdhsa--gfx90a"
    HOST = "host-x86_64-unknown-linux-gnu-"

    def test_the_gfx90a_entry_of_a_bundle_is_read(self):
        b = bundle([(self.HOST, b""), (self.GFX, hsaco(HSACO_KERNELS))])
        # The same entries; the digest is of the binary as given (the bundle boot loads).
        strip = lambda ms: {k: re.sub(r"code-sha256 \w+", "", v) for k, v in ms.items()}  # noqa: E731
        self.assertEqual(strip(run(binary=b)), strip(run(binary=hsaco(HSACO_KERNELS))))
        self.assertIn(f"code-sha256 {hashlib.sha256(b).hexdigest()}\n", run(binary=b)["k_demo"])

    def test_a_bundle_without_exactly_one_gfx90a_entry_is_refused(self):
        refused(self, binary=bundle([(self.HOST, b"")]), want="0 bundle entries for " + self.GFX)
        other = "hipv4-amdgcn-amd-amdhsa--gfx942"
        refused(self, binary=bundle([(self.HOST, b""), (other, hsaco(HSACO_KERNELS))]), want="0 bundle entries")
        two = bundle([(self.GFX, hsaco(HSACO_KERNELS)), (self.GFX + ":xnack+", hsaco(HSACO_KERNELS))])
        refused(self, binary=two, want="2 bundle entries")
        refused(self, binary=bundle([(self.GFX + ":xnack+", hsaco(HSACO_KERNELS))]),
                want=f"gfx90a entry is {self.GFX}:xnack+")

    def test_a_truncated_bundle_is_refused(self):
        b = bundle([(self.HOST, b""), (self.GFX, hsaco(HSACO_KERNELS))])
        refused(self, binary=b[:30], want="bundle header: truncated")
        refused(self, binary=b[:40], want="bundle entry 0: truncated")
        refused(self, binary=b[:32 + 24 + 10], want="bundle entry 0: truncated triple")
        refused(self, binary=b[:-1], want="bundle entry 1 (" + self.GFX + ") runs past the end of the file")
        # A whole bundle whose code object is cut is refused by the ELF reader.
        cut = bundle([(self.GFX, hsaco(HSACO_KERNELS)[:-100])])
        refused(self, binary=cut, want="<binary>: truncated (offset")


class GivenInt(unittest.TestCase):
    SRC = SOURCE.replace("i64 n, float eps,", "i64 n, int eps,")

    def test_a_ranged_int_gets_its_bounds_in_the_manifest(self):
        m = run(FAMILY.replace("param eps given32", "param eps given_int 0 4096"), self.SRC)
        self.assertIn("\nfamily param eps given_int 0 4096\n", m["k_demo"])
        m = run(FAMILY.replace("param eps given32", "param eps given_int -8 -2"), self.SRC)
        self.assertIn("\nfamily param eps given_int -8 -2\n", m["k_demo"])

    def test_a_float_or_unsigned_given_int_is_refused(self):
        fam = FAMILY.replace("param eps given32", "param eps given_int 0 4096")
        refused(self, fam, SOURCE, want="param eps given_int: declared `float`, another width")
        refused(self, fam, SOURCE.replace("i64 n, float eps,", "i64 n, unsigned eps,"), want="another width")

    def test_malformed_bounds_are_refused(self):
        for bad, want in [
            ("given_int", "expected 2 more fields"),
            ("given_int 0", "expected 2 more fields"),
            ("given_int 0 1 2", "expected 2 more fields"),
            ("given_int 2 1", "2 > 1"),
            ("given_int +1 2", "not a decimal integer"),
            ("given_int 01 2", "not a decimal integer"),
            ("given_int -0 2", "not a decimal integer"),
            ("given_int 0x1 2", "not a decimal integer"),
            ("given_int 0 2147483648", "outside i32"),
            ("given_int -2147483649 0", "outside i32"),
        ]:
            with self.subTest(bad=bad):
                refused(self, FAMILY.replace("param eps given32", f"param eps {bad}"), self.SRC, want=want)


# ---- Infix to prefix: every .family size, evaluated both ways. ----

U64 = (1 << 64) - 1


def eval_infix(t, env):
    """Infix size `t` read by Python's own parser (independent of family.py's), in checked u64 arithmetic: None on an
    overflow, a negative step or a zero divisor, as the verified evaluator."""

    def go(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            v = n.value
        elif isinstance(n, ast.Name):
            v = env[n.id]
        elif isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult):
            a, b = go(n.left), go(n.right)
            if a is None or b is None:
                return None
            v = {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(n.op)]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "ceil" and len(n.args) == 1 \
                and isinstance(n.args[0], ast.BinOp) and isinstance(n.args[0].op, ast.Div):
            a, b = go(n.args[0].left), go(n.args[0].right)
            v = None if a is None or b is None or b == 0 else -(-a // b)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max", "mod") \
                and len(n.args) == 2:
            a, b = go(n.args[0]), go(n.args[1])
            if a is None or b is None or (n.func.id == "mod" and b == 0):
                return None
            v = {"min": min(a, b), "max": max(a, b), "mod": a % b if b else 0}[n.func.id]
        else:
            raise AssertionError(f"{t}: unexpected {ast.dump(n)}")
        return v if v is not None and 0 <= v <= U64 else None

    return go(ast.parse(t, mode="eval").body)


def eval_prefix(s, env):
    """Prefix size `s`, evaluated as the manifest's prefix size grammar defines it."""
    pos = 0

    def go():
        nonlocal pos
        m = re.compile(r"[A-Za-z_]\w*|\d+").match(s, pos)
        word, pos = m.group(0), m.end()
        if word.isdigit():
            return int(word)
        if pos < len(s) and s[pos] == "(":
            pos += 1
            a = go()
            assert s[pos] == ","
            pos += 1
            b = go()
            assert s[pos] == ")"
            pos += 1
            if a is None or b is None:
                return None
            v = {"add": lambda: a + b, "mul": lambda: a * b, "min": lambda: min(a, b), "max": lambda: max(a, b),
                 "ceil": lambda: None if b == 0 else -(-a // b), "mod": lambda: None if b == 0 else a % b,
                 "sub": lambda: None if b > a else a - b}[word]()
            return v if v is not None and v <= U64 else None
        return env[word]

    v = go()
    assert pos == len(s), s
    return v


def family_sizes(text):
    """Every size token of a `.family` text, with whether it is a relation's: grid axes, sized params, rel sides."""
    for raw in text.splitlines():
        toks = raw.split("#", 1)[0].split()
        if not toks:
            continue
        if toks[0] == "grid":
            yield from ((t, False) for t in toks[1:])
        elif toks[0] == "param" and len(toks) >= 4 and toks[2] in family.SIZED_KINDS:
            yield toks[-1], False
        elif toks[0] == "rel" and len(toks) >= 3:
            yield from ((t, True) for t in (toks[2:3] if toks[1] == "In" else toks[2:]))


COMMITTED = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "**", "*.family"),
                         recursive=True))


class PrefixSizes(unittest.TestCase):
    """The committed manifest is the contract: each `.family` size, translated by `family.to_prefix`, has the infix
    original's value at sample dimensions (every name, dimension or source constant, gets a sample value)."""

    def check_sizes(self, sizes, rounds=64):
        rng = random.Random(12)
        n = 0
        for t, _relation in sizes:
            p = family.to_prefix(t)
            names = set(re.findall(r"[A-Za-z_]\w*", t)) - set(family.FUNCTIONS)
            samples = [{k: 1 for k in names}, {k: 0 for k in names}, {k: U64 for k in names}]
            samples += [{k: rng.choice([1, 2, 3, 7, 16, 100, 1024, 4096, rng.randrange(1, 1 << 20)]) for k in names}
                        for _ in range(rounds)]
            for env in samples:
                self.assertEqual(eval_prefix(p, env), eval_infix(t, env), f"{t} -> {p} at {env}")
            n += 1
        return n

    def test_every_committed_family_size_round_trips(self):
        self.assertTrue(COMMITTED, "no .family file found")
        total = 0
        for path in COMMITTED:
            with open(path) as f:
                total += self.check_sizes(family_sizes(f.read()))
        self.assertGreater(total, 0)

    def test_each_form_translates(self):
        for t, want in [("n", "n"), ("16", "16"), ("rows*n", "mul(rows,n)"), ("a+b*c", "add(a,mul(b,c))"),
                        ("a*b+c", "add(mul(a,b),c)"), ("a-b-c", "sub(sub(a,b),c)"), ("(a+b)*c", "mul(add(a,b),c)"),
                        ("ceil(n/16)", "ceil(n,16)"), ("ceil((a+b)/(c*d))", "ceil(add(a,b),mul(c,d))"),
                        ("min(a,b+1)", "min(a,add(b,1))"), ("max(a,b)*2", "mul(max(a,b),2)"),
                        ("mod(n,1024)", "mod(n,1024)")]:
            with self.subTest(t=t):
                self.assertEqual(family.to_prefix(t), want)
        self.check_sizes([(t, True) for t in ["a+b*c", "a-b-c", "(a+b)*c", "ceil((a+b)/(c*d))", "min(a,b+1)",
                                              "mod(a*b,c)+1", "max(a,b)*2"]])

    def test_a_malformed_size_is_refused(self):
        for bad in ["", "a+", "(a", "ceil(a,b)", "a b", "min(a)"]:
            with self.subTest(bad=bad):
                self.assertRaises(family.FamilyError, family.to_prefix, bad)


def regenerate_fixtures():
    """Write fixtures/family/manifests/ from accepted.family (the committed manifests the Rust binder test binds)."""
    t = SharedFixture()
    m = run(t.text("accepted.family"), t.SRC, t.BIN)
    out = os.path.join(t.DIR, "manifests")
    os.makedirs(out, exist_ok=True)
    for name, text in m.items():
        with open(os.path.join(out, f"{name}.manifest"), "w") as f:
            f.write(text)


TRITON_MANIFEST = """coral-code-object 1
entry k_attn
symbol kernel_unified_attention
target hip:gfx90a:64
code-sha256 """ + "ab" * 32 + """
block 256
shared 16384
param out ptr 16 range32
param scale f32 1
param block_table_stride i64 16
param query_stride_0 i64 16
param v_cache_delta i64 16
param num_seqs i32 1
param global_scratch null 1
const HEAD_SIZE 128
const V_ALIGN 1
const USE_CAUSAL true
"""


class Triton(unittest.TestCase):
    """The --triton mode: a build manifest's signature, the compiled-in values of the scalars, the LDS bound."""

    def checked(self, params, rels):
        return family.Checked("k_attn", ["rows", "width"], ["rows", "1", "1"], 256, (256, 1, 1), params, rels)

    def test_the_signature_is_the_build_manifests(self):
        t = family.triton_signature("k_attn", TRITON_MANIFEST, "m")
        self.assertEqual((t.symbol, t.shared), ("kernel_unified_attention", 16384))
        self.assertEqual([n for _, n in t.kernel.params],
                         ["out", "scale", "block_table_stride", "query_stride_0", "v_cache_delta", "num_seqs",
                          "global_scratch"])
        self.assertEqual(t.kernel.params[1], ("float", "scale"))
        self.assertEqual((t.consts["HEAD_SIZE"], t.raw_consts["USE_CAUSAL"], t.aligns["block_table_stride"]),
                         (128, "true", "16"))
        with self.assertRaisesRegex(family.FamilyError, "entry"):
            family.triton_signature("k_other", TRITON_MANIFEST, "m")
        with self.assertRaisesRegex(family.FamilyError, "symbol"):
            family.triton_signature("k_attn", TRITON_MANIFEST.replace("symbol kernel_unified_attention\n", ""), "m")

    def test_a_pointer_line_may_omit_range32_and_nothing_else(self):
        # The build writes `range32` only for a pointer Triton hinted as 32-bit offsets (Inductor's RoPE objects
        # leave some unhinted); any other fifth field, or one on a scalar, is refused.
        t = family.triton_signature("k_attn", TRITON_MANIFEST.replace("param out ptr 16 range32", "param out ptr 16"),
                                    "m")
        self.assertEqual(t.kernel.params[0], ("void *", "out"))
        for bad in ("param out ptr 16 write", "param out ptr 16 range32 x"):
            with self.assertRaisesRegex(family.FamilyError, "param line"):
                family.triton_signature("k_attn", TRITON_MANIFEST.replace("param out ptr 16 range32", bad), "m")
        with self.assertRaisesRegex(family.FamilyError, "param line"):
            family.triton_signature("k_attn", TRITON_MANIFEST.replace("param num_seqs i32 1", "param num_seqs i32 1 "
                                                                      "range32"), "m")

    def test_a_range32_pointer_spans_under_2_gib(self):
        # `out` is range32 in the build manifest: its largest span, at the dims' stated bounds, must be < 2^31 bytes.
        t = family.triton_signature("k_attn", TRITON_MANIFEST, "m")
        self.assertEqual(t.range32, {"out"})
        out = "out buf write bf16 contiguous rows*128"
        top = (1 << 31) // 256  # rows at which `out` is exactly 2^31 bytes
        family.check_range32(self.checked([out], [f"AtMost rows {top - 1}"]), t, "w")
        family.check_range32(self.checked([out], [f"Less rows {top}", "AtMost rows 99999999"]), t, "w")
        with self.assertRaisesRegex(family.FamilyError, "rows has no upper bound"):
            family.check_range32(self.checked([out], ["AtLeast rows 1"]), t, "w")
        with self.assertRaisesRegex(family.FamilyError, "range32.*2147483648 bytes"):
            family.check_range32(self.checked([out], [f"AtMost rows {top}"]), t, "w")
        with self.assertRaisesRegex(family.FamilyError, "range32"):
            family.check_range32(self.checked(["out buf write bf16 contiguous 1073741824"], []), t, "w")
        family.check_range32(self.checked(["out buf write bf16 contiguous 1073741823"], []), t, "w")
        # ceil takes its divisor at the least the relations allow; min and max of bounded dims.
        family.check_range32(self.checked(["out buf write bf16 contiguous ceil(rows/width)*128"],
                                          [f"AtMost rows {top - 1}", "AtLeast width 1"]), t, "w")
        with self.assertRaisesRegex(family.FamilyError, "range32"):
            family.check_range32(self.checked(["out buf write bf16 contiguous ceil(rows/width)*128"],
                                              [f"AtMost rows {top}", "AtLeast width 1"]), t, "w")
        with self.assertRaisesRegex(family.FamilyError, "divisor may be 0"):
            family.check_range32(self.checked(["out buf write bf16 contiguous ceil(rows/width)"],
                                              ["AtMost rows 4"]), t, "w")
        family.check_range32(self.checked(["out buf write bf16 contiguous min(rows,width)*128"],
                                          [f"AtMost rows {top - 1}", f"AtMost width {top}"]), t, "w")
        # A pointer the build did not mark range32 is not bounded.
        plain = family.triton_signature("k_attn", TRITON_MANIFEST.replace("ptr 16 range32", "ptr 16"), "m")
        family.check_range32(self.checked([out], []), plain, "w")
        # A range32 pointer always passed null forms no offset: nothing to bound (the 3D decode's output, an unread
        # R_SWA column); declared as a sized buffer it is bounded as any other.
        family.check_range32(self.checked(["out null"], []), t, "w")
        with self.assertRaisesRegex(family.FamilyError, "rows has no upper bound"):
            family.check_range32(self.checked([out], []), t, "w")
        # Every such pointer is named, one line each.
        two = family.triton_signature("k_attn", TRITON_MANIFEST.replace("param scale", "param z ptr 16 range32\nparam scale"),
                                      "m")
        with self.assertRaises(family.FamilyError) as cm:
            family.check_range32(self.checked([out, "z buf read bf16 contiguous width"], [f"AtMost rows {top}"]), two, "w")
        lines = str(cm.exception).splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertIn("param out: ", lines[0])
        self.assertIn("param z (range32): size width: dim width has no upper bound", lines[1])

    def test_scalars_meet_the_compiled_specialization(self):
        t = family.triton_signature("k_attn", TRITON_MANIFEST, "m")
        good = ["out buf write bf16 contiguous rows*128", "scale given32", "block_table_stride i64 width",
                "query_stride_0 i64 16*128", "v_cache_delta i64 0", "num_seqs i32 rows", "global_scratch null"]
        family.check_triton_values(self.checked(good, ["Divides 16 width"]), t, None, "w")
        # Controls: each one refused.
        with self.assertRaisesRegex(family.FamilyError, "states no `rel Divides 16 width`"):
            family.check_triton_values(self.checked(good, []), t, None, "w")
        bad = [p.replace("16*128", "24") for p in good]
        with self.assertRaisesRegex(family.FamilyError, "divisible by 16"):
            family.check_triton_values(self.checked(bad, ["Divides 16 width"]), t, None, "w")
        live = family.triton_signature("k_attn", TRITON_MANIFEST.replace("const V_ALIGN 1", "const V_ALIGN 2"), "m")
        with self.assertRaisesRegex(family.FamilyError, "compiles it in"):
            family.check_triton_values(self.checked(good, ["Divides 16 width"]), live, None, "w")
        other = [p.replace("v_cache_delta i64 0", "v_cache_delta i64 32") for p in good]
        with self.assertRaisesRegex(family.FamilyError, "reference value is 0"):
            family.check_triton_values(self.checked(other, ["Divides 16 width"]), t, None, "w")

    def test_an_unread_argument_is_unread_only_in_its_source(self):
        m = TRITON_MANIFEST.replace("symbol kernel_unified_attention", "symbol reduce_segments")
        t = family.triton_signature("k_attn", m, "m")
        params = ["out buf write bf16 contiguous rows*128", "scale given32", "block_table_stride i64 0",
                  "query_stride_0 i64 16*128", "v_cache_delta i64 0", "num_seqs i32 rows", "global_scratch null"]
        sha = family.TRITON_UNREAD[("reduce_segments", "block_table_stride")][0]
        family.check_triton_values(self.checked(params, []), t, sha, "w")
        with self.assertRaisesRegex(family.FamilyError, "unread only in source"):
            family.check_triton_values(self.checked(params, []), t, "0" * 64, "w")

    def test_the_dynamic_lds_fits_the_workgroup(self):
        family.check_lds(0, 16384, "hip:gfx90a:64", "w")
        with self.assertRaisesRegex(family.FamilyError, "exceed"):
            family.check_lds(0, 65537, "hip:gfx90a:64", "w")
        with self.assertRaisesRegex(family.FamilyError, "exceed"):
            family.check_lds(0, 16384, "hip:gfx942:64", "w")
        family.check_lds(448, 232000, "cuda:sm_90:32", "w")
        with self.assertRaisesRegex(family.FamilyError, "exceed"):
            family.check_lds(449, 232000, "cuda:sm_90:32", "w")

    def test_a_cubins_static_shared_memory_is_its_section(self):
        self.assertEqual(family.static_shared(cubin({"k": kparams([8])}), "k", "b"), 0)
        b = cubin({"k": kparams([8]), "j": kparams([8])}, shared={"k": 48})
        self.assertEqual((family.static_shared(b, "k", "b"), family.static_shared(b, "j", "b")), (48, 0))



class WvSplitK(unittest.TestCase):
    """The committed `wvsplitk.family` (vLLM's skinny GEMM builds, onboarded): every entry checks against its committed
    build manifest and a code object carrying the build's mangled symbol and argument words, and yields the committed
    own manifest's lines (all but the digest, which is the synthetic object's here). Controls: an entry declaring the
    weights before the activations (the arguments out of order), a block past the kernel's bound, or a parameter the
    build does not have is refused."""

    GFX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "std", "kernels", "mi210", "kernels",
                       "gfx90a")
    ENTRIES = ("wvsplitk_bf16_y4_u1_n2", "wvsplitk_bf16_k2048_y4_u1_n4", "wvsplitk_bf16_y2_u1_n2",
               "wvsplitk_bf16_y2_u1_n3", "wvsplitk_bf16_y2_u1_n4", "wvsplitk_bf16_k2048_y2_u2_n1",
               "wvsplitk_bf16_k2048_y4_u2_n3", "wvsplitk_bf16_y2_u1_n1", "wvsplitk_bf16_mf_y2_u1_n3",
               "wvsplitk_bf16_mf_y2_u1_n4")

    def inputs(self):
        with open(os.path.join(self.GFX, "wvsplitk.family")) as f:
            text = f.read()
        ms, bs = {}, {}
        for e in self.ENTRIES:
            with open(os.path.join(self.GFX, "manifests", f"{e}.manifest")) as f:
                ms[e] = f.read()
            sym = re.search(r"^symbol (\S+)$", ms[e], re.M).group(1)
            # Six i32 words, four pointers, two i32 words: wvSplitK_hf_sml_'s arguments; vLLM's 1024-thread bound.
            args = hip_args([4] * 6 + [8] * 4 + [4] * 2)
            meta = {"amdhsa.version": [1, 2], "amdhsa.kernels": [
                {".name": sym, ".symbol": f"{sym}.kd", ".max_flat_workgroup_size": 1024, ".args": args,
                 ".group_segment_fixed_size": 0}]}
            bs[e] = hsaco({sym: (1024, args)}, meta_bytes=mp(meta))
        return text, ms, bs

    def test_the_committed_family_yields_the_committed_manifests(self):
        text, ms, bs = self.inputs()
        out = family.check_triton(text, ms, bs, "wvsplitk.family")
        self.assertEqual(list(out), list(self.ENTRIES))
        # Every line but the digest (the synthetic object's here) is the committed own manifest's, abi lines included;
        # the written abi lines are the object's.
        strip = lambda t: [l for l in t.splitlines() if not l.startswith("code-sha256 ")]  # noqa: E731
        for e in self.ENTRIES:
            with open(os.path.join(self.GFX, "own", "wvsplitk", f"{e}.manifest")) as f:
                self.assertEqual(strip(out[e]), strip(f.read()), e)
            sym = re.search(r"^symbol (\S+)$", ms[e], re.M).group(1)
            self.assertEqual([l for l in out[e].splitlines() if l.startswith("abi ")], family.abi_lines(bs[e], sym, e))

    def test_a_mismatched_entry_is_refused(self):
        text, ms, bs = self.inputs()
        swapped = text.replace("param B buf read bf16 contiguous m*k\nparam A buf read bf16 contiguous WV_N*k",
                               "param A buf read bf16 contiguous WV_N*k\nparam B buf read bf16 contiguous m*k", 1)
        self.assertNotEqual(swapped, text)
        for bad, why in ((swapped, "param A: the kernel's parameter here is B"),
                         (text.replace("block 64 16 1", "block 64 32 1", 1), "2048 threads, above the binary's bound"),
                         (text.replace("param By i32 1", "param Bz i32 1", 1),
                          "param Bz: the kernel's parameter here is By")):
            with self.assertRaisesRegex(family.FamilyError, re.escape(why)):
                family.check_triton(bad, ms, bs, "wvsplitk.family")

    def test_the_build_manifests_abi_lines_are_copied(self):
        """A build manifest's `abi` lines (the binary's parameters; each committed build manifest states them, read from
        its rebuilt object by `gfx90a_rebuild.py --abi`) end up in the own manifest, after the family lines; control: abi
        lines that are not the code object's parameters are refused."""
        text, ms, bs = self.inputs()
        for e in self.ENTRIES:
            sym = re.search(r"^symbol (\S+)$", ms[e], re.M).group(1)
            stated = [ln for ln in ms[e].splitlines() if ln.startswith("abi ")]
            self.assertEqual(stated, family.abi_lines(bs[e], sym, e), f"{e}: the committed build manifest's abi lines")
        out = family.check_triton(text, ms, bs, "wvsplitk.family")
        for e in self.ENTRIES:
            sym = re.search(r"^symbol (\S+)$", ms[e], re.M).group(1)
            abis = [ln for ln in out[e].splitlines() if ln.startswith("abi ")]
            self.assertEqual(abis, family.abi_lines(bs[e], sym, e), e)
            self.assertEqual(len(abis), 12, "six i32 words, four pointers, two i32 words")
        bad = dict(ms)
        bad[self.ENTRIES[0]] = bad[self.ENTRIES[0]].replace("abi 0 4\n", "abi 0 8\n", 1)
        self.assertNotEqual(bad, ms)
        with self.assertRaisesRegex(family.FamilyError, re.escape("are not the code object's parameters")):
            family.check_triton(text, bad, bs, "wvsplitk.family")

    def test_the_cli_writes_and_compares_the_onboarded_manifests(self):
        text, ms, bs = self.inputs()
        want = family.check_triton(text, ms, bs, "wvsplitk.family")
        with tempfile.TemporaryDirectory() as tmp:
            fam, mdir, bdir, out = (os.path.join(tmp, d) for d in ("w.family", "m", "b", "out"))
            os.makedirs(mdir)
            os.makedirs(bdir)
            with open(fam, "w") as f:
                f.write(text)
            for e in self.ENTRIES:
                with open(os.path.join(mdir, f"{e}.manifest"), "w") as f:
                    f.write(ms[e])
                with open(os.path.join(bdir, f"{e}.hsaco"), "wb") as f:
                    f.write(bs[e])
            self.assertEqual(family.main([fam, "--triton", mdir, bdir, "--out", out]), 0)
            for e in self.ENTRIES:
                with open(os.path.join(out, f"{e}.manifest")) as f:
                    self.assertEqual(f.read(), want[e], e)
            with open(os.path.join(out, "MANIFESTS.rs")) as f:
                self.assertEqual(f.read(), family.manifests_rs(list(self.ENTRIES)))
            self.assertEqual(family.main([fam, "--triton", mdir, bdir, "--out", out, "--compare"]), 0)
            # Control: a missing code object is refused for that entry.
            os.remove(os.path.join(bdir, f"{self.ENTRIES[0]}.hsaco"))
            self.assertEqual(family.main([fam, "--triton", mdir, bdir]), 1)


# The own/ subdirectory each onboarded family writes (attention.family writes own/ itself).
SUBDIRS = {"rope.family": "rope", "embed.family": "embed", "norm_act.family": "norm_act",
           "norm_add.family": "norm_add", "norm_g3.family": "norm_g3"}


class OnboardedFamilies(unittest.TestCase):
    """Each committed onboarded `.family` in std/kernels/mi210/kernels/gfx90a yields its committed own manifests from
    the committed build manifests and specs: every entry checks against its build manifest and a code object carrying the
    build's symbol, argument words (pointer 8 bytes, i64 8, i32 4, f32 4) and the launch bound the own manifest
    records, and the lines written are the committed ones (all but the digest, which is the synthetic object's
    here). Controls per family: a parameter renamed, and a block past the bound, are each refused."""

    GFX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "std", "kernels", "mi210", "kernels",
                       "gfx90a")
    SIZES = {"ptr": 8, "null": 8, "i64": 8, "i32": 4, "f32": 4}

    def inputs(self, family_file):
        with open(os.path.join(self.GFX, family_file)) as f:
            text = f.read()
        ms, bs, ss = {}, {}, {}
        for e in family.parse_family(text, family_file):
            with open(os.path.join(self.GFX, "manifests", f"{e.name}.manifest")) as f:
                ms[e.name] = f.read()
            with open(os.path.join(self.GFX, "specs", f"{e.name}.json")) as f:
                ss[e.name] = f.read()
            sym = re.search(r"^symbol (\S+)$", ms[e.name], re.M).group(1)
            sizes = [self.SIZES[m.group(1)] for m in re.finditer(r"^param \S+ (\S+) ", ms[e.name], re.M)]
            args = hip_args(sizes)
            bound = int(re.search(r"^family launch_bounds (\d+)$", self.own(family_file, e.name), re.M).group(1))
            meta = {"amdhsa.version": [1, 2], "amdhsa.kernels": [
                {".name": sym, ".symbol": f"{sym}.kd", ".max_flat_workgroup_size": bound, ".args": args,
                 ".group_segment_fixed_size": 0}]}
            bs[e.name] = hsaco({sym: (bound, args)}, meta_bytes=mp(meta))
        return text, ms, bs, ss

    def own(self, family_file, entry):
        sub = SUBDIRS.get(family_file, "")
        with open(os.path.join(self.GFX, "own", sub, f"{entry}.manifest")) as f:
            return f.read()

    def check_committed(self, family_file, rename, block):
        text, ms, bs, ss = self.inputs(family_file)
        out = family.check_triton(text, ms, bs, family_file, ss)
        # Every line but the digest (the synthetic object's here) is the committed own manifest's, abi lines included.
        strip = lambda t: [ln for ln in t.splitlines() if not ln.startswith("code-sha256 ")]  # noqa: E731
        for e, m in out.items():
            self.assertEqual(strip(m), strip(self.own(family_file, e)), e)
            sym = re.search(r"^symbol (\S+)$", ms[e], re.M).group(1)
            self.assertEqual([ln for ln in m.splitlines() if ln.startswith("abi ")], family.abi_lines(bs[e], sym, e))
        # Controls: each refused for its reason.
        for bad, why in ((text.replace(*rename, 1), "the kernel's parameter here is"),
                         (text.replace(*block, 1), "above the binary's bound")):
            self.assertNotEqual(bad, text)
            with self.assertRaisesRegex(family.FamilyError, re.escape(why)):
                family.check_triton(bad, ms, bs, family_file, ss)

    def test_rope(self):
        self.check_committed("rope.family", ("param ks0 i64", "param ks9 i64"), ("block 256", "block 512"))

    def test_embed(self):
        self.check_committed("embed.family", ("param vocab i64", "param vocb i64"), ("block 256", "block 512"))

    def test_attention(self):
        self.check_committed("attention.family", ("param slot_mapping_ptr", "param slot_map_ptr"),
                             ("block 512", "block 1024"))

    def test_norm_act(self):
        self.check_committed("norm_act.family", ("param in_ptr1 buf", "param in_ptr9 buf"), ("block 512", "block 1024"))

    def test_norm_add(self):
        self.check_committed("norm_add.family", ("param in_out_ptr0 buf", "param in_out_ptr9 buf"),
                             ("block 512", "block 1024"))

    def test_norm_g3(self):
        self.check_committed("norm_g3.family", ("param in_ptr3 buf", "param in_ptr9 buf"), ("block 256", "block 512"))


class H100Families(unittest.TestCase):
    """The committed H100 families of Gemma 3 27B's Triton kernels (`dense_h5376`), each entry against its committed build
    manifest, its spec and a cubin with the build's symbol and parameter words. No H100 object is built with 32-bit
    offsets, so no span is bounded; the control plants the word on the KV caches, whose extent no relation bounds."""

    DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "std", "kernels", "h100", "kernels",
                       "dense_h5376")

    def check(self, family_file, mark=lambda m: m):
        with open(os.path.join(self.DIR, family_file)) as f:
            text = f.read()
        ms, bs, ss = {}, {}, {}
        for e in family.parse_family(text, family_file):
            with open(os.path.join(self.DIR, "manifests", f"{e.name}.manifest")) as f:
                ms[e.name] = mark(f.read())
            with open(os.path.join(self.DIR, "specs", f"{e.name}.json")) as f:
                ss[e.name] = f.read()
            sizes = [OnboardedFamilies.SIZES[k] for k in re.findall(r"^param \S+ (\S+) ", ms[e.name], re.M)]
            sym = re.search(r"^symbol (\S+)$", ms[e.name], re.M).group(1)
            bs[e.name] = cubin({sym: kparams(sizes)}, abi=7, osabi=0x33)
        self.assertEqual(set(family.check_triton(text, ms, bs, family_file, ss)), set(ms))

    def test_every_entry_checks_against_its_cubin(self):
        self.check("attention.family")
        self.check("norm_g3.family")

    def test_a_cache_marked_range32_is_refused(self):  # negctl
        with self.assertRaises(family.FamilyError) as cm:
            self.check("attention.family", lambda m: re.sub(r"^(param (?:key|value)_cache_ptr ptr 16)$", r"\1 range32", m,
                                                            flags=re.M))
        got = [re.search(r"\((\w+)\): param (\w+) \(range32\): size reach: dim reach has no upper bound", ln).groups()
               for ln in str(cm.exception).splitlines()]
        self.assertEqual(sorted(got), sorted((e + w, p) for e in ("uattn_bf16_qh32_kvh16_d128_p16",
                                                                  "vua_decode_bf16_qh32_g2_d128_p16_s16")
                                             for w in ("", "_w1024") for p in ("key_cache_ptr", "value_cache_ptr")))


class WhenRelations(unittest.TestCase):
    """`rel R A B when CODE {v,...}`: a relation required only under some values of a code dim. The dim it pins must be
    covered exactly once over every value the entry declares for the code dim; relations without `when` are emitted
    unchanged (as in the k_demo manifest of `Manifests`)."""

    WHEN = "rel AtMost rows 2\nrel Eq n 512 when rows {0,1}\nrel Eq n 1024 when rows {2}\n"

    def with_rels(self, rels):
        return FAMILY.replace("rel Divides 16 n\n", "rel Divides 16 n\n" + rels, 1)

    def test_when_relations_are_emitted_with_their_condition(self):
        m = run(family_text=self.with_rels(self.WHEN))["k_demo"]
        self.assertIn("family rel AtMost rows 2\nfamily rel Eq n 512 when rows {0,1}\nfamily rel Eq n 1024 when rows {2}\n", m)

    def test_a_code_value_left_uncovered_is_refused(self):
        with self.assertRaisesRegex(family.FamilyError, r"not covered exactly once .*missing \[2\]"):
            run(family_text=self.with_rels("rel AtMost rows 2\nrel Eq n 512 when rows {0,1}\n"))

    def test_a_code_value_covered_twice_is_refused(self):
        with self.assertRaisesRegex(family.FamilyError, r"twice \[1\]"):
            run(family_text=self.with_rels("rel AtMost rows 2\nrel Eq n 512 when rows {0,1}\nrel Eq n 1024 when rows {1,2}\n"))

    def test_a_value_listed_twice_in_one_relation_is_refused(self):
        with self.assertRaisesRegex(family.FamilyError, r"listed twice"):
            run(family_text=self.with_rels("rel AtMost rows 2\nrel Eq n 512 when rows {0,0,1,2}\n"))

    def test_a_code_dim_with_no_declared_values_is_refused(self):
        with self.assertRaisesRegex(family.FamilyError, r"declares no values for rows"):
            run(family_text=self.with_rels("rel Eq n 512 when rows {0}\n"))

    def test_a_when_over_an_undeclared_dim_is_refused(self):
        with self.assertRaisesRegex(family.FamilyError, r"over a declared dim"):
            run(family_text=self.with_rels("rel Eq n 512 when mode {0}\n"))

if __name__ == "__main__":
    if sys.argv[1:] == ["--regenerate-fixtures"]:
        regenerate_fixtures()
    else:
        unittest.main()
