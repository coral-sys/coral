#!/usr/bin/env python3
"""What is inside a kernel's parameters, H100 and MI210, held against the sizes its compiled object states. A manifest's
`abi <offset> <size>` lines, one a parameter, are held against the vendor's own reading of the object by
`abi_witness_cuda.py` (H100) and `abi_witness.py` (MI210). This tool holds everything else the manifest and the struct
tables say of a parameter against those lines, so the two together tie a struct's field to the object.

Per entry:
- KIND    every parameter's kind has the bytes of its `abi` line (ptr 8, i32 4, .., a tensor map 128, bN and blob N their
          N).
- FIELDS  a struct's `structs/<entry>.fields`: each field is aligned to its width and inside the struct, none overlaps
          another, and every byte is in a `field` line or in a `pad` line (padding, from the layout probe). A `pad`
          line covers no field's byte and is not longer than the struct's alignment, or 8 bytes where no line is a field:
          then the kernel reads nothing of it. A struct parameter without a line is a finding. One of which nothing is known has the one line `opaque <parameter> <bytes>`; the last line counts
          these.
- SIZE    every size the table's comment states (`.., N bytes`, `(N bytes`) is the size of a struct parameter of its own, an `opaque`
          line has the size of its parameter's `abi` line, and the table names only struct parameters of the entry.
- TMAP    a tensor-map parameter has its `family tmap` line and the multiple 16, and a struct's `tmap` field its
          line. A name has one such line, and is a parameter's or a field's, never both. Each map: an element type of the hardware, rank 1 to 5, as many box sides as sizes, each 1 to 256 and
          within a fixed size, unless its boxes go past the edge, which a load says by `oob` and a store by a `provenance premise` line; the innermost side a multiple of 16 bytes and at most the swizzle's span; `in PARAM OFFSET`
          is a tensor-map field at that byte; the last word is `read` or `write`. A map inside a struct is held
          against the one element type the entry's symbol names (a CUTLASS template argument, part of the object); an
          entry whose symbol names none or two is refused. The symbol of a map that is a parameter does not say which map
          has which element: `cuda_rebuild.py` holds that one to the format in the spec.
- CARRY   each name among a map's sizes, strides and box sides has one `family carry NAME in PARAM OFFSET` line, and so has no
          name two; it is an integer parameter, at byte 0, or an integer field of the struct at that byte.

Every `*.manifest` below a KERNELS_DIR is read; its struct table is `<entry>.fields` in the nearest `structs/` above it.
Outside this check: the model kernel images in `std/kernels/h100/images`, whose manifests pack a `tag` parameter as four
words, which this reader does not know.

Usage: struct_witness.py KERNELS_DIR... [--controls]. One FAIL line a finding. Exit 0 only when at least one entry was
read, nothing was found and, with --controls, every planted fault was refused with its own code; the faults are planted
in entries of both devices, so --controls takes both devices' kernels. A fault counts as refused only when it is the one
finding of its entry, so no other check answers for it. It reads text only: no object, no GPU. It does not see a member
that a hand-edited table calls padding: `cuda_rebuild.py` does, which compares each table with the layout probe's. Stdlib
only.
"""
import argparse
import re
import sys
from pathlib import Path

WIDTH = {"ptr": 8, "buf": 8, "opt": 8, "null": 8, "unread": 8, "i32": 4, "u32": 4, "f32": 4, "given32": 4, "i64": 8,
         "u64": 8, "f64": 8, "bool": 1, "tmap": 128, "tmap_unread": 128}
ELEM = {"u8": 1, "bf16": 2, "f32": 4, "tf32": 4}
FORMAT = {"fp8e4m3": "u8", "bf16": "bf16"}  # the element of a map over each format of SYMBOL_ELEM that has one
SPAN = {"none": None, "16b": 16, "32b": 32, "64b": 64, "128b": 128}
MAP_ALIGN = 128
STRUCT = re.compile(r"b(\d+)|blob")
# CUTLASS's element types as a mangled symbol spells them, and the format each is.
SYMBOL_ELEM = {"10bfloat16_t": "bf16", "13float8_e4m3_t": "fp8e4m3", "13float8_e5m2_t": "fp8e5m2"}
# The number of words of each line of a table, its name first. A pointer's line has two more, in all of a table's or in none:
# the multiple that its address is of, and how the code reaches a byte from it (cuda_rebuild.py, pointer_words).
LINE = {"field": 5, "pad": 4, "opaque": 3}
MULTIPLE, REACH = re.compile(r"1|2|4|8|16|32|64|128|256"), ("index64", "range32")
TMAP = re.compile(r"family tmap (\S+) (\S+) dims (.*?) strides (.*?) box (.*?) swizzle (\S+) l2 \S+( oob (?:zero|nan))?"
                  r"(?: in (\S+) (\d+))? (read|write)$")
CARRY = re.compile(r"family carry (\S+) in (\S+) (\d+)$")
INTEGERS = ("i32", "u32", "i64", "u64")
MAP_MULTIPLE = "16"


def manifest(text: str) -> dict:
    """The manifest's parameters (`param` lines, or `family param` ones), its `abi` lines and its tensor maps by name (None:
    a `family tmap` line this reader does not know). `twice`: the names with more than one such line. `carries`: the place of
    each size by name, a list; None for a line this reader does not know. `elems`: the formats its symbol names."""
    lines = [x.split() for x in text.splitlines()]
    raw = [w[1:] for w in lines if w[:1] == ["param"]] or [w[2:] for w in lines if w[:2] == ["family", "param"]]
    maps, twice, carries = {}, set(), {}
    edge = [w[2][:-1] for w in lines if w[:2] == ["provenance", "premise"] and " ".join(w[3:]).startswith("a store writes nothing past the edge")]
    for x in text.splitlines():
        if x.startswith("family carry "):
            m = CARRY.match(x)
            carries.setdefault(x.split()[2] if m else x, []).append((m[2], int(m[3])) if m else None)
        if x.startswith("family tmap "):
            if x.split()[2] in maps:
                twice.add(x.split()[2])
            m = TMAP.match(x)
            names = re.findall(r"(?!(?:packed|mul|ceil|min)\b)\b[A-Za-z_]\w*", f"{m[3]} {m[4]} {m[5]}") if m else []
            maps[x.split()[2]] = m and dict(elem=m[2], dims=m[3].split(), box=m[5].split(), swizzle=m[6], names=set(names),
                                            over=bool(m[7]) or (m[10] == "write" and m[1] in edge), filled=bool(m[7]), use=m[10], at=(m[8], int(m[9])) if m[8] else None)
    symbol = " ".join(w[1] for w in lines if w[:1] == ["symbol"] and len(w) == 2)
    return dict(params=raw, abi=[(int(w[1]), int(w[2])) for w in lines if w[:1] == ["abi"] and len(w) == 3], maps=maps,
                twice=sorted(twice), carries=carries,
                elems=sorted(f for s, f in SYMBOL_ELEM.items() if s in symbol))


def stated_sizes(table: str) -> list:
    """Every size the table's comment states, `.., N bytes` or `(N bytes`, also where a line ends between the two."""
    comment = " ".join(x.lstrip("# ") for x in table.splitlines() if x.startswith("#"))
    return [int(n) for n in re.findall(r"(?:, |\()(\d+) bytes\b", comment)]


def table_of(path: Path, root: Path) -> str | None:
    """The struct table of the manifest at `path`: `<entry>.fields` in the nearest `structs/` above it, inside `root`."""
    for d in path.parents:
        if (d / "structs").is_dir():
            t = d / "structs" / f"{path.stem}.fields"
            return t.read_text() if t.is_file() else None
        if d == root:
            break
    return None


def align_of(kind: str) -> int:
    return MAP_ALIGN if kind.startswith("tmap") else WIDTH[kind]


def struct_problems(name: str, size: int, fields: list, pads: list) -> list:
    """`fields` are (byte, kind, path) and `pads` (byte, bytes) of struct parameter `name`, `size` bytes in the object."""
    out = [("FIELDS", f"{path}: no width is known for kind {kind}") for _, kind, path in fields if kind not in WIDTH]
    if out:
        return out
    whole = max((align_of(kind) for _, kind, _ in fields), default=8)  # none: a struct that the kernel never reads, by words
    runs = [(off, WIDTH[kind], align_of(kind), path) for off, kind, path in fields]
    runs += [(off, n, 1, "pad") for off, n in pads]
    out += [("FIELDS", f"{name}: a pad of {n} bytes at {off}, the struct is aligned to {whole}")
            for off, n in pads if not 0 < n <= whole]
    at = 0
    for off, width, align, path in sorted(runs):
        if off % align:
            out.append(("FIELDS", f"{path}: byte {off} is not aligned to {align}"))
        if off < at:
            out.append(("FIELDS", f"{path}: byte {off} is inside the line before it, which ends at {at}"))
        elif off > at:
            out.append(("FIELDS", f"{name}: bytes {at} to {off} are in no line"))
        at = max(at, off + width)
    if at > size:
        out.append(("FIELDS", f"{name}: a line ends at {at}, the object's parameter at {size}"))
    elif at < size:
        out.append(("FIELDS", f"{name}: bytes {at} to {size} are in no line"))
    return out


def map_problems(name: str, m: dict | None, declared: str | None = None) -> list:
    """`declared`: the format that the symbol names, for a map inside a struct."""
    if m is None:
        return [("TMAP", f"{name}: a line this reader does not know")]
    if m["elem"] not in ELEM:
        return [("TMAP", f"{name}: element {m['elem']}")]
    out = []
    if not 1 <= len(m["dims"]) <= 5 or len(m["box"]) != len(m["dims"]):
        out.append(("TMAP", f"{name}: {len(m['dims'])} sizes, {len(m['box'])} box sides"))
    for d, b in zip(m["dims"], m["box"]):
        most = re.fullmatch(r"(\d+)|min\((\d+),(.*)\)", b)  # `min(16,rows)`: at most 16, and never over the size it names
        side = int(most[1] or most[2]) if most else 0
        # A box may go past the tensor's edge. A load finds zeros or NaNs there, as the map's `oob` says (PTX ISA 5.5.3.3). What a store does there no page of
        # NVIDIA's says: the manifest names it as a premise about the hardware (cuda_rebuild.py, past_edge_lines).
        if not 1 <= side <= 256 or (int(d) < side and not m["over"] if d.isdigit() else bool(most[3]) and most[3] != d):
            out.append(("TMAP", f"{name}: box side {b} over size {d}"))
    if m["filled"] and m["use"] == "write":
        out.append(("TMAP", f"{name}: a store is filled with nothing"))
    inner = int(m["box"][0]) * ELEM[m["elem"]] if m["box"][0].isdigit() else 0
    span = SPAN.get(m["swizzle"], 0)
    if inner == 0 or inner % 16 or span is not None and inner > span:
        out.append(("TMAP", f"{name}: innermost box side of {inner} bytes with swizzle {m['swizzle']}"))
    if declared is not None and FORMAT.get(declared) != m["elem"]:
        out.append(("TMAP", f"{name}: declared {declared}, the map's element {m['elem']}"))
    return out


def problems(text: str, table: str | None) -> list:
    """Every (code, why) of one entry: its manifest's text and its struct table's, None when it has none."""
    m, out = manifest(text), []
    if not m["abi"] and not m["params"]:  # a library call, or an image that lists names alone
        return []
    if len(m["params"]) != len(m["abi"]):
        return [("KIND", f"{len(m['params'])} parameters, {len(m['abi'])} abi lines")]
    rows = [x.split() for x in (table or "").splitlines() if x.strip() and not x.startswith("#")]
    pointers = [w for w in rows if w[0] == "field" and w[3:4] == ["ptr"]]
    said = [w for w in pointers if len(w) == LINE["field"] + 2 and w[2].isdigit() and MULTIPLE.fullmatch(w[5]) and w[6] in REACH]
    out += [("FIELDS", f"a line this reader does not know: {' '.join(w)}") for w in rows if w not in said
            and (len(w) != LINE.get(w[0]) or not w[2].isdigit() or w[0] == "pad" and not w[3].isdigit())]
    if said:
        out += [("FIELDS", f"{w[4]}: no multiple and reach, and other pointers of the table have them")
                for w in pointers if len(w) == LINE["field"]]
    if out:
        return out
    structs = {p[0]: size for p, (_, size) in zip(m["params"], m["abi"]) if STRUCT.fullmatch(p[1])}
    out += [("SIZE", f"the table has a line of {name}, which is no struct parameter of the entry")
            for name in sorted({w[1] for w in rows} - set(structs))]
    left = list(structs.values())
    for n in stated_sizes(table or ""):
        if n in left:
            left.remove(n)
        else:
            out.append(("SIZE", f"the table says {n} bytes, no struct parameter left in the object has that size"))
    out += [("TMAP", f"{name}: more than one family tmap line") for name in m["twice"]]
    used = set()
    for (name, kind, *rest), (_, size) in zip(m["params"], m["abi"]):
        by_value = STRUCT.fullmatch(kind)
        want = int(by_value[1] or rest[0]) if by_value else WIDTH.get(kind)
        if want != size:
            out.append(("KIND", f"{name}: {kind} is {want} bytes, the object's parameter {size}"))
        fields = [(int(w[2]), w[3], w[4]) for w in rows if w[:2] == ["field", name]]
        pads = [(int(w[2]), int(w[3])) for w in rows if w[:2] == ["pad", name]]
        opaque = [int(w[2]) for w in rows if w[:2] == ["opaque", name]]
        if name in structs and opaque:
            if len(opaque) > 1 or fields or pads:
                out.append(("FIELDS", f"{name}: an opaque line beside another line of the parameter"))
            out += [("SIZE", f"{name}: opaque, {n} bytes, the object's parameter {size}") for n in opaque if n != size]
        elif name in structs and (fields or pads):
            out += struct_problems(name, size, fields, pads)
        elif name in structs:
            out.append(("FIELDS", f"{name}: a struct of {size} bytes with no field line and no opaque line"))
        if kind == "tmap" and name not in m["maps"]:
            out.append(("TMAP", f"{name}: a tensor map without its family tmap line"))
        elif kind == "tmap" and m["maps"][name] and m["maps"][name]["at"]:
            out.append(("TMAP", f"{name}: a parameter's own map and a map inside {m['maps'][name]['at'][0]} have this name"))
        elif kind == "tmap":
            used.add(name)
            out += map_problems(name, m["maps"][name])
            if rest != [MAP_MULTIPLE]:
                out.append(("TMAP", f"{name}: the parameter's line says {' '.join(rest)}, a map's address is a multiple of {MAP_MULTIPLE}"))
        stated = {t["at"] for t in m["maps"].values() if t}
        out += [("TMAP", f"{path}: a tensor map at byte {off} of {name} without its family tmap line")
                for off, k, path in fields if k == "tmap" and (name, off) not in stated and m["maps"].get(path, "") is not None]
        for path, t in m["maps"].items():
            if t and t["at"] and t["at"][0] == name:
                used.add(path)
                if (t["at"][1], "tmap") not in {(o, k) for o, k, _ in fields}:
                    out.append(("TMAP", f"{path}: no tensor-map field at byte {t['at'][1]} of {name}"))
                if len(m["elems"]) == 1:
                    out += map_problems(path, t, m["elems"][0])
                else:
                    out.append(("TMAP", f"{path}: the symbol names {len(m['elems'])} element types, not one"))
    out += [("TMAP", f"{p}: " + ("belongs to no parameter" if t else "a line this reader does not know")) for p, t in m["maps"].items() if p not in used]
    integers = {(w[0], 0) for w in m["params"] if w[1] in INTEGERS} | {(w[1], int(w[2])) for w in rows if w[0] == "field" and w[3] in INTEGERS}
    for name, at in m["carries"].items():
        if None in at:
            out.append(("CARRY", f"a line this reader does not know: {name}"))
        elif len(at) > 1:
            out.append(("CARRY", f"{name}: {len(at)} carry lines"))
        elif at[0] not in integers:
            out.append(("CARRY", f"{name}: no integer at byte {at[0][1]} of {at[0][0]}"))
    names = set().union(*(t["names"] for t in m["maps"].values() if t))
    return out + [("CARRY", f"{name}: a size of a map, and no line says which argument holds it") for name in sorted(names - set(m["carries"]))]


# (name, code, entry, 0 for the manifest or 1 for the table, the text to change, its replacement; None: the whole file
# taken away).
MLA, GEMM, FA3 = "flashmla_decode_bf16_d576", "dg1d2d_n2048_k2048_b128x128_s5_c1", "fa3_fwd_hd256_bf16_paged_split_causal"
TF32 = "hc_tf32_bf16_h4096_s4"
M64 = "fa3_fwd_hd128_bf16_paged_causal_m64"
TOPK, CAR = "vllm034_topk_softmax_bf16_e64", "car_1stage_bf16_w2"
GDN = "fi_gdn_prefill_rows_bf16"
PLANTED = [
    ("a field left out", "FIELDS", MLA, 1, "field params 8 i32 params.q_seq_per_hk\n", ""),
    ("the last member left out", "FIELDS", MLA, 1, "field params 232 ptr params.stream 1 range32\n", ""),
    ("a pointer at byte 44", "FIELDS", MLA, 1, "field params 44 f32 params.scale_softmax_log2\nfield params 48 ptr params.q_ptr 16 range32\n",
     "field params 44 ptr params.q_ptr 16 range32\nfield params 52 f32 params.scale_softmax_log2\n"),
    ("two fields on one byte", "FIELDS", MLA, 1, "field params 4 i32", "field params 0 i32 again\nfield params 4 i32"),
    ("an i64 where the header has an i32", "FIELDS", MLA, 1, "field params 24 i32", "field params 24 i64"),
    ("a field past the end", "FIELDS", MLA, 1, "field params 232 ptr params.stream 1 range32\n",
     "field params 232 ptr params.stream 1 range32\nfield params 240 ptr past 1 range32\n"),
    ("the end of a nested struct left out", "FIELDS", FA3, 1, "pad params 1984 64\n", ""),
    ("a struct that is never read, its last bytes in no line", "FIELDS", GDN, 1, "pad tma_tensor_k 8 4\n", ""),
    ("a struct that is never read, in one line for all", "FIELDS", GDN, 1, "pad tma_tensor_k 0 8\npad tma_tensor_k 8 4\n", "pad tma_tensor_k 0 12\n"),
    ("a pad over a field", "FIELDS", FA3, 1, "pad params 1984 64", "pad params 1976 72"),
    ("a pointer without its two words beside others that have them", "FIELDS", M64, 1, "mainloop.ptr_K 16 index64", "mainloop.ptr_K"),
    ("a pointer without its multiple", "FIELDS", M64, 1, "mainloop.ptr_K 16 index64", "mainloop.ptr_K index64"),
    ("a pointer without its reach", "FIELDS", M64, 1, "mainloop.ptr_K 16 index64", "mainloop.ptr_K 16"),
    ("a pointer's two words exchanged", "FIELDS", M64, 1, "mainloop.ptr_K 16 index64", "mainloop.ptr_K index64 16"),
    ("another word for the reach", "FIELDS", M64, 1, "mainloop.ptr_K 16 index64", "mainloop.ptr_K 16 index32"),
    ("a multiple that is no power of two", "FIELDS", M64, 1, "mainloop.ptr_K 16 index64", "mainloop.ptr_K 12 index64"),
    ("a pointer at no number", "FIELDS", M64, 1, "field params 104 ptr mainloop.ptr_K", "field params bad ptr mainloop.ptr_K"),
    ("the two words on a number", "FIELDS", M64, 1, " i64 mainloop.stride_K.0", " i64 mainloop.stride_K.0 8 index64"),
    ("a struct of another size", "KIND", MLA, 0, "param params b240", "param params b248"),
    ("a table for another size", "SIZE", MLA, 1, "structs, 240 bytes", "structs, 256 bytes"),
    ("a table for another size", "SIZE", CAR, 1, "(128 bytes)", "(256 bytes)"),
    ("a second size that is wrong", "SIZE", MLA, 1, "structs, 240 bytes", "structs, 240 bytes, 1160 bytes"),
    ("a struct whose table is missing", "FIELDS", TOPK, 1, "", None),
    ("a struct whose table is missing", "FIELDS", CAR, 1, "", None),
    ("an opaque line of another size", "SIZE", TOPK, 1, "field routed_scaling_factor 0 f64 routed_scaling_factor\n",
     "opaque routed_scaling_factor 4\n"),
    ("a map at a byte that holds none", "TMAP", MLA, 0, "family tmap tma_params.tma_O",
     "family tmap extra bf16 dims 64 strides packed box 64 swizzle 128b l2 128b in tma_params 384 read\nfamily tmap tma_params.tma_O"),
    ("a map inside a struct without its line", "TMAP", MLA, 0, "family tmap tma_params.tma_K", "family no-tmap tma_params.tma_K"),
    ("a map without its line", "TMAP", GEMM, 0, "family tmap tensor_map_a", "family no-tmap tensor_map_a"),
    ("a map whose address may be any", "TMAP", GEMM, 0, "param tensor_map_a tmap 16", "param tensor_map_a tmap 1"),
    ("a map that does not say its use", "TMAP", GEMM, 0, "swizzle none l2 256b read", "swizzle none l2 256b"),
    ("a map in a struct that does not say its use", "TMAP", MLA, 0, "in tma_params 896 write", "in tma_params 896"),
    ("another word for the use", "TMAP", MLA, 0, "in tma_params 896 write", "in tma_params 896 writes"),
    ("a size that no argument holds", "CARRY", GEMM, 0, "family carry rows in shape_m 0\n", ""),
    ("a size that two arguments hold", "CARRY", GEMM, 0, "family carry rows in shape_m 0", "family carry rows in shape_m 0\nfamily carry rows in shape_n 0"),
    ("a size held by a pointer", "CARRY", GEMM, 0, "family carry rows in shape_m 0", "family carry rows in sfb 0"),
    ("a size held past its parameter", "CARRY", GEMM, 0, "family carry rows in shape_m 0", "family carry rows in shape_m 4"),
    ("a size in the other struct", "CARRY", MLA, 0, "family carry nb in tma_params 388", "family carry nb in params 388"),
    ("a carry line without its byte", "CARRY", MLA, 0, "family carry b in tma_params 12", "family carry b in tma_params 12\nfamily carry b tma_params"),
    ("two lines of one map", "TMAP", GEMM, 0, "family tmap tensor_map_a",
     "family tmap tensor_map_a u8 dims 4096 rows strides packed box 128 128 swizzle 128b l2 256b read\nfamily tmap tensor_map_a"),
    ("a parameter with the name of a map inside a struct", "TMAP", MLA, 0, "abi 240 1152",
     "abi 240 1152\nparam tma_params.tma_Q.tma_desc tmap 16\nabi 1392 128"),
    ("a map inside a struct of another element", "TMAP", MLA, 0, "tma_Q.tma_desc bf16", "tma_Q.tma_desc u8"),
    ("an element that the hardware has not", "TMAP", GEMM, 0, "family tmap tensor_map_d bf16", "family tmap tensor_map_d i4"),
    ("a map with a side too few", "TMAP", GEMM, 0, "tensor_map_a u8 dims 2048 rows strides packed box 128 128",
     "tensor_map_a u8 dims 2048 rows strides packed box 128"),
    ("a box wider than the size", "TMAP", GEMM, 0, "dims mul(ceil(rows,4),4) 16 strides packed box 128 1",
     "dims mul(ceil(rows,4),4) 16 strides packed box 128 32"),
    ("a load past the edge that does not say so", "TMAP", TF32, 0, "l2 256b oob zero read", "l2 256b read"),
    ("a store past the edge without its premise", "TMAP", TF32, 0, "provenance premise tensor_map_d: a store writes nothing", "provenance note tensor_map_d: a store writes nothing"),
    ("a fill that the hardware has not", "TMAP", TF32, 0, "l2 256b oob zero read", "l2 256b oob one read"),
    ("a store that is filled", "TMAP", TF32, 0, "64 1 swizzle 128b l2 256b write", "64 1 swizzle 128b l2 256b oob zero write"),
    ("a box wider than its swizzle", "TMAP", GEMM, 0, "tensor_map_d bf16 dims 2048 rows strides packed box 64 128",
     "tensor_map_d bf16 dims 2048 rows strides packed box 128 128"),
    ("a number of another width", "KIND", GEMM, 0, "param shape_n u32", "param shape_n u64"),
]


def planted(texts: dict) -> list:
    """One (name, code, entry, refused) a planted fault; `texts` holds each manifest's and table's text by the manifest's
    path. A fault counts as refused only when one manifest has the entry's name, the entry has no finding without the
    fault, the change was made and its one finding has the fault's code."""
    out = []
    for name, code, entry, which, old, new in PLANTED:
        found = [t for path, t in texts.items() if path.stem == entry]
        t = list(found[0]) if len(found) == 1 else ["", None]
        clean = len(found) == 1 and not problems(*t)
        made = t[which] is not None and old in t[which]
        if made:
            t[which] = None if new is None else t[which].replace(old, new, 1)
        out.append((name, code, entry, clean and made and [c for c, _ in problems(*t)] == [code]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kernels", nargs="+", type=Path)
    ap.add_argument("--controls", action="store_true", help="plant each fault; every one must be refused")
    a = ap.parse_args(argv)
    texts, bad, entries, fields, opaque, maps = {}, 0, 0, 0, 0, 0
    for path, root in sorted((p, d) for d in a.kernels for p in d.rglob("*.manifest")):
        texts[path] = text, table = path.read_text(), table_of(path, root)
        m = manifest(text)
        if m["abi"]:
            entries += 1
            fields += len(re.findall(r"^field ", table or "", re.M))
            opaque += len(re.findall(r"^opaque ", table or "", re.M))
            maps += len(m["maps"])
        for code, why in problems(text, table):
            bad += 1
            print(f"FAIL {path}: {code}: {why}")
    faults = planted(texts) if a.controls else []
    for name, code, entry, ok in faults:
        print(f"{'CONTROL' if ok else 'VOID'} {entry}: {name} {'refused' if ok else 'NOT refused'} ({code})")
    void = sum(not ok for *_, ok in faults)
    print(f"struct_witness: {entries} entries, {fields} fields, {opaque} opaque structs, {maps} tensor maps, "
          f"{bad} findings, {len(faults) - void} controls refused, {void} void")
    return int(bool(bad or void or not entries))


if __name__ == "__main__":
    sys.exit(main())
