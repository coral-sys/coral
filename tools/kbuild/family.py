"""Own-kernel `.family` files: check each entry against its kernel source and compiled object; write its manifest.

A `.family` file says what each parameter of a model's own CUDA/HIP kernels means (sizes infix here, prefix in the
manifest). For every entry this tool, fail closed:

- parses the file strictly: only `entry`, `dims`, `grid`, `block`, `param`, `rel`, `derive` and `end`; every entry declares
  one `grid` and one `block X [Y Z]` (positive decimals; `block X` is X 1 1), and any other directive is refused;
- refuses a name a size uses that is neither a declared dim nor an integer `#define` / `constexpr` of the source
  (such a constant is replaced by its value in the manifest, so the literal is build-checked by construction);
- finds the entry's `extern "C" __global__` definition in the macro-expanded source (`cpp`; a local `#include "NAME"`
  is inlined from the source's directory first, so a shared header's kernels are the source's, and a `<system>` include
  is dropped);
- checks the parameter names and order against the definition (a `tag` parameter stands for the four `TAG` words,
  `tag_id tag_decl tag_launch tag_parts`), and pointer-ness and width against each kind;
- reads the entry's launch bound and parameter words from the compiled object the driver loads, never from source
  annotations. A cubin (`nvcc -cubin`, CUDA ELF ABI 8): the kernel's `.nv.info.<entry>` EIATTR_MAX_THREADS, or, when
  the kernel has none (no `__launch_bounds__`), the architecture's threads-per-block maximum, which is what the driver
  enforces; its parameters are the EIATTR_KPARAM_INFO records, which must tile the parameter bank exactly. An hsaco
  (an AMDGPU ELF code object, or hipcc's ROCm 7 offload bundle, whose one gfx90a entry is read): the kernel's
  metadata note `.max_flat_workgroup_size` and its explicit `.args`. Any malformed or missing record is refused,
  never defaulted;
- refuses a kernel of a cubin that may store to a variable of its own module, of which every launch on the GPU shares one
  copy (`module_memory`): two such launches side by side would see each other's words;
- refuses a binary whose parameter words differ from the declared ones in count or size, a source
  `__launch_bounds__` that disagrees with the binary's bound, a block of more threads than the bound, and a block
  other than the exact one the binary requires, if it records one (EIATTR_REQNTID; `.reqd_workgroup_size`);
- `param NAME alias TARGET` and `param NAME alias_opt TARGET` (an optional alias: null, or TARGET itself): TARGET must
  be an earlier readwrite `buf` or `opt`;
- `derive DIM page_stride WORD`: dimension DIM is the page slot stride, in elements of WORD's element type, of the KV
  pool view a launch binds to WORD; WORD must be a `buf` parameter (not `opt`, not `peer`) of layout `paged_kv` and DIM
  a declared dim; one dim may stride several words (a K and a V cache), each (DIM, WORD) pair at most once. Every launch is refused unless the dim it passes is that stride, so no call
  site can hand the kernel a stride other than its pool's;
- writes one `coral-code-object 1` manifest per entry (`manifest`, the one emitter; read by the verified Rust
  `parse_manifest`):

      coral-code-object 1
      entry NAME
      symbol NAME
      target cuda:sm_NN:32 | hip:gfxNNN:64        # from the binary
      code-sha256 HEX                              # SHA-256 of BINARY as given (the bytes boot loads)
      block XxYxZ                                  # the entry's block
      shared 0                                     # no dynamic shared memory
      family dims D1 D2 ...
      family grid X Y Z
      family launch_bounds N                       # the binary's bound; the block is within it
      family param ...                             # the entry's params, in order
      family rel ...
      family derive DIM page_stride WORD           # after the rels
      family end
      abi OFFSET SIZE                              # the binary's parameters, in order (boot checks them against
                                                   # the words the family param lines pack)
      provenance ...                               # with --image-manifest: the image's build record, verbatim

  with constants replaced, comments dropped and every size in prefix form (`to_prefix`: `a+b` is `add(a,b)`, `a-b`
  `sub(a,b)`, `a*b` `mul(a,b)`, `ceil(P/Q)` `ceil(P,Q)`, `min`/`max`/`mod` keep their name; left-associative).

With `--image-manifest PATH` (the binary's own image manifest, which `tools/kbuild/cuda_rebuild.py` writes when it
builds the image: `std/kernels/h100/images/manifests/<image>.manifest`), every entry's manifest ends with that
manifest's `provenance` lines, verbatim (source, compiler command, build image), so each entry records how its code
object was built (`provenance compiler`, which the kernel verifiers' fast-math scan reads). Refused unless that
manifest's `code-sha256` and `target` are the binary's and it has a `provenance compiler` line: the record copied is
the one of these bytes.

`--out DIR` owns exactly the files its own `MANIFESTS.rs` lists there, so a directory may also hold other manifests:
the family's previous output is the set the existing `DIR/MANIFESTS.rs` lists (refused unless that file is this tool's
form), and a listed manifest whose entry is gone is deleted. `--copies DIR` names a directory of verbatim copies of
some of the family's manifests (test fixtures): each `DIR/<entry>.manifest` of a generated entry is rewritten with it,
and a copy of an entry the family no longer has is refused (its reader must change first). `--compare` writes
nothing: it lists every file `--out` / `--copies` would change and exits 1 if there is one. `model_images.sh` runs
this for every own-kernel image after building it (compare mode, or `--write`): one command regenerates every family
manifest from the image's bytes and build record.

**Onboarded kernels** (`--triton BUILD_MANIFESTS BINARIES`): a vendor kernel adopted verbatim (a Triton kernel, or a HIP
template instance such as vLLM's wvSplitK) is built one code object per entry and named by the kernel's own symbol. Each
entry's signature is then its build manifest's (`BUILD_MANIFESTS/<entry>.manifest`, written by the onboarding build: its
`param NAME TYPE ALIGN` lines (a pointer's optionally followed by `range32`, the build's 32-bit offset hint) in the
kernel's argument order, `ptr`/`null` a pointer, `i64`/`i32` a signed integer, `f32` a float) and its integer `const`
lines stand for the source's constants; its binary is `BINARIES/<entry>.hsaco` or `<entry>.cubin`, checked as above. The
manifest written keeps the build manifest's `symbol` (the kernel's own name) and `shared` (Triton's kernels take their
shared memory as dynamic shared memory at launch). Every manifest written, own or onboarded, states the code object's
`abi` lines after its family lines (its parameters, read from the object; an onboarded kernel's build manifest's `abi` lines, when it has
them, must be the same), which boot checks against the words the `family param` lines pack. A pointer the build compiled
with 32-bit offsets (`range32`) must span fewer than 2^31 bytes at its largest: its size at the upper bounds the entry's
relations state for its dims (`AtMost`/`Less`), times the element width; a span over an unbounded dim is refused. The
binder checks those relations at every launch.

Usage: `python3 -I family.py FAMILY SOURCE BINARY [--out DIR [--copies DIR] [--compare]] [--image-manifest PATH]`, or
`python3 -I family.py FAMILY --triton BUILD_MANIFESTS BINARIES [--out DIR [--copies DIR] [--compare]]`
(without `--out` it only checks). Stdlib only. This tool writes manifests; the ones it reads are `--image-manifest`'s,
for its pin and its provenance lines, and `--out`'s `MANIFESTS.rs`, for the names it owns.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass, field

# The four words the `TAG` macro declares, which one `tag` parameter stands for.
TAG_WORDS = ("tag_id", "tag_decl", "tag_launch", "tag_parts")
KINDS = ("tag", "buf", "opt", "peer", "peer_opt", "alias", "alias_opt", "i32", "i64", "u32", "u64", "given32",
         "given_int", "null")
ROLES = ("read", "write", "readwrite")
DTYPES = ("bf16", "f16", "f32", "fp8e4m3", "i32", "i64", "tf32", "u32", "u64", "u8")
LAYOUTS = ("contiguous", "row_major", "paged_kv")
RELATIONS = {"AtMost": 2, "AtLeast": 2, "Eq": 2, "Less": 2, "Divides": 2, "In": 2, "PowerOfTwo": 1}
FUNCTIONS = ("ceil", "min", "max", "mod")
# Scalar widths: kind -> the C types it may be declared as.
SCALAR_TYPES = {
    "i32": {"int", "int32_t"},
    "u32": {"unsigned", "unsigned int", "uint32_t"},
    "i64": {"i64", "long long", "int64_t", "long"},
    "u64": {"u64", "unsigned long long", "uint64_t", "size_t"},
    # A given float (eps, scale): packed as its bits, any value.
    "given32": {"float"},
    # A given signed integer (a window, a pass counter): range-checked at launch against `given_int LO HI`.
    "given_int": {"int", "int32_t"},
}


class FamilyError(Exception):
    """A refusal, with the file and line it is about."""


@dataclass
class Entry:
    name: str
    line: int
    dims: list[str] = field(default_factory=list)
    grid: list[str] = field(default_factory=list)
    block: tuple[int, int, int] | None = None  # the launch block, (x, y, z)
    params: list[tuple[int, list[str]]] = field(default_factory=list)  # (line, tokens after `param`)
    rels: list[tuple[int, list[str]]] = field(default_factory=list)  # (line, tokens after `rel`)
    derives: list[tuple[int, list[str]]] = field(default_factory=list)  # (line, tokens after `derive`)


def parse_family(text: str, path: str = "<family>") -> list[Entry]:
    """The entries of a `.family` file, strictly."""
    entries: list[Entry] = []
    cur: Entry | None = None
    seen: set[str] = set()
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        where = f"{path}:{n}"
        head = toks[0]
        if cur is None:
            if head != "entry" or len(toks) != 2:
                raise FamilyError(f"{where}: expected `entry NAME`, got {line!r}")
            if toks[1] in seen:
                raise FamilyError(f"{where}: entry {toks[1]} repeated")
            seen.add(toks[1])
            cur = Entry(toks[1], n)
            continue
        if head == "dims":
            if cur.dims or cur.grid or cur.params:
                raise FamilyError(f"{where}: `dims` must come first, once")
            cur.dims = toks[1:]
            if len(set(cur.dims)) != len(cur.dims):
                raise FamilyError(f"{where}: a dim is declared twice")
        elif head == "grid":
            if len(toks) != 4 or cur.grid:
                raise FamilyError(f"{where}: expected one `grid X Y Z`")
            cur.grid = toks[1:]
        elif head == "block":
            if len(toks) not in (2, 4) or cur.block is not None:
                raise FamilyError(f"{where}: expected one `block X` or `block X Y Z`")
            dims = [block_dim(t, where) for t in toks[1:]]
            cur.block = (dims[0], 1, 1) if len(dims) == 1 else tuple(dims)
        elif head == "param":
            cur.params.append((n, toks[1:]))
        elif head == "rel":
            if cur.derives:
                raise FamilyError(f"{where}: `rel` lines come before the `derive` lines")
            cur.rels.append((n, toks[1:]))
        elif head == "derive":
            cur.derives.append((n, toks[1:]))
        elif head == "built":
            # A whole number that stands in the kernel's compiled text: the contract table takes it (tools/contract-scaffold, declared.rs).
            # `built ROWS_MOST` has the number of the entry's `rel AtMost rows N`.
            if toks[1:] != ["ROWS_MOST"] and not (len(toks) == 3 and toks[1].isidentifier() and toks[2].isdecimal()):
                raise FamilyError(f"{where}: expected `built NAME NUMBER` or `built ROWS_MOST`, got {line!r}")
        elif head == "end" and len(toks) == 1:
            if not cur.grid:
                raise FamilyError(f"{where}: entry {cur.name} has no `grid`")
            if cur.block is None:
                raise FamilyError(f"{where}: entry {cur.name} has no `block`")
            entries.append(cur)
            cur = None
        else:
            raise FamilyError(f"{where}: unknown directive {head!r}")
    if cur is not None:
        raise FamilyError(f"{path}: entry {cur.name} has no `end`")
    return entries


def block_dim(t: str, where: str) -> int:
    """A block extent: a canonical positive decimal (no sign, no leading zeros)."""
    if not re.fullmatch(r"[1-9][0-9]*", t):
        raise FamilyError(f"{where}: block extent {t!r} is not a positive decimal integer")
    return int(t)


_TOKEN = re.compile(r"\s*(\d+|[A-Za-z_]\w*|[-+*/(),])")


def size_names(t: str, relation: bool, where: str) -> list[str]:
    """The names size token `t` uses (not function names), checking its syntax; `relation` admits `mod` and `-`."""
    pos, toks = 0, []
    while pos < len(t):
        m = _TOKEN.match(t, pos)
        if not m:
            raise FamilyError(f"{where}: size {t!r}: unexpected {t[pos:]!r}")
        toks.append(m.group(1))
        pos = m.end()
    names: list[str] = []
    i = 0

    def term() -> None:
        nonlocal i
        if i >= len(toks):
            raise FamilyError(f"{where}: size {t!r} ends early")
        tk = toks[i]
        if tk == "(":
            i += 1
            total()
            expect(")")
        elif tk.isdigit():
            i += 1
        elif tk in FUNCTIONS and i + 1 < len(toks) and toks[i + 1] == "(":
            if tk == "mod" and not relation:
                raise FamilyError(f"{where}: size {t!r}: mod is for relations only")
            i += 2
            total()
            expect("/" if tk == "ceil" else ",")
            total()
            expect(")")
        elif re.fullmatch(r"[A-Za-z_]\w*", tk):
            names.append(tk)
            i += 1
        else:
            raise FamilyError(f"{where}: size {t!r}: unexpected {tk!r}")

    def product() -> None:
        nonlocal i
        term()
        while i < len(toks) and toks[i] == "*":
            i += 1
            term()

    def total() -> None:
        nonlocal i
        product()
        while i < len(toks) and toks[i] in "+-":
            if toks[i] == "-" and not relation:
                raise FamilyError(f"{where}: size {t!r}: subtraction is for relations only")
            i += 1
            product()

    def expect(c: str) -> None:
        nonlocal i
        if i >= len(toks) or toks[i] != c:
            raise FamilyError(f"{where}: size {t!r}: expected {c!r}")
        i += 1

    total()
    if i != len(toks):
        raise FamilyError(f"{where}: size {t!r}: trailing {toks[i:]}")
    return names


def to_prefix(t: str) -> str:
    """Size `t` (infix, syntax-checked by `size_names`, constants replaced) in the manifest's prefix form: `a+b` is
    `add(a,b)`, `a-b` `sub(a,b)`, `a*b` `mul(a,b)`, `ceil(P/Q)` `ceil(P,Q)`, `min(a,b)`/`max(a,b)`/`mod(a,b)` keep their
    name, parentheses go; `+`, `-` and `*` are left-associative, `*` binding tighter."""
    toks, pos = [], 0
    while pos < len(t):
        m = _TOKEN.match(t, pos)
        if not m:
            raise FamilyError(f"size {t!r}: unexpected {t[pos:]!r}")
        toks.append(m.group(1))
        pos = m.end()
    i = 0

    def take(c: str) -> None:
        nonlocal i
        if i >= len(toks) or toks[i] != c:
            raise FamilyError(f"size {t!r}: expected {c!r}")
        i += 1

    def term() -> str:
        nonlocal i
        if i >= len(toks):
            raise FamilyError(f"size {t!r} ends early")
        tk = toks[i]
        if tk == "(":
            i += 1
            e = total()
            take(")")
            return e
        if tk in FUNCTIONS and i + 1 < len(toks) and toks[i + 1] == "(":
            i += 2
            a = total()
            take("/" if tk == "ceil" else ",")
            b = total()
            take(")")
            return f"{tk}({a},{b})"
        if tk.isdigit() or re.fullmatch(r"[A-Za-z_]\w*", tk):
            i += 1
            return tk
        raise FamilyError(f"size {t!r}: unexpected {tk!r}")

    def product() -> str:
        nonlocal i
        e = term()
        while i < len(toks) and toks[i] == "*":
            i += 1
            e = f"mul({e},{term()})"
        return e

    def total() -> str:
        nonlocal i
        e = product()
        while i < len(toks) and toks[i] in ("+", "-"):
            op = "add" if toks[i] == "+" else "sub"
            i += 1
            e = f"{op}({e},{product()})"
        return e

    out = total()
    if i != len(toks):
        raise FamilyError(f"size {t!r}: trailing {toks[i:]}")
    return out


@dataclass
class Kernel:
    name: str
    bounds: str | None
    params: list[tuple[str, str]]  # (C type without the name, name)


_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+\(?\s*(\d+)\s*\)?\s*(?://.*)?$", re.M)
_CONSTEXPR = re.compile(r"\bconstexpr\s+(?:static\s+)?(?:int|unsigned|long long|i64|u64|uint32_t|int64_t)\s+([A-Za-z_]\w*)\s*=\s*(\d+)\s*;")
# A kernel may carry `__launch_bounds__(...)` and `__maxnreg__(...)` (a register cap, which says nothing about the block),
# in either order, between `void` and its name.
_ENTRY = re.compile(r'extern\s+"C"\s+__global__\s+void\s+'
                    r'(?:__maxnreg__\s*\(\s*[^)]*?\s*\)\s+)?'
                    r'(?:__launch_bounds__\s*\(\s*([^)]*?)\s*\)\s+)?'
                    r'(?:__maxnreg__\s*\(\s*[^)]*?\s*\)\s+)?'
                    r'([A-Za-z_]\w*)\s*\(')


def constants(source: str) -> dict[str, int]:
    """The source's integer constants: object-like `#define NAME N` and `constexpr <int type> NAME = N;`."""
    out: dict[str, int] = {}
    for rx in (_DEFINE, _CONSTEXPR):
        for m in rx.finditer(source):
            out.setdefault(m.group(1), int(m.group(2)))
    return out


_LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def with_local_includes(source: str, directory: str, stack: frozenset[str] = frozenset()) -> str:
    """The source with each `#include "NAME"` replaced by NAME's text, recursively, as the compiler reads it: NAME is
    resolved against the directory of the file that includes it (`directory` for the top source), and a header reached
    twice is inlined twice (its include guard, if any, keeps one copy). A model's kernel source and the shared headers
    it includes, such as `rule_pick.cuh`, are one translation unit; a `<system>` include stays and is dropped by
    [`expand`]. Refused: a quoted include whose file does not exist and an include cycle."""
    def one(m: re.Match) -> str:
        name = m.group(1)
        path = os.path.normpath(os.path.join(directory, name))
        if not os.path.isfile(path):
            raise FamilyError(f'#include "{name}": no such file beside the source ({directory})')
        real = os.path.realpath(path)
        if real in stack:
            raise FamilyError(f'#include "{name}": an include cycle')
        with open(path) as f:
            return with_local_includes(f.read(), os.path.dirname(path), stack | {real})
    return _LOCAL_INCLUDE.sub(one, source)


def expand(source: str, cpp: str = "cpp") -> str:
    """The source with its macros expanded (`cpp`; includes and pragmas dropped, nothing predefined)."""
    kept = "\n".join("" if re.match(r"\s*#\s*(include|pragma)\b", l) else l for l in source.splitlines())
    r = subprocess.run([cpp, "-P", "-undef", "-nostdinc", "-w", "-x", "c++", "-"], input=kept, capture_output=True,
                       text=True)
    if r.returncode != 0:
        raise FamilyError(f"cpp failed: {r.stderr.strip()[:400]}")
    return r.stdout


def kernels(expanded: str) -> dict[str, Kernel]:
    """Every `extern "C" __global__` definition of the expanded source: its launch bounds and parameters."""
    out: dict[str, Kernel] = {}
    for m in _ENTRY.finditer(expanded):
        depth, i = 1, m.end()
        while depth and i < len(expanded):
            depth += {"(": 1, ")": -1}.get(expanded[i], 0)
            i += 1
        params = []
        for p in (q.strip() for q in expanded[m.end():i - 1].split(",")):
            if not p:
                continue
            pm = re.fullmatch(r"(.*?)\s*\b([A-Za-z_]\w*)", p)
            if not pm:
                raise FamilyError(f"kernel {m.group(2)}: cannot read parameter {p!r}")
            params.append((" ".join(pm.group(1).split()), pm.group(2)))
        out[m.group(2)] = Kernel(m.group(2), m.group(1), params)
    return out


def bounds_value(expr: str, consts: dict[str, int], where: str) -> int:
    """The launch bounds' threads per block (its first argument; a second, the minimum blocks per multiprocessor, is
    not the block): a literal, a constant, or a product of those."""
    threads = expr.split(",")[0]
    total = 1
    for part in threads.replace("(", " ").replace(")", " ").split("*"):
        p = part.strip()
        if p.isdigit():
            total *= int(p)
        elif p in consts:
            total *= consts[p]
        else:
            raise FamilyError(f"{where}: __launch_bounds__({expr}) is not a literal or a source constant")
    return total


# ---- The compiled object: each entry's launch bound and parameter sizes, read from the binary the driver loads. ----

EM_CUDA, EM_AMDGPU = 190, 224
SHT_SYMTAB, SHT_RELA, SHT_NOTE, SHT_REL, SHT_CUDA_INFO = 2, 4, 7, 9, 0x70000000
STT_FUNC, STT_OBJECT, STO_CUDA_ENTRY = 2, 1, 0x10
# The CUDA ELF ABIs read (e_ident[EI_OSABI], e_ident[EI_ABIVERSION]) and where each keeps the SM number in e_flags:
# 0x41/8 (nvcc of CUDA 12.8 and later) bits 8..15; 0x33/7 (older ptxas, such as the one Triton bundles) bits 0..7.
# Any other ABI is refused (fail closed: its e_flags layout is not known here).
CUDA_ELF_ABIS = {(0x41, 8): 8, (0x33, 7): 0}
# The most threads per block each architecture's driver admits (a kernel without EIATTR_MAX_THREADS gets this bound).
CUDA_MAX_THREADS = {75: 1024, 80: 1024, 86: 1024, 87: 1024, 88: 1024, 89: 1024, 90: 1024, 100: 1024, 103: 1024,
                    110: 1024, 120: 1024, 121: 1024}
# AMDGPU code object versions 4, 5 and 6 (e_ident[EI_ABIVERSION] 2, 3, 4); every gfx9+ target admits 1024 work-items.
AMDGPU_ABIS = (2, 3, 4)
AMDGPU_MAX_FLAT = 1024
NT_AMDGPU_METADATA = 32
# .nv.info record formats (EIFMT_*): NVAL, BVAL and HVAL are 4-byte records; SVAL has a u16 size and that many bytes.
EIFMT_NVAL, EIFMT_BVAL, EIFMT_HVAL, EIFMT_SVAL = 1, 2, 3, 4
# The .nv.info attributes (EIATTR_*) this tool reads; every other record is parsed for its length and skipped.
EIATTR_PARAM_CBANK, EIATTR_MAX_THREADS, EIATTR_REQNTID = 0x0A, 0x05, 0x10
EIATTR_KPARAM_INFO, EIATTR_CBANK_PARAM_SIZE = 0x17, 0x19


@dataclass
class BinKernel:
    """An entry as the compiled object has it: the most threads per block the driver admits, and its parameters'
    sizes in bytes, in order (explicit parameters only)."""

    name: str
    bound: int
    bound_source: str  # "EIATTR_MAX_THREADS", "sm_NN maximum" or ".max_flat_workgroup_size"
    param_sizes: list[int]
    # The exact block the kernel requires, if it records one (EIATTR_REQNTID; `.reqd_workgroup_size`), and its name.
    required: tuple[int, int, int] | None = None
    required_source: str = ""
    # Each explicit parameter's byte offset, in order (the manifest's `abi` lines, with `param_sizes`).
    param_offsets: list[int] = field(default_factory=list)


def _u(fmt: str, data: bytes, off: int, what: str) -> tuple:
    if off < 0 or off + struct.calcsize(fmt) > len(data):
        raise FamilyError(f"{what}: truncated (offset {off})")
    return struct.unpack_from(fmt, data, off)


class Elf:
    """A little-endian ELF64 file's sections and symbols, every offset bounds-checked."""

    def __init__(self, data: bytes, what: str):
        self.data, self.what = data, what
        if data[:4] != b"\x7fELF":
            raise FamilyError(f"{what}: not an ELF file")
        if data[4] != 2 or data[5] != 1:
            raise FamilyError(f"{what}: not a little-endian ELF64 file")
        self.osabi, self.abiversion = data[7], data[8]
        (self.machine,) = _u("<H", data, 18, what)
        (self.flags,) = _u("<I", data, 0x30, what)
        (shoff,) = _u("<Q", data, 0x28, what)
        shentsize, shnum, shstrndx = _u("<HHH", data, 0x3A, what)
        if shentsize != 64 or shnum == 0 or shstrndx >= shnum:
            raise FamilyError(f"{what}: bad section header table")
        self.sections, self.infos = [], []
        for k in range(shnum):
            name, typ, _fl, _addr, off, size, link, info, _al, entsize = _u("<IIQQQQIIQQ", data, shoff + 64 * k, what)
            if typ != 8 and off + size > len(data):  # SHT_NOBITS has no file bytes
                raise FamilyError(f"{what}: section {k} runs past the end of the file")
            self.sections.append((name, typ, off, size, link, entsize))
            self.infos.append(info)
        strtab = self.sections[shstrndx]
        self.names = [self.string(strtab, s[0]) for s in self.sections]

    def string(self, tab, off: int) -> str:
        start = tab[2] + off
        end = self.data.find(b"\0", start, tab[2] + tab[3])
        if off >= tab[3] or end < 0:
            raise FamilyError(f"{self.what}: string offset {off} outside its table")
        return self.data[start:end].decode("utf-8", "strict")

    def body(self, k: int) -> bytes:
        _n, _t, off, size, _l, _e = self.sections[k]
        return self.data[off:off + size]

    def symbols(self) -> list[tuple[str, int, int, int]]:
        """(name, type, st_other, section index) of every symbol of the one SHT_SYMTAB."""
        tabs = [k for k, s in enumerate(self.sections) if s[1] == SHT_SYMTAB]
        if len(tabs) != 1:
            raise FamilyError(f"{self.what}: {len(tabs)} symbol tables, not one")
        sec = self.sections[tabs[0]]
        if sec[5] != 24 or sec[3] % 24 or sec[4] >= len(self.sections):
            raise FamilyError(f"{self.what}: bad symbol table")
        strtab = self.sections[sec[4]]
        out = []
        for k in range(sec[3] // 24):
            name, info, other, shndx, _v, _s = _u("<IBBHQQ", self.data, sec[2] + 24 * k, self.what)
            out.append((self.string(strtab, name), info & 0xF, other, shndx))
        return out


def nv_info_records(body: bytes, what: str) -> list[tuple[int, bytes]]:
    """The (attribute, value bytes) records of an .nv.info section; any malformed record is refused."""
    out, i = [], 0
    while i < len(body):
        if i + 4 > len(body):
            raise FamilyError(f"{what}: truncated record at byte {i}")
        fmt, attr = body[i], body[i + 1]
        if fmt == EIFMT_SVAL:
            (size,) = struct.unpack_from("<H", body, i + 2)
            if i + 4 + size > len(body):
                raise FamilyError(f"{what}: record 0x{attr:02x} of {size} bytes runs past the section")
            out.append((attr, body[i + 4:i + 4 + size]))
            i += 4 + size
        elif fmt in (EIFMT_NVAL, EIFMT_BVAL, EIFMT_HVAL):
            out.append((attr, body[i + 2:i + 4]))
            i += 4
        else:
            raise FamilyError(f"{what}: unknown record format {fmt} at byte {i}")
    return out


def cuda_sm(elf: Elf) -> int:
    """The SM number of a cubin, from e_flags at the place its CUDA ELF ABI keeps it (`CUDA_ELF_ABIS`); refused
    (FamilyError) for any other ABI."""
    shift = CUDA_ELF_ABIS.get((elf.osabi, elf.abiversion))
    if shift is None:
        known = ", ".join(f"{o:#x}/{v}" for o, v in CUDA_ELF_ABIS)
        raise FamilyError(f"{elf.what}: CUDA ELF ABI {elf.osabi:#x}/{elf.abiversion}, not one of {known}")
    return (elf.flags >> shift) & 0xFF


def param_align(size: int) -> int:
    """The boundary a parameter of `size` bytes sits on: a type's alignment is a power of two dividing its size, so the
    lowest set bit of the size, capped at 8 (a pointer or a 64-bit scalar at 8, a 32-bit scalar at 4, a 12-byte
    by-value struct such as cutlass::FastDivmod, three 32-bit fields, at 4)."""
    return min(size & -size, 8)


# How sm_90 writes an instruction: 16 bytes, of which the first word has the opcode (bits 0..11, whose top three say the
# operands' form), the predicate (12..15, 7: none) and, in the two forms with a constant, its bank (54..58). BAR.SYNC has
# such a form and no constant. Read off nvdisasm (CUDA 13.1): both name the same places in the 1.06 million instructions
# of the H100 objects that were at hand. Not held against it for another architecture.
SASS_BYTES, SASS_CONST_FORMS, SASS_BAR_SYNC, ADDRESS_TABLE_BANK = 16, (3, 5), 0xB1D, 4
# The digits of 2/pi that sinf and cosf (sin and cos) of a large angle read: `static const` in CUDA's own
# crt/math_functions.hpp, a name of the kind that C++ keeps for the compiler. Nothing stores there.
READ_ALONE = {"__cudart_i2opi_f", "__cudart_i2opi_d"}
SASS_TRAP, SASS_TRAP_KIND = 0x40000795C, 0x300000  # BPT.TRAP under no predicate; bits 20..22 of the second word
# What an assertion that failed runs before its trap: LDC and ULDC of the text's address, MOV, IMAD.MOV, STL (to the
# thread's own stack), LEPC, CALL.ABS.
SASS_TO_TRAP = {0xB82, 0xAB9, 0x802, 0xC02, 0x202, 0x424, 0xE24, 0x224, 0x387, 0x94E, 0x343}


def module_memory(elf: Elf, name: str) -> None:
    """Refused (FamilyError): a kernel `name` of a cubin that may store to a variable of its own module (`.nv.global`,
    `.nv.global.init`), of which there is one copy for all launches on the GPU. Its address reaches code by one of two
    ways: a relocation of the code, or the module's table of addresses (constant bank 4). So a kernel that has neither
    can store to none. A read of the table is taken only where straight code leads from it to a trap, as in an assertion
    that failed; any other address is one that this check does not follow, and is refused, though it may be read from
    alone. One table of addresses says by itself that it is read from alone: that of a module whose every entry is a table
    of CUDA's own sine and cosine (`READ_ALONE`). The functions that the kernels of the module call are judged with each
    of them."""
    symbols = elf.symbols()
    entries = {s[0] for s in symbols if s[1] == STT_FUNC and s[2] & STO_CUDA_ENTRY}
    variables = {k for k, n in enumerate(elf.names) if n.startswith(".nv.global")}

    def relocated(k: int, what: str) -> list[tuple[str, int, int, int]]:
        """The symbols by which the words of section `k` are relocated."""
        out = []
        for s, target in zip(elf.sections, elf.infos):
            if s[1] in (SHT_RELA, SHT_REL) and target == k:
                for at in range(s[2], s[2] + s[3], 24 if s[1] == SHT_RELA else 16):
                    _place, info = _u("<QQ", elf.data, at, what)
                    if info >> 32 >= len(symbols):
                        raise FamilyError(f"{what}: a relocation of its code by symbol {info >> 32}, which is none")
                    out.append(symbols[info >> 32])
        return out

    tables = [k for k, n in enumerate(elf.names) if n.startswith(f".nv.constant{ADDRESS_TABLE_BANK}")]
    # Eight bytes an address: as many relocations as addresses, or one of them has no name here.
    named = [(elf.sections[k][3], relocated(k, f"{elf.what}: its table of addresses")) for k in tables]
    read_alone = bool(named) and all(size == 8 * len(by) and {s[0] for s in by} <= READ_ALONE for size, by in named)
    for k, n in enumerate(elf.names):
        code = n.removeprefix(".text.")
        if code == n or code != name and code in entries:
            continue
        what = f"{elf.what}: {name}" + ("" if code == name else f", by {code}")
        if any(s[3] in variables for s in relocated(k, what)):
            raise FamilyError(f"{what}: its code holds the address of a variable of its module")
        body = elf.body(k)
        if len(body) % SASS_BYTES:
            raise FamilyError(f"{what}: {len(body)} bytes of code, no whole number of instructions")
        code = [struct.unpack_from("<QQ", body, at) for at in range(0, len(body), SASS_BYTES)]
        for i, (word, _) in enumerate(code):
            op = word & 0xFFF
            if op >> 9 not in SASS_CONST_FORMS or op == SASS_BAR_SYNC or word >> 54 & 0x1F != ADDRESS_TABLE_BANK:
                continue
            if read_alone:
                continue
            end = next((j for j in range(i, len(code)) if code[j][0] & 0xFFF not in SASS_TO_TRAP), None)
            if end is None or code[end][0] != SASS_TRAP or code[end][1] & 0x700000 != SASS_TRAP_KIND:
                raise FamilyError(f"{what}: the instruction at 0x{i * SASS_BYTES:x} takes the address of a variable of its "
                                  "module, and no trap ends the code behind it: what is stored there, another launch sees")


def cuda_kernel(elf: Elf, name: str) -> BinKernel:
    """Entry `name` of a cubin: its bound (EIATTR_MAX_THREADS, else the architecture's maximum) and the sizes of its
    EIATTR_KPARAM_INFO parameters, which must tile the parameter constant bank exactly."""
    what = f"{elf.what}: {name}"
    sm = cuda_sm(elf)
    if sm not in CUDA_MAX_THREADS:
        raise FamilyError(f"{elf.what}: sm_{sm} has no known threads-per-block maximum")
    entries = [s for s in elf.symbols() if s[0] == name and s[1] == STT_FUNC and s[2] & STO_CUDA_ENTRY]
    if len(entries) != 1 or entries[0][3] >= len(elf.names) or elf.names[entries[0][3]] != f".text.{name}":
        raise FamilyError(f"{what}: no kernel entry symbol in .text.{name}")
    module_memory(elf, name)
    infos = [k for k, n in enumerate(elf.names) if n == f".nv.info.{name}"]
    if len(infos) != 1 or elf.sections[infos[0]][1] != SHT_CUDA_INFO:
        raise FamilyError(f"{what}: {len(infos)} .nv.info.{name} sections of type CUDA_INFO, not one")
    # The module-wide .nv.info keys records by symbol; none of the attributes read here may hide there.
    for k, n in enumerate(elf.names):
        if n == ".nv.info":
            for attr, _ in nv_info_records(elf.body(k), f"{elf.what}: .nv.info"):
                if attr in (EIATTR_MAX_THREADS, EIATTR_REQNTID, EIATTR_KPARAM_INFO, EIATTR_PARAM_CBANK):
                    raise FamilyError(f"{elf.what}: .nv.info carries a per-kernel attribute 0x{attr:02x}")
    max_threads, reqntid, params, cbank_size, param_cbank = [], [], [], [], []
    for attr, val in nv_info_records(elf.body(infos[0]), f"{what}: .nv.info.{name}"):
        if attr in (EIATTR_MAX_THREADS, EIATTR_REQNTID):
            label = "EIATTR_MAX_THREADS" if attr == EIATTR_MAX_THREADS else "EIATTR_REQNTID"
            if len(val) != 12:
                raise FamilyError(f"{what}: {label} of {len(val)} bytes, not 12")
            (max_threads if attr == EIATTR_MAX_THREADS else reqntid).append(struct.unpack("<III", val))
        elif attr == EIATTR_KPARAM_INFO:
            if len(val) != 12:
                raise FamilyError(f"{what}: EIATTR_KPARAM_INFO of {len(val)} bytes, not 12")
            _index, ordinal, offset, flags = struct.unpack("<IHHI", val)
            params.append((ordinal, offset, (flags >> 18) & 0x3FFF))
        elif attr == EIATTR_CBANK_PARAM_SIZE:
            cbank_size.append(struct.unpack("<H", val)[0])
        elif attr == EIATTR_PARAM_CBANK:
            if len(val) != 8:
                raise FamilyError(f"{what}: EIATTR_PARAM_CBANK of {len(val)} bytes, not 8")
            param_cbank.append(struct.unpack("<IHH", val)[2])
    if len(max_threads) > 1 or len(reqntid) > 1 or len(cbank_size) != 1 or len(param_cbank) != 1:
        raise FamilyError(f"{what}: EIATTR_MAX_THREADS x{len(max_threads)}, EIATTR_REQNTID x{len(reqntid)}, "
                          f"EIATTR_CBANK_PARAM_SIZE x{len(cbank_size)}, EIATTR_PARAM_CBANK x{len(param_cbank)}: "
                          "want at most one, at most one, one, one")
    params.sort()
    if [o for o, _, _ in params] != list(range(len(params))):
        raise FamilyError(f"{what}: parameter ordinals {[o for o, _, _ in params]} are not 0..{len(params) - 1}")
    end = 0
    for ordinal, offset, size in params:
        if size == 0 or offset < end or offset % param_align(size):
            raise FamilyError(f"{what}: parameter {ordinal} at offset {offset}, size {size}, overlaps or is misaligned")
        end = offset + size
    if not end == cbank_size[0] == param_cbank[0]:
        raise FamilyError(f"{what}: parameters end at {end}, but the parameter bank is "
                          f"{cbank_size[0]}/{param_cbank[0]}")
    sizes = [s for _, _, s in params]
    offsets = [o for _, o, _ in params]
    required = None
    if reqntid:
        required = reqntid[0]
        if min(required) < 1:
            raise FamilyError(f"{what}: EIATTR_REQNTID {required} has a zero extent")
    if max_threads:
        x, y, z = max_threads[0]
        if y != 1 or z != 1 or not 1 <= x <= CUDA_MAX_THREADS[sm]:
            raise FamilyError(f"{what}: EIATTR_MAX_THREADS ({x}, {y}, {z}) is not (N, 1, 1), "
                              f"1 <= N <= the sm_{sm} maximum")
        return BinKernel(name, x, "EIATTR_MAX_THREADS", sizes, required, "EIATTR_REQNTID", offsets)
    return BinKernel(name, CUDA_MAX_THREADS[sm], f"sm_{sm} maximum", sizes, required, "EIATTR_REQNTID", offsets)


def msgpack(data: bytes, what: str):
    """The one msgpack value `data` holds (maps, arrays, strings, integers, booleans, nil); anything else, or trailing
    bytes, is refused."""
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise FamilyError(f"{what}: metadata truncated")
        pos += n
        return data[pos - n:pos]

    def num(fmt: str):
        return struct.unpack(">" + fmt, take(struct.calcsize(fmt)))[0]

    def value():
        b = take(1)[0]
        if b <= 0x7F or b >= 0xE0:
            return b if b <= 0x7F else b - 0x100
        if 0x80 <= b <= 0x8F or b in (0xDE, 0xDF):
            n = b & 0x0F if b <= 0x8F else num("H" if b == 0xDE else "I")
            out = {}
            for _ in range(n):
                k = value()
                if not isinstance(k, str) or k in out:
                    raise FamilyError(f"{what}: metadata map key {k!r} is not a new string")
                out[k] = value()
            return out
        if 0x90 <= b <= 0x9F or b in (0xDC, 0xDD):
            n = b & 0x0F if b <= 0x9F else num("H" if b == 0xDC else "I")
            return [value() for _ in range(n)]
        if 0xA0 <= b <= 0xBF or b in (0xD9, 0xDA, 0xDB):
            n = b & 0x1F if b <= 0xBF else num({0xD9: "B", 0xDA: "H", 0xDB: "I"}[b])
            try:
                return take(n).decode("utf-8")
            except UnicodeDecodeError:
                raise FamilyError(f"{what}: metadata string is not UTF-8") from None
        ints = {0xCC: "B", 0xCD: "H", 0xCE: "I", 0xCF: "Q", 0xD0: "b", 0xD1: "h", 0xD2: "i", 0xD3: "q"}
        if b in ints:
            return num(ints[b])
        if b in (0xC0, 0xC2, 0xC3):
            return {0xC0: None, 0xC2: False, 0xC3: True}[b]
        raise FamilyError(f"{what}: metadata byte 0x{b:02x} is not a msgpack type this tool reads")

    v = value()
    if pos != len(data):
        raise FamilyError(f"{what}: {len(data) - pos} bytes after the metadata")
    return v


def amdgpu_metadata(elf: Elf) -> dict:
    """The code object's one NT_AMDGPU_METADATA note ("AMDGPU"), decoded."""
    if elf.osabi != 0x40 or elf.abiversion not in AMDGPU_ABIS:
        raise FamilyError(f"{elf.what}: AMDGPU ELF ABI {elf.osabi:#x}/{elf.abiversion}, not 0x40/{AMDGPU_ABIS}")
    found = []
    for k, s in enumerate(elf.sections):
        if s[1] != SHT_NOTE:
            continue
        body, i = elf.body(k), 0
        while i < len(body):
            namesz, descsz, typ = _u("<III", body, i, f"{elf.what}: note")
            name_end = i + 12 + namesz
            desc = i + 12 + (namesz + 3) // 4 * 4
            if desc + descsz > len(body):
                raise FamilyError(f"{elf.what}: note runs past its section")
            if body[i + 12:name_end] == b"AMDGPU\0" and typ == NT_AMDGPU_METADATA:
                found.append(body[desc:desc + descsz])
            i = desc + (descsz + 3) // 4 * 4
    if len(found) != 1:
        raise FamilyError(f"{elf.what}: {len(found)} AMDGPU metadata notes, not one")
    meta = msgpack(found[0], f"{elf.what}: metadata")
    if not isinstance(meta, dict) or not isinstance(meta.get("amdhsa.kernels"), list):
        raise FamilyError(f"{elf.what}: metadata has no amdhsa.kernels list")
    return meta


def amdgpu_kernel(elf: Elf, meta: dict, name: str) -> BinKernel:
    """Entry `name` of an hsaco: its `.max_flat_workgroup_size` and its explicit `.args` sizes (the `hidden_*`
    arguments the runtime appends after them are not the caller's)."""
    what = f"{elf.what}: {name}"
    ks = [k for k in meta["amdhsa.kernels"] if isinstance(k, dict) and k.get(".name") == name]
    if len(ks) != 1:
        raise FamilyError(f"{what}: {len(ks)} metadata kernels of this name, not one")
    k = ks[0]
    kd = [s for s in elf.symbols() if s[0] == f"{name}.kd" and s[1] == STT_OBJECT]
    if k.get(".symbol") != f"{name}.kd" or len(kd) != 1:
        raise FamilyError(f"{what}: no kernel descriptor symbol {name}.kd")
    bound = k.get(".max_flat_workgroup_size")
    if type(bound) is not int or not 1 <= bound <= AMDGPU_MAX_FLAT:
        raise FamilyError(f"{what}: .max_flat_workgroup_size {bound!r} is not an integer in 1..{AMDGPU_MAX_FLAT}")
    required = k.get(".reqd_workgroup_size")
    if required is not None:
        if not isinstance(required, list) or len(required) != 3 or any(type(v) is not int or v < 1 for v in required):
            raise FamilyError(f"{what}: .reqd_workgroup_size {required!r} is not three positive integers")
        required = tuple(required)
    args = k.get(".args")
    if not isinstance(args, list):
        raise FamilyError(f"{what}: metadata has no .args list")
    sizes, offsets, end, hidden = [], [], 0, False
    for n, a in enumerate(args):
        if not isinstance(a, dict):
            raise FamilyError(f"{what}: .args[{n}] is not a map")
        size, offset, kind = a.get(".size"), a.get(".offset"), a.get(".value_kind")
        if type(size) is not int or type(offset) is not int or not isinstance(kind, str) or size <= 0:
            raise FamilyError(f"{what}: .args[{n}] lacks an integer .size, .offset or a .value_kind")
        if offset < end or offset % param_align(size):
            raise FamilyError(f"{what}: .args[{n}] at offset {offset}, size {size}, overlaps or is misaligned")
        end = offset + size
        if kind.startswith("hidden_"):
            hidden = True
        elif hidden:
            raise FamilyError(f"{what}: explicit .args[{n}] after a hidden argument")
        else:
            sizes.append(size)
            offsets.append(offset)
    return BinKernel(name, bound, ".max_flat_workgroup_size", sizes, required, ".reqd_workgroup_size", offsets)


# A clang offload bundle (`hipcc --genco` on ROCm 7): the gfx90a code object is this entry.
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
BUNDLE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx90a"


def unbundle(data: bytes, what: str) -> bytes:
    """The one `BUNDLE_TARGET` code object of an uncompressed clang offload bundle: the magic, a u64 entry count, then
    per entry a u64 offset, u64 size, u64 triple length and the triple. Refused: a truncated header or entry, no entry
    for the target, or more than one entry for it (another feature set of the same processor, e.g. `gfx90a:xnack+`,
    counts as one)."""
    (count,) = _u("<Q", data, len(BUNDLE_MAGIC), f"{what}: bundle header")
    pos, found = len(BUNDLE_MAGIC) + 8, []
    for n in range(count):
        offset, size, tlen = _u("<QQQ", data, pos, f"{what}: bundle entry {n}")
        pos += 24
        if pos + tlen > len(data):
            raise FamilyError(f"{what}: bundle entry {n}: truncated triple")
        try:
            triple = data[pos:pos + tlen].decode("ascii")
        except UnicodeDecodeError:
            raise FamilyError(f"{what}: bundle entry {n}: triple is not ASCII") from None
        pos += tlen
        if offset + size > len(data):
            raise FamilyError(f"{what}: bundle entry {n} ({triple}) runs past the end of the file")
        if triple == BUNDLE_TARGET or triple.startswith(BUNDLE_TARGET + ":"):
            found.append((triple, data[offset:offset + size]))
    if len(found) != 1:
        raise FamilyError(f"{what}: {len(found)} bundle entries for {BUNDLE_TARGET} ({[t for t, _ in found]}), not one")
    if found[0][0] != BUNDLE_TARGET:
        raise FamilyError(f"{what}: the bundle's gfx90a entry is {found[0][0]}, not {BUNDLE_TARGET}")
    return found[0][1]


def binary_kernels(data: bytes, names: list[str], what: str = "<binary>") -> dict[str, BinKernel | FamilyError]:
    """Each named entry of a cubin or an hsaco (by e_machine; an hsaco may come as hipcc's offload bundle), or the
    refusal for it."""
    if data.startswith(BUNDLE_MAGIC):
        data = unbundle(data, what)
    elf = Elf(data, what)
    if elf.machine == EM_CUDA:
        read = lambda n: cuda_kernel(elf, n)  # noqa: E731
    elif elf.machine == EM_AMDGPU:
        meta = amdgpu_metadata(elf)
        read = lambda n: amdgpu_kernel(elf, meta, n)  # noqa: E731
    else:
        raise FamilyError(f"{what}: e_machine {elf.machine} is neither CUDA ({EM_CUDA}) nor AMDGPU ({EM_AMDGPU})")
    out: dict[str, BinKernel | FamilyError] = {}
    for n in names:
        try:
            out[n] = read(n)
        except FamilyError as e:
            out[n] = e
    return out


def binary_abi_lines(b: BinKernel) -> list[str]:
    """The `abi <offset> <size>` lines of a kernel read from its code object: its explicit parameters, in order."""
    return [f"abi {o} {s}" for o, s in zip(b.param_offsets, b.param_sizes)]


def abi_lines(binary: bytes, symbol: str, what: str = "<binary>") -> list[str]:
    """The `abi <offset> <size>` manifest lines of entry `symbol` of a cubin or an hsaco: its explicit parameters, in
    order, read from the binary's own metadata (CUDA `.nv.info` KPARAM records, AMD `.args`). Boot checks them against
    the manifest's `param` lines (trust assumption `kernel-abi-extract`). Refused (FamilyError):
    a binary or entry the readers refuse; nothing is guessed."""
    b = binary_kernels(binary, [symbol], what)[symbol]
    if isinstance(b, FamilyError):
        raise b
    return binary_abi_lines(b)


def given_bound(t: str, where: str) -> int:
    """A `given_int` bound: a canonical decimal i32 (optional `-`, no `+`, no leading zeros, not `-0`)."""
    if not re.fullmatch(r"-?(0|[1-9][0-9]*)", t) or t == "-0":
        raise FamilyError(f"{where}: bound {t!r} is not a decimal integer")
    v = int(t)
    if not -(1 << 31) <= v < (1 << 31):
        raise FamilyError(f"{where}: bound {t} is outside i32")
    return v


def _is_pointer(ctype: str) -> bool:
    return "*" in ctype


def _scalar_type(ctype: str) -> str:
    words = [w for w in ctype.replace("*", " ").split() if w not in ("const", "__restrict__", "volatile")]
    return " ".join(words)


# The bytes one declared word takes in the kernel's parameter block, by kind (each `tag` stands for four u64 words).
WORD_BYTES = {"tag": 8, "buf": 8, "opt": 8, "peer": 8, "peer_opt": 8, "alias": 8, "alias_opt": 8, "null": 8,
              "i64": 8, "u64": 8, "i32": 4, "u32": 4, "given32": 4, "given_int": 4}


def check_binary(e: Entry, k: Kernel, b: BinKernel, consts: dict[str, int], where: str) -> int:
    """The entry's launch bound, read from the compiled kernel `b`; refused when the binary's parameter count or sizes
    differ from the declared words, when a source `__launch_bounds__` disagrees with the binary, when the declared
    block exceeds the bound, or when the binary requires an exact block other than the declared one."""
    words = []
    for _line, toks in e.params:
        if len(toks) >= 2 and toks[1] in WORD_BYTES:
            words += [WORD_BYTES[toks[1]]] * (len(TAG_WORDS) if toks[1] == "tag" else 1)
    if len(b.param_sizes) != len(words):
        raise FamilyError(f"{where}: the binary kernel takes {len(b.param_sizes)} parameter words, the entry declares "
                          f"{len(words)}")
    for n, (got, want) in enumerate(zip(b.param_sizes, words)):
        if got != want:
            raise FamilyError(f"{where}: parameter word {n} is {got} bytes in the binary, {want} as declared")
    if k.bounds is not None:
        src = bounds_value(k.bounds, consts, where)
        if src != b.bound:
            raise FamilyError(f"{where}: __launch_bounds__({k.bounds}) = {src} in the source, but the binary's bound "
                              f"({b.bound_source}) is {b.bound}")
    x, y, z = e.block
    if x * y * z > b.bound:
        raise FamilyError(f"{where}: block {x} {y} {z} is {x * y * z} threads, above the binary's bound "
                          f"({b.bound_source}) {b.bound}")
    if b.required is not None and b.required != e.block:
        raise FamilyError(f"{where}: block {x} {y} {z}, but the binary requires exactly "
                          f"{' '.join(map(str, b.required))} ({b.required_source})")
    return b.bound


@dataclass
class Checked:
    """A checked entry, with constants replaced: what its manifest says."""

    name: str
    dims: list[str]
    grid: list[str]
    launch_bounds: int
    block: tuple[int, int, int]
    params: list[str]  # each `param` line's fields after `param`
    rels: list[str]  # each `rel` line's fields after `rel`
    derives: list[str] = field(default_factory=list)  # each `derive` line's fields after `derive`


# The param kinds whose last field is a size.
SIZED_KINDS = ("buf", "opt", "peer", "peer_opt", "i32", "i64", "u32", "u64")


def family_lines(c: Checked) -> list[str]:
    """The `family` lines of a checked entry (each after its `family ` key), sizes in prefix form."""
    lines = [" ".join(["dims", *c.dims]), " ".join(["grid", *map(to_prefix, c.grid)]),
             f"launch_bounds {c.launch_bounds}"]
    for p in c.params:
        f = p.split()
        if f[1] in SIZED_KINDS:
            f[-1] = to_prefix(f[-1])
        lines.append(" ".join(["param", *f]))
    for r in c.rels:
        f = r.split()
        rel = f[:f.index("when")] if "when" in f else f
        sizes = rel[1:2] if rel[0] == "In" else rel[1:]
        f[1:1 + len(sizes)] = map(to_prefix, sizes)
        lines.append(" ".join(["rel", *f]))
    for d in c.derives:
        lines.append(f"derive {d}")
    lines.append("end")
    return lines


def manifest(c: Checked, code: Code, provenance: list[str] | None = None, symbol: str | None = None,
             shared: int = 0, abis: list[str] | None = None) -> str:
    """The `coral-code-object 1` manifest of a checked entry of code object `code`, ending with `provenance` (the
    image's build record, [`image_provenance`]) when given (the one emitter: every manifest line is written here).
    `symbol` is the kernel's name in the code object when it is not the entry's (an onboarded kernel), `shared` its
    dynamic shared memory (0 for our own kernels), `abis` the binary's parameters (`abi OFFSET SIZE` lines, an
    onboarded kernel's from its build manifest: boot counts its packed words from the `family param` lines and checks
    them against these)."""
    lines = ["coral-code-object 1", f"entry {c.name}", f"symbol {symbol or c.name}", f"target {code.target}",
             f"code-sha256 {code.sha256}", "block " + "x".join(map(str, c.block)), f"shared {shared}"]
    lines += [f"family {line}" for line in family_lines(c)]
    lines += abis or []
    lines += provenance or []
    return "\n".join(lines) + "\n"


def image_provenance(text: str, code: Code, path: str = "<image manifest>") -> list[str]:
    """The `provenance` lines of image manifest `text`, verbatim, after checking it is the record of `code`: its one
    `code-sha256` and one `target` are `code`'s, and it has a `provenance compiler` line. Refused (FamilyError)
    otherwise."""
    def values(key: str) -> list[str]:
        return [ln.split(" ", 1)[1] if " " in ln else "" for ln in text.splitlines() if ln.split(" ", 1)[0] == key]

    shas, targets = values("code-sha256"), values("target")
    if shas != [code.sha256]:
        raise FamilyError(f"{path}: code-sha256 {shas} is not the binary's {code.sha256}")
    if targets != [code.target]:
        raise FamilyError(f"{path}: target {targets} is not the binary's {code.target}")
    prov = [ln for ln in text.splitlines() if ln.startswith("provenance ")]
    if not any(ln.startswith("provenance compiler ") for ln in prov):
        raise FamilyError(f"{path}: no provenance compiler line (the image's build is unrecorded)")
    return prov


@dataclass
class Code:
    """The code object every entry of a family file is compiled into: its target and digest."""

    target: str  # `<vendor>:<arch>:<warp>`
    sha256: str  # of the binary as given


# AMDGPU e_flags machine numbers (EF_AMDGPU_MACH) of the processors this tool names.
AMDGPU_MACH = {0x3F: "gfx90a"}


def code_of(binary: bytes, what: str = "<binary>") -> Code:
    """The target and digest of `binary` (a cubin, an hsaco or hipcc's offload bundle of one)."""
    elf = Elf(unbundle(binary, what) if binary.startswith(BUNDLE_MAGIC) else binary, what)
    if elf.machine == EM_CUDA:
        target = f"cuda:sm_{cuda_sm(elf)}:32"
    elif elf.machine == EM_AMDGPU and (elf.flags & 0xFF) in AMDGPU_MACH:
        target = f"hip:{AMDGPU_MACH[elf.flags & 0xFF]}:64"
    else:
        raise FamilyError(f"{what}: e_machine {elf.machine} / e_flags {elf.flags:#x} names no known target")
    return Code(target, hashlib.sha256(binary).hexdigest())


def check_entry(e: Entry, k: Kernel, b: BinKernel, consts: dict[str, int], path: str) -> Checked:
    """Check entry `e` against kernel `k` and its compiled form `b`."""
    where = f"{path}:{e.line} ({e.name})"
    dims = set(e.dims)

    def resolve(tok: str, relation: bool, line: int) -> str:
        for name in size_names(tok, relation, f"{path}:{line}"):
            if name not in dims and name not in consts:
                raise FamilyError(f"{path}:{line}: {name} is neither a declared dim nor a constant of the source")
        return re.sub(r"[A-Za-z_]\w*", lambda m: m.group(0) if m.group(0) in dims or m.group(0) in FUNCTIONS
                      else str(consts[m.group(0)]), tok)

    grid = [resolve(g, False, e.line) for g in e.grid]
    out: list[str] = []  # the param fields
    rels: list[str] = []
    sig = list(k.params)
    targets: dict[str, str] = {}  # buffer param -> role
    earlier: dict[str, str] = {}  # param so far -> kind
    for line, toks in e.params:
        if len(toks) < 2 or toks[1] not in KINDS:
            raise FamilyError(f"{path}:{line}: param {' '.join(toks)!r}: unknown kind")
        name, kind, rest = toks[0], toks[1], toks[2:]
        want = {"tag": 0, "buf": 4, "opt": 4, "peer": 4, "peer_opt": 4, "alias": 1, "alias_opt": 1, "given32": 0,
                "given_int": 2, "null": 0}.get(kind, 1)
        if len(rest) != want:
            raise FamilyError(f"{path}:{line}: param {name} {kind}: expected {want} more fields")
        if kind == "tag":
            got = [n for _, n in sig[:4]]
            if tuple(got) != TAG_WORDS:
                raise FamilyError(f"{path}:{line}: param {name} tag: the kernel's next words are {got}, not TAG")
            del sig[:4]
            out.append(f"{name} tag")
            earlier[name] = kind
            continue
        if not sig:
            raise FamilyError(f"{path}:{line}: param {name}: the kernel has no more parameters")
        ctype, cname = sig.pop(0)
        if cname != name:
            raise FamilyError(f"{path}:{line}: param {name}: the kernel's parameter here is {cname}")
        pointer_kind = kind in ("buf", "opt", "peer", "peer_opt", "alias", "alias_opt", "null")
        if pointer_kind != _is_pointer(ctype):
            raise FamilyError(f"{path}:{line}: param {name} {kind}: declared `{ctype}`")
        if kind in SCALAR_TYPES and _scalar_type(ctype) not in SCALAR_TYPES[kind]:
            raise FamilyError(f"{path}:{line}: param {name} {kind}: declared `{ctype}`, another width")
        if kind in ("buf", "opt", "peer", "peer_opt"):
            role, dtype, layout, size = rest
            if role not in ROLES or dtype not in DTYPES or layout not in LAYOUTS:
                raise FamilyError(f"{path}:{line}: param {name}: unknown role, element type or layout")
            out.append(f"{name} {kind} {role} {dtype} {layout} {resolve(size, False, line)}")
            targets[name] = role
        elif kind in ("alias", "alias_opt"):
            # An alias (or optional alias: null, or the target itself). The target is an earlier buf or opt, readwrite.
            if rest[0] not in earlier:
                raise FamilyError(f"{path}:{line}: param {name} {kind} {rest[0]}: not an earlier parameter")
            if earlier[rest[0]] not in ("buf", "opt"):
                raise FamilyError(f"{path}:{line}: param {name} {kind} {rest[0]}: a {earlier[rest[0]]}, not a buf "
                                  "or opt")
            if targets[rest[0]] != "readwrite":
                raise FamilyError(f"{path}:{line}: param {name} {kind} {rest[0]}: not a readwrite buf")
            out.append(f"{name} {kind} {rest[0]}")
        elif kind in ("given32", "null"):
            out.append(f"{name} {kind}")
        elif kind == "given_int":
            lo, hi = (given_bound(b, f"{path}:{line}: param {name} given_int") for b in rest)
            if lo > hi:
                raise FamilyError(f"{path}:{line}: param {name} given_int: {lo} > {hi}")
            out.append(f"{name} given_int {lo} {hi}")
        else:
            out.append(f"{name} {kind} {resolve(rest[0], False, line)}")
        earlier[name] = kind
    if sig:
        raise FamilyError(f"{where}: the kernel's parameters {[n for _, n in sig]} have no `param`")
    whens: list[tuple[int, str, str, list[int]]] = []  # (line, pinned dim, code dim, codes) of each `when` relation
    for line, toks in e.rels:
        cond = ""
        if "when" in toks:
            # `rel R A B when CODE {v1,v2,...}`: R is required only when the launch's code dim CODE is one of the values
            # (the set token of `rel In`).
            i = toks.index("when")
            tail = toks[i + 1:]
            if len(tail) != 2 or tail[0] not in dims or not re.fullmatch(r"\{(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*\}", tail[1]):
                raise FamilyError(f"{path}:{line}: expected `... when DIM {{v1,v2,...}}` over a declared dim")
            vals = tail[1].strip("{}").split(",")
            if len(set(vals)) != len(vals):
                raise FamilyError(f"{path}:{line}: when {tail[0]}: a value is listed twice")
            code = tail
            toks, cond = toks[:i], f" when {tail[0]} {tail[1]}"
            if len(toks) < 2 or toks[1] not in dims:
                raise FamilyError(f"{path}:{line}: a `when` relation pins a declared dim (its first size)")
            whens.append((line, toks[1], code[0], [int(v) for v in vals]))
        if not toks or toks[0] not in RELATIONS:
            raise FamilyError(f"{path}:{line}: unknown relation {' '.join(toks)!r}")
        args = toks[1:]
        if len(args) != RELATIONS[toks[0]]:
            raise FamilyError(f"{path}:{line}: {toks[0]} takes {RELATIONS[toks[0]]} sizes")
        if toks[0] == "In":
            if not re.fullmatch(r"\{\d+(,\d+)*\}", args[1]):
                raise FamilyError(f"{path}:{line}: In: the set is not {{v1,v2,...}}")
            rels.append(f"In {resolve(args[0], True, line)} {args[1]}" + cond)
        else:
            rels.append(f"{toks[0]} " + " ".join(resolve(a, True, line) for a in args) + cond)
    check_when_cover(e, whens, where)
    derives: list[str] = []
    derived: set[tuple[str, str]] = set()
    pool_words = {f.split()[0] for f in out if f.split()[1] == "buf" and f.split()[4] == "paged_kv"}
    for line, toks in e.derives:
        if len(toks) != 3 or toks[1] != "page_stride":
            raise FamilyError(f"{path}:{line}: expected `derive DIM page_stride WORD`")
        dim, word = toks[0], toks[2]
        if dim not in dims:
            raise FamilyError(f"{path}:{line}: derive {dim}: not a declared dim")
        if (dim, word) in derived:
            raise FamilyError(f"{path}:{line}: derive {dim} page_stride {word}: given twice")
        if word not in pool_words:
            raise FamilyError(f"{path}:{line}: derive {dim}: {word} is not a paged_kv buf parameter (not opt, not peer)")
        derived.add((dim, word))
        derives.append(f"{dim} page_stride {word}")
    # Last, once the declaration matches the source: the compiled kernel's parameter words, bound and block.
    bound = check_binary(e, k, b, consts, where)
    return Checked(e.name, e.dims, grid, bound, e.block, out, rels, derives)


def code_values(e: "Entry", code: str) -> list[int] | None:
    """The values entry `e` declares for its code dim `code`: the set of its `rel In CODE {..}`, else `0..=N` of its
    `rel AtMost CODE N`; `None` when it declares neither (a `when` over it is refused)."""
    for _, toks in e.rels:
        t = toks[:toks.index("when")] if "when" in toks else toks
        if len(t) == 3 and t[0] == "In" and t[1] == code:
            return [int(v) for v in t[2].strip("{}").split(",")]
        if len(t) == 3 and t[0] == "AtMost" and t[1] == code and re.fullmatch(r"0|[1-9][0-9]*", t[2]):
            return list(range(int(t[2]) + 1))
    return None


def check_when_cover(e: "Entry", whens: list[tuple[int, str, str, list[int]]], where: str) -> None:
    """**Every dim a `when` relation pins is covered exactly once** over each declared value of its code dim: the
    relations pinning one dim under one code dim list every value [`code_values`] declares, none twice."""
    groups: dict[tuple[str, str], list[int]] = {}
    for _line, pinned, code, vals in whens:
        groups.setdefault((pinned, code), []).extend(vals)
    for (pinned, code), vals in sorted(groups.items()):
        declared = code_values(e, code)
        if declared is None:
            raise FamilyError(f"{where}: when {code}: the entry declares no values for {code} (`rel In` or `rel AtMost`)")
        if sorted(vals) != sorted(declared):
            missing = sorted(set(declared) - set(vals))
            twice = sorted({v for v in vals if vals.count(v) > 1})
            extra = sorted(set(vals) - set(declared))
            raise FamilyError(f"{where}: {pinned} under {code}: not covered exactly once over {declared} "
                              f"(missing {missing}, twice {twice}, undeclared {extra})")


def check(family_text: str, source_text: str, binary: bytes, family_path: str = "<family>", cpp: str = "cpp",
          binary_path: str = "<binary>", image_manifest: tuple[str, str] | None = None) -> dict[str, str]:
    """Every entry's manifest text, by entry name; refused (FamilyError, one line per refused entry) when any entry is.
    `binary` is the source compiled: a cubin or an hsaco. `image_manifest` (`(text, path)`), when given, is the
    binary's image manifest, whose provenance lines end every entry's manifest ([`image_provenance`])."""
    entries = parse_family(family_text, family_path)
    consts = constants(source_text)
    ks = kernels(expand(source_text, cpp))
    bs = binary_kernels(binary, [e.name for e in entries], binary_path)
    code = code_of(binary, binary_path)
    prov = image_provenance(image_manifest[0], code, image_manifest[1]) if image_manifest else None
    out, errors = {}, []
    for e in entries:
        k, b = ks.get(e.name), bs[e.name]
        try:
            if k is None:
                raise FamilyError(f"{family_path}:{e.line}: no extern \"C\" __global__ {e.name} in the source")
            if isinstance(b, FamilyError):
                raise FamilyError(f"{family_path}:{e.line} ({e.name}): {b}")
            out[e.name] = manifest(check_entry(e, k, b, consts, family_path), code, prov, abis=binary_abi_lines(b))
        except FamilyError as err:
            errors.append(str(err))
    if errors:
        raise FamilyError("\n".join(errors))
    return out


TRITON_TYPES = {"ptr": "void *", "null": "void *", "i64": "int64_t", "i32": "int32_t", "f32": "float"}


@dataclass
class TritonEntry:
    """An onboarded Triton kernel's signature, from its build manifest."""

    kernel: Kernel  # named by the entry; parameters in argument order
    consts: dict[str, int]  # the integer `const` lines
    symbol: str
    shared: int
    aligns: dict[str, str]  # each parameter's specialization column (`16`: Triton assumed divisibility by 16)
    raw_consts: dict[str, str]  # every `const` line, as written (the compiled constexprs)
    range32: set[str] = field(default_factory=set)  # the pointers the build compiled with 32-bit offsets (`range32`)
    abis: list[str] = field(default_factory=list)  # the build manifest's `abi` lines (the binary's parameters), verbatim


# The scalar arguments the compiled specialization never reads, each with the constexpr that compiles it out (the build
# manifest must record exactly that value) and the value a declaration passes for it (vLLM's launcher's): a
# declaration giving one of these a constant is refused unless both hold. Any other constant scalar is a layout
# constant of the build (a stride of a fixed shape), not a dead argument.
TRITON_DEAD = {
    "v_cache_delta": ("V_ALIGN", "1", 0),  # V is addressed from K only when V_ALIGN > 1
    "qq_bias_stride_0": ("USE_QQ_BIAS", "false", 16),
    "softcap": ("USE_SOFTCAP", "false", 0),
    "dim_stride_k": ("USE_HEAD_MAJOR_LAYOUT", "false", 0),  # read only by the head-major cache layout
    "dim_stride_v": ("USE_HEAD_MAJOR_LAYOUT", "false", 0),
}
# Scalar arguments a kernel's source declares and never reads, by (symbol, parameter): the source the build's spec
# names (its `source_sha256`) and the value a declaration passes. vLLM v0.35.0's reduce_segments takes
# block_table_stride and never reads it.
TRITON_UNREAD = {
    ("reduce_segments", "block_table_stride"): ("804f6414999a40053af64ed1a04113db97e1452b8c0b600d4c0067b83d4bbf8f", 0),
}
# The shared memory (AMD: LDS) a workgroup may use, static plus dynamic, bytes: gfx90a's 64 KiB; H100's 227 KiB
# (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).
SHARED_BYTES = {"hip:gfx90a:64": 65536, "cuda:sm_90:32": 232448}


def triton_signature(entry: str, text: str, where: str) -> TritonEntry:
    """Entry `entry`'s signature from its onboarding build manifest `text`: refused when the manifest names another
    entry, lacks a symbol or shared line, or has a parameter of a type this tool does not know."""
    fields = [l.split() for l in text.splitlines() if l.strip()]
    if not fields or fields[0] != ["coral-code-object", "1"]:
        raise FamilyError(f"{where}: not a coral-code-object 1 manifest")
    one = {f[0]: f[1:] for f in fields if f[0] in ("entry", "symbol", "shared")}
    if one.get("entry") != [entry]:
        raise FamilyError(f"{where}: the manifest is of entry {one.get('entry')}, not {entry}")
    if len(one.get("symbol", [])) != 1 or not re.fullmatch(r"[A-Za-z_]\w*", one["symbol"][0]):
        raise FamilyError(f"{where}: no symbol line")
    if len(one.get("shared", [])) != 1 or not re.fullmatch(r"0|[1-9][0-9]*", one["shared"][0]):
        raise FamilyError(f"{where}: no shared line")
    params, consts, aligns, raw, range32, abis = [], {}, {}, {}, set(), []
    for f in fields:
        if f[0] == "abi":
            if len(f) != 3 or not all(re.fullmatch(r"0|[1-9][0-9]*", x) for x in f[1:]):
                raise FamilyError(f"{where}: abi line {' '.join(f)!r}: not `abi OFFSET SIZE`")
            abis.append(" ".join(f))
        if f[0] == "const" and len(f) == 3:
            raw[f[1]] = f[2]
        if f[0] == "param":
            ok = len(f) == 4 or (len(f) == 5 and f[2] == "ptr" and f[4] == "range32")
            if not ok or f[2] not in TRITON_TYPES:
                raise FamilyError(f"{where}: param line {' '.join(f)!r}: not `param NAME TYPE ALIGN` (a ptr: and "
                                  "optionally range32)")
            params.append((TRITON_TYPES[f[2]], f[1]))
            aligns[f[1]] = f[3]
            if len(f) == 5:
                range32.add(f[1])
        elif f[0] == "const" and len(f) == 3 and re.fullmatch(r"-?(0|[1-9][0-9]*)", f[2]):
            consts[f[1]] = int(f[2])
    return TritonEntry(Kernel(entry, None, params), consts, one["symbol"][0], int(one["shared"][0]), aligns, raw,
                       range32, abis)


def check_triton_values(c: Checked, t: TritonEntry, source_sha256: str | None, where: str) -> None:
    """The scalar values of checked entry `c` against what its build compiled in (`t`): an argument Triton specialized
    as divisible by 16 is a multiple of 16 when constant and carries `rel Divides 16 VALUE` when a dim expression; a
    constant dead argument ([`TRITON_DEAD`], [`TRITON_UNREAD`]) is the declared reference value and is compiled out
    (its guarding constexpr as recorded, or its source as named). Refused otherwise."""
    rels = {r for r in c.rels}
    for p in c.params:
        f = p.split()
        name, kind = f[0], f[1]
        if kind not in ("i32", "i64", "u32", "u64"):
            continue
        value = f[2]
        # A constant size (constants already replaced): digits, `+`, `*` and parentheses only.
        literal = re.fullmatch(r"[0-9+*() ]+", value) is not None
        if literal:
            value = str(eval(value, {"__builtins__": {}}, {}))  # noqa: S307 (digits and + * only)
        if t.aligns.get(name) == "16":
            if literal and int(value) % 16:
                raise FamilyError(f"{where}: param {name} is {value}, but the build specialized it as divisible by 16")
            if not literal and f"Divides 16 {value}" not in rels:
                raise FamilyError(f"{where}: param {name} = {value}: the build specialized it as divisible by 16; the "
                                  f"entry states no `rel Divides 16 {value}`")
        if not literal:
            continue
        if name in TRITON_DEAD:
            const, want, ref = TRITON_DEAD[name]
            if t.raw_consts.get(const) != want:
                raise FamilyError(f"{where}: param {name} is the constant {value}, but the build compiles it in "
                                  f"({const} is {t.raw_consts.get(const)!r}, not {want}): tie it to its operand")
            if int(value) != ref:
                raise FamilyError(f"{where}: param {name} is {value}; the dead argument's reference value is {ref}")
        elif (t.symbol, name) in TRITON_UNREAD:
            sha, ref = TRITON_UNREAD[(t.symbol, name)]
            if source_sha256 != sha:
                raise FamilyError(f"{where}: param {name}: unread only in source {sha[:12]}, the build's spec names "
                                  f"{(source_sha256 or 'none')[:12]}")
            if int(value) != ref:
                raise FamilyError(f"{where}: param {name} is {value}; the unread argument's reference value is {ref}")


# Element widths in bytes, by `.family` element type.
DTYPE_BYTES = {"bf16": 2, "f16": 2, "f32": 4, "fp8e4m3": 1, "i32": 4, "i64": 8, "tf32": 4, "u32": 4, "u64": 8,
               "u8": 1}
# A `range32` pointer's buffer: Triton compiled its offsets as 32-bit, so every byte it may touch is below 2^31.
RANGE32_BYTES = 1 << 31


def dim_bounds(rels: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    """Each dim's upper and lower bound stated by a checked entry's relations: `AtMost D N` (N), `Less D N` (N - 1),
    `AtLeast D N` (lower N), for a bare dim `D` and a constant `N` (digits, `+`, `*`, parentheses)."""
    upper: dict[str, int] = {}
    lower: dict[str, int] = {}
    for r in rels:
        f = r.split()
        if len(f) != 3 or not re.fullmatch(r"[A-Za-z_]\w*", f[1]) or not re.fullmatch(r"[0-9+*() ]+", f[2]):
            continue
        n = eval(f[2], {"__builtins__": {}}, {})  # noqa: S307 (digits and + * only)
        if f[0] == "AtMost":
            upper[f[1]] = min(upper.get(f[1], n), n)
        elif f[0] == "Less":
            upper[f[1]] = min(upper.get(f[1], n - 1), n - 1)
        elif f[0] == "AtLeast":
            lower[f[1]] = max(lower.get(f[1], n), n)
    return upper, lower


def size_max(size: str, upper: dict[str, int], lower: dict[str, int], where: str) -> int:
    """The largest value buffer size `size` (infix, constants replaced: `+`, `*`, `ceil`, `min`, `max`, all
    nondecreasing in their arguments except a ceil's divisor) takes under the dims' bounds; refused when a dim it
    names has no upper bound or a ceil's divisor may be 0."""
    toks = re.findall(r"\w+|[(),]", to_prefix(size))
    i = 0

    def parse():  # a prefix term: a number, a dim, or (function, left, right)
        nonlocal i
        tk = toks[i]
        i += 1
        if i < len(toks) and toks[i] == "(":
            i += 1
            left = parse()
            i += 1  # ,
            right = parse()
            i += 1  # )
            return (tk, left, right)
        return int(tk) if tk.isdigit() else tk

    def ev(e, hi: bool) -> int:
        if isinstance(e, int):
            return e
        if isinstance(e, str):
            if not hi:
                return lower.get(e, 0)
            if e not in upper:
                raise FamilyError(f"{where}: size {size}: dim {e} has no upper bound (state `rel AtMost {e} N`)")
            return upper[e]
        op, l, r = e
        if op == "ceil":
            d = ev(r, not hi)  # the divisor at its least for the maximum
            if d < 1:
                raise FamilyError(f"{where}: size {size}: the ceil's divisor may be 0")
            return -(-ev(l, hi) // d)
        a, b = ev(l, hi), ev(r, hi)
        return {"add": a + b, "mul": a * b, "min": min(a, b), "max": max(a, b)}[op]

    return ev(parse(), True)


def check_range32(c: Checked, t: TritonEntry, where: str) -> None:
    """Every pointer the build marked `range32` (32-bit offsets) spans fewer than 2^31 bytes at its largest: its
    declared size, at the dims' upper bounds the entry's relations state, times the element width. The binder checks
    those relations at every launch, so a launch past the bound is refused; a plan-sized bound's guarantor is the
    plan's boot-time region check. Refused otherwise, one line per pointer."""
    upper, lower = dim_bounds(c.rels)
    errors = []
    for p in c.params:
        f = p.split()
        # A pointer always passed null is never dereferenced: no offset of it is ever formed.
        if f[0] not in t.range32 or f[1] == "null":
            continue
        at = f"{where}: param {f[0]}"
        try:
            if f[1] not in ("buf", "opt", "peer", "peer_opt"):
                raise FamilyError(f"{at} is a range32 pointer declared {f[1]}, not a sized buffer")
            top = size_max(f[-1], upper, lower, f"{at} (range32)") * DTYPE_BYTES[f[3]]
            if top >= RANGE32_BYTES:
                raise FamilyError(f"{at}: the build compiled 32-bit offsets (range32), but the span reaches {top} "
                                  f"bytes (2^31 is {RANGE32_BYTES})")
        except FamilyError as e:
            errors.append(str(e))
    if errors:
        raise FamilyError("\n".join(errors))


def check_lds(static: int, dynamic: int, target: str, where: str) -> None:
    """The build's dynamic shared memory rides on every launch (the manifest's `shared`): with the binary's static part
    it must fit a workgroup's on `target`. The binary records only the static part (Triton's kernels: 0); the dynamic
    size is the build's, from Triton's compile, and the litmus runs launch with it."""
    limit = SHARED_BYTES.get(target)
    if limit is None or static + dynamic > limit:
        raise FamilyError(f"{where}: static {static} + the build's dynamic {dynamic} bytes of shared memory exceed "
                          f"{target}'s {limit}")


def static_shared(binary: bytes, symbol: str, what: str) -> int:
    """Kernel `symbol`'s static shared memory in an hsaco (`.group_segment_fixed_size`) or a cubin (the size of its
    `.nv.shared.<symbol>` section, which a kernel without any does not have)."""
    data = unbundle(binary, what) if binary.startswith(BUNDLE_MAGIC) else binary
    elf = Elf(data, what)
    if elf.machine == EM_CUDA:
        return sum(s[3] for s, n in zip(elf.sections, elf.names) if n == f".nv.shared.{symbol}")
    ks = [k for k in amdgpu_metadata(elf)["amdhsa.kernels"] if isinstance(k, dict) and k.get(".name") == symbol]
    lds = ks[0].get(".group_segment_fixed_size") if len(ks) == 1 else None
    if type(lds) is not int or lds < 0:
        raise FamilyError(f"{what}: {symbol}: no integer .group_segment_fixed_size")
    return lds


def check_triton(family_text: str, build_manifests: dict[str, str], binaries: dict[str, bytes],
                 family_path: str = "<family>", specs: dict[str, str] | None = None) -> dict[str, str]:
    """Every entry's manifest text, by entry name, for onboarded Triton kernels: each entry checked against its build
    manifest's signature and constants and against its own code object (`binaries[entry]`); refused (FamilyError, one
    line per refused entry) when any entry is."""
    out, errors = {}, []
    for e in parse_family(family_text, family_path):
        try:
            if e.name not in build_manifests:
                raise FamilyError(f"{family_path}:{e.line}: no build manifest {e.name}.manifest")
            if e.name not in binaries:
                raise FamilyError(f"{family_path}:{e.line}: no code object of {e.name}")
            t = triton_signature(e.name, build_manifests[e.name], f"{e.name}.manifest")
            b = binary_kernels(binaries[e.name], [t.symbol], f"{e.name}'s code object")[t.symbol]
            if isinstance(b, FamilyError):
                raise FamilyError(f"{family_path}:{e.line} ({e.name}): {b}")
            code = code_of(binaries[e.name], f"{e.name}'s code object")
            c = check_entry(e, t.kernel, b, t.consts, family_path)
            sha = None
            if specs and e.name in specs:
                m = re.search(r'"source_sha256"\s*:\s*"([0-9a-f]{64})"', specs[e.name])
                sha = m.group(1) if m else None
            check_triton_values(c, t, sha, f"{family_path}:{e.line} ({e.name})")
            check_range32(c, t, f"{family_path}:{e.line} ({e.name})")
            lds = static_shared(binaries[e.name], t.symbol, f"{e.name}'s code object")
            check_lds(lds, t.shared, code.target, f"{family_path}:{e.line} ({e.name})")
            got = binary_abi_lines(b)
            if t.abis and t.abis != got:
                raise FamilyError(f"{family_path}:{e.line} ({e.name}): the build manifest's abi lines {t.abis} are not "
                                  f"the code object's parameters {got}")
            out[e.name] = manifest(c, code, symbol=t.symbol, shared=t.shared, abis=got)
        except FamilyError as err:
            errors.append(str(err))
    if errors:
        raise FamilyError("\n".join(errors))
    return out


def manifests_rs(names: list[str]) -> str:
    """The include list of a family's manifests, in `.family` order: the item `MANIFESTS: &[&[u8]]`, which a model's
    crate `include!`s inside a module (generated with the manifests, never edited; `rustfmt::skip` keeps its one
    entry per line)."""
    lines = ["// Generated by tools/kbuild/family.py --out, with the manifests beside it; never edited.",
             "/// The family's manifests, one per entry, in `.family` order.", "#[rustfmt::skip]",
             "pub const MANIFESTS: &[&[u8]] = &["]
    lines += [f'    include_bytes!("{n}.manifest"),' for n in names]
    lines.append("];")
    return "\n".join(lines) + "\n"


_LISTED = re.compile(r'    include_bytes!\("([A-Za-z_]\w*)\.manifest"\),')


def listed_entries(rs: str, path: str) -> list[str]:
    """The entries an existing `MANIFESTS.rs` lists: refused unless it is exactly `manifests_rs` of them (so `--out`
    deletes only files this tool wrote)."""
    names = [m.group(1) for m in (_LISTED.fullmatch(line) for line in rs.splitlines()) if m]
    if manifests_rs(names) != rs:
        raise FamilyError(f"{path}: not family.py's MANIFESTS.rs form; refusing to replace the manifests it lists")
    return names


def plan_out(manifests: dict[str, str], out: str, copies: str | None) -> tuple[dict[str, str], list[str]]:
    """What `--out` (and `--copies`) make of OUT: the files to write (path -> text, only those that differ) and the
    listed manifests whose entry is gone (to delete). Refuses a copy of a gone entry."""
    old: list[str] = []
    rs_path = os.path.join(out, "MANIFESTS.rs")
    if os.path.exists(rs_path):
        with open(rs_path) as f:
            old = listed_entries(f.read(), rs_path)
    want = {os.path.join(out, f"{n}.manifest"): t for n, t in manifests.items()}
    want[rs_path] = manifests_rs(list(manifests))
    gone = [os.path.join(out, f"{n}.manifest") for n in old if n not in manifests]
    if copies:
        for name in sorted(os.listdir(copies)):
            entry = name.removesuffix(".manifest")
            if name.endswith(".manifest") and entry in manifests:
                want[os.path.join(copies, name)] = manifests[entry]
            elif name.endswith(".manifest") and entry in old:
                raise FamilyError(f"{os.path.join(copies, name)}: a copy of {entry}, which the family no longer has")
    writes = {}
    for path, text in want.items():
        try:
            with open(path) as f:
                same = f.read() == text
        except FileNotFoundError:
            same = False
        if not same:
            writes[path] = text
    return writes, [g for g in gone if os.path.exists(g)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("family")
    ap.add_argument("source", nargs="?")
    ap.add_argument("binary", nargs="?", help="the source compiled: a cubin (nvcc -cubin) or an hsaco (hipcc --genco)")
    ap.add_argument("--triton", nargs=2, metavar=("BUILD_MANIFESTS", "BINARIES"),
                    help="onboarded kernels: each entry's build manifest and its <entry>.hsaco or .cubin, in these dirs")
    ap.add_argument("--out", help="write one <entry>.manifest per entry here, and MANIFESTS.rs, their include list; "
                    "the previous output (what the old MANIFESTS.rs lists) is replaced")
    ap.add_argument("--copies", help="a directory of verbatim copies of some entries' manifests, kept identical")
    ap.add_argument("--compare", action="store_true", help="write nothing; exit 1 if --out/--copies would change")
    ap.add_argument("--cpp", default="cpp")
    ap.add_argument("--image-manifest", help="the binary's image manifest: its provenance lines end every manifest")
    a = ap.parse_args(argv)
    if (a.copies or a.compare) and not a.out:
        ap.error("--copies and --compare need --out")
    if (a.triton is None) == (a.source is None or a.binary is None) or (a.triton and (a.source or a.binary)):
        ap.error("give SOURCE BINARY, or --triton BUILD_MANIFESTS BINARIES")
    if a.triton and a.image_manifest:
        ap.error("--image-manifest is for SOURCE BINARY (an onboarded entry's build record is its build manifest)")
    try:
        if a.triton:
            with open(a.family) as f:
                text = f.read()
            names = [e.name for e in parse_family(text, a.family)]
            mdir, bdir = a.triton
            ms, bs, ss = {}, {}, {}
            for n in names:
                spec = os.path.join(mdir, "..", "specs", f"{n}.json")
                if os.path.exists(spec):
                    with open(spec) as h:
                        ss[n] = h.read()
                for d, ext, into, mode in ((mdir, "manifest", ms, "r"), (bdir, "hsaco", bs, "rb"),
                                           (bdir, "cubin", bs, "rb")):
                    path = os.path.join(d, f"{n}.{ext}")
                    if os.path.exists(path):
                        with open(path, mode) as h:
                            into[n] = h.read()
            manifests = check_triton(text, ms, bs, a.family, ss)
        else:
            image = None
            if a.image_manifest:
                with open(a.image_manifest) as m:
                    image = (m.read(), a.image_manifest)
            with open(a.family) as f, open(a.source) as g, open(a.binary, "rb") as h:
                source = with_local_includes(g.read(), os.path.dirname(os.path.abspath(a.source)))
                manifests = check(f.read(), source, h.read(), a.family, a.cpp, a.binary, image)
        writes, gone = plan_out(manifests, a.out, a.copies) if a.out else ({}, [])
    except FamilyError as e:
        for line in str(e).splitlines():
            print(f"family: {line}", file=sys.stderr)
        return 1
    if a.compare:
        for path in writes:
            print(f"family: {path} differs from its regeneration", file=sys.stderr)
        for path in gone:
            print(f"family: {path} is listed but its entry is gone", file=sys.stderr)
        print(f"family: {len(manifests)} entries checked, {len(writes) + len(gone)} files differ")
        return 1 if writes or gone else 0
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        for path in gone:
            os.remove(path)
        for path, text in writes.items():
            with open(path, "w") as f:
                f.write(text)
    print(f"family: {len(manifests)} entries checked" + (f", {len(writes)} files written, {len(gone)} deleted"
                                                        if a.out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
