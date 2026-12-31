#!/usr/bin/env python3
"""Build every CUDA code object of a kernels directory from its spec and refuse any digest mismatch.

RUN IT ONLY WHERE NOTHING CAN REACH OUT, no network and no docker socket (a sealed run of the pool): it runs the makers of others, Triton's, CuTe-DSL's and Humming's, in the
interpreters that it is given, and cuts nothing itself. Fetch and install their wheels first. nvcc alone runs in a container of its own without a network.

    python3 -I cuda_rebuild.py OUT --kernels DIR [--entries DIR] [--triton VERSION=PYTHON ...] [--cutedsl VERSION=PYTHON] [--humming VERSION=PYTHON] [--docker PATH] [--write] [ENTRY ...]
    python3 -I cuda_rebuild.py --wheel-files WHEEL     # print a wheel's two toolchains.json pins
    python3 -I cuda_rebuild.py --check-derivable DIR...  # no build: each manifest's lines the spec and tree decide

DIR holds `specs/<entry>.json`, `manifests/<entry>.manifest` and `toolchains.json` (for Qwen3.6 on H100:
coral/std/kernels/h100/kernels/sm90-qwen). Each spec names a source by a path relative to DIR (the sm90 specs
name the gfx90a sources, `../../../mi210/kernels/gfx90a/src/...`, so one source serves both targets) and is checked against the spec's
SHA-256. Writes OUT/<entry>.cubin and OUT/SHA256SUMS (matching objects only); prints one line per entry; exits 1 if
any entry mismatches or fails. `--entries DIR2` takes `specs/` and `manifests/` from DIR2 instead, the sources and
toolchains still from DIR: the planted kernels that `qualify` refuses (coral/tests/planted/sm90-qualify) are built from
the served kernels' own sources, the ones of one DIR at a time, by name. A planted spec may state one change of a source (`patch`, [`patched`]).

- Triton entries (`"compiler": "triton"`): compiled by `triton.compile` for the spec's target `cuda:<capability>:32`
  in the interpreter named for the spec's Triton version (`--triton 3.8.0=/path/python`), in its own process with a
  fresh cache, no caller `TRITON_*` setting and no GPU (the wheel's bundled ptxas assembles). DIR/toolchains.json pins
  each version's wheel by its file's SHA-256 (`wheel_sha256`) and that wheel's file list (`files`: [`files_digest`]
  of the wheel's own RECORD, which `--wheel-files WHEEL` prints). The interpreter's install must be that wheel's:
  every file the wheel ships is read back and hashed, each must match its RECORD row, and the rows' digest must be the
  pin, else every entry of that version is refused. The manifest's compiler line records the math options the build
  passed to Triton, read from that options object (MATH_OPTIONS: `ftz` from `enable_reflect_ftz`, libdevice's flush
  to zero, and `fp-fusion` from `enable_fp_fusion`), which kernel-verifiers' citation gate reads. Pip's own additions (compiled `.pyc` files, launcher scripts
  outside the package, INSTALLER, REQUESTED, direct_url.json, RECORD) are not the wheel's and are not counted, so any
  fresh install of the pinned wheel passes. The spec format is gfx90a_rebuild.py's, whose argument parser this tool
  shares.
- nvcc entries (`"compiler": "nvcc"`): `nvcc -x cu -cubin -arch=sm_<capability>[a] -O3 <flags> -I<include>...
  -I<tree>... -D<define>...` run in the Docker image toolchains.json pins by digest (`docker run --network none`, the
  kernels directory mounted read-only; nvcc's `--dryrun` steps run as one script whose device-compiler step reads a
  fixed module id, see module_id), whose `nvcc --version` must report the pinned release line. A source that turns
  floating-point contraction off with `#pragma clang fp contract(off)` (hipcc honours it, nvcc ignores it) is refused
  unless the spec's flags carry `--fmad=false`, so a product and a sum stay two roundings as on gfx90a. `includes` are
  this project's build shims (one provenance line per `.h` the source reads, transitively: shim_provenance); `trees`
  are vendored upstream include trees (CUTLASS, FlashAttention-3's hopper/), each recorded by one provenance line with
  its [`tree_digest`].

- Humming entries (`"compiler": "humming"`): humming_form.py says what a spec names and what a manifest says; humming_worker.py makes the objects in the
  interpreter whose wheels DIR/toolchains.json pins under `humming`, with no GPU and no driver.

The pin: a manifest's `code-sha256` (the whole cubin). `--write` (re)writes each built entry's manifest instead of
comparing: symbol, target, digest, block (warps x 32 for Triton, the spec's for nvcc), dynamic shared memory, the
spec's `grid` when it has one (three expressions in the declaration table's language: the launch grid this build needs,
e.g. vLLM's CUDA split of a grid whose y would pass 65535; an image bound by a Triton family ABI has none, because the
family states its grid and the verified join refuses a manifest `grid` line), the
arguments in order (Triton appends its two null scratch pointers), the compile-time constants sorted by name, and the
provenance lines. Each Triton build also checks that its PTX entry declares exactly the manifest's argument count.

Image specs (`"image": NAME` instead of `"entry"`): a model's own kernel source, every extern "C" kernel of one file
in one code object (std/kernels/h100/images: qwen36.cu). The object builds once with nvcc
as above; its manifest is `manifests/NAME.manifest` in the image form: the header, `entry NAME`, `target`, the
object's `code-sha256` once, the provenance lines, then one `kernel <symbol> <block> <shared>` line per kernel, in the
order of the file `--image-kernels NAME=FILE` gives (the image's kernel table: model_images.sh passes the committed
manifest's own kernel lines; this tool copies those lines and never parses them), each followed by that kernel's `param`
lines: its launch parameters read from its extern "C" signature in the source as nvcc preprocesses it with the spec's
flags in the same pinned image (`nvcc -E`, so macro-built entries count; see image_params.py). A kernel line with no
signature, or with no parameters, refuses the image. An image spec builds only with its `--image-kernels` file. Compare mode regenerates the manifest text and diffs it against the committed file, so no
reader here parses the image form (the one reader is the verified `parse_manifest`).

Behind-main guard (every build, both modes): before an entry builds, `git fetch origin main` (a failed fetch refuses:
never a stale origin/main) and refuse unless HEAD contains every origin/main commit that touched the entry's source or
the local headers and directories it reads, behind links too (a cherry-pick of it in HEAD counts: its `-x` trailer, or an
equal patch-id), naming each missing commit and its path (merge main first). Compare mode
may pass `--allow-behind-main` to warn and go on (reproducing an old pin); `--write` with it is refused.
A run that already fetched main and cannot fetch (the build pool mounts the checkout's .git read-only) passes main's
sha as `--main-sha SHA` or in `CORAL_MAIN_SHA`: the guard then compares against that commit and fetches nothing. With
no fetch and no sha, `--allow-behind-main` compares against the local origin/main as it stands, or skips the check
when there is none, warning either way; without it the build is refused.

Struct layout probe (a kernels directory with `probe/probe.json`, sm90-fa3): after the entries, the rebuild compiles the
probe with the named spec's own nvcc flags in the pinned image, runs it and writes (`--write`) or compares each entry's
by-value struct field table, `structs/<entry>.fields` (the clean reader's input for a `b<n>` parameter), whose comment
lines pin the probe source, the image, the flag line and the entry's code-sha256; check_derivable refuses a table whose
pins are stale.

Stdlib only in this process. Negative control: `--plant ENTRY` flips one byte of that entry's built object before the
comparison, so the run must report it as a mismatch (tests: test_cuda_rebuild.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gfx90a_rebuild import (DTYPES, behind_main, const_text, manifest_fields, param_hint, param_line,  # noqa: E402
                            patch_lines, patched, sha)
from image_params import with_params  # noqa: E402
from sass_fp8_sums import problems as fp8_sum_problems  # noqa: E402
from family import FamilyError, abi_lines  # noqa: E402
import humming_form  # noqa: E402

# hipcc honours this pragma; nvcc ignores it and contracts a * b + c into one FMA unless --fmad=false is given.
NO_CONTRACT = '#pragma clang fp contract(off)'
TYPES = {'fp32': 'f32', 'f32': 'f32', 'i32': 'i32', 'i64': 'i64', 'u32': 'i32', 'u64': 'i64'}


def cuda_arch(target: str) -> str:
    """The nvcc architecture of a `cuda:<capability>[a]:32` spec target (refused otherwise): `90`, or `90a` for sm_90's
    architecture-specific features (wgmma, setmaxnreg), which Hopper kernels such as FlashAttention-3 need; built for
    plain sm_90 they compile to nothing."""
    parts = target.split(':')
    if len(parts) != 3 or parts[0] != 'cuda' or parts[2] != '32' or not re.fullmatch(r'[0-9]+a?', parts[1]):
        raise ValueError(f'target {target!r} is not cuda:<capability>[a]:32')
    return parts[1]


def capability(target: str) -> int:
    """The compute capability of a Triton spec's `cuda:<capability>:32` target (Triton takes no `a` suffix)."""
    arch = cuda_arch(target)
    if not arch.isdigit():
        raise ValueError(f'target {target!r}: a Triton build takes a plain capability, not an arch-specific one')
    return int(arch)


def source_of(spec: dict, kernels: Path) -> Path:
    if 'file' in spec:
        return kernels / spec['file']
    return kernels / spec['path'] / (spec['module'].replace('.', '/') + '.py')


def refuse_patch(spec: dict, served: bool) -> None:
    """No kernel of a served folder has a `patch`, whatever its name says, and none of a compiler that would leave it out without a word."""
    if 'patch' in spec and (served or 'image' in spec or spec['compiler'] not in ('nvcc', 'triton')):
        raise ValueError(f'{spec.get("image", spec.get("entry"))}: a patch is for a planted nvcc or Triton kernel outside of the served folders')


def tensordesc_ndim(p) -> int:
    """The rank of a host tensor-descriptor parameter type (`tensordesc<fp8e4nv[1, 64, 128]>`, Triton's signature
    form), counted as Triton's `expand_signature` counts it; 0 for any other parameter."""
    if not (isinstance(p, str) and p.startswith('tensordesc<')):
        return 0
    if not re.fullmatch(r'tensordesc<[a-z0-9]+\[[0-9]+(, [0-9]+)*\]>', p):
        raise ValueError(f'tensor descriptor type {p!r} is not tensordesc<dtype[d0, d1, ...]>')
    return p.count(',') + 1


# Triton 3.8's TMA element type per tensor-descriptor dtype (`TMA_DTYPE_DEVICE_TO_HOST`: every 1-byte type is
# encoded as UINT8): the `tmap` line's dtype word, Triton's `elem_type` code and the element's bytes.
TMAP_DTYPES = {'fp8e4nv': ('u8', 0, 1), 'fp8e5': ('u8', 0, 1), 'i8': ('u8', 0, 1), 'u8': ('u8', 0, 1)}


def tensordesc_parts(p: str) -> tuple:
    """(dtype, block) of a host tensor-descriptor type `tensordesc<fp8e4nv[1, 64, 128]>`, the block outermost first."""
    tensordesc_ndim(p)
    dtype, _, rest = p[len('tensordesc<'):-1].partition('[')
    return dtype, [int(x) for x in rest[:-1].split(', ')]


def triton_swizzle(inner_bytes: int) -> int:
    """The swizzle Triton 3.8 picks for a TMA block whose innermost row is `inner_bytes` bytes (its NVMMA shared
    layout): the widest of 128, 64 and 32 bytes that divides the row, else none (0). The build checks it against the
    compile's own `tensordesc_meta`."""
    return next((w for w in (128, 64, 32) if inner_bytes % w == 0), 0)


# What the address of a tensor map is a multiple of: `cuTensorMapEncodeTiled` takes no other base. The number of a map's `param` line.
MAP_MULTIPLE = 16
# How a kernel uses a map's bytes, the last word of its `family tmap` line.
MAP_USES = ('read', 'write')
# The element type a map has for the format that a family block declares of its parameter.
# `tf32`: f32 numbers in memory, which the map loads rounded to 11 significant bits.
MAP_ELEMS = {'fp8e4m3': 'u8', 'u8': 'u8', 'bf16': 'bf16', 'f32': 'f32', 'tf32': 'tf32'}


def tmap_lines(spec: dict) -> list:
    """The family `tmap` line of each host tensor-descriptor parameter, in kernel order (without the `family `
    prefix): the parameter, its element type, the global dims (innermost first, sizes over the family's dims) and
    strides as the spec's `tmaps` entry states them (Triton has no view of the family's dims), and the box, swizzle,
    L2 promotion and out-of-bounds fill as Triton 3.8's launcher encodes them (`make_tensordesc_arg`: the block
    reversed, 128-byte L2 promotion, zero fill for a descriptor without `nan` padding, no interleave, unit element
    strides). A descriptor parameter without a `tmaps` entry is refused."""
    lines, tmaps = [], spec.get('tmaps', {})
    if spec.get('compiler', 'triton') != 'triton':
        return lines
    for name, p in spec.get('params', {}).items():
        if not tensordesc_ndim(p):
            continue
        if name not in tmaps:
            raise ValueError(f'tensor descriptor {name} has no tmaps entry (its dims and strides)')
        t = tmaps[name]
        dtype, block = tensordesc_parts(p)
        if dtype not in TMAP_DTYPES:
            raise ValueError(f'tensor descriptor {name}: no TMA element type for {dtype}')
        word, _, size = TMAP_DTYPES[dtype]
        dims = t['dims'].split()
        if len(dims) != len(block):
            raise ValueError(f'tensor descriptor {name}: {len(dims)} dims for a rank-{len(block)} block')
        box = list(reversed(block))
        sw = triton_swizzle(box[0] * size)
        lines.append(f'tmap {name} {word} dims {" ".join(dims)} strides {t["strides"]} '
                     f'box {" ".join(map(str, box))} swizzle {f"{sw}b" if sw else "none"} l2 128b oob zero')
    return lines


def check_tensordesc_meta(spec: dict, meta) -> None:
    """Refuse a build whose compile encodes a descriptor differently from `tmap_lines`' reading of the spec (Triton's
    `tensordesc_meta`: swizzle code 0..3 for none/32/64/128 bytes, element type, block)."""
    descs = [(n, p) for n, p in spec['params'].items() if tensordesc_ndim(p)]
    if len(meta or []) != len(descs):
        raise ValueError(f'the compile reports {len(meta or [])} descriptors, the spec {len(descs)}')
    for (name, p), m in zip(descs, meta):
        dtype, block = tensordesc_parts(p)
        _, code, size = TMAP_DTYPES[dtype]
        want = ({0: 0, 32: 1, 64: 2, 128: 3}[triton_swizzle(block[-1] * size)], code, block)
        got = (m['swizzle'], m['elem_type'], list(m['block_size']))
        if got != want or m.get('fp4_padded') or m.get('is_im2col'):
            raise ValueError(f'tensor descriptor {name}: the compile encodes {m}, the tmap line {want}')


def cuda_hint(name: str, p: str) -> tuple:
    """(type, divisibility or '') of a run-time parameter of an H100 spec. An `S` (every offset from the pointer fits in
    32 bits) is refused: only Triton's AMD compiler reads it. The CUDA compiler gives the same bytes with and without
    it, so an H100 object has no such limit, and a manifest that states one would refuse buffers the object can take."""
    ty, div, rng = param_hint(name, p)
    if rng:
        raise ValueError(f'parameter {name}: {p!r} marks 32-bit offsets (tt.pointer_range 32), which Triton\'s CUDA '
                         'compiler ignores: take the S out of the H100 spec')
    return ty, div


def triton_params(spec: dict, arg_names: list) -> tuple:
    """(param lines, const lines) of a Triton spec, the arguments in kernel order, each as [`param_line`] writes it, its hint one [`cuda_hint`] takes. A
    host tensor descriptor (`tensordesc<...>`, a TMA `TensorDescriptor` argument) is the words Triton's NVIDIA launcher
    passes for it (`expand_signature` with TMA metadata): the 128-byte `CUtensorMap` by value (`tmap`), then the
    descriptor's shape as `ndim` i32 words and its strides as `ndim` i64 words, named `<param>_shape_<i>` and
    `<param>_stride_<i>`."""
    params, consts = [], []
    for name in arg_names:
        p = spec['params'][name]
        if ndim := tensordesc_ndim(p):
            params.append(f'param {name} tmap {MAP_MULTIPLE}')
            params += [f'param {name}_shape_{i} i32 1' for i in range(ndim)]
            params += [f'param {name}_stride_{i} i64 1' for i in range(ndim)]
        elif isinstance(p, str) and p != 'one':
            cuda_hint(name, p)
            params.append(param_line(name, p, TYPES))
        else:
            consts.append((name, 1 if p == 'one' else p))
    params += ['param global_scratch null 1', 'param profile_scratch null 1']
    return params, [f'const {n} {const_text(v)}' for n, v in sorted(consts)]


def block_text(block) -> str:
    """A spec's block as the manifest writes it: `N` for a 1D block, `XxY[xZ]` for a list (a kernel indexing
    `threadIdx.y`, such as FlashInfer's norms at (32, warps), needs its 2D shape, not the thread count)."""
    if isinstance(block, list):
        if not 1 <= len(block) <= 3 or not all(isinstance(b, int) and b > 0 for b in block):
            raise ValueError(f'block {block} is not 1 to 3 positive integers')
        return 'x'.join(map(str, block))
    return str(block)


def check_lines(spec: dict, kernels: Path, name: str, shown: str) -> None:
    """Refuse `shown`, the source lines a spec gives for what it says of `name`, unless it is "file:line, ..", each a line
    that the file has; files from the kernels directory."""
    for m in (re.fullmatch(r'([^\s:]+):([1-9][0-9]*)', x.strip()) for x in str(shown).split(',')):
        if not m or not (kernels / m[1]).is_file() or int(m[2]) > len((kernels / m[1]).read_text().splitlines()):
            raise ValueError(f'{spec["entry"]}: {name}: {shown!r} is not a list of source lines')


def need_line(spec: dict) -> list:
    """A spec's `shared_need` as one manifest line, or none: how many bytes of its shared memory a launch indexes.
    `family shared-need <bytes>` when the build alone fixes them; `family shared-need <bytes> <each> <argument>` when a launch
    argument sizes them: bytes + each * argument. The spec says `bytes`, `per` ({argument: each}, at most one, a plain
    parameter by its name) and `lines`, the source lines that show it. A CuTe-DSL entry's is the build's own number, the
    struct of its shared memory: its spec types no parameter that could size it."""
    need = spec.get('shared_need')
    if need is None:
        return []
    entry = spec['entry']
    whole = lambda n, least: isinstance(n, int) and not isinstance(n, bool) and n >= least
    if not isinstance(need, dict) or not {'bytes', 'lines'} <= set(need) <= {'bytes', 'per', 'lines'}:
        raise ValueError(f'{entry}: shared_need {need} is not bytes, lines and perhaps per')
    per = need.get('per', {})
    if (not isinstance(per, dict) or len(per) > 1 or not whole(need['bytes'], 0) or not all(whole(n, 1) for n in per.values())
            or not need['bytes'] + len(per)):
        raise ValueError(f'{entry}: shared_need {need} is no number of bytes, or more than one argument')
    typed = spec.get('params', [])
    names = [p[0] for p in typed] if isinstance(typed, list) else list(typed)
    if not set(per) <= set(names):
        raise ValueError(f'{entry}: shared_need names {list(per)}, which is no parameter')
    return [' '.join(map(str, ['family shared-need', need['bytes'], *(w for x, n in per.items() for w in (n, x))]))]


def check_need(spec: dict, shared: int) -> None:
    """Refuse a `shared_need` that the entry's shared memory does not hold: the fixed bytes, or one item; and one of a CuTe-DSL entry
    that is not all of it, the struct that its launch asks the memory for."""
    if spec.get('compiler') == 'cutedsl' and need_line(spec) and spec['shared_need'].get('bytes') != shared:
        raise ValueError(f'{spec["entry"]}: the build takes {shared} shared bytes, its shared_need says {spec["shared_need"]}')
    if need_line(spec) and spec['shared_need']['bytes'] + sum(spec['shared_need'].get('per', {}).values()) > shared:
        raise ValueError(f'{spec["entry"]}: {shared} shared bytes do not hold shared_need {spec["shared_need"]}')


def shared_bytes(text: str) -> int:
    """A kernel manifest's `shared` line, which it must have once."""
    lines = [x.split() for x in text.splitlines() if x.startswith('shared ')]
    if len(lines) != 1 or len(lines[0]) != 2:
        raise ValueError(f'the manifest has {len(lines)} `shared` lines, not one')
    return int(lines[0][1])


# The entries with shared memory whose manifest does not say yet what a launch needs of it: `<family>/<entry>` a line, the
# family by its path below std/kernels.
NEED_UNSAID = Path(__file__).resolve().parent / 'shared_need_unsaid.txt'


def family_path(kernels: Path) -> str:
    """A kernels directory by its path below std/kernels; empty for one outside of it, which no list names."""
    d, std = kernels.resolve(), Path(__file__).resolve().parents[2] / 'std' / 'kernels'
    return d.relative_to(std).as_posix() if std in d.parents else ''


def need_problems(kernels: Path, family: str, unsaid: Path = NEED_UNSAID) -> list:
    """An entry with shared memory says what it needs of it, or stands in the list of those that do not yet. The list
    only shrinks: an entry in it that is gone, has no shared memory or says its need is a problem too."""
    listed = {x.strip() for x in unsaid.read_text().splitlines() if x.strip() and not x.startswith('#')}
    silent, problems = set(), []
    for sp in sorted((kernels / 'specs').glob('*.json')):
        spec = json.loads(sp.read_text())
        if 'image' in spec or not spec.get('target', '').startswith('cuda:'):
            continue
        text = (kernels / 'manifests' / f'{spec["entry"]}.manifest').read_text()
        if 'shared_need' in spec:
            check_lines(spec, kernels, 'shared_need', spec['shared_need']['lines'])
        elif shared_bytes(text) > 0 and spec['compiler'] != 'humming':  # its manifest has the object's own number (humming_form.derivable_problems)
            silent.add(f'{family}/{spec["entry"]}')
    problems += [f'{x}: shared memory without a shared_need in its spec' for x in sorted(silent - listed)]
    mine = {x for x in listed if x.rpartition('/')[0] == family}
    return problems + [f'{x}: take it out of {unsaid.name}, it has nothing left to say' for x in sorted(mine - silent)]


def family_words(spec: dict) -> list:
    """The lines of a spec's `family` block, each as its words, without the last one, `end`. Refused: anything but a non-empty
    list of strings, and an `end` before the last line."""
    fam = spec['family']
    if not isinstance(fam, list) or not fam or not all(isinstance(x, str) and x.strip() for x in fam):
        raise ValueError(f'{spec["entry"]}: family must be a non-empty list of lines')
    body = [x.split() for x in fam]
    if ['end'] in body[:-1]:
        raise ValueError(f'{spec["entry"]}: family has an `end` before its last line')
    return body[:-1] if body[-1] == ['end'] else body


# The kinds of a `param` line that a family block's word for the parameter may stand for (`blob N` is `bN`). `u32` also stands
# for an `f32` whose bits the block gives, and `tmap` for the 128 bytes that a C++ signature shows.
FAMILY_KINDS = {'buf': ('ptr',), 'null': ('null',), 'tmap': ('tmap', 'b128'), 'u32': ('u32', 'f32'), 'given32': ('f32',),
                'bool': ('bool',), 'i32': ('i32',), 'i64': ('i64',), 'u64': ('u64',), 'f32': ('f32',)}
# Triton's word, in a spec's `params`, for the number format that a family block names. Triton compiles from the one and the block's is prose
# beside it, so the two are held against each other; a format without a row here is refused.
TRITON_FORMATS = {'bf16': 'bf16', 'f32': 'fp32', 'fp8e4m3': 'fp8e4nv', 'i32': 'i32'}


def check_triton_format(spec: dict, w: list) -> None:
    """Refuse a family block's `buf` or `tmap` line whose format is not that of the parameter's type in a Triton spec."""
    if spec.get('compiler') != 'triton' or w[2] not in ('buf', 'tmap'):
        return
    typed, said = str(spec['params'].get(w[1])), w[4] if len(w) > 4 else ''
    word = re.match(r'\*(\w+)(?::\d+\w?)?$|tensordesc<(\w+)\[', typed)
    if not word or TRITON_FORMATS.get(said) != (word[1] or word[2]):
        raise ValueError(f'{spec["entry"]}: the family block says {" ".join(w)}, the spec types it {typed}')


def family_params(spec: dict, params: list) -> list:
    """The `param` lines of an entry with a family block: the build's own, `params`, a tensor map's with its kind and its
    multiple. The manifest states each parameter in this one line; the block's `param` lines stay in the spec, and are held to
    the build's here: the same names in the same order, each kind one that the block's word may stand for, and each format of a Triton entry's the one that its spec types."""
    said = [w for w in family_words(spec) if w[0] == 'param']
    if [w[1] if len(w) > 2 else None for w in said] != [x.split()[1] for x in params]:
        raise ValueError(f'{spec["entry"]}: the family block states the parameters {[w[1:2] for w in said]}, the build '
                         f'{[x.split()[1] for x in params]}')
    out = []
    for w, line in zip(said, params):
        kind = line.split()[2]
        if kind not in ((f'b{w[3]}',) if w[2] == 'blob' and len(w) > 3 else FAMILY_KINDS.get(w[2], ())):
            raise ValueError(f'{spec["entry"]}: the family block says {" ".join(w[1:3])}, the build {line}')
        check_triton_format(spec, w)
        out.append(f'param {w[1]} tmap {MAP_MULTIPLE}' if w[2] == 'tmap' else line)
    return out


def map_lines(spec: dict) -> list:
    """The `tmap` lines of an entry, each with its use, `read` or `write`, as the last word. A map that is a parameter of its
    own has the use of the block's `param` line, whose format is held to the map's element; a map inside a struct has no such
    line, and the spec writes the use behind its place."""
    body = family_words(spec)
    own, stated = {w[1]: w for w in body if w[0] == 'param'}, [w for w in body if w[0] == 'tmap']
    if stated and tmap_lines(spec):
        raise ValueError(f'{spec["entry"]}: family states tmap lines its tensor descriptors also render')
    out = []
    # A Triton host tensor descriptor's map is rendered from its parameter type and the spec's `tmaps` entry.
    for w in stated + [x.split() for x in tmap_lines(spec)]:
        said = own.get(w[1])
        if said is None:
            if 'in' not in w or w[-1] not in MAP_USES:
                raise ValueError(f'{spec["entry"]}: tmap {w[1]}: no parameter of this name, and no `in PARAM OFFSET read` or `write`')
        elif w[-1] in MAP_USES or 'in' in w or said[2] != 'tmap' or len(said) < 5 or said[3] not in MAP_USES:
            raise ValueError(f'{spec["entry"]}: tmap {w[1]}: its use, read or write, is the word of its param line, once')
        elif MAP_ELEMS.get(said[4]) != w[2]:
            raise ValueError(f'{spec["entry"]}: tmap {w[1]}: element {w[2]}, its param line declares {said[4]}')
        out.append(' '.join(w if said is None else [*w, said[3]]))
    for name, w in own.items():
        if w[2:3] == ['tmap'] and not any(x.split()[1] == name for x in out):
            raise ValueError(f'{spec["entry"]}: {name} is a tensor map without a tmap line')
    return out


def past_edge_lines(spec: dict) -> list:
    """A line for each map in the spec's `stores_past_edge`: the kernel stores boxes that go past its tensor's edge, and is right only if such a store writes
    nothing there. That is a premise about the hardware. Refused: a name that is no map of the entry that it writes through."""
    if 'stores_past_edge' not in spec:
        return []
    written = {w[1] for w in (x.split() for x in map_lines(spec)) if w[-1] == 'write'}
    if other := [m for m in spec['stores_past_edge'] if m not in written]:
        raise ValueError(f'{spec["entry"]}: stores_past_edge names {other}, which it does not write through')
    return [f'provenance premise {m}: a store writes nothing past the edge of the tensor; no page of NVIDIA\'s says it, runs on an H100 do'
            for m in spec['stores_past_edge']]


def carry_lines(spec: dict) -> list:
    """`carry NAME in PARAM OFFSET`, one line for every size that the launch gives a map by name: the argument that holds it.
    A struct's field is named in the block. A parameter of its own is the number that the block's `param` line gives the
    name, at byte 0. Refused: a name of a map's sizes, strides or box that no argument holds, or that two hold."""
    body = family_words(spec)
    holders = [(w[1], ' '.join(w)) for w in body if w[0] == 'carry']
    holders += [(w[3], f'carry {w[3]} in {w[1]} 0') for w in body
                if w[0] == 'param' and w[2] in ('i32', 'u32', 'i64', 'u64') and len(w) == 4]
    out = [' '.join(w) for w in body if w[0] == 'carry']
    for line in map_lines(spec):
        for name in re.findall(r'\b(?!(?:dims|strides|box|packed|mul|ceil|min)\b)[A-Za-z_]\w*', line[line.index(' dims '):line.index(' swizzle ')]):
            by = [x for n, x in holders if n == name]
            if len(by) != 1:
                raise ValueError(f'{spec["entry"]}: {len(by)} arguments hold the size {name} of {line.split()[1]}, not one')
            out += [x for x in by if x not in out]
    return out


def family_lines(spec: dict) -> list:
    """A spec's `family` block as manifest lines, `family <line>` each, ending `family end`. Its parameters are the manifest's
    `param` lines (`family_params`); every size name of a map has its `carry` line and every map its use."""
    body = [' '.join(w) for w in family_words(spec) if w[0] not in ('param', 'carry', 'tmap')]
    return [f'family {x}' for x in body + carry_lines(spec) + map_lines(spec)] + need_line(spec) + ['family end']


def cluster_line(spec: dict) -> list:
    """A spec's `cluster X Y Z` line (the compiled thread-block cluster shape the loader checks against the binary and
    every launch carries), or none."""
    c = spec.get('cluster')
    if c is None:
        return []
    if not (isinstance(c, list) and len(c) == 3 and all(isinstance(v, int) and v > 0 for v in c)):
        raise ValueError(f'{spec["entry"]}: cluster {c} is not three positive integers')
    return ['cluster ' + ' '.join(map(str, c))]


def struct_ptr_paths(kernels: Path, entry: str) -> list:
    """The pointer fields of entry's committed struct field table (`structs/<entry>.fields`, `field <param> <offset>
    ptr <path>`), by source path; none when it has no table. A `wait-first-after` name may be one of them: the clean
    reader places each struct field as its own arg, named by that path."""
    t = kernels / STRUCTS / f'{entry}.fields'
    if not t.exists():
        return []
    return [x.split()[4] for x in t.read_text().splitlines() if x.split()[:1] == ['field'] and len(x.split()) >= 5
            and x.split()[3] == 'ptr']


def parse_form(toks: list) -> tuple:
    """(early-read names, trigger after wait) of a `pdl` line's tokens; ValueError on any other form."""
    toks = list(toks)
    trigger = bool(toks) and toks[-1] == 'trigger-after-wait'
    if trigger:
        toks.pop()
    if toks == ['wait-first']:
        return [], trigger
    if len(toks) >= 2 and toks[0] == 'wait-first-after' and 'trigger-after-wait' not in toks:
        return toks[1:], trigger
    raise ValueError(f'`pdl {" ".join(toks)}` is no pdl form (wait-first or wait-first-after NAME.., then optionally '
                     'trigger-after-wait)')


def pdl_line(spec: dict, words: list, fields: list = ()) -> list:
    """A spec's `pdl` line (trust assumption pdl-wait-first: `wait-first` or `wait-first-after NAME..`,
    then optionally `trigger-after-wait`), or none. Refused: any other form, or an early-read name that is neither a
    parameter of the manifest's `words` (its `param` lines) nor a pointer field of its struct field
    table (`fields`, struct_ptr_paths: a by-value struct's pointer, FlashMLA combine's `params.num_splits_ptr`). The
    order it claims is checked against the built object's SASS by coral-sass-pdl."""
    p = spec.get('pdl')
    if p is None:
        return []
    if not isinstance(p, str):
        raise ValueError(f'{spec["entry"]}: pdl {p!r} is not a string')
    names, _ = parse_form(p.split())
    have = {w.split()[1] for w in words if w.startswith('param ')} | set(fields)
    missing = [n for n in names if n not in have]
    if missing:
        raise ValueError(f'{spec["entry"]}: pdl reads {missing} early, which are no parameters')
    return ['pdl ' + ' '.join(p.split())]


def struct_family_problems(spec: dict, layout: dict, param: str) -> list:
    """Why a family-form spec's struct slots do not name its structs' probe-table fields (`layout`, the probe's leaves; a
    leaf without a fifth element is in struct parameter `param`, as in fields_text): each `tmap ... in PARAM OFFSET USE`
    line (a descriptor field's TMA map, which boot mints from) must be a
    descriptor leaf of that name at OFFSET of struct PARAM, each `carry DIM in PARAM OFFSET` an integer leaf of PARAM,
    and every descriptor leaf of every struct needs exactly one tmap line (boot refuses a descriptor without a map).
    Slots are keyed by (PARAM, OFFSET): FlashMLA decode's two structs both have a field at offset 128. A spec without
    `in` slots has nothing to check."""
    lines = [x for x in spec.get('family') or [] if x.split()[:1] in (['tmap'], ['carry']) and ' in ' in x]
    leaves = {(rest[0] if rest else param, off): (path, k) for path, k, off, size, *rest in layout['leaves']}
    problems, mapped = [], []
    for x in lines:
        t = x.split()
        at = (t[t.index('in') + 1], int(t[t.index('in') + 2]))
        path, k = leaves.get(at, (None, None))
        where = f'{at[0]} offset {at[1]}'
        if t[0] == 'tmap' and k != 'tensormap':
            problems.append(f'tmap {t[1]}: {where} is no descriptor field ({path} {k})')
        elif t[0] == 'tmap' and t[1] != path:
            problems.append(f'tmap {t[1]}: {where} is field {path}')
        elif t[0] == 'carry' and k not in ('int', 'uint'):
            problems.append(f'carry {t[1]}: {where} is no integer field ({path} {k})')
        if t[0] == 'tmap':
            mapped.append(at)
    descs = sorted(at for at, (_, k) in leaves.items() if k == 'tensormap')
    if lines and sorted(mapped) != descs:
        problems.append(f'descriptor fields at {descs} need exactly one tmap line each; lines map {sorted(mapped)}')
    return problems


def manifest_text(spec: dict, digest: str, block, shared: int, symbol: str, params: list, consts: list,
                  provenance: list, abi: list | None = None, fields: list = ()) -> str:
    arch = cuda_arch(spec['target'])
    head = ['coral-code-object 1', f'entry {spec["entry"]}', f'symbol {symbol}', f'target cuda:sm_{arch}:32',
            f'code-sha256 {digest}', f'block {block_text(block)}', f'shared {shared}']
    if 'grid' in spec:
        # the launch grid this build needs (never for an image a Triton family ABI binds: the family states its grid)
        head.append('grid ' + json.dumps(spec['grid']))
    head += cluster_line(spec)
    check_need(spec, shared)
    words = family_params(spec, params) + consts + family_lines(spec) if 'family' in spec else params + consts + need_line(spec)
    head += pdl_line(spec, words, fields)
    return '\n'.join(head + words + provenance + (abi or [])) + '\n'


def image_manifest_text(spec: dict, digest: str, provenance: list, kernels: str, unit: str) -> str:
    """The image-form manifest of a model's own kernel object: header, entry, target and digest once, the provenance
    lines, then the kernel lines exactly as given (`kernels`, one `kernel <symbol> <block> <shared>` line each), each
    followed by its kernel's `param` lines from `unit`, the preprocessed source."""
    arch = cuda_arch(spec['target'])
    head = ['coral-code-object 1', f'entry {spec["image"]}', f'target cuda:sm_{arch}:32', f'code-sha256 {digest}']
    rows = [line for line in kernels.splitlines() if line.strip()]
    if not rows or any(not line.startswith('kernel ') for line in rows):
        raise ValueError(f'image {spec["image"]}: the kernel list must be one or more `kernel ...` lines')
    try:
        body = with_params(rows, unit)
    except ValueError as e:
        raise ValueError(f'image {spec["image"]}: {e}') from e
    return '\n'.join(head + provenance + body) + '\n'


# Every `#include` (and `#include_next`) line, and the two forms included_files follows; any other form (a computed
# include, `#include MACRO`) is refused, since the header it reads cannot be named without preprocessing.
INCLUDE_LINE = re.compile(r'^[ \t]*#[ \t]*include(?:_next)?\b[ \t]*(.*)$', re.M)
INCLUDE = re.compile(r'"([^"]+)"|<([^>]+)>')


def _norm(p: Path) -> Path:
    """p made absolute and normalized by its text (`a/../b` is `b`), symlinks kept, as `rglob` lists a directory."""
    return Path(os.path.normpath(os.path.abspath(p)))


def included_files(src: Path, dirs: list = ()) -> list:
    """Every file `src` reads through `#include`, transitively, as the preprocessor searches: a quoted name in the
    including file's own directory, then (both forms) in each of `dirs` (the build's `-I` directories). A name found in
    several places counts at each, and an include inside an `#if` block counts (an over-approximation: a header the
    build may read is never missed); a name found nowhere is a system header and is skipped. An `#include` of any other
    form (a computed include, `#include MACRO`) raises ValueError: the walk cannot name the header it reads, so it fails
    closed rather than miss it. The files, normalized, in the order first found."""
    seen, todo = {}, [_norm(src)]
    while todo:
        f = todo.pop()
        for rest in INCLUDE_LINE.findall(f.read_text(errors='replace')):
            m = INCLUDE.match(rest)
            if not m:
                raise ValueError(f'{f}: computed include `#include {rest.strip()}`: the header it reads cannot be '
                                 'named without preprocessing (included_files fails closed)')
            quoted, angled = m.groups()
            bases = ([f.parent] if quoted else []) + [_norm(d) for d in dirs]
            for b in bases:
                h = _norm(b / (quoted or angled))
                if h not in seen and h.is_file():
                    seen[h] = None
                    todo.append(h)
    return list(seen)


def local_headers(src: Path) -> dict:
    """Every local header (`#include "..."`) an image source reads, transitively, by path relative to the source's
    directory, with its SHA-256."""
    base = _norm(src).parent
    return dict(sorted((os.path.relpath(h, base), sha(h.read_bytes())) for h in included_files(src)))


def shim_provenance(spec: dict, kernels: Path) -> list:
    """The provenance lines of an nvcc entry's build shims: one `provenance shim <path> <sha256>` per `.h` file under
    one of the spec's `includes` directories that the source reads (included_files, searching the includes and trees
    as nvcc's `-I` does), path relative to DIR; per include directory in spec order, sorted by path. A header in the
    directory that the source never reads is not a build input and gets no line. A spec with no `includes` reads no
    shim, so its sources are not walked: vendored trees are recorded whole by their digest (`provenance tree`), and
    CUTLASS 4's computed includes (`#include CUDA_STD_HEADER(tuple)`) need not be followed."""
    if not spec.get('includes'):
        return []
    read = set(included_files(source_of(spec, kernels), [kernels / d for d in spec.get('includes', []) +
                                                         spec.get('trees', [])]))
    lines = []
    for d in spec.get('includes', []):
        base = _norm(kernels / d)
        found = sorted(kernels / d / h.relative_to(base) for h in read
                       if h.suffix == '.h' and base in h.parents)
        lines += [f'provenance shim {h.relative_to(kernels).as_posix()} {sha(h.read_bytes())}' for h in found]
    return lines


def header_provenance(spec: dict, src: Path) -> list:
    """The provenance lines of an image source's local headers: each must be listed in the spec's `headers` at its
    SHA-256, so editing a header is a source change the spec records, like editing the source."""
    found, listed = local_headers(src), spec.get('headers', {})
    if found != listed:
        raise ValueError(f'image {spec["image"]}: the source reads local headers {found}, the spec lists {listed} '
                         'under `headers` (model_images.sh --write refreshes them)')
    return [f'provenance header {h} {d}' for h, d in found.items()]


def entry_paths(spec: dict, kernels: Path) -> list:
    """The tree paths an entry's build reads: its source; an image's local headers (transitively); an nvcc entry's
    spec-listed headers, include directories and trees."""
    if spec.get('compiler') == 'humming':
        return [kernels / 'calls.json']
    src = source_of(spec, kernels)
    if 'image' in spec:
        return [src, *(src.parent / h for h in local_headers(src))]
    return [src, *(src.parent / h for h in spec.get('headers', [])),
            *(kernels / d for d in spec.get('includes', []) + spec.get('trees', []))]


def guarded(spec: dict, kernels: Path) -> list:
    """What the behind-main guard asks about: [`entry_paths`], and the folders that the links in its directories point into,
    since git's log of a link says nothing of a change to the file behind it."""
    paths = entry_paths(spec, kernels)
    return [*paths, *linked([p for p in paths if p.is_dir()])]


def image_provenance(spec: dict, kernels: Path, chain: dict) -> list:
    """An image's provenance lines (source, local headers, compiler, image), all from the spec and the tree."""
    return [f'provenance source {spec["file"]} {spec["source_sha256"]}',
            *header_provenance(spec, source_of(spec, kernels)),
            f'provenance compiler nvcc {chain["version"]} {" ".join(nvcc_flags(spec))}',
            f'provenance image {chain["image"]} module-id {module_id(spec, kernels)}']


def build_image(spec: dict, kernels: Path, chains: dict, docker: str, obj: Path) -> tuple:
    """Build an image spec's object once with nvcc in the pinned image: its provenance lines and its preprocessed
    source (the signatures' one source)."""
    src = source_of(spec, kernels)
    if spec.get('compiler') != 'nvcc':
        raise ValueError(f'image {spec["image"]}: only nvcc builds an image')
    if sha(src.read_bytes()) != spec['source_sha256']:
        raise ValueError(f'source {src.name} digest is not the spec\'s')
    chain = chains['nvcc']
    if NO_CONTRACT in src.read_text() and '--fmad=false' not in spec.get('flags', []):
        raise ValueError(f'{src.name} turns contraction off ({NO_CONTRACT}), which nvcc ignores: the spec needs '
                         'flags ["--fmad=false"]')
    prov = image_provenance(spec, kernels, chain)
    build_nvcc(spec, kernels, chain, docker, obj)
    return prov, preprocess_nvcc(spec, kernels, chain, docker, obj.with_suffix('.ii'))


def ptx_param_count(ptx: str, symbol: str) -> int:
    m = re.search(r'\.entry\s+' + re.escape(symbol) + r'\s*\((.*?)\)', ptx, re.S)
    if not m:
        raise ValueError(f'PTX has no entry {symbol}')
    return len(re.findall(r'\.param\b', m.group(1)))


def worker() -> None:
    """In the pinned Triton interpreter: compile one spec read from stdin; write the cubin and a JSON of its facts."""
    job = json.loads(sys.stdin.read())
    spec, root = job['spec'], Path(job['root'])
    import importlib
    import importlib.util
    import triton
    import triton.backends.compiler
    import triton.compiler
    import triton.language as tl
    import triton.runtime.jit
    if 'module' in spec:
        sys.path.insert(0, str(root / spec['path']))
        mod = importlib.import_module(spec['module'])
    else:
        loader = importlib.util.spec_from_file_location(f'coral_aot_{spec["entry"]}', root / spec['file'])
        mod = importlib.util.module_from_spec(loader)
        sys.modules[loader.name] = mod
        loader.loader.exec_module(mod)
    kernel = getattr(mod, spec['kernel'])
    while not isinstance(kernel, triton.runtime.jit.JITFunction):
        kernel = kernel.fn
    signature, consts, attrs = {}, {}, {}
    for i, name in enumerate(kernel.arg_names):
        p = spec['params'][name]
        if p == 'one':
            signature[name], consts[name] = 'constexpr', 1
        elif not isinstance(p, str):
            if isinstance(p, dict):
                p = p['str'] if 'str' in p else getattr(tl, DTYPES[p['dtype']])
            signature[name], consts[name] = 'constexpr', p
        else:
            signature[name], div = cuda_hint(name, p)
            if div:
                attrs[(i,)] = [['tt.divisibility', int(div)]]
    target = triton.backends.compiler.GPUTarget('cuda', capability(spec['target']), 32)
    opts = triton.compiler.make_backend(target).parse_options({'num_warps': spec['num_warps'], 'num_stages': spec['num_stages']})
    cc = triton.compile(triton.compiler.ASTSource(fn=kernel, signature=signature, constexprs=consts, attrs=attrs),
                        target=target, options=opts.__dict__)
    Path(job['out']).write_bytes(cc.asm['cubin'])
    if job.get('ptx'):
        # The PTX this very compile handed its bundled ptxas (kernel-verifiers' SentryWard pipeline reads it).
        Path(job['ptx']).write_text(cc.asm['ptx'])
    md = cc.metadata
    facts = {'symbol': md.name, 'shared': md.shared, 'num_warps': md.num_warps, 'arg_names': list(kernel.arg_names),
             'ptx_params': ptx_param_count(cc.asm['ptx'], md.name), 'version': triton.__version__,
             'math': math_options(opts), 'tensordesc_meta': getattr(md, 'tensordesc_meta', None)}
    Path(job['out'] + '.json').write_text(json.dumps(facts))


# The math options a Triton build records, from the options object it passes to `triton.compile` (the one source, no
# table of our own): the manifest word and the backend option's name. `enable_reflect_ftz` sets libdevice's flush to
# zero (Triton links libdevice with nvvm-reflect FTZ); `enable_fp_fusion` lets a product and a sum contract to one fma.
MATH_OPTIONS = (('ftz', 'enable_reflect_ftz'), ('fp-fusion', 'enable_fp_fusion'))


def math_options(opts) -> list:
    """`[word, on|off]` for each of MATH_OPTIONS the options object has (a Triton without one records nothing for it,
    and kernel-verifiers then reads the line as unrecorded: fail closed)."""
    return [[word, 'on' if getattr(opts, name) else 'off'] for word, name in MATH_OPTIONS if hasattr(opts, name)]


def triton_compiler_line(version: str, spec: dict, math: list) -> str:
    """The manifest's Triton compiler line: version, warps, stages, line info, then the recorded math options
    (`ftz on|off`, `fp-fusion on|off`). The math options are read from the build's options object, so before a build
    (`math` = []) the line is its known prefix (check_derivable)."""
    words = [f'triton {version} warps {spec["num_warps"]} stages {spec["num_stages"]} line-info off']
    words += [f'{w} {v}' for w, v in math]
    return 'provenance compiler ' + ' '.join(words)


def triton_provenance(spec: dict, chains: dict, math: list) -> list:
    """A Triton entry's provenance lines: source, compiler (triton_compiler_line) and the pinned wheel."""
    return [f'provenance source {spec.get("module", spec.get("file"))} {spec["source_sha256"]}',
            triton_compiler_line(spec['triton'], spec, math),
            f'provenance triton-wheel-sha256 {chains["triton"][spec["triton"]]["wheel_sha256"]}']


def awaits_table(spec: dict, kernels: Path) -> bool:
    """Whether the struct table of an nvcc entry is still to be written, by the layout probe of its directory."""
    structs = any(re.fullmatch(r'b\d+', t) for _, t, _ in spec['params'])
    return structs and (kernels / PROBE).exists() and not (kernels / STRUCTS / f'{spec["entry"]}.fields').exists()


def nvcc_lines(spec: dict, kernels: Path, chain: dict) -> tuple:
    """An nvcc entry's (param lines, const lines, provenance lines): all from the spec and the source tree, none from
    the build, so check_derivable renders the very lines a build writes."""
    src = source_of(spec, kernels)
    flat = [n for n, t, _ in spec['params'] if t == 'ptr']
    if set(flat) & set(spec.get('multiple', {})):
        raise ValueError(f'{spec["entry"]}: a plain pointer states its multiple in params')
    # An entry with a struct also names the struct's pointers: its table has their words, and probe_problems holds every
    # name to it. The build that writes the first table has none to look at.
    named = [*spec.get('index64', {}), *spec.get('multiple', {})]
    beside = named if awaits_table(spec, kernels) else struct_ptr_paths(kernels, spec['entry'])
    words = pointer_words(spec, kernels, flat, beside) if flat else {}
    params = [f'param {n} {t} {d}' + (' range32' if 'range32' in words.get(n, ()) else '') for n, t, d in spec['params']]
    consts = [f'const {k} {v}' for k, v in sorted(spec.get('defines', {}).items())]
    consts = sorted(consts + template_consts(spec))
    prov = [f'provenance source {spec["file"]} {spec["source_sha256"]}']
    prov += [f'provenance include {p} {sha((src.parent / p).read_bytes())}' for p in spec.get('headers', [])]
    prov += shim_provenance(spec, kernels)
    prov += [f'provenance tree {d} {tree_digest(kernels / d)}' for d in spec.get('trees', [])]
    prov += past_edge_lines(spec)
    prov += [f'provenance compiler nvcc {chain["version"]} {" ".join(nvcc_flags(spec))}',
             f'provenance image {chain["image"]} module-id {module_id(spec, kernels)}']
    marks, texts = patch_lines(spec, kernels)
    return params, sorted(consts + marks), prov + texts


def build_triton(spec: dict, kernels: Path, py: str, out: Path, ptx: Path = None) -> dict:
    """Compile one Triton spec into OUT; with PTX, also write the PTX the same compile assembled OUT from."""
    with tempfile.TemporaryDirectory() as cache:
        texts = patched(spec, kernels)
        if texts:
            # The sources may lie outside DIR, as the MI210's do for an sm_90 build: the copy has a folder of its own.
            home = kernels / spec['path']
            shutil.copytree(home, Path(cache) / 'patched')
            for file, text in texts.items():
                (Path(cache) / 'patched' / (kernels / file).resolve().relative_to(home.resolve())).write_text(text)
            kernels, spec = Path(cache), {**spec, 'path': 'patched'}
        env = {k: v for k, v in os.environ.items() if not k.startswith('TRITON_')}
        env.update(TRITON_CACHE_DIR=cache, TRITON_DISABLE_LINE_INFO='1', CUDA_VISIBLE_DEVICES='')
        job = json.dumps({'spec': spec, 'root': str(kernels.resolve()), 'out': str(out.resolve()),
                          'ptx': str(ptx.resolve()) if ptx else None})
        r = subprocess.run([py, '-I', __file__, '--worker'], input=job, text=True, env=env, capture_output=True, cwd=cache)
        if r.returncode != 0:
            raise ValueError(f'triton build failed: {r.stderr.strip().splitlines()[-1:] or r.returncode}')
    facts = json.loads(Path(str(out) + '.json').read_text())
    Path(str(out) + '.json').unlink()
    return facts


# CuTe-DSL entries (`"compiler": "cutedsl"`). The DSL compiles a kernel from a Python host wrapper's own call, so a
# spec states that call (the wrapper, its operands' shapes and dtypes as the reference passes them, and the device
# facts the wrapper and the DSL ask the driver for); cutedsl_worker.py runs it in the pinned interpreter and returns
# each kernel the call compiles. Several entries may name one call (FlashInfer's context-parallel prefill compiles
# four kernels); the call runs once per build.
CUTEDSL_OPTIONS = 'enable-tvm-ffi'


def cutedsl_request_key(spec: dict) -> str:
    """The canonical text of a CuTe-DSL spec's call: one worker run per distinct key."""
    return json.dumps({k: spec[k] for k in ('module', 'function', 'args', 'kwargs', 'device')}, sort_keys=True)


def memref_words(ty: str) -> dict:
    """The numbers that a CuTe tensor's by-value struct holds behind its pointer, from its MLIR type: `{offset: (bytes, name)}`. The type
    says a size and a stride for each mode, `"(sizes):(strides)"`; one that is not known when the kernel is built (`?`, 4 bytes, or
    `?{i64}`, 8) has a place in the struct, in that order, aligned to itself. `size<n>` and `stride<n>` name the n-th mode's. `?{i64 div=16}` is
    such a number of which the kernel was built to take a multiple of 16: the contract that gives it has to give one."""
    m = re.search(r'"([^":]*):([^":]*)"', ty)
    out, at = {}, 8
    for part, text in zip(('size', 'stride'), m.groups() if m else ()):
        for n, item in enumerate(re.findall(r'\?(?:\{[^}]*\})?|-?\d+', text)):
            if item.startswith('?'):
                known = re.fullmatch(r'\?(?:\{(i64)?(?: ?div=\d+)?\})?', item)
                if not known or item == '?{}':
                    raise ValueError(f'a size or stride of type {item}')
                width = 8 if known[1] else 4
                at += -at % width
                out[at] = (width, f'{part}{n}')
                at += width
    return out


def sptr_words(kind: str) -> list:
    """The `(offset, name)` of the 8-byte numbers that an `sptr<n>` kind says the kernel reads beside the pointer word."""
    return [(int(at), name) for at, name in (x.split('.') for x in kind.split(':')[1:])]


def cutedsl_param(row: dict, entry: str) -> str:
    """The manifest `param` line of one device parameter, from how the kept PTX reads it (cutedsl_worker.param_reads)
    and its MLIR type: a by-value TMA descriptor read whole is `tmap`; a CuTe tensor struct of which the PTX reads only
    its pointer word, bytes [0, 8), is `sptr<bytes>` with the tensor's assumed alignment, or its element's where the type names none (`sptr8` for a fully static
    tensor, whose struct is that word alone), and `sptr<bytes>:<offset>.<name>:..` where it reads 8-byte sizes or strides of the
    tensor too, each whole and in its own place (memref_words); a parameter the PTX never
    reads is `pad<bytes>`; an `i32`, `f32` or `i64` scalar is itself. Anything else is refused: the launch could not pack it
    without knowing more of the struct."""
    name, size, reads, ty = row['name'], row['bytes'], row['reads'], row['type']
    if reads == 'whole':
        if size == 128 and row['align'] == 64 and ty.startswith('!cute_nvgpu.atom.non_exec_tiled_tma_'):
            return f'param {name} tmap {MAP_MULTIPLE}'
        raise ValueError(f'{entry}: parameter {name} ({size} B, {ty[:40]}) has its address taken; only a TMA '
                         'descriptor may')
    if (ty, size) in (('i32', 4), ('f32', 4), ('i64', 8)):
        return f'param {name} {ty} 1'
    if ty.startswith('!cute.memref<') and reads[:1] == [[0, 8]] and size >= 8:
        words = memref_words(ty)
        if all(words.get(at, (0,))[0] == n == 8 and at + n <= size for at, n in reads[1:]):
            beside = ''.join(f':{at}.{words[at][1]}' for at, _ in reads[1:])
            element = re.match(r'!cute\.memref<[a-z]+(\d+)\b', ty)
            align = row['assumed_align'] or (int(element[1]) // 8 if element else 0)
            if align:
                return f'param {name} sptr{size}{beside} {align}'
    if reads == []:
        return f'param {name} pad{size} 1'
    raise ValueError(f'{entry}: parameter {name} ({size} B, {ty[:160]}) is read at {reads}, which no manifest kind '
                     'packs')


def cutedsl_struct_kind(line: str) -> str:
    """A plain `param` line as the manifest records it: an `sptr<n>` or `pad<n>` parameter (a CuTe tensor or coordinate
    struct passed by value) is a by-value struct `b<n>` of the same size and alignment, the kind the clean reader and
    the loader take for any by-value struct; which of its bytes the kernel reads (the pointer word of an `sptr` and the numbers it
    names, none of a `pad`) is the declaration's field table. Other kinds pass unchanged."""
    w = line.split()
    m = re.fullmatch(r'(?:sptr|pad)(\d+)(?::.+)?', w[2])
    return f'param {w[1]} b{m[1]} {w[3]}' if m else line


def carried_words(spec: dict) -> dict:
    """The sizes of a CuTe entry's tensor maps that its spec's family block takes out of a by-value struct (`carry NAME in PARAM BYTE`):
    `{param: {byte: name}}`."""
    out = {}
    for w in family_words(spec) if 'family' in spec else []:
        if w[0] == 'carry':
            out.setdefault(w[3], {})[int(w[4])] = w[1]
    return out


def cutedsl_fields(entry: str, digest: str, rows: list, plain: list, abi: list, carried: dict = {}) -> str:
    """A CuTe-DSL entry's `.fields` table (the clean reader's `reader::structs`), from the build alone: for each by-value struct
    parameter its bytes in their order, every byte once. The pointer word that the kernel reads (`sptr<n>`, a CuTe tensor) is `field <name>
    0 ptr <name>.ptr <multiple> range32` (the multiple is the alignment that the build assumed, and `range32` asks that the buffer stays
    under 2^31 bytes, whatever the index), each number that it reads beside the pointer `field <name> <offset> i64 <name>.<size or stride>`, and
    the bytes that it never reads `pad` lines, up to 8 bytes each, or up to 4 where no word of the struct is longer. Of a struct that it never reads (`pad<n>`, the sizes of the tensor behind a
    tensor map) all is pad but what `carried` names (carried_words): `field <name> <offset> i32 <name>.<size>`, the argument that gives
    that size to the launch's maps. The head pins
    the entry's object digest and, on a `# pin writes` line, the pointer fields the kernel writes memory through
    (cutedsl_worker.pointer_writes over the kept PTX), which roles_problems checks the entry's roles file against.
    `plain` is the entry's plain `param` lines (cutedsl_param), `abi` its `(offset, size)` per parameter."""
    lines = [f'# {entry}: its by-value CuTe structs: the pointer word of each tensor struct whose bytes [0, 8) the kernel '
             'reads, and a',
             '# `pad` line for every other 8 bytes, or fewer: never read. GENERATED by',
             '# tools/kbuild/cuda_rebuild.py --write from the kept PTX (parameter reads, and the stores through each '
             'pointer);',
             '# never edit by hand.',
             f'# pin entry {entry} {digest}']
    fields, writes, left = [], [], dict(carried)
    for row, line, _ in zip(rows, plain, abi):
        w = line.split()
        m = re.fullmatch(r'(sptr|pad)(\d+)(?::.+)?', w[2])
        if not m:
            continue
        name, size, said = w[1], int(m[2]), left.pop(w[1], {})
        if m[1] == 'sptr':
            if said:
                raise ValueError(f'{entry}: a size of a map is carried in {name}, whose numbers the kernel reads')
            words = {0: (8, f'ptr {name}.ptr {w[3]} range32')} | {at: (8, f'i64 {name}.{x}') for at, x in sptr_words(w[2])}
            if row.get('written'):
                writes.append(f'{name}.ptr')
        else:
            words = {at: (4, f'i32 {name}.{x}') for at, x in said.items()}
        if any(at % n or at + n > size for at, (n, _) in words.items()):
            raise ValueError(f'{entry}: {name}, of {size} bytes, has no whole number at each of {sorted(words)}')
        # A struct is aligned to its largest word, and no run of padding is longer than that.
        whole = max((n for n, _ in words.values()), default=8)
        at = 0
        while at < size:
            if at in words:
                fields.append(f'field {name} {at} {words[at][1]}')
                at += words[at][0]
            else:
                to = min([size, at - at % whole + whole, *(x for x in words if x > at)])
                fields.append(f'pad {name} {at} {to - at}')
                at = to
    if left:
        raise ValueError(f'{entry}: a size of a map is carried in {sorted(left)}, no by-value struct')
    if not fields:
        return ''
    return '\n'.join(lines + ['# pin writes' + ''.join(f' {x}' for x in writes)] + fields) + '\n'


def roles_problems(fields: str, roles: str) -> list:
    """Problems with a `.roles` file against its `.fields` table's `# pin writes` line (the pointer fields the kernel's
    object writes through): each must have the role `write` or `readwrite` (optionally `opt:`), stated, since a field
    the roles file leaves out would take a role from no source; and every path the roles file names must be a pointer
    field of the table. A table with no `# pin writes` line pins nothing (the probe's tables: their roles are FA3's
    reading of its source)."""
    pins = [x.split()[3:] for x in fields.splitlines() if x.split()[:3] == ['#', 'pin', 'writes']]
    ptrs = {x.split()[4] for x in fields.splitlines() if x.split()[:1] == ['field'] and len(x.split()) >= 5
            and x.split()[3] in ('ptr', 'tmap')}
    named = {}
    for x in roles.splitlines():
        t = x.split()
        if t and not t[0].startswith('#'):
            named[t[0]] = t[1].split(':')[-1] if len(t) > 1 else ''
    problems = [f'roles name {p}, which is not a pointer field of the table' for p in named if p not in ptrs]
    for path in (pins[0] if pins else []):
        if named.get(path) not in ('write', 'readwrite'):
            problems.append(f'{path}: the object writes through it, the roles file says {named.get(path, "nothing")}')
    return problems


# The constant-bank offset of a kernel's first parameter on sm_90 (parameters start at c[0x0][0x210]).
SM90_PARAM_BASE = 0x210
SASS_CBANK = re.compile(r'(?P<op>\b[A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)\s[^;]*?c\[0x0\]\[(?P<at>0x[0-9a-f]+)\]')


def sass_param_reads(sass: str, abi: list) -> dict:
    """The parameter bytes the SASS reads from the constant bank: for each `c[0x0][X]` operand at or past the
    parameter base, the parameter (index into `abi`, its `(offset, size)` lines) it falls in and the bytes read (8 for
    a `.64` instruction, 16 for `.128`, else 4), as `{index: {(offset in the parameter, bytes)}}`. A reference past
    every parameter is refused (ValueError)."""
    end = max((o + n for o, n in abi), default=0)
    out = {}
    for m in SASS_CBANK.finditer(sass):
        at = int(m.group('at'), 16) - SM90_PARAM_BASE
        if at < 0:
            continue
        width = 16 if '.128' in m.group('op') else 8 if '.64' in m.group('op') else 4
        if at >= end:
            raise ValueError(f'SASS reads c[0x0][{m.group("at")}], past the {end} parameter bytes')
        i = next(i for i, (o, n) in enumerate(abi) if o <= at < o + n)
        out.setdefault(i, set()).add((at - abi[i][0], width))
    return out


def sass_cross_check(params: list, abi: list, sass_reads: dict) -> list:
    """Problems where the SASS reads parameter bytes its manifest kind does not pack: any byte of a `pad<n>`, any byte
    of an `sptr<n>` outside its pointer word and the numbers it names, a scalar's bytes past its size. A `tmap` parameter (read whole by the TMA
    unit) admits any read. `params` are the plain `param` lines, in binary order."""
    problems = []
    for i, refs in sorted(sass_reads.items()):
        name, kind = params[i].split()[1], params[i].split()[2]
        if kind == 'tmap':
            continue
        whole = [(0, 0 if kind.startswith('pad') else abi[i][1])]
        packed = [(at, 8) for at in [0, *dict(sptr_words(kind))]] if kind.startswith('sptr') else whole
        for off, width in sorted(refs):
            if not all(any(at <= x < at + n for at, n in packed) for x in range(off, off + width)):
                problems.append(f'SASS reads bytes [{off}, {off + width}) of {name} ({kind}), which its kind does not')
    return problems


def cuobjdump_sass(cubin: bytes, image: str, docker: str = 'docker') -> str:
    """`cuobjdump -sass` of `cubin`, run in the pinned CUDA image (no network)."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'k.cubin'
        f.write_bytes(cubin)
        r = subprocess.run([docker, 'run', '--rm', '--network', 'none', '-u', f'{os.getuid()}:{os.getgid()}', '-v',
                            f'{d}:{d}', image, 'cuobjdump', '-sass', str(f)], capture_output=True, text=True)
        if r.returncode != 0:
            raise ValueError(f'cuobjdump failed: {r.stderr.strip()[-200:]}')
        return r.stdout


def cutedsl_provenance(spec: dict, kernels: Path, chains: dict) -> list:
    """A CuTe-DSL entry's provenance lines, all decided by the spec and the tree: the source, the vendored package tree
    and each build shim (one digest each), the compiler (version, backend flavor, architecture, options), the digest
    of every pinned wheel's SHA-256 (sorted), and the digest of the call (cutedsl_request_key)."""
    pin = chains['cutedsl'][spec['cutedsl']]
    wheels = sha(''.join(sorted(r['wheel_sha256'] + '\n' for r in pin['wheels'].values())).encode())
    prov = [f'provenance source {spec["module"]} {spec["source_sha256"]}',
            f'provenance tree {spec["path"]} {tree_digest(kernels / spec["path"])}']
    for d in spec.get('includes', []):
        prov += [f'provenance shim {f.relative_to(kernels).as_posix()} {sha(f.read_bytes())}'
                 for f in sorted((kernels / d).rglob('*.py'))]
    prov += [f'provenance compiler cutedsl {spec["cutedsl"]} {pin["backend"]} sm_{cuda_arch(spec["target"])} '
             f'{CUTEDSL_OPTIONS}',
             f'provenance cutedsl-wheels {wheels}',
             f'provenance call {spec["function"]} {sha(cutedsl_request_key(spec).encode())}']
    return prov


# Run in the build interpreter (`python -I -c`, argv = the distribution names): each installed distribution's wheel
# rows read back from disk against its RECORD; prints `<name> <files digest>` per distribution, or exits naming the
# first file that differs.
INSTALL_CHECK_ALL = r"""
import base64, csv, hashlib, importlib.metadata as m, io, sys
for name in sys.argv[1:]:
    d = m.distribution(name)
    rec = d.read_text("RECORD")
    for r in csv.reader(io.StringIO(rec)):
        if not r or not WHEEL_ROW(r[0]):
            continue
        b = d.locate_file(r[0]).read_bytes()
        h = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()
        if h != r[1] or str(len(b)) != r[2]:
            sys.exit("installed file %s of %s differs from its RECORD row" % (r[0], name))
    print(name, FILES_DIGEST(rec))
"""


def wheels_installed(py: str, pin: dict) -> None:
    """Check interpreter `py`'s install against a toolchain that is a list of pinned wheels, CuTe-DSL's or Humming's: every pinned wheel installed, each file
    on disk equal to its RECORD row, each wheel's files digest the pin. Raises ValueError otherwise."""
    import inspect
    names = {r['requirement'].split('==')[0]: r['files'] for r in pin['wheels'].values()}
    code = '\n'.join(['sha = lambda b: __import__("hashlib").sha256(b).hexdigest()', inspect.getsource(wheel_row),
                      inspect.getsource(files_digest), INSTALL_CHECK_ALL.replace('WHEEL_ROW', 'wheel_row')
                      .replace('FILES_DIGEST', 'files_digest')])
    r = subprocess.run([py, '-I', '-c', code, *sorted(names)], capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f'install of {py}: {(r.stderr.strip().splitlines() or ["failed"])[-1]}')
    got = dict(line.split() for line in r.stdout.splitlines())
    for n, files in sorted(names.items()):
        if got.get(n) != files:
            raise ValueError(f'install of {py}: {n} files {got.get(n)} are not the pinned {files}')


def build_cutedsl(spec: dict, kernels: Path, py: str, pin: dict, cache: dict) -> dict:
    """Run (or reuse) the worker for the spec's call and return the facts of the one kernel of class spec['kernel']
    it compiled, with that kernel's cubin bytes under 'object'."""
    key = cutedsl_request_key(spec)
    if key not in cache:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / 'pkg'
            for d in spec.get('includes', []):
                subprocess.run(['cp', '-r', f'{kernels / d}/.', str(stage)], check=True)
            subprocess.run(['cp', '-r', f'{kernels / spec["path"]}/.', str(stage)], check=True)
            req = {k: spec[k] for k in ('module', 'function', 'args', 'kwargs', 'device')}
            req.update(pkg=str(stage), out=str(Path(tmp) / 'out'), backend=pin['backend'])
            (Path(tmp) / 'req.json').write_text(json.dumps(req))
            env = {'HOME': tmp, 'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': ''}
            r = subprocess.run([py, '-I', str(Path(__file__).with_name('cutedsl_worker.py')), str(Path(tmp) / 'req.json')],
                               capture_output=True, text=True, env=env, cwd=tmp)
            if r.returncode != 0:
                raise ValueError(f'cutedsl build failed: {r.stderr.strip().splitlines()[-1:] or r.returncode}')
            res = json.loads(r.stdout)
            for k in res['kernels']:
                k['object'] = Path(k['cubin']).read_bytes()
            cache[key] = res
    found = [k for k in cache[key]['kernels'] if k['class'] == spec['kernel']]
    if len(found) != 1:
        raise ValueError(f'the call compiled {[k["class"] for k in cache[key]["kernels"]]}, not one {spec["kernel"]}')
    return found[0]


def nvcc_flags(spec: dict) -> list:
    flags = ['-x', 'cu', '-cubin', f'-arch=sm_{cuda_arch(spec["target"])}', '-O3']
    flags += spec.get('flags', [])
    flags += [f'-I{i}' for i in spec.get('includes', []) + spec.get('trees', [])]
    flags += [f'-D{k}={v}' for k, v in spec.get('defines', {}).items()]
    return flags


def template_args(symbol: str) -> list:
    """The template arguments of an instantiated function template's mangled symbol (`...I<args>E...`), in order:
    each integral argument `L<type><value>E` as an int (`b1` is 1, `n5` is -5). Refused unless every argument is one."""
    m = re.search(r'I((?:L[a-z]n?[0-9]+E)+)E', symbol)
    if not m:
        raise ValueError(f'symbol {symbol} has no integral template arguments')
    return [int(v.replace('n', '-')) for v in re.findall(r'L[a-z](n?[0-9]+)E', m.group(1))]


def derived_value(expr: str, names: dict) -> int:
    """Evaluate a derived constant: integers, template argument names, `+`, `-`, `*`, `//`, `max`, `min` and
    `a if c else b` only."""
    import ast
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.FloorDiv) and b == 0:
                raise ValueError(f'derived constant {expr!r}: division by zero')
            return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}.get(type(n.op), a // b if b else 0)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ('max', 'min') and n.args
                and not n.keywords):
            vals = [ev(x) for x in n.args]
            return max(vals) if n.func.id == 'max' else min(vals)
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        raise ValueError(f'derived constant {expr!r}: only integers, template argument names, +, -, *, //, max, min '
                         'and if-else')
    return ev(ast.parse(expr, mode='eval'))


def template_consts(spec: dict) -> list:
    """The manifest's `const` lines for an instantiated template: each of the spec's `constants` (name, value) is a
    named template argument (`template_args`, in order) or a `derived` expression of them, recomputed from the mangled
    symbol, and refused unless the recorded value is that. A
    `threads` template argument is the block the kernel indexes with: a spec `block` other than it is refused. A
    `shared_min` expression of the arguments is the least dynamic shared memory the instantiation needs: a spec
    `shared` below it is refused."""
    if 'template_args' not in spec:
        return []
    args = template_args(spec['kernel'])
    names = spec['template_args']
    if len(args) != len(names):
        raise ValueError(f'symbol {spec["kernel"]} has {len(args)} template arguments, the spec names {len(names)}')
    named = dict(zip(names, args))
    if 'threads' in named and spec.get('block') != named['threads']:
        raise ValueError(f'block {spec.get("block")} is not the symbol\'s threads ({named["threads"]})')
    lines = []
    for name, want in sorted(spec.get('constants', {}).items()):
        got = derived_value(spec['derived'][name], named) if name in spec.get('derived', {}) else named.get(name)
        if got is None or got != want:
            raise ValueError(f'constant {name} = {want} is not the symbol\'s ({got})')
        lines.append(f'const {name} {want}')
    if 'shared_min' in spec:
        # the least dynamic shared memory the instantiation needs, from its template arguments
        least = derived_value(spec['shared_min'], named)
        if spec.get('shared', 0) < least:
            raise ValueError(f'shared {spec.get("shared", 0)} is below the {least} bytes this instantiation needs')
    return lines


def tree_digest(d: Path) -> str:
    """The SHA-256 of a vendored include tree: one `<path> <sha256>` line per file under d, sorted by path (every
    header kind, `.h`, `.hpp`, `.inl`, so any edited, added or removed file changes it)."""
    rows = sorted(f'{f.relative_to(d).as_posix()} {sha(f.read_bytes())}' for f in d.rglob('*') if f.is_file())
    if not rows:
        raise ValueError(f'include tree {d} is empty')
    return sha(''.join(r + '\n' for r in rows).encode())


GEN_ID = re.compile(r'--gen_module_id_file --module_id_file_name "[^"]*"')


def module_id(spec: dict, kernels: Path) -> str:
    """The module id the build gives nvcc's device compiler: `_<first 8 hex of the source's SHA-256>_<len>_<name>`
    (nvcc's own layout, name = the file name with every non-alphanumeric character as `_`). nvcc generates one from
    the source path, the file's mtime and the compiler process's pid; it names every internal-linkage device symbol
    (CUB's anonymous-namespace objects in the vLLM MoE entries), so a generated id gives new bytes per checkout and
    per run."""
    name = re.sub(r'[^0-9A-Za-z]', '_', Path(spec['file']).name)
    return f'_{sha(source_of(spec, kernels).read_bytes())[:8]}_{len(name)}_{name}'


def nvcc_script(dryrun: str, id_file: str) -> str:
    """nvcc's own steps (`--dryrun` lines `#$ ...`) as one sh script whose device-compiler step reads the module id
    from id_file instead of generating one; nvcc's variable lines become exported shell assignments."""
    lines = ['set -a']
    for raw in dryrun.splitlines():
        if not raw.startswith('#$ '):
            continue
        line = raw[3:].strip()
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)=(.*)$', line)
        lines.append(f'{m.group(1)}={shlex.quote(m.group(2).strip())}' if m else
                     GEN_ID.sub(f'--module_id_file_name "{id_file}"', line))
    if sum(1 for line in lines if id_file in line) != 1:
        raise ValueError('nvcc --dryrun has no single device-compiler step generating a module id')
    return '\n'.join(lines) + '\n'


def linked(read: list) -> list:
    """The folders that the links under `read` (files or directories; for a file, beside it) point into, each once and none
    inside another: what a build reads there without naming it (std/kernels/h100/vendor)."""
    ends = {f.resolve().parent for r in read for f in (r if r.is_dir() else r.parent).rglob('*') if f.is_symlink()}
    return sorted(d for d in ends if not any(o in d.parents for o in ends))


def mounted(kernels: Path, *read: Path) -> Path:
    """The folder a build container gets: the nearest one that holds DIR's parent, each of `read` (files or
    directories), and what the links under them or beside a file point at (headers that several sets share stand once,
    in std/kernels/h100/vendor). A link whose target the container does not hold would be a missing header there."""
    ends = [kernels.resolve().parent, *(r.resolve().parent for r in read), *linked(read)]
    return Path(os.path.commonpath(ends))


def build_nvcc(spec: dict, kernels: Path, chain: dict, docker: str, out: Path) -> None:
    """nvcc in the pinned image, the folder of [`mounted`] read-only at /p (a source may sit outside DIR's parent, as the
    own HIP sources under the MI210 kernels do). The steps nvcc would run (from `nvcc --dryrun`) run as one
    sh script in a fresh container, the device compiler reading module_id(spec) from a file, so no build input outside
    the source, flags and image reaches the cubin."""
    root = mounted(kernels, *entry_paths(spec, kernels))
    rel = kernels.resolve().relative_to(root)
    with tempfile.TemporaryDirectory() as tmp:
        base = [docker, 'run', '--rm', '--network', 'none', '-u', f'{os.getuid()}:{os.getgid()}', '-v', f'{root}:/p:ro',
                '-v', f'{out.resolve().parent}:/o', '-v', f'{tmp}:/m:ro', '-w', f'/p/{rel}']
        for i, (file, text) in enumerate(patched(spec, kernels).items()):  # the changed file lies over the one of the tree
            (Path(tmp) / f'patched{i}').write_text(text)
            base += ['-v', f'{tmp}/patched{i}:/p/{(kernels / file).resolve().relative_to(root)}:ro']
        nvcc = base + ['--entrypoint', 'nvcc', chain['image']]
        v = subprocess.run(nvcc + ['--version'], capture_output=True, text=True, check=True).stdout
        if chain['release'] not in v:
            raise ValueError(f'nvcc in {chain["image"]} is not {chain["release"]}: {v.strip().splitlines()[-2:]}')
        args = [*nvcc_flags(spec), '-o', f'/o/{out.name}', spec['file']]
        dry = subprocess.run(nvcc + ['--dryrun', *args], capture_output=True, text=True, check=True)
        (Path(tmp) / 'module_id').write_text(module_id(spec, kernels))
        (Path(tmp) / 'steps.sh').write_text(nvcc_script(dry.stderr + dry.stdout, '/m/module_id'))
        subprocess.run(base + ['--entrypoint', '/bin/sh', chain['image'], '-e', '/m/steps.sh'], capture_output=True,
                       text=True, check=True)


def preprocess_nvcc(spec: dict, kernels: Path, chain: dict, docker: str, out: Path) -> str:
    """The source as nvcc preprocesses it (`nvcc -E` with the spec's flags, `-cubin` aside) in the pinned image, mounted
    as build_nvcc mounts it; the text, read back from `out`, which is then removed."""
    root = mounted(kernels, *entry_paths(spec, kernels))
    rel = kernels.resolve().relative_to(root)
    flags = [f for f in nvcc_flags(spec) if f != '-cubin']
    cmd = [docker, 'run', '--rm', '--network', 'none', '-u', f'{os.getuid()}:{os.getgid()}', '-v', f'{root}:/p:ro',
           '-v', f'{out.resolve().parent}:/o', '-w', f'/p/{rel}', '--entrypoint', 'nvcc', chain['image'], '-E', *flags,
           '-o', f'/o/{out.name}', spec['file']]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    try:
        return out.read_text()
    finally:
        out.unlink(missing_ok=True)


def wheel_row(path: str) -> bool:
    """Whether a RECORD row is a file the wheel ships into site-packages (not one pip adds at install: compiled `.pyc`
    files, launcher scripts outside site-packages, the dist-info's INSTALLER, REQUESTED, direct_url.json and RECORD;
    nor a file the wheel ships under `<name>.data/scripts|data|headers/`, which pip installs outside site-packages)."""
    return not (path.endswith('.pyc') or '/__pycache__/' in f'/{path}' or path.startswith('../')
                or (path.split('/')[0].endswith('.data') and path.split('/')[1:2] in (['scripts'], ['data'], ['headers']))
                or (path.split('/')[0].endswith('.dist-info')
                    and path.rsplit('/', 1)[-1] in ('RECORD', 'INSTALLER', 'REQUESTED', 'direct_url.json')))


def files_digest(record: str) -> str:
    """The SHA-256 of a RECORD's wheel rows (`path,sha256=...,size`, [`wheel_row`]), sorted, one per line: the same for
    the wheel's own RECORD and for every install of it."""
    import csv
    import io
    rows = sorted(','.join(r[:3]) for r in csv.reader(io.StringIO(record)) if r and wheel_row(r[0]))
    return sha('\n'.join(rows).encode())


def wheel_files(whl: Path) -> tuple:
    """A wheel file's (SHA-256, [`files_digest`] of the RECORD inside it): the two pins of its toolchains.json entry."""
    import zipfile
    with zipfile.ZipFile(whl) as z:
        rec = next(n for n in z.namelist() if n.count('/') == 1 and n.endswith('.dist-info/RECORD'))
        return sha(whl.read_bytes()), files_digest(z.read(rec).decode())


# Run in the build interpreter (`python -I -c`): every wheel row of the installed Triton's RECORD read back from disk
# (sha256, urlsafe base64 without padding, and size, as RECORD writes them); prints the rows' digest, or the first
# file that differs from its row.
INSTALL_CHECK = r'''
import base64, csv, hashlib, importlib.metadata as m, io, sys
d = m.distribution("triton")
rec = d.read_text("RECORD")
for r in csv.reader(io.StringIO(rec)):
    if not r or not WHEEL_ROW(r[0]):
        continue
    b = d.locate_file(r[0]).read_bytes()
    h = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()
    if h != r[1] or str(len(b)) != r[2]:
        sys.exit("installed file %s differs from its RECORD row" % r[0])
print(FILES_DIGEST(rec))
'''


def triton_files(py: str) -> str:
    """The [`files_digest`] of interpreter `py`'s Triton install, after checking each wheel file on disk against its
    RECORD row; raises ValueError when one differs."""
    import inspect
    code = '\n'.join([f'sha = lambda b: __import__("hashlib").sha256(b).hexdigest()', inspect.getsource(wheel_row),
                      inspect.getsource(files_digest), INSTALL_CHECK.replace('WHEEL_ROW', 'wheel_row')
                      .replace('FILES_DIGEST', 'files_digest')])
    r = subprocess.run([py, '-I', '-c', code], capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f'Triton install of {py}: {(r.stderr.strip().splitlines() or ["failed"])[-1]}')
    return r.stdout.strip()


POINTER_RANGE = """
import pathlib, sys, triton
root = pathlib.Path(triton.__file__).parent
for f in sorted(root.rglob('*.py')):
    if 'pointer_range' in f.read_text(encoding='utf-8') and f.relative_to(root).parts[:2] != ('backends', 'amd'):
        print(f.relative_to(root).as_posix())
"""


def check_pointer_range(py: str, version: str) -> None:
    """Refuse a Triton whose Python code names `pointer_range` outside its AMD backend: that version may put 32-bit
    offsets into an H100 object with no word of it in the spec. The compiled library is not searched, because the AMD
    passes in the same file name the word."""
    r = subprocess.run([py, '-I', '-c', POINTER_RANGE], capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f'Triton install of {py}: {(r.stderr.strip().splitlines() or ["failed"])[-1]}')
    if found := r.stdout.split():
        raise ValueError(f'Triton {version} names pointer_range in {", ".join(found)}, outside its AMD backend: look at '
                         'what this version does with it on CUDA. If it compiles pointers with 32-bit offsets, the H100 '
                         'manifests must say range32 before it can build them')


# ---- struct layout probe ---------------------------------------------------------------------------------------------
# A kernels directory whose entries take a by-value struct (sm90-fa3's FA3 `Params`) has probe/probe.json: the spec
# whose flags, defines and include trees build the probe (`spec`), the probe source (`source`) and the parameter the
# struct is (`param`, the manifest `param` name). The rebuild compiles the probe as a host program with exactly that
# spec's nvcc flags in the pinned image, runs it, and writes one field table per probed entry, structs/<entry>.fields
# (fields_text). Its comment lines pin its inputs (probe_pins): the probe source's digest, the image, the digest of the
# flag line and the entry's code-sha256, so check_derivable refuses a table left behind by a probe, flag, image or
# binary change.
PROBE = Path('probe') / 'probe.json'
STRUCTS = 'structs'
# A probe leaf's kind as a `.fields` kind token (the clean reader's `reader::structs`).
LAYOUT_KINDS = {'ptr': 'ptr', 'tensormap': 'tmap', 'f32': 'f32', 'bool': 'bool', 'enum': 'i32'}
LAYOUT_INTS = {('int', 4): 'i32', ('int', 8): 'i64', ('uint', 4): 'u32', ('uint', 8): 'u64'}


def probe_config(kernels: Path):
    """DIR's probe/probe.json with its spec loaded (`spec_data`), or None when DIR has no probe."""
    p = kernels / PROBE
    if not p.exists():
        return None
    cfg = json.loads(p.read_text())
    cfg['spec_data'] = json.loads((kernels / 'specs' / f'{cfg["spec"]}.json').read_text())
    return cfg


def probe_flags(spec: dict) -> list:
    """The probe's nvcc flags: the spec's own (nvcc_flags) for a host program instead of a cubin."""
    return [f for f in nvcc_flags(spec) if f != '-cubin']


def probe_pins(kernels: Path, cfg: dict, chain: dict, entry: str) -> list:
    """A table's pin lines: the probe source, the image, the flag line's digest and the entry's code-sha256."""
    digest = manifest_fields((kernels / 'manifests' / f'{entry}.manifest').read_text())['code-sha256']
    return [f'# pin probe {cfg["source"]} {sha((kernels / cfg["source"]).read_bytes())}',
            f'# pin image {chain["image"]}',
            f'# pin flags {sha(" ".join(probe_flags(cfg["spec_data"])).encode())}',
            f'# pin entry {entry} {digest}']


def pointer_words(spec: dict, kernels: Path, pointers: list, beside: list = ()) -> dict:
    """What an entry's code asks of each of its pointers, by name: `(multiple, reach)`, the two words that end the line
    of a struct's pointer. `multiple`: its address is a multiple of that many bytes, 1 when the spec does not say. `reach`:
    `index64` when the source computes the index in 64 bits before it adds it to the pointer, else `range32`, which asks
    that the buffer stays under 2^31 bytes. The spec's `index64` ({path: lines}) names the first kind and every other pointer
    is `range32`; `multiple` is {path: [number, lines]}. `lines` are the source lines that show it, "file:line, ..", files
    from the kernels directory. Nothing without the `index64` field: a reader that needs the words refuses the entry.
    The spec may also name pointers `beside` these: an entry can have plain ones and ones in a struct.
    Refused: a name that is no pointer, a line that the file does not have, a number that is no power of two."""
    entry, wide, multiple = spec['entry'], spec.get('index64'), spec.get('multiple', {})
    if wide is None and not multiple:
        return {}
    if spec['compiler'] != 'nvcc' or not all(isinstance(x, dict) and set(x) <= {*pointers, *beside} for x in (wide, multiple)):
        raise ValueError(f'{entry}: index64 and multiple do not both name pointers of an nvcc entry')
    if not all(isinstance(x, list) and len(x) == 2 for x in multiple.values()):
        raise ValueError(f'{entry}: multiple {multiple} is not {{path: [number, lines]}}')
    for name, (n, _) in multiple.items():
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n & (n - 1):
            raise ValueError(f'{entry}: multiple of {name}: {n} is no power of two')
    for name, shown in [*wide.items(), *((x, lines) for x, (_, lines) in multiple.items())]:
        check_lines(spec, kernels, name, shown)
    return {x: (str(multiple.get(x, [1])[0]), 'index64' if x in wide else 'range32') for x in pointers}


def struct_words(spec: dict, kernels: Path, pointers: list) -> dict:
    """[`pointer_words`] of the pointers in an entry's structs, whose spec may also name its plain ones."""
    plain = spec['params'] if isinstance(spec.get('params'), list) else []
    return pointer_words(spec, kernels, pointers, [n for n, t, _ in plain if t == 'ptr'])


def fields_head(entry: str, size: int, align: int, pins: list, what: str = 'Params struct') -> list:
    """A table's lines before its fields (`what`: the by-value parameters the table lays out)."""
    return [f'# {entry}: its by-value {what}, {size} bytes, aligned to {align}: each field\'s offset, kind and',
            '# source path, as the pinned nvcc lays out the headers. GENERATED by tools/kbuild/cuda_rebuild.py --write (the',
            '# struct layout probe, probe/layout_probe.cu, built with the entries\' own flags in the pinned image); never',
            '# edit by hand. Every byte is in a line: a `pad` line is padding or a compile-time (empty) member, not read by',
            '# the launch.', *pins]


def layout_pads(sizes: dict, leaves: list) -> list:
    """The bytes of each struct parameter that are in no leaf, as `(parameter, offset, bytes)`. `sizes` is the probe's
    `sizes`, each struct parameter's bytes. A probe binds every member of its structs, so the compiler refuses one that
    leaves a member out, and such a byte is padding or a compile-time member. `leaves` are `(parameter, path, kind, offset, size)`. Refused: a leaf that overlaps another or ends outside
    its struct, and a leaf of a parameter without a size."""
    if set(sizes) != {p for p, *_ in leaves}:
        raise ValueError(f'the probe gives sizes of {sorted(sizes)}, leaves of {sorted({p for p, *_ in leaves})}')
    out = []
    for p, size in sizes.items():
        at = 0
        for off, n, path in sorted((off, n, path) for q, path, _, off, n in leaves if q == p):
            if off < at:
                raise ValueError(f'{p}: {path} at {off} is inside the leaf before it, which ends at {at}')
            if off > at:
                out.append((p, at, off - at))
            at = off + n
        if at > size:
            raise ValueError(f'{p}: a leaf ends at {at}, the struct at {size}')
        if at < size:
            out.append((p, at, size - at))
    return out


UNREAD_NOTE = ('# unread {path}: the object issues no TMA operation and loads no parameter word inside the descriptor\'s '
               'bytes (cuda_rebuild.py checks its SASS), so the kernel never reads it')


def fields_text(layout: dict, param: str, pins: list, unread: frozenset = frozenset(), words=lambda pointers: {}) -> str:
    """One entry's `.fields` table: its head, then `field <param> <offset> <kind> <path>` per leaf, in (parameter,
    offset) order. A leaf naming its own parameter (a fifth element: an entry with several struct parameters, FA3's
    scheduler-metadata kernel's two FastDivmod ones) is in that one; any other is in `param`. A descriptor leaf in
    `unread` (probe.json's `unread`, checked against the entry's own function in the object's SASS by
    `unread_problems`) has kind `tmap_unread` (the clean reader reads it as a null word: no descriptor is minted for
    it), with a comment line saying why. One `pad <param> <offset> <bytes>` line states each run of bytes
    in no leaf (layout_pads), and each leaf of kind `unread`: a member that the entry's kernel never reads (`not_read`). A pointer's line ends with its `words` (pointer_words), when it has some."""
    out = fields_head(layout['entry'], layout['size'], layout['align'], pins, layout.get('what', 'Params struct'))
    leaves = [(leaf[4] if len(leaf) > 4 else param, *leaf[:4]) for leaf in layout['leaves']]
    tmaps = {path for _, path, k, _, _ in leaves if k == 'tensormap'}
    if not unread <= tmaps:
        raise ValueError(f'{layout["entry"]}: unread {sorted(unread - tmaps)} are not descriptor fields')
    out += [UNREAD_NOTE.format(path=p) for p in sorted(unread)]
    order = list(dict.fromkeys(p for p, *_ in leaves))
    lines, words = [], words([path for _, path, k, _, _ in leaves if k == 'ptr'])
    for p, path, k, off, size in leaves:
        if k == 'unread':
            lines.append((order.index(p), off, f'pad {p} {off} {size}'))
            continue
        kind = 'tmap_unread' if path in unread else LAYOUT_KINDS.get(k) or LAYOUT_INTS[(k, size)]
        lines.append((order.index(p), off, ' '.join(['field', p, str(off), kind, path, *words.get(path, [])])))
    lines += [(order.index(p), off, f'pad {p} {off} {n}') for p, off, n in layout_pads(layout['sizes'], leaves)]
    out += [line for *_, line in sorted(lines, key=lambda x: x[:2])]
    return '\n'.join(out) + '\n'


# sm_90 places a kernel's parameters in constant bank 0 from this byte (the manifest's `abi` offsets are relative to it).
PARAM_BANK_BASE = 0x210
TMA_OPS = re.compile(r'\b(UTMA[A-Z0-9_.]*|UBLKCP[A-Z0-9_.]*)')
BANK0 = re.compile(r'c\[0x0\]\[(0x[0-9a-f]+)\]')


def unread_problems(sass: str, ranges: list) -> list:
    """Why descriptor fields `ranges` (`(path, first byte, end byte)` in constant bank 0) may not be declared unread
    from object SASS `sass` (cuobjdump -sass of every function in the object): any TMA operation (UTMA*, UBLKCP*:
    a descriptor is read through its address, which a bank-0 scan cannot see), or a parameter load whose word starts
    inside a range. Empty: the kernel never reads them."""
    problems = []
    ops = sorted(set(TMA_OPS.findall(sass)))
    if ops:
        problems.append(f'the object issues TMA operations {ops}')
    loads = {int(x, 16) for x in BANK0.findall(sass)}
    for path, lo, hi in ranges:
        hit = sorted(a for a in loads if lo <= a < hi)
        if hit:
            problems.append(f'{path}: parameter loads at {[hex(a) for a in hit]} inside [{hex(lo)}, {hex(hi)})')
    return problems


FUNCTION = re.compile(r'^\s*Function : (\S+)\s*$', re.M)


def not_read(layout: dict) -> frozenset:
    """The members of entry `layout`'s struct that its probe gives the kind `unread`. The build holds them to the object: no load
    at a fixed address inside their bytes (`unread_problems`). A load at a computed address, a place of an array, it does not see."""
    return frozenset(path for path, k, *_ in layout['leaves'] if k == 'unread')


def function_sass(sass: str, symbol: str) -> str:
    """The SASS of kernel `symbol` alone, out of `cuobjdump -sass` of a whole object (`Function : <symbol>` up to the
    next function). An object can hold kernels whose Params lay out differently (FA3's hdim64/512 file holds the qv and
    no-qv variants), so another kernel's parameter loads say nothing about this one's descriptor bytes. Refused when
    the object has no such function, or when the function calls a subroutine (CALL) outside its own lines, whose loads this
    scan would not see. An exact f32 division calls one that stands inside them."""
    marks = list(FUNCTION.finditer(sass))
    for i, m in enumerate(marks):
        if m.group(1) == symbol:
            body = sass[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(sass)]
            own = {int(a, 16) for a in re.findall(r'/\*([0-9a-f]{4,})\*/', body)}
            if any(not re.fullmatch(r'\.REL\S*\s+0x[0-9a-f]+', c.strip()) or int(c.split()[-1], 16) not in own
                   for c in re.findall(r'\bCALL\b([^;]*);', body)):
                raise ValueError(f'{symbol} calls a subroutine: its descriptor reads cannot be scanned from its body')
            return body
    raise ValueError(f'the object\'s SASS has no function {symbol}')


def unread_ranges(kernels: Path, cfg: dict, layout: dict, unread: frozenset) -> list:
    """The constant-bank byte ranges of entry `layout`'s unread descriptor fields: the struct parameter's `abi` offset
    (its manifest's `param` and `abi` lines, in order) plus each field's offset, 128 bytes each."""
    lines = (kernels / 'manifests' / f'{layout["entry"]}.manifest').read_text().splitlines()
    params = [x.split()[1] for x in lines if x.startswith('param ')]
    abis = [int(x.split()[1]) for x in lines if x.startswith('abi ')]
    at = PARAM_BANK_BASE + abis[params.index(cfg['param'])]
    return [(path, at + off, at + off + size) for path, k, off, size, *_ in layout['leaves'] if path in unread]


def sass_of(obj: Path, chain: dict, docker: str) -> str:
    """cuobjdump -sass of `obj` in the pinned image."""
    cmd = [docker, 'run', '--rm', '--network', 'none', '-u', f'{os.getuid()}:{os.getgid()}', '-v',
           f'{obj.resolve().parent}:/d:ro', '--entrypoint', 'cuobjdump', chain['image'], '-sass', f'/d/{obj.name}']
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def hold_fp8_sums(target: str, obj: Path, chains: dict, kernels: Path, docker: str) -> None:
    """Refuse an object for a GPU with the instruction for FP8 products if a sum stays in it past 128 terms (trust row `h100-fp8-sums`). Triton's
    objects have the instruction too, though their target does not say `a`. A folder whose kernels nvcc does not make names no CUDA image: there it
    is the one of the folder `sm90` beside it."""
    if target.startswith('cuda:90'):
        chain = chains.get('nvcc') or json.loads((kernels.parent / 'sm90' / 'toolchains.json').read_text())['nvcc']
        carried = fp8_sum_problems(sass_of(obj, chain, docker))
        if carried:
            raise ValueError('; '.join(carried))


def build_probe(kernels: Path, cfg: dict, chain: dict, docker: str, source: str = '') -> list:
    """Compile the probe, `source` or the layout's own, with the spec's flags in the pinned image (mounted read-only, as build_nvcc mounts it),
    run it there, and return its layouts (a JSON list of `{entry, size, align, leaves}`)."""
    root = mounted(kernels, *entry_paths(cfg['spec_data'], kernels))
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [docker, 'run', '--rm', '--network', 'none', '-u', f'{os.getuid()}:{os.getgid()}', '-v', f'{root}:/k:ro',
               '-v', f'{tmp}:/o', '-w', f'/k/{kernels.resolve().relative_to(root)}', '--entrypoint', '/bin/sh', chain['image'],
               '-c', shlex.join(['nvcc', *probe_flags(cfg['spec_data']), '-o', '/o/probe', source or cfg['source']])
               + ' && /o/probe > /o/layouts.json']
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads((Path(tmp) / 'layouts.json').read_text())


# The words of a struct's pointer for what it is to: a number format; `none` for a live pointer whose type says no format (`void*`); `null`
# for a member of nullptr's own type, which the entry leaves out.
ELEMENTS = ('bf16', 'f16', 'f32', 'i32', 'u32', 'i64', 'u64', 'i8', 'u8', 'none', 'null')


def elements_text(kernels: Path, cfg: dict, chain: dict, entry: str, lines: list) -> str:
    """An entry's `structs/<entry>.elements`: `element <param> <byte> <word> <path>` for each pointer of its field table, in the
    table's order. Its pins are the table's, with the digest of the second probe source and that of the lines, so a word changed
    by hand is refused without a build."""
    return '\n'.join([f'# {entry}: what each pointer of its by-value structs is to, as the pinned nvcc types the members. GENERATED by',
                      '# tools/kbuild/cuda_rebuild.py --write (the struct layout probe, with the types); never edit by hand.',
                      f'# pin probe {cfg["elements"]} {sha((kernels / cfg["elements"]).read_bytes())}',
                      *probe_pins(kernels, cfg, chain, entry),
                      f'# pin lines {sha(chr(10).join(lines).encode())}', *lines]) + '\n'


def element_lines(layout: dict, typed: dict, param: str) -> list:
    """The lines of [`elements_text`]: `typed` is the entry in the second probe, whose pointers have the kind `ptr <word>`. Refused:
    two probes that do not give the same leaves, and a word that is none of `ELEMENTS`."""
    if [[p, k.split()[0], *rest] for p, k, *rest in typed['leaves']] != [list(x) for x in layout['leaves']]:
        raise ValueError(f'{layout["entry"]}: the two probes do not give the same fields')
    order = list(dict.fromkeys(x[4] if len(x) > 4 else param for x in layout['leaves']))
    out = []
    for path, kind, off, _, *of in typed['leaves']:
        if kind.split()[0] == 'ptr':
            if kind.split()[1:] not in [[w] for w in ELEMENTS]:
                raise ValueError(f'{layout["entry"]}: {path}: `{kind}` has no word for what it is to')
            at = of[0] if of else param
            out.append((order.index(at), off, f'element {at} {off} {kind.split()[1]} {path}'))
    return [line for *_, line in sorted(out)]


def element_problems(kernels: Path, cfg: dict, chain: dict, table: Path) -> list:
    """Why `structs/<entry>.elements` is not the one of the field table `table`: a table with a pointer has the file, any other has none;
    each pointer has its line, with a known word, and there is no other line; every pin is the tree's."""
    path = table.with_suffix('.elements')
    rows = [x.split() for x in table.read_text().splitlines() if x.startswith('field ') and x.split()[3] == 'ptr']
    if not rows or not path.exists():
        return [f'{path.name}: ' + ('its table has no pointer' if path.exists() else 'missing')] if rows or path.exists() else []
    text = path.read_text()
    lines = [x for x in text.splitlines() if not x.startswith('#')]
    words = [x.split() for x in lines]
    if [[w[1], w[2], w[4]] for w in words if len(w) == 5 and w[0] == 'element' and w[3] in ELEMENTS] != [[r[1], r[2], r[4]] for r in rows] or len(words) != len(rows):
        return [f'{path.name}: its lines are not one for each pointer of {table.name}, each with a word']
    if text != elements_text(kernels, cfg, chain, table.stem, lines):
        return [f'{path.name}: its head or its pins are not the tree\'s (rebuild with cuda_rebuild.py --write)']
    return []


def probe_problems(kernels: Path, chains: dict) -> list:
    """check_derivable's part for DIR's probe: every committed table's pin lines must be probe_pins of its own entry
    (the manifest's current code-sha256) and its head the generator's."""
    cfg = probe_config(kernels)
    if cfg is None:
        return []
    chain = chains['nvcc']
    tables = sorted((kernels / STRUCTS).glob('*.fields'))
    if not tables:
        return [f'{STRUCTS}/: no tables']
    problems = [f'{e.name}: ' + ('of no table' if 'elements' in cfg else 'probe.json names no `elements` source') for e in
                sorted((kernels / STRUCTS).glob('*.elements')) if 'elements' not in cfg or not e.with_suffix('.fields').exists()]
    for t in tables:
        lines = t.read_text().splitlines()
        want = probe_pins(kernels, cfg, chain, t.stem)
        got = [x for x in lines if x.startswith('# pin ')]
        if got != want:
            stale = [x for x in got if x not in want] + [f'(want) {x}' for x in want if x not in got]
            problems.append(f'{t.name}: pins {stale} are not the tree\'s (rebuild with cuda_rebuild.py --write)')
            continue
        m = re.match(r'^# (\S+): its by-value (.+?), (\d+) bytes, aligned to (\d+):', lines[0] if lines else '')
        head = fields_head(t.stem, int(m.group(3)), int(m.group(4)), want, m.group(2)) if m else []
        if not m or m.group(1) != t.stem or lines[:len(head)] != head:
            problems.append(f'{t.name}: the head is not the generator\'s (rebuild with cuda_rebuild.py --write)')
        declared = set(cfg.get('unread', {}).get(t.stem, []))
        marked = {x.split()[4] for x in lines if x.startswith('field ') and x.split()[3] == 'tmap_unread'}
        if marked != declared:
            problems.append(f'{t.name}: tmap_unread fields {sorted(marked)} are not probe.json\'s unread {sorted(declared)}')
        kinds = {x.split()[3] for x in lines if x.startswith('field ')} - set(TABLE_KINDS)
        if kinds:
            problems.append(f'{t.name}: kinds {sorted(kinds)} that no build writes (rebuild with cuda_rebuild.py --write)')
            continue
        spec = kernels / 'specs' / f'{t.stem}.json'
        if spec.exists():
            rows = [x.split() for x in lines if x.startswith('field ') and x.split()[3] == 'ptr']
            words = struct_words(json.loads(spec.read_text()), kernels, [x[4] for x in rows])
            wrong = [x[4] for x in rows if tuple(x[5:]) != words.get(x[4], ())]
            if wrong:
                problems.append(f'{t.name}: the pointers {wrong} do not end with the words of the spec')
            problems += [f'{t.name}: struct_family slots: {p}' for p in
                         struct_family_problems(json.loads(spec.read_text()), table_layout(lines), cfg['param'])]
        if 'elements' in cfg:
            problems += element_problems(kernels, cfg, chain, t)
    return problems


TABLE_KINDS = {'tmap': 'tensormap', 'tmap_unread': 'tensormap', 'ptr': 'ptr', 'f32': 'f32', 'bool': 'bool',
               'i32': 'int', 'i64': 'int', 'u32': 'uint', 'u64': 'uint'}


def table_layout(lines: list) -> dict:
    """**A committed `.fields` table read back as the probe's leaves** (path, kind, offset, size, parameter), so
    struct_family_problems can hold a spec's slots to the committed table without a build (the build checks the
    probe's own leaves). Sizes are not in the table and are not used; an `enum` leaf reads back as `int`."""
    leaves = [[t[4], TABLE_KINDS[t[3]], int(t[2]), 0, t[1]] for t in (x.split() for x in lines) if t[:1] == ['field']]
    return {'leaves': leaves}


def build(spec: dict, kernels: Path, chains: dict, pythons: dict, records: dict, docker: str, obj: Path,
          cache: dict) -> tuple:
    """Build one entry; (symbol, block, shared, params, consts, provenance). Entries with the same build key (an
    nvcc object: source, flags, includes and headers, image, module id; a Triton object: source, kernel, every
    parameter and constant, warps, stages, Triton version) are one object: `cache` maps a key to its bytes, so the
    object compiles once and each further entry of it (another symbol of the same object) reuses the bytes."""
    if spec['compiler'] == 'humming':
        version = spec['humming']
        if version not in pythons.get('humming', {}):
            raise ValueError(f'no interpreter for Humming {version} (--humming {version}=PYTHON)')
        if isinstance(records.get(('humming', version)), ValueError):
            raise records[('humming', version)]
        k = humming_form.build(spec, kernels, pythons['humming'][version], cache)
        obj.write_bytes(k['object'])
        params, consts, shared = humming_form.lines_of(spec['entry'], humming_form.call_of(spec, kernels), k)
        if shared:  # what a launch asks for is the struct that the object's own constant measures, all of it
            spec['shared_need'] = {'bytes': shared, 'lines': 'SMEM_SIZE of the object'}
        return k['symbol'], k['constants']['NUM_THREADS'], shared, params, consts, humming_form.provenance(spec, kernels, chains)
    src = source_of(spec, kernels)
    if sha(src.read_bytes()) != spec['source_sha256']:
        raise ValueError(f'source {src.name} digest is not the spec\'s')
    origin = spec.get('module', spec.get('file'))
    if spec['compiler'] == 'triton':
        version = spec['triton']
        if version not in pythons:
            raise ValueError(f'no interpreter for Triton {version} (--triton {version}=PYTHON)')
        pin = chains['triton'].get(version, {})
        if isinstance(records[version], ValueError):
            raise records[version]
        if records[version] != pin.get('files'):
            raise ValueError(f'Triton {version} install files {records[version]} are not the toolchains.json wheel\'s '
                             f'({pin.get("wheel")}, files {pin.get("files")})')
        key = ('triton', spec['source_sha256'], origin, spec['kernel'], json.dumps(spec['params'], sort_keys=True),
               spec['num_warps'], spec['num_stages'], version, spec['target'], json.dumps(spec.get('patch')))
        if key in cache:
            obj.write_bytes(cache[key][0])
            f = cache[key][1]
        else:
            f = build_triton(spec, kernels, pythons[version], obj)
            cache[key] = (obj.read_bytes(), f)
        params, consts = triton_params(spec, f['arg_names'])
        if f['ptx_params'] != len(params):
            raise ValueError(f'PTX entry declares {f["ptx_params"]} arguments, the manifest {len(params)}')
        marks, texts = patch_lines(spec, kernels)
        consts, prov = consts + marks, triton_provenance(spec, chains, f['math']) + texts
        if tmap_lines(spec):
            check_tensordesc_meta(spec, f.get('tensordesc_meta'))
        return f['symbol'], f['num_warps'] * 32, f['shared'], params, consts, prov
    if spec['compiler'] == 'nvcc':
        chain = chains['nvcc']
        if NO_CONTRACT in src.read_text() and '--fmad=false' not in spec.get('flags', []):
            raise ValueError(f'{src.name} turns contraction off ({NO_CONTRACT}), which nvcc ignores: the spec needs '
                             'flags ["--fmad=false"]')
        params, consts, prov = nvcc_lines(spec, kernels, chain)
        key = ('nvcc', spec['file'], *prov)
        if key in cache:
            obj.write_bytes(cache[key])
        else:
            build_nvcc(spec, kernels, chain, docker, obj)
            cache[key] = obj.read_bytes()
        if spec['kernel'].encode() not in obj.read_bytes():
            raise ValueError(f'symbol {spec["kernel"]} is not in the built object')
        return spec['kernel'], spec['block'], spec.get('shared', 0), params, consts, prov
    if spec['compiler'] == 'cutedsl':
        version = spec['cutedsl']
        if version not in pythons.get('cutedsl', {}):
            raise ValueError(f'no interpreter for CuTe-DSL {version} (--cutedsl {version}=PYTHON)')
        if isinstance(records.get(('cutedsl', version)), ValueError):
            raise records[('cutedsl', version)]
        k = build_cutedsl(spec, kernels, pythons['cutedsl'][version], chains['cutedsl'][version], cache)
        obj.write_bytes(k['object'])
        if k['block'][0] is None or None in k['block'] or k['shared'] is None:
            raise ValueError(f'block {k["block"]} or shared {k["shared"]} is not a constant of the host launch')
        on = {int(a): v for a, v in k['attributes'].items() if v != 0}
        if (on.pop(6, None) is not None) != ('pdl' in spec):
            raise ValueError('the host launch sets programmatic dependent launch (attribute 6) exactly when the spec '
                             f'states a pdl form; here launch {6 in k["attributes"]}, spec {spec.get("pdl")!r}')
        if on:
            raise ValueError(f'launch attributes {on} are set (cooperative 2): not declared by this builder')
        params = [cutedsl_param(row, spec['entry']) for row in k['params']]
        # Cross-check the PTX scan against the machine code: every constant-bank byte the SASS reads must be one its
        # parameter's kind packs (cuobjdump in the pinned CUDA image).
        sass_image = chains['cutedsl'][spec['cutedsl']].get('cuobjdump_image')
        if sass_image is None:
            raise ValueError('toolchains.json pins no cuobjdump_image for the SASS cross-check')
        abi_now = [tuple(int(x) for x in a.split()[1:3]) for a in abi_lines(k['object'], k['symbol'], spec['entry'])]
        sass = cuobjdump_sass(k['object'], sass_image, docker)
        bad = sass_cross_check(params, abi_now, sass_param_reads(sass, abi_now))
        if bad:
            raise ValueError(f'{spec["entry"]}: ' + '; '.join(bad))
        spec['_cutedsl_fields'] = (k['params'], params, abi_now, carried_words(spec))
        params = [cutedsl_struct_kind(p) for p in params]
        block = k['block'][0] if k['block'][1:] == [1, 1] else 'x'.join(str(b) for b in k['block'])
        return k['symbol'], block, k['shared'], params, [], cutedsl_provenance(spec, kernels, chains)
    raise ValueError(f'unknown compiler {spec["compiler"]!r}')


def cutedsl_table_problems(kernels: Path, entry: str, manifest: str, carried: dict = {}) -> list:
    """Problems with a CuTe-DSL entry's committed `structs/<entry>.fields` and `.roles`, judged without compiling: the
    table must be exactly the text cutedsl_fields writes for the committed manifest (its code-sha256 on the `# pin
    entry` line, a `ptr` field for each struct whose pointer the kernel reads, `<name>.ptr` paths, and the sizes `carried` that the spec takes out of one),
    with the pointer kinds and `# pin writes` paths the table records (those come from the PTX, which only a build
    reads: compare mode checks them), and its roles must pass roles_problems. A table in another generator's format,
    a table missing for an entry with struct parameters, or a stale digest is a problem."""
    lines = manifest.splitlines()
    params = [x for x in lines if x.startswith('param ')]
    structs = [w for w in (x.split() for x in params) if re.fullmatch(r'b\d+', w[2])]
    target = kernels / STRUCTS / f'{entry}.fields'
    if not structs:
        return [f'{entry}: {target.name} exists for an entry with no struct parameter'] if target.exists() else []
    if not target.exists():
        return [f'{entry}: no {target.name} for its struct parameters']
    text = target.read_text()
    kinds = {x.split()[1]: x.split()[3] for x in text.splitlines() if x.split()[:1] == ['field'] and len(x.split()) >= 4
             and x.split()[2] == '0'}
    beside = {}
    for x in (x.split() for x in text.splitlines()):
        if x[:1] == ['field'] and len(x) == 5 and x[2] != '0' and x[3] == 'i64':
            beside[x[1]] = beside.get(x[1], '') + f':{x[2]}.{x[4].rsplit(".", 1)[-1]}'
    pins = [x.split()[3:] for x in text.splitlines() if x.split()[:3] == ['#', 'pin', 'writes']]
    writes = set(pins[0]) if pins else set()
    plain, rows = [], []
    for x in params:
        w = x.split()
        if re.fullmatch(r'b\d+', w[2]):
            w[2] = 'sptr' + w[2][1:] + beside.get(w[1], '') if kinds.get(w[1]) == 'ptr' else 'pad' + w[2][1:]
        plain.append(' '.join(w))
        rows.append({'written': f'{w[1]}.ptr' in writes})
    abi = [tuple(int(v) for v in x.split()[1:3]) for x in lines if x.startswith('abi ')]
    try:
        want = cutedsl_fields(entry, manifest_fields(manifest)['code-sha256'], rows, plain, abi, carried)
    except ValueError as e:
        return [f'{entry}: {target.name}: {e}']
    problems = [] if text == want else [f'{entry}: {target.name} is not cutedsl_fields\' text for its manifest '
                                        '(regenerate with cuda_rebuild.py --write)']
    roles = target.with_suffix('.roles')
    problems += [f'{entry}: {roles.name}: {p}' for p in roles_problems(text, roles.read_text() if roles.exists() else '')]
    return problems


def cutedsl_structs(kernels: Path, entry: str, digest: str, facts: tuple, write: bool) -> str:
    """Write (`--write`) or compare a CuTe-DSL entry's `structs/<entry>.fields` (cutedsl_fields) and check its
    `structs/<entry>.roles` against it (roles_problems; a table pinning writes needs a roles file). Returns the note
    for the entry's line; refused (ValueError) when the committed table is not the build's or the roles fall short."""
    text = cutedsl_fields(entry, digest, *facts)
    target = kernels / STRUCTS / f'{entry}.fields'
    if not text:
        return ''
    if write:
        target.parent.mkdir(exist_ok=True)
        target.write_text(text)
    elif not target.exists() or target.read_text() != text:
        raise ValueError(f'{target.name} is not the build\'s table')
    roles = target.with_suffix('.roles')
    problems = roles_problems(text, roles.read_text() if roles.exists() else '')
    if problems:
        raise ValueError(f'{roles.name}: ' + '; '.join(problems))
    return '  (table written)' if write else ''


def triton_arg_names(spec: dict, kernels: Path):
    """The parameter names, in order, of a Triton spec's kernel, read from its source's `def` without importing it
    (None when the source has no top-level `def` of that name)."""
    import ast
    for node in ast.parse(source_of(spec, kernels).read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == spec['kernel']:
            return [a.arg for a in node.args.posonlyargs + node.args.args]
    return None


def recorded_math(tail: str) -> bool:
    """Whether `tail` is what math_options records: `<word> on|off` for one or more MATH_OPTIONS words, in order."""
    words, order = tail.split(' '), [w for w, _ in MATH_OPTIONS]
    pairs = list(zip(words[::2], words[1::2]))
    names = [w for w, _ in pairs]
    return (len(words) % 2 == 0 and bool(pairs) and all(v in ('on', 'off') for _, v in pairs)
            and all(w in order for w in names) and names == sorted(set(names), key=order.index))


def check_derivable(kernels: Path, math_tails: dict = None) -> list:
    """Problems with DIR's committed manifests, judged without compiling: each manifest must hold exactly the lines a
    build would write that the spec and the source tree decide. An nvcc entry's whole manifest is decided but for its
    digest and its `abi` lines (nvcc_lines; the `abi` lines are read from the built binary, so compare mode and boot's
    ABI check judge them, not this), so the committed text must equal the rendered text with the committed digest and
    the committed `abi` lines in their place at the end. A Triton entry's
    symbol, shared memory and math options come from the compiler: its entry, target, grid, block (warps x 32), params
    and consts (in the kernel's `def` order when triton_arg_names finds it, else as a set) and provenance lines must be
    the rendered ones, its compiler line the rendered prefix followed by `<word> on|off` for one or more MATH_OPTIONS
    words in their order (math_options writes those the Triton has), and every compiler line of one Triton version in
    DIR must record the same options (they come from the backend's defaults, which no spec sets; `math_tails` collects
    them, so a caller can compare across directories too). An image's header and provenance lines must be
    image_provenance's (its kernel lines come from the model program, which this does not run). The lines of one kind
    that a manifest has beyond these are problems too."""
    chains = json.loads((kernels / 'toolchains.json').read_text())
    problems = []
    tails = {} if math_tails is None else math_tails
    for sp in sorted((kernels / 'specs').glob('*.json')):
        spec = json.loads(sp.read_text())
        entry = spec.get('image', spec.get('entry'))
        mpath = kernels / 'manifests' / f'{entry}.manifest'
        try:
            if not spec.get('target', '').startswith('cuda:'):
                continue
            refuse_patch(spec, True)
            text = mpath.read_text()
            lines = text.splitlines()
            digest = manifest_fields(text)['code-sha256']
            if 'image' in spec:
                head = ['coral-code-object 1', f'entry {entry}', f'target cuda:sm_{cuda_arch(spec["target"])}:32',
                        f'code-sha256 {digest}']
                want = head + image_provenance(spec, kernels, chains['nvcc'])
                got = [x for x in lines if not x.startswith(('kernel ', 'param '))]
                if got != want:
                    problems.append(f'{entry}: lines {got} are not the rendered {want}')
            elif spec['compiler'] == 'nvcc':
                params, consts, prov = nvcc_lines(spec, kernels, chains['nvcc'])
                abi = [x for x in lines if x.startswith('abi ')]
                want = manifest_text(spec, digest, spec['block'], spec.get('shared', 0), spec['kernel'], params,
                                     consts, prov, abi, struct_ptr_paths(kernels, entry))
                if text != want:
                    missing = [x for x in want.splitlines() if x not in lines]
                    extra = [x for x in lines if x not in want.splitlines()]
                    problems.append(f'{entry}: missing {missing}, extra {extra} (or out of order)')
            elif spec['compiler'] == 'cutedsl':
                # Symbol, block, shared memory, params and abi lines come from the build; the header and every
                # provenance line are the spec's and the tree's.
                head = [x for x in lines[:4] if not x.startswith(('symbol ', 'code-sha256 '))]
                want_head = ['coral-code-object 1', f'entry {entry}', f'target cuda:sm_{cuda_arch(spec["target"])}:32']
                got_prov = [x for x in lines if x.startswith('provenance ')]
                want_prov = cutedsl_provenance(spec, kernels, chains)
                got_fam = [x for x in lines if x.startswith('family ')]
                want_fam = family_lines(spec) if 'family' in spec else []
                if got_fam != want_fam:
                    problems.append(f'{entry}: family lines {got_fam[:3]}... are not the spec\'s {want_fam[:3]}...')
                got_params = [x for x in lines if x.startswith('param ')]
                if 'family' in spec and (want_params := family_params(spec, got_params)) != got_params:
                    problems.append(f'{entry}: params {got_params} are not the rendered {want_params}')
                if head != want_head or got_prov != want_prov:
                    problems.append(f'{entry}: header {head} / provenance {got_prov} are not the rendered '
                                    f'{want_head} / {want_prov}')
                check_need(spec, shared_bytes(text))
                problems += cutedsl_table_problems(kernels, entry, text, carried_words(spec))
            elif spec['compiler'] == 'humming':
                problems += humming_form.derivable_problems(spec, kernels, chains, text, shared_bytes(text))
                got_params = [x for x in lines if x.startswith('param ')]
                spoken = {**spec, 'shared_need': {'bytes': shared_bytes(text), 'lines': 'SMEM_SIZE of the object'}} if shared_bytes(text) else spec
                if (got_fam := [x for x in lines if x.startswith('family ')]) != (want_fam := family_lines(spoken)):
                    problems.append(f'{entry}: family lines {got_fam} are not the spec\'s {want_fam}')
                if (want_params := family_params(spec, got_params)) != got_params:
                    problems.append(f'{entry}: params {got_params} are not the rendered {want_params}')
            elif spec['compiler'] == 'triton':
                names = triton_arg_names(spec, kernels)
                params, consts = triton_params(spec, names or list(spec['params']))
                prov = triton_provenance(spec, chains, [])
                head = [x for x in lines[:7] if not x.startswith(('symbol ', 'code-sha256 ', 'shared '))]
                want_head = ['coral-code-object 1', f'entry {entry}', f'target cuda:sm_{capability(spec["target"])}:32',
                             f'block {spec["num_warps"] * 32}']
                got_params = [x for x in lines if x.startswith('param ')]
                got_consts = [x for x in lines if x.startswith('const ')]
                got_prov = [x for x in lines if x.startswith('provenance ')]
                got_grid = [x for x in lines if x.startswith('grid ')]
                want_grid = ['grid ' + json.dumps(spec['grid'])] if 'grid' in spec else []
                if head != want_head or got_grid != want_grid:
                    problems.append(f'{entry}: header {head + got_grid} is not the rendered {want_head + want_grid}')
                if (got_params if names else sorted(got_params)) != (params if names else sorted(params)):
                    problems.append(f'{entry}: params {got_params} are not the rendered {params}')
                if got_consts != consts:
                    problems.append(f'{entry}: consts {got_consts} are not the rendered {consts}')
                got_family = [x for x in lines if x.startswith('family ')]
                want_family = family_lines(spec) if 'family' in spec else need_line(spec)
                if got_family != want_family:
                    problems.append(f'{entry}: family lines {got_family} are not the rendered {want_family}')
                if 'family' in spec and (want_params := family_params(spec, got_params)) != got_params:
                    problems.append(f'{entry}: params {got_params} are not the rendered {want_params}')
                check_need(spec, shared_bytes(text))
                compiler = [x for x in got_prov if x.startswith('provenance compiler ')]
                tail = compiler[0][len(prov[1]):] if len(compiler) == 1 and compiler[0].startswith(prov[1]) else None
                if tail is None or not tail.startswith(' ') or not recorded_math(tail[1:]):
                    problems.append(f'{entry}: compiler line {compiler} is not {prov[1]!r} followed by the math '
                                    f'options {[w for w, _ in MATH_OPTIONS]} (regenerate with --write)')
                else:
                    tails.setdefault(spec['triton'], {}).setdefault(tail[1:], []).append(f'{kernels}/{entry}')
                if [x for x in got_prov if x not in compiler] != [prov[0], prov[2]] or got_prov[1:2] != compiler:
                    problems.append(f'{entry}: provenance {got_prov} is not the rendered {prov} (+ math options)')
        except (ValueError, OSError, KeyError) as e:
            problems.append(f'{entry}: {e!r}')
    try:
        problems += need_problems(kernels, family_path(kernels)) if family_path(kernels) else []
    except (ValueError, OSError, KeyError) as e:
        problems.append(f'shared_need: {e!r}')
    try:
        problems += probe_problems(kernels, chains)
    except (ValueError, OSError, KeyError) as e:
        problems.append(f'probe: {e!r}')
    if math_tails is None:
        problems += math_disagreements(tails)
    return problems


def math_disagreements(tails: dict) -> list:
    """One problem per Triton version whose compiler lines record more than one set of math options."""
    return [f'Triton {v}: compiler lines record different math options: ' +
            '; '.join(f'{t!r} in {len(es)} ({es[0]}, ...)' for t, es in sorted(by.items()))
            for v, by in sorted(tails.items()) if len(by) > 1]


def main(argv: list) -> int:
    if argv[:1] == ['--check-derivable']:
        tails = {}
        problems = [f'{d}: {p}' for d in argv[1:] for p in check_derivable(Path(d), tails)]
        problems += math_disagreements(tails)
        print('\n'.join(problems or ['every manifest holds exactly its derivable lines']))
        return 1 if problems else 0
    if argv[:1] == ['--worker']:
        worker()
        return 0
    if argv[:1] == ['--wheel-files'] and len(argv) == 2:
        w, f = wheel_files(Path(argv[1]))
        print(f'wheel_sha256 {w}\nfiles {f}')
        return 0
    out, kernels, entries, pythons, plant, only, docker, write = None, None, None, {}, set(), [], 'docker', False
    image_rows, allow_behind, fetched = {}, False, {}
    main_sha = os.environ.get('CORAL_MAIN_SHA', '')
    it = iter(argv)
    for a in it:
        if a == '--kernels':
            kernels = Path(next(it))
        elif a == '--entries':
            entries = Path(next(it))
        elif a == '--allow-behind-main':
            allow_behind = True
        elif a == '--main-sha':
            main_sha = next(it)
        elif a == '--triton':
            v, _, py = next(it).partition('=')
            pythons[v] = py
        elif a == '--cutedsl':
            v, _, py = next(it).partition('=')
            pythons.setdefault('cutedsl', {})[v] = py
        elif a == '--humming':
            v, _, py = next(it).partition('=')
            pythons.setdefault('humming', {})[v] = py
        elif a == '--docker':
            docker = next(it)
        elif a == '--plant':
            plant.add(next(it))
        elif a == '--write':
            write = True
        elif a == '--image-kernels':
            name, _, path = next(it).partition('=')
            image_rows[name] = Path(path)
        elif out is None:
            out = Path(a)
        else:
            only.append(a)
    if out is None or kernels is None:
        print(__doc__)
        return 2
    if write and allow_behind:
        print('REFUSED  --allow-behind-main is for compare mode only: --write never builds from a tree behind main')
        return 2
    entries = entries or kernels
    out.mkdir(parents=True, exist_ok=True)
    chains = json.loads((kernels / 'toolchains.json').read_text())
    records = {}
    for v, py in pythons.items():
        if v in ('cutedsl', 'humming'):
            for cv, cpy in py.items():
                try:
                    records[(v, cv)] = wheels_installed(cpy, chains[v][cv])
                except (ValueError, KeyError) as e:
                    records[(v, cv)] = ValueError(str(e))
            continue
        try:
            records[v] = triton_files(py)
            check_pointer_range(py, v)
        except ValueError as e:
            records[v] = e
    bad, sums, cache = 0, [], {}
    for sp in sorted((entries / 'specs').glob('*.json')):
        spec = json.loads(sp.read_text())
        entry = spec.get('image', spec.get('entry'))
        if only and entry not in only:
            continue
        obj = out / f'{entry}.cubin'
        mpath = entries / 'manifests' / f'{entry}.manifest'
        try:
            refuse_patch(spec, entries.resolve() == kernels.resolve())
        except ValueError as e:
            bad += 1
            print(f'REFUSED  {entry}  {e}')
            continue
        if 'image' in spec:
            try:
                for w in behind_main(guarded(spec, kernels), write, allow_behind, fetched, main_sha):
                    print(w)
                if entry not in image_rows:
                    raise ValueError(f'image {entry} needs --image-kernels {entry}=FILE (its kernel lines, as model_images.sh passes them)')
                prov, unit = build_image(spec, kernels, chains, docker, obj)
                b = bytearray(obj.read_bytes())
                if entry in plant:
                    b[len(b) // 2] ^= 0xFF
                got = sha(bytes(b))
                hold_fp8_sums(spec['target'], obj, chains, kernels, docker)
                text = image_manifest_text(spec, got, prov, image_rows[entry].read_text(), unit)
                if write:
                    mpath.parent.mkdir(exist_ok=True)
                    mpath.write_text(text)
                    note = '  (manifest written)'
                else:
                    # The committed manifest must be this build's text byte for byte (digest, provenance and kernel
                    # lines): a regenerate and a diff, no parse.
                    if not mpath.exists() or mpath.read_text() != text:
                        raise ValueError(f'object sha256 {got}: the committed manifest is not this build\'s text')
                    note = ''
                sums.append(f'{got}  {entry}.cubin')
                print(f'OK       {entry}  image  {got}{note}')
            except (ValueError, OSError, KeyError, subprocess.CalledProcessError, FamilyError) as e:
                bad += 1
                obj.unlink(missing_ok=True)
                detail = (e.stderr or '').strip().splitlines()[-3:] if isinstance(e, subprocess.CalledProcessError) else ''
                print(f'REFUSED  {entry}  {e} {detail}')
            continue
        try:
            if write and only and spec['compiler'] == 'nvcc' and awaits_table(spec, kernels):
                raise ValueError('its struct has no table yet: write the whole directory, whose layout probe makes it')
            for w in behind_main(guarded(spec, kernels), write, allow_behind, fetched, main_sha):
                print(w)
            symbol, block, shared, params, consts, prov = build(spec, kernels, chains, pythons, records, docker, obj,
                                                                cache)
            b = bytearray(obj.read_bytes())
            if entry in plant:
                b[len(b) // 2] ^= 0xFF
            got = sha(bytes(b))
            hold_fp8_sums(spec['target'], obj, chains, kernels, docker)
            # The binary's own parameters (`abi` lines), read from the built object, for boot's ABI check.
            abi = abi_lines(obj.read_bytes(), symbol, entry) if params else []
            text = manifest_text(spec, got, block, shared, symbol, params, consts, prov, abi,
                                 struct_ptr_paths(kernels, entry))
            if write:
                mpath.parent.mkdir(exist_ok=True)
                mpath.write_text(text)
                note = '  (manifest written)'
            else:
                pinned = manifest_fields(mpath.read_text())['code-sha256']
                if got != pinned:
                    raise ValueError(f'object sha256 {got} is not the pinned {pinned}')
                if mpath.read_text() != text:
                    raise ValueError('manifest text differs from the build (block, shared, arguments or provenance)')
                note = ''
            if '_cutedsl_fields' in spec:
                note += cutedsl_structs(kernels, entry, got, spec['_cutedsl_fields'], write)
            sums.append(f'{got}  {entry}.cubin')
            print(f'OK       {entry}  {spec["compiler"]}  {got}{note}')
        except (ValueError, OSError, KeyError, subprocess.CalledProcessError, FamilyError) as e:
            bad += 1
            obj.unlink(missing_ok=True)
            detail = (e.stderr or '').strip().splitlines()[-3:] if isinstance(e, subprocess.CalledProcessError) else ''
            print(f'REFUSED  {entry}  {e} {detail}')
    cfg = probe_config(kernels)
    if cfg is not None and not only and entries is kernels:
        try:
            typed = {x['entry']: x for x in build_probe(kernels, cfg, chains['nvcc'], docker, cfg['elements'])} if 'elements' in cfg else None
            for layout in build_probe(kernels, cfg, chains['nvcc'], docker):
                target = kernels / STRUCTS / f'{layout["entry"]}.fields'
                spec_e = json.loads((kernels / 'specs' / f'{layout["entry"]}.json').read_text())
                slot_problems = struct_family_problems(spec_e, layout, cfg['param'])
                if slot_problems:
                    raise ValueError(f'{layout["entry"]}: struct_family slots: {slot_problems}')
                unread = frozenset(cfg.get('unread', {}).get(layout['entry'], []))
                if unread or not_read(layout):
                    obj = out / f'{layout["entry"]}.cubin'
                    problems = unread_problems(function_sass(sass_of(obj, chains['nvcc'], docker), spec_e['kernel']),
                                               unread_ranges(kernels, cfg, layout, unread | not_read(layout)))
                    if problems:
                        raise ValueError(f'{layout["entry"]}: fields declared unread are read: {problems}')
                text = fields_text(layout, cfg['param'], probe_pins(kernels, cfg, chains['nvcc'], layout['entry']),
                                   unread, lambda pointers: struct_words(spec_e, kernels, pointers))
                if write:
                    target.parent.mkdir(exist_ok=True)
                    target.write_text(text)
                    print(f'OK       probe  {target.name}  (table written)')
                elif not target.exists() or target.read_text() != text:
                    raise ValueError(f'{target.name} is not the probe\'s table')
                else:
                    print(f'OK       probe  {target.name}')
                if typed is not None:
                    lines = element_lines(layout, typed[layout['entry']], cfg['param'])
                    target = target.with_suffix('.elements')
                    text = elements_text(kernels, cfg, chains['nvcc'], layout['entry'], lines) if lines else ''
                    if write and lines:
                        target.write_text(text)
                    elif (target.read_text() if target.exists() else '') != text:
                        raise ValueError(f'{target.name} is not the probe\'s table')
                    print(f'OK       probe  {target.name}  ({len(lines)} pointers)')
        except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as e:
            bad += 1
            detail = (e.stderr or '').strip().splitlines()[-3:] if isinstance(e, subprocess.CalledProcessError) else ''
            print(f'REFUSED  probe  {e} {detail}')
    (out / 'SHA256SUMS').write_text(''.join(s + '\n' for s in sums))
    print(f'{len(sums)} match, {bad} refused ({len(cache)} object(s) compiled)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
