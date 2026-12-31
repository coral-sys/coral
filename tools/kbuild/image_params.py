"""The `param` lines of a model kernel image: each kernel's launch parameters, read from its extern "C" signature.

A kernel image's manifest (cuda_rebuild.py, image specs) lists one `kernel <symbol> <block> <shared>` line per entry;
the lines this module derives follow each kernel line, in signature order, in the ParamLine grammar of every kernel
manifest (std/kernels/manifest): `param <name> <kind> <divisibility>`.

- The source is the preprocessed translation unit (`nvcc -E` with the image spec's own flags, in the pinned image), so
  entries a macro writes (a source's TAG parameters among them) are read as the compiler reads them.
  The raw file is not a source: a macro-built entry has no signature there, and `kernel_params` refuses it.
- A kernel's signature is its definition `extern "C" __global__ void [attributes] <symbol>(<params>) {`, with
  `__global__`, `__launch_bounds__(n)` and `__maxnreg__(n)` in either spelling (as written, or as nvcc's headers expand
  them). Every
  kernel line must have exactly one, with at least one parameter, else the image is refused (completeness).
- Kinds: a pointer is `ptr`, its divisibility the alignment of the type it points to as written (`bf16` 2, `float` 4,
  `uint4` 16; a pointer to a pointer 8). A scalar is `i32`, `i64` or `f32` (unsigned integers by their width, as the
  Triton manifests write them), divisibility 1. Typedefs in the unit are resolved first; any other type is refused.

Stdlib only.
"""
import re

# The alignment, in bytes, of every type a kernel pointer may point to.
ALIGN = {
    'void': 1, 'char': 1, 'signed char': 1, 'unsigned char': 1, 'bool': 1, 'int8_t': 1, 'uint8_t': 1,
    '__nv_fp8_e4m3': 1, '__nv_fp8_e5m2': 1, '__nv_fp8_storage_t': 1,
    'short': 2, 'unsigned short': 2, 'int16_t': 2, 'uint16_t': 2, '__nv_bfloat16': 2, '__half': 2,
    'int': 4, 'unsigned': 4, 'unsigned int': 4, 'int32_t': 4, 'uint32_t': 4, 'float': 4, '__nv_bfloat162': 4,
    '__half2': 4,
    'long long': 8, 'long long int': 8, 'unsigned long long': 8, 'unsigned long long int': 8, 'int64_t': 8,
    'uint64_t': 8, 'double': 8, 'float2': 8, 'int2': 8, 'uint2': 8,
    'float4': 16, 'int4': 16, 'uint4': 16, 'double2': 16, 'longlong2': 16, 'ulonglong2': 16,
}

# The manifest kind of every scalar parameter type.
SCALAR = {
    'int': 'i32', 'unsigned': 'i32', 'unsigned int': 'i32', 'int32_t': 'i32', 'uint32_t': 'i32',
    'long long': 'i64', 'long long int': 'i64', 'unsigned long long': 'i64', 'unsigned long long int': 'i64',
    'int64_t': 'i64', 'uint64_t': 'i64', 'float': 'f32',
}

GLOBAL = r'(?:__global__|__attribute__\(\(global\)\))'
BOUNDS = (r'(?:__launch_bounds__\([^()]*\)|__attribute__\(\(launch_bounds\([^()]*\)\)\)'
          r'|__maxnreg__\([^()]*\)|__attribute__\(\(maxnreg\([^()]*\)\)\))')
TYPEDEF = re.compile(r'\btypedef\s+([A-Za-z_][\w ]*?)\s+([A-Za-z_]\w*)\s*;')
USING = re.compile(r'\busing\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_][\w ]*?)\s*;')
QUALIFIERS = {'const', 'volatile', '__restrict__', '__restrict', 'struct'}


def typedefs(unit: str) -> dict:
    """Every plain typedef (`typedef <words> <name>;`, `using <name> = <words>;`) of the unit, name to type."""
    out = {name: ' '.join(t.split()) for t, name in TYPEDEF.findall(unit)}
    out.update({name: ' '.join(t.split()) for name, t in USING.findall(unit)})
    return out


def resolve(t: str, defs: dict) -> str:
    """`t` with typedefs followed to a type this module knows (a type that is its own typedef stops the walk)."""
    seen = set()
    while t not in ALIGN and t not in SCALAR and t in defs and t not in seen:
        seen.add(t)
        t = defs[t]
    return t


def split_params(text: str) -> list:
    """The parameter declarations of a parameter list, split at top-level commas."""
    out, depth, cur = [], 0, ''
    for ch in text:
        if ch in '(<[':
            depth += 1
        elif ch in ')>]':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [p.strip() for p in out]


def param_line(decl: str, defs: dict, where: str) -> str:
    """The `param` line of one parameter declaration (`const bf16* __restrict__ w`)."""
    m = re.match(r'^(.*?)([A-Za-z_]\w*)$', decl.strip())
    if not m or not m.group(1).strip():
        raise ValueError(f'{where}: parameter {decl!r} has no type and name')
    t, name = m.group(1), m.group(2)
    stars = t.count('*')
    words = ' '.join(w for w in t.replace('*', ' ').replace('&', ' & ').split() if w not in QUALIFIERS)
    if '&' in words or '[' in decl:
        raise ValueError(f'{where}: parameter {decl!r} is not a pointer or a scalar')
    base = resolve(words, defs)
    if stars > 1:
        return f'param {name} ptr 8'
    if stars == 1:
        if base not in ALIGN:
            raise ValueError(f'{where}: parameter {name} points to {words!r} ({base!r}), whose alignment is not known')
        return f'param {name} ptr {ALIGN[base]}'
    if base not in SCALAR:
        raise ValueError(f'{where}: parameter {name} has scalar type {words!r} ({base!r}), which has no manifest kind')
    return f'param {name} {SCALAR[base]} 1'


def signature(unit: str, symbol: str) -> str:
    """The parameter list of `symbol`'s one extern "C" kernel definition in `unit`."""
    head = re.compile(r'extern\s+"C"\s+' + GLOBAL + r'\s+void\s+(?:' + BOUNDS + r'\s+)*' + re.escape(symbol) +
                      r'\s*\(')
    found = []
    for m in head.finditer(unit):
        depth, i = 1, m.end()
        while i < len(unit) and depth:
            depth += {'(': 1, ')': -1}.get(unit[i], 0)
            i += 1
        if depth:
            raise ValueError(f'kernel {symbol}: unbalanced parameter list')
        rest = unit[i:].lstrip()
        if rest.startswith('{'):
            found.append(unit[m.end():i - 1])
    if len(found) != 1:
        raise ValueError(f'kernel {symbol}: {len(found)} extern "C" kernel definitions in the preprocessed source, '
                         'not 1')
    return found[0]


def kernel_params(unit: str, symbols: list) -> dict:
    """Each symbol's `param` lines, in signature order; refused unless every symbol has one definition with at least
    one parameter, each of a known type."""
    defs = typedefs(unit)
    out = {}
    for s in symbols:
        decls = split_params(' '.join(signature(unit, s).split()))
        if not decls or decls == ['void']:
            raise ValueError(f'kernel {s}: no parameters')
        out[s] = [param_line(d, defs, f'kernel {s}') for d in decls]
    return out


def with_params(rows: list, unit: str) -> list:
    """The kernel lines `rows` (`kernel <symbol> <block> <shared>`), each followed by its kernel's `param` lines."""
    params = kernel_params(unit, [r.split()[1] for r in rows])
    out = []
    for r in rows:
        out.append(r)
        out.extend(params[r.split()[1]])
    return out
