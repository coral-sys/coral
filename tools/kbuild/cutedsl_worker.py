#!/usr/bin/env python3
"""Compile a vendored CuTe-DSL kernel set's device code by running its own host wrapper on CPU stand-in tensors.

    PYTHON -I cutedsl_worker.py REQUEST.json

Runs inside the CuTe-DSL build interpreter (a fresh CPython 3.12 venv holding the wheels the set's toolchains.json
pins under `cutedsl`); cuda_rebuild.py starts it, one process per entry, with no GPU and a fresh dump directory.

Why the host wrapper: a CuTe-DSL kernel's compile-time specialization (dtypes, which optional operands exist, which
layouts are dynamic, their assumed alignment, the variant a heuristic picks) is decided by the wrapper from the live
tensors of the call. Calling the verbatim wrapper with tensors of the shapes and dtypes the reference passes (vLLM's
call) reproduces those decisions without copying them. Two things are replaced, in the loaded modules' namespaces
only, never in the source files:

- the device queries and FlashInfer's scratch cache (`get_device_sm_count`, `get_device_nsmid`, `get_device_name`,
  `get_compute_capability`, `_get_cache_buf`, `torch.cuda.current_stream`): answered from the request's `device`
  block (the H100 the objects are for), with CPU buffers. The bound on `%smid` only sizes a scratch buffer whose
  length no object holds, so the SM count stands for it here;
- the compile cache (`cached_compile`, `get_cached_compile`): each compile the wrapper asks for runs
  `cute.compile` with the wrapper's own options plus KeepCUBIN, KeepPTX and a per-kernel DumpDir, and returns a
  callable that launches nothing, so the wrapper goes on to its next kernel.

REQUEST: {"pkg": dir holding the staged `flashinfer` package, "out": dir, "module": dotted module,
"function": wrapper name, "args": [operand ...], "kwargs": {name: operand}, "device": {"sm_count", "name",
"capability"}, "backend": "cu13"}. An operand is {"tensor": [shape...], "dtype": "bfloat16"|"float32"|"int32"|
"int64", "fill": optional list of int values (index operands such as cu_seqlens)}, or a plain JSON scalar, or null.

Prints one JSON object: {"backend": flavor actually loaded, "kernels": [{"class", "dump": dir, "cubin": file,
"ptx": file, "symbol", "params": [[name, align, bytes] ...], "shared": dynamic shared bytes or null}]} in compile
order. Exits 1 with the error on stderr when anything fails.
"""
import json
import os
import re
import sys
from pathlib import Path

# .param lines of a PTX .entry: `.param .u64 .ptr .align 1 name`, `.param .align 64 .b8 name[128]`, `.param .u32 name`
PTX_PARAM = re.compile(r'\.param\s+(?:\.(?P<scalar>[usfb]\d+)(?:\s+\.ptr(?:\s+\.\w+)*)?)?\s*'
                       r'(?:\.align\s+(?P<align>\d+)\s+)?(?:\.(?P<elem>[usfb]\d+)\s+)?(?P<name>\w+)'
                       r'(?:\[(?P<count>\d+)\])?')


def ptx_entries(ptx: str) -> list:
    """Each `.entry` of a PTX text: (symbol, [(name, align, bytes)])."""
    out = []
    for m in re.finditer(r'\.entry\s+(\S+?)\s*\((.*?)\)', ptx, re.S):
        params = []
        for line in m.group(2).split(','):
            line = line.strip()
            if not line:
                continue
            p = PTX_PARAM.search(line)
            if p is None:
                raise ValueError(f'unreadable PTX parameter {line!r}')
            kind = p.group('scalar') or p.group('elem')
            width = int(kind[1:]) // 8
            count = int(p.group('count') or 1)
            align = int(p.group('align') or width)
            params.append((p.group('name'), align, width * count))
        out.append((m.group(1), params))
    return out


# The PTX forms that may name a kernel parameter, each matched against a whole instruction (one `;`-terminated
# statement) holding the name. A load gives the bytes it reads; taking the parameter's address (`mov`, `cvta.param`)
# gives the whole parameter (a descriptor the TMA unit reads, or any struct read through that address).
PARAM_LOAD = re.compile(r'^ld\.param(?:\.nc)?(?:\.v(?P<vec>[24]))?\.(?P<ty>[busf])(?P<bits>8|16|32|64)\s+'
                        r'(?:\{[^}]*\}|[^,{}]+),\s*'
                        r'\[\s*(?P<name>\w+)\s*(?:\+\s*(?P<off>\d+)\s*)?\]$')
PARAM_ADDR = re.compile(r'^(?:mov\.(?:b64|u64)|cvta\.param\.(?:u64|b64))\s+%\w+,\s*(?P<name>\w+)$')


def param_reads(ptx: str, pname: str):
    """How the PTX reads parameter `pname`, fail-closed: every instruction outside the `.entry` signature that names
    it must be a load (`ld.param[.nc][.v2|.v4].<type>` of `[pname]` or `[pname + off]`, its bytes recorded) or take its
    address (`mov.b64` / `mov.u64` / `cvta.param.u64` of `pname`: the whole parameter, 'whole'). Any other mention is
    refused (ValueError naming the instruction), so no read form can be missed and a parameter read in some unseen
    way is never packed as unread zeros. Returns 'whole' or the sorted (offset, bytes) of its loads."""
    body_at = ptx.find('{', ptx.find('.entry'))
    body = ptx[body_at:] if body_at >= 0 else ptx
    word = re.compile(r'(?<![\w$.%])' + re.escape(pname) + r'(?!\w)')
    reads, whole = set(), False
    for stmt in body.split(';'):
        if not word.search(stmt):
            continue
        ins = ' '.join(stmt.split()).lstrip('{} ')  # a block's braces before the statement
        ins = re.sub(r'^(?:\$\w+:\s*)+', '', ins)  # labels
        ins = re.sub(r'^@!?%\w+\s+', '', ins)       # a predicate guard
        m = PARAM_LOAD.match(ins)
        if m and m.group('name') == pname:
            reads.add((int(m.group('off') or 0), int(m.group('vec') or 1) * int(m.group('bits')) // 8))
            continue
        m = PARAM_ADDR.match(ins)
        if m and m.group('name') == pname:
            whole = True
            continue
        raise ValueError(f'parameter {pname} is named by an instruction this scan does not read: {ins!r}')
    return 'whole' if whole else sorted(reads)


# The PTX instructions that write memory at the address in their `[...]` operand. `cp.async.bulk.tensor` is not one:
# its `[...]` is the descriptor, which it reads; what it writes is the descriptor's tensor, whose role the descriptor
# parameter's source states.
PTX_STORE = re.compile(r'^(?:st|atom|red|st\.async|tensormap\.replace|cp\.reduce\.async\.bulk|multimem\.st|'
                       r'multimem\.red|cp\.async\.bulk(?!\.tensor))(?:\.|\s)')
PTX_REG = re.compile(r'%\w+')


def ptx_statements(ptx: str) -> list:
    """The instructions of the PTX's one `.entry` body, one string each, comments, labels, block braces and predicate guards
    removed."""
    body_at = ptx.find('{', ptx.find('.entry'))
    out = []
    # A comment stands in front of the instruction of the next line and is no part of it (`// %bb.2:` at the head of a block).
    for stmt in re.sub(r'//[^\n]*', '', ptx[body_at:] if body_at >= 0 else ptx).split(';'):
        ins = ' '.join(stmt.split()).lstrip('{} ')
        ins = re.sub(r'^(?:\$\w+:\s*)+', '', ins)
        ins = re.sub(r'^@!?%\w+\s+', '', ins)
        if ins and not ins.startswith('.'):
            out.append(ins)
    return out


def pointer_writes(ptx: str, pnames: list) -> list:
    """Which of the by-value struct parameters `pnames` (CuTe tensors whose pointer word, bytes [0, 8), the kernel
    reads) the kernel writes memory through, fail-closed. Each register loaded from a parameter's pointer word, and
    every register an instruction computes from one (flow-insensitive, so every path counts), carries that parameter;
    a store-class instruction (PTX_STORE) whose address operand holds such a register writes through it. A value
    loaded from memory carries nothing (it is data, not the pointer). Refused (ValueError naming the instruction): a
    register carrying a parameter stored to memory or passed to a call, after which the scan could not follow it.
    Returns the parameters written through, in `pnames` order."""
    stmts = ptx_statements(ptx)
    carries = {}
    for ins in stmts:
        m = re.match(r'^ld\.param(?:\.nc)?\.[bsu]64\s+(%\w+),\s*\[\s*(\w+)\s*\]$', ins)
        if m and m.group(2) in pnames:
            carries.setdefault(m.group(1), set()).add(m.group(2))
    changed = True
    while changed:
        changed = False
        for ins in stmts:
            op, _, rest = ins.partition(' ')
            if PTX_STORE.match(ins) or op.startswith('ld') or op.startswith('call'):
                continue
            regs = PTX_REG.findall(rest)
            dsts = PTX_REG.findall(rest.split(',')[0]) if ',' in rest else []
            got = set().union(*(carries.get(r, set()) for r in regs[len(dsts):]))
            for d in dsts:
                if not got <= carries.get(d, set()):
                    carries.setdefault(d, set()).update(got)
                    changed = True
    written = set()
    for ins in stmts:
        op, _, rest = ins.partition(' ')
        addr = re.search(r'\[([^\]]*)\]', rest)
        inside = set(PTX_REG.findall(addr.group(1))) if addr else set()
        outside = [r for r in PTX_REG.findall(re.sub(r'\[[^\]]*\]', '', rest)) if carries.get(r)]
        if PTX_STORE.match(ins):
            for r in inside:
                written |= carries.get(r, set())
            # Every register outside the address of a store is a stored value (an atom's destination is a load).
            stored = outside[1:] if op.startswith('atom') else outside
            if stored:
                raise ValueError(f'a pointer of {sorted(carries[stored[0]])} is stored to memory: {ins!r}')
        elif op.startswith('call') and outside:
            raise ValueError(f'a pointer of {sorted(carries[outside[0]])} is passed to a call: {ins!r}')
    return [p for p in pnames if p in written]


def tensor_pointers(rows: list) -> list:
    """The parameters of `rows` whose pointer the kernel may write through: each CuTe tensor's struct of which it reads the pointer word,
    whatever it reads of the struct beside it."""
    return [r['pname'] for r in rows if r['type'].startswith('!cute.memref<') and (0, 8) in r['reads']]


def split_top(text: str) -> list:
    """`text` split at commas outside any bracket or string."""
    out, depth, cur, quote = [], 0, [], False
    for ch in text:
        if ch == '"':
            quote = not quote
        elif not quote and ch in '<([{':
            depth += 1
        elif not quote and ch in '>)]}':
            depth -= 1
        if ch == ',' and depth == 0 and not quote:
            out.append(''.join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if ''.join(cur).strip():
        out.append(''.join(cur).strip())
    return out


def kernel_arg_types(ir: str, symbol: str) -> list:
    """The MLIR types of `cuda.kernel @symbol`'s runtime arguments in a kept clean IR, type aliases resolved."""
    aliases = dict(re.findall(r'^(![\w.]+) = (.*)$', ir, re.M))
    m = re.search(r'cuda\.kernel @' + re.escape(symbol) + r'\(', ir)
    if m is None:
        raise SystemExit(f'no cuda.kernel @{symbol} in the kept IR')
    depth, i = 1, m.end()
    while depth:
        depth += {'(': 1, ')': -1}.get(ir[i], 0)
        i += 1
    types = []
    for arg in split_top(ir[m.end():i - 1]):
        t = re.sub(r'\s*\{[^{}]*\}$', '', arg.split(':', 1)[1].strip())
        t = aliases.get(t, t)
        # A fully static layout or shape (no `?` dynamic leaf) is a compile-time argument the device entry does not take.
        if re.match(r'!cute\.(layout|shape|tile)<', t) and '?' not in t:
            continue
        types.append(t)
    return types


def launch_facts(host: str) -> dict:
    """Block, dynamic shared memory and launch attributes the lowered host function gives its one launch: the
    constants it stores into the cudaLaunchConfig_t {gridDim, blockDim, dynamicSmemBytes, stream, attrs, numAttrs}
    and into each launch attribute {id, pad, value}. A field that is not a constant is refused (None)."""
    funcs = re.split(r'\n  llvm\.func ', host)
    calls = [f for f in funcs if f.startswith('@cutlass___call_')]
    if len(calls) != 1:
        raise SystemExit(f'expected one lowered host function, found {len(calls)}')
    host = calls[0]
    cfg = 'struct<(array<3 x i32>, array<3 x i32>, i64, ptr, ptr, i32)>'
    consts = dict(re.findall(r'(%\w+) = llvm\.mlir\.constant\((-?\d+) : i\d+\)', host))
    geps = {}
    for v, idx in re.findall(r'(%\w+) = llvm\.getelementptr %\w+\[([\d, ]+)\] : \(!llvm\.ptr\) -> !llvm\.ptr, '
                             r'!llvm\.' + re.escape(cfg), host):
        geps[v] = tuple(int(x) for x in idx.split(','))
    stored = {}
    for val, ptr in re.findall(r'llvm\.store (%\w+), (%\w+) : i(?:32|64), !llvm\.ptr', host):
        if ptr in geps:
            stored[geps[ptr]] = consts.get(val)
    attrs = {}
    akind = 'struct<(i32, array<4 x i8>, array<64 x i8>)>'
    agep = dict(re.findall(r'(%\w+) = llvm\.getelementptr %\w+\[0, (\d)\] : \(!llvm\.ptr\) -> !llvm\.ptr, !llvm\.'
                           + re.escape(akind), host))
    pending = None
    for val, ptr in re.findall(r'llvm\.store (%\w+), (%\w+) : i32, !llvm\.ptr', host):
        if agep.get(ptr) == '0':
            pending = consts.get(val)
        elif agep.get(ptr) == '2' and pending is not None:
            attrs[int(pending)] = int(consts[val]) if val in consts else None
            pending = None
    block = [stored.get((0, 1, k)) for k in range(3)]
    return {'block': [int(b) if b is not None else None for b in block],
            'shared': int(stored[(0, 2)]) if stored.get((0, 2)) is not None else None,
            'attributes': attrs}


def main(argv: list) -> int:
    req = json.loads(Path(argv[1]).read_text())
    out = Path(req['out'])
    out.mkdir(parents=True, exist_ok=True)
    os.environ['CUTE_DSL_ARCH'] = 'sm_90a'
    os.environ['CUTE_DSL_KEEP'] = 'ir'
    os.environ['CUTE_DSL_DUMP_DIR'] = str(out / 'ir')
    sys.path.insert(0, req['pkg'])

    import torch
    import cutlass  # noqa: F401
    import cutlass.cute as cute
    from cutlass.base_dsl.compiler import DumpDir

    flavor = Path(sys.modules['cutlass._mlir._mlir_libs._cutlass_ir'].__file__).name
    loaded = re.match(r'_cutlass_ir\.(cu\d+)\.', flavor)
    if loaded is None or loaded.group(1) != req['backend']:
        raise SystemExit(f'CuTe-DSL loaded backend {flavor}, the toolchain pins {req["backend"]}')

    import importlib
    mod = importlib.import_module(req['module'])
    dev = req['device']
    compiled = []

    def aligned(shape, dtype):
        # every stand-in buffer 256-byte aligned, as the device allocations the wrapper would see are
        n = 1
        for d in shape:
            n *= d
        nbytes = n * torch.empty((), dtype=dtype).element_size()
        raw = torch.zeros(nbytes + 256, dtype=torch.uint8)
        off = (-raw.data_ptr()) % 256
        return raw[off:off + nbytes].view(dtype).view(shape)

    def cache_buf(name, num_bytes, device, zero_init=False):
        return aligned([num_bytes], torch.uint8)

    class Stream:
        cuda_stream = 0

    import inspect

    orig_compile = cute.compile

    def traced_compile(func, args, kwargs, opts):
        """cute.compile of `func` with the wrapper's own options plus KeepCUBIN, KeepPTX and a per-kernel DumpDir,
        recording the kernel's class, dump and device parameter names; returns a callable that launches nothing."""
        n = len(compiled)
        dump = out / f'k{n}'
        dump.mkdir()
        opts = tuple(opts) + (cute.KeepCUBIN(True), cute.KeepPTX(True), DumpDir(str(dump)))
        # The device entry's parameters are the `kernel` method's runtime arguments, in order: those that are not None
        # (the DSL erases a None operand) and not compile-time (a `Constexpr` annotation, a layout or a shape, which
        # the DSL folds into the code), recorded by name as the host function traces its launch.
        cls = type(func)
        orig = cls.kernel
        sig = inspect.signature(orig)
        names = [p for p in sig.parameters if p != 'self']
        static = {p for p in names if 'Constexpr' in str(sig.parameters[p].annotation)
                  or sig.parameters[p].annotation in (cute.Layout, cute.Shape)}
        seen = []

        def kernel(self, *a, **k):
            bound = dict(zip(names, a))
            bound.update(k)
            seen.append([nm for nm in names if nm in bound and bound[nm] is not None and nm not in static])
            return orig(self, *a, **k)

        cls.kernel = kernel
        before = set((out / 'ir').glob('*')) if (out / 'ir').exists() else set()
        if isinstance(kwargs.get('options'), str) and kwargs['options'].strip():
            # A string `options=` replaces the bracket options (CompileCallable builds a fresh CompileOptions from
            # it), so the keep and dump flags join the string instead.
            kwargs = {**kwargs, 'options': f'{kwargs["options"]} --keep-cubin --keep-ptx --dump-dir={dump}'}
        try:
            fn = orig_compile[opts](func, *args, **kwargs)
        finally:
            cls.kernel = orig
        if len(seen) != 1:
            raise SystemExit(f'{cls.__name__}: expected one kernel launch while tracing, saw {len(seen)}')
        clean = [f for f in set((out / 'ir').glob('*_clean.mlir')) - before]
        if len(clean) != 1:
            raise SystemExit(f'{cls.__name__}: expected one kept clean IR, found {clean}')
        (dump / 'clean.mlir').write_text(clean[0].read_text())
        (dump / 'host.mlir').write_text(str(fn.ir_module))
        compiled.append((cls.__name__, dump, seen[0]))
        return lambda *a, **k: None

    def cached_compile(func, *args, compile_options=None, **kwargs):
        return traced_compile(func, args, kwargs, compile_options or ())

    class DirectCompile:
        """`cute.compile` as a wrapper that calls it directly sees it (FlashInfer's norms: `cute.compile(obj, *fakes,
        options=...)`), traced the same way; `cute.compile[opts]` keeps the wrapper's extra options."""

        def __init__(self, opts=()):
            self.opts = opts

        def __getitem__(self, opts):
            return DirectCompile(self.opts + (tuple(opts) if isinstance(opts, tuple) else (opts,)))

        def __call__(self, func, *args, **kwargs):
            return traced_compile(func, args, kwargs, self.opts)

    class Props:
        """torch.cuda.get_device_properties' answer for the request's device; any field the request does not give is
        refused, so no device fact the compile reads is guessed."""

        def __init__(self, facts):
            self.facts = facts

        def __getattr__(self, k):
            if k not in self.facts:
                raise SystemExit(f'the wrapper asked for device property {k}, which the request does not give')
            return self.facts[k]

    props = Props({'name': dev['name'], 'major': dev['capability'][0], 'minor': dev['capability'][1],
                   'multi_processor_count': dev['sm_count'], **dev.get('properties', {})})
    torch.cuda.is_available = lambda: True
    torch.cuda.current_device = lambda: 0
    torch.cuda.device_count = lambda: 1
    torch.cuda.get_device_properties = lambda device=None: props
    torch.cuda.get_device_capability = lambda device=None: tuple(dev['capability'])
    torch.cuda.get_device_name = lambda device=None: dev['name']
    cute.compile = DirectCompile()

    patches = {
        'get_device_sm_count': lambda device: dev['sm_count'],
        'get_device_nsmid': lambda device: dev['sm_count'],
        'get_device_name': lambda device: dev['name'],
        'get_compute_capability': lambda device: tuple(dev['capability']),
        '_get_cache_buf': cache_buf,
        'cached_compile': cached_compile,
        'get_cached_compile': lambda func, compile_options=None: None,
    }
    for name, loaded_mod in list(sys.modules.items()):
        if name.startswith('flashinfer.'):
            for attr, fn in patches.items():
                if hasattr(loaded_mod, attr):
                    setattr(loaded_mod, attr, fn)
    torch.cuda.current_stream = lambda device=None: Stream()

    # The DSL itself asks the driver for one device fact while tracing a launch with min_blocks_per_mp > 1 (the
    # shared memory per SM, for its preferred carveout): answered from the request, any other query refused.
    import cutlass.base_dsl.runtime.cuda as cuda_rt
    attrs = {getattr(cuda_rt.cuda.CUdevice_attribute, k): v for k, v in dev.get('attributes', {}).items()}

    def device_attribute(attribute, device_id=0):
        if attribute not in attrs:
            raise SystemExit(f'the compile asked for device attribute {attribute}, which the request does not give')
        return attrs[attribute]

    cuda_rt.get_device_attribute = device_attribute

    # The stand-ins are host tensors, but the DSL types a pointer by its DLPack device (host memory is `generic`,
    # CUDA memory `gmem`, and the two compile to different loads). Each tensor the wrapper hands to
    # `cute.runtime.from_dlpack` is exported with its DLPack device set to CUDA device 0, so the kernel is the one
    # the wrapper compiles for device tensors. Only the DLTensor's device field changes; nothing reads the memory.
    import ctypes
    import cutlass.cute.runtime as cute_runtime
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype, get_ptr.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype, get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]

    class OnDevice:
        def __init__(self, t):
            self.t = t

        def __dlpack_device__(self):
            return (2, 0)

        def __dlpack__(self, **kw):
            kw.pop('stream', None)
            cap = self.t.__dlpack__(**kw)
            name = get_name(cap)
            # DLManagedTensorVersioned keeps its DLTensor after version, manager_ctx, deleter and flags (32 bytes);
            # DLManagedTensor starts with it. DLTensor.device follows the data pointer.
            at = get_ptr(cap, name) + (32 if name == b'dltensor_versioned' else 0) + 8
            dev = (ctypes.c_int32 * 2).from_address(at)
            if dev[0] != 1:
                raise SystemExit(f'stand-in DLPack device {dev[0]} is not the host')
            dev[0], dev[1] = 2, 0
            return cap

    orig_from_dlpack = cute_runtime.from_dlpack

    def from_dlpack(t, *a, **k):
        return orig_from_dlpack(OnDevice(t) if isinstance(t, torch.Tensor) else t, *a, **k)

    cute_runtime.from_dlpack = from_dlpack

    dtypes = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32, 'int32': torch.int32,
              'int64': torch.int64}

    def operand(o):
        if not isinstance(o, dict):
            return o
        t = aligned(o['tensor'], dtypes[o['dtype']])
        if 'fill' in o:
            t.copy_(torch.tensor(o['fill'], dtype=dtypes[o['dtype']]).reshape(o['tensor']))
        return t

    fn = getattr(mod, req['function'])
    fn(*[operand(a) for a in req['args']], **{k: operand(v) for k, v in req['kwargs'].items()})

    kernels = []
    for cls, dump, names in compiled:
        cubins = sorted(dump.rglob('*.cubin'))
        ptxs = sorted(dump.rglob('*.ptx'))
        if len(cubins) != 1 or len(ptxs) != 1:
            raise SystemExit(f'{cls}: expected one cubin and one PTX in {dump}, found {cubins} {ptxs}')
        entries = ptx_entries(ptxs[0].read_text())
        if len(entries) != 1:
            raise SystemExit(f'{cls}: expected one .entry in {ptxs[0].name}, found {[e[0] for e in entries]}')
        symbol, params = entries[0]
        if len(names) != len(params):
            raise SystemExit(f'{cls}: {len(names)} non-None kernel arguments, {len(params)} PTX parameters')
        ptx = ptxs[0].read_text()
        types = kernel_arg_types((dump / 'clean.mlir').read_text(), symbol)
        if len(types) != len(params):
            raise SystemExit(f'{cls}: {len(types)} kernel arguments in the IR, {len(params)} PTX parameters')
        rows = []
        for nm, ty, (pname, align, size) in zip(names, types, params):
            a = re.search(r'align<(\d+)>', ty)
            rows.append({'name': nm, 'align': align, 'bytes': size, 'reads': param_reads(ptx, pname), 'type': ty,
                         'assumed_align': int(a.group(1)) if a and ty.startswith('!cute.memref<') else None,
                         'pname': pname})
        written = set(pointer_writes(ptx, tensor_pointers(rows)))
        for r in rows:
            r['written'] = r.pop('pname') in written
        kernels.append({'class': cls, 'dump': str(dump), 'cubin': str(cubins[0]), 'ptx': str(ptxs[0]),
                        'symbol': symbol, 'params': rows, **launch_facts((dump / 'host.mlir').read_text())})
    print(json.dumps({'backend': loaded.group(1), 'kernels': kernels}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
