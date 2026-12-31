#!/usr/bin/env python3
"""Write a builder spec (`specs/<entry>.json`, the form cuda_rebuild.py compiles) from a recorded Triton launch
specialization, so a kernel compiled through a vLLM entry point at run time is rebuilt ahead of time, torch-free.

    python3 -I from_triton_spec.py SPEC_JSON META_JSON --entry NAME --kernels DIR --path SRC_TREE --module MODULE \
        --entry-point ENTRY_POINT --upstream 'vllm vX.Y.Z <commit>' [--config KEY=VALUE ...] [--key KEY] --reason TEXT

SPEC_JSON records each kernel parameter in order: `{"name", "constexpr": value}` or `{"name", "type",
"divisible_by_16"}` (written from Triton's compiled-kernel cache entry). META_JSON is
Triton's metadata for the same object; only `num_warps` and `num_stages` are read from it (it also holds private
paths, which never enter the repo). The kernel's own `tl.constexpr` parameters keep their values; a runtime
parameter Triton specialized as the constant 1 becomes `"one"`, and `None` stays a null constexpr. `--entry-point` and
`--config` record how the reference engine launched it (provenance and the compile key), never how it is built;
`--upstream` records the source's release and commit (read by sha256-keyed kernel tables).
"""
import hashlib
import json
import re
import sys
from pathlib import Path

DTYPE_NAMES = {'bf16': 'bf16', 'fp16': 'fp16', 'fp32': 'fp32'}


def constexpr_params(source: str, kernel: str) -> set[str]:
    """The parameters `kernel` declares `: tl.constexpr` in `source`."""
    m = re.search(rf'def {re.escape(kernel)}\((.*?)\):', source, re.S)
    if not m:
        raise SystemExit(f'kernel {kernel} not found in the source')
    names = set()
    body = '\n'.join(line.split('#')[0] for line in m.group(1).splitlines())
    for part in body.split(','):
        part = part.strip()
        if ':' in part and 'constexpr' in part.split(':', 1)[1]:
            names.add(part.split(':', 1)[0].strip())
    return names


def convert(spec: dict, meta: dict, source: str, kernel: str) -> dict:
    """The builder's `params` map from a recorded specialization."""
    cx = constexpr_params(source, kernel)
    params = {}
    for p in spec['params']:
        name = p['name']
        if 'constexpr' in p:
            v = p['constexpr']
            if name in cx:
                params[name] = {'dtype': DTYPE_NAMES[v]} if isinstance(v, str) and v in DTYPE_NAMES else v
            elif v is None:
                params[name] = None
            elif v == 1:
                params[name] = 'one'
            else:
                raise SystemExit(f'{name}: runtime parameter specialized to {v!r}, not 1 or None')
        else:
            params[name] = p['type'] + (':16' if p['divisible_by_16'] else '')
    return params


def main(argv: list[str]) -> int:
    spec_path, meta_path, *rest = argv
    opts, config = {}, {}
    it = iter(rest)
    for a in it:
        if a == '--config':
            k, v = next(it).split('=', 1)
            config[k] = v
        elif a.startswith('--'):
            opts[a[2:]] = next(it)
    kernels = Path(opts['kernels'])
    src_file = kernels / opts['path'] / (opts['module'].replace('.', '/') + '.py')
    source = src_file.read_bytes()
    spec, meta = json.loads(Path(spec_path).read_text()), json.loads(Path(meta_path).read_text())
    out = {
        'entry': opts['entry'],
        'compiler': 'triton',
        'reason': opts['reason'],
        'path': opts['path'],
        'module': opts['module'],
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'kernel': spec['name'],
        'target': 'cuda:90:32',
        'num_warps': int(meta['num_warps']),
        'num_stages': int(meta['num_stages']),
        'triton': opts.get('triton', '3.8.0'),
        'entry_point': opts['entry-point'],
        'upstream': opts['upstream'],
        'config': config,
        'params': convert(spec, meta, source.decode(), spec['name']),
    }
    if 'key' in opts:
        out['key'] = opts['key']
    dst = kernels / 'specs' / f"{opts['entry']}.json"
    dst.write_text(json.dumps(out, indent=1) + '\n')
    print(dst)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
