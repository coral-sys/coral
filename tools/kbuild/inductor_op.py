#!/usr/bin/env python3
"""The recipe of a kernel source that TorchInductor generates from one unchanged vLLM op, from several in one expression, or from one function of PyTorch's own operations.

    python3 -I inductor_op.py --check RECIPE ...     no GPU, no torch: the committed files say what the recipe says
    python3 -I inductor_op.py OUT RECIPE             in the recipe's pinned image, on one GPU: generates the source again

A recipe (`<module>.recipe.json` beside the generated `<module>.py`) names everything the compiler is given: the vendored
vLLM file and the op in it, the image with its torch and Triton builds, the compile options, the inputs and the constants
(`given`). `given_sha256` is the digest of all that, the op file's bytes included, so a changed text or option is refused
until the source is generated again. `split` in it names an input that the op gets as the first part of wider rows, with the
widths of the parts: the compiled function splits it itself, as vLLM's model does, so the text reads those rows where they lie.

`op` names one op, or a list of them: then `program` says how they are chained, one expression over the ops, the names of `inputs`
and those of `constants`, with nothing else in it but sums, small whole numbers and the choice of an output ([`chain`]).
That one line is ours, the ops' texts are vLLM's. Without `image_path` the op file is ours: its function calls PyTorch's operations alone, and nothing in
the image is compared with it. `dtype` names one type for all inputs, or gives each input its own. An extent that is a word (`rows`, `kept`) is one that a launch chooses; `example_rows` is
the size that each of them has while the kernel is made, or gives each its own. `outputs` says in which order its results are handed out, by their numbers: the generated
kernel has their pointers in that order, and nothing else tells one 16-bit buffer from another.

Where the compiler makes several kernels of one function, each has a recipe of its own with the same `given`, and `kernel` names the one that it is of.

`source_sha256` is the generated file's. `choice` holds the block sizes, warps and
stages the object is built with: fixed here and in the spec. Inductor's tuner picks them by timing, so a run may pick others; where
its heuristic offers one candidate alone, it launches that and times nothing. `tuner_picks` lists what the runs launched; the
generated text does not depend on it. A `choice` that no run launched is the quickest of `timed`, forms of the same text that somebody
timed side by side: each with its times on one card in milliseconds, one a turn.

The object is built from the committed source by gfx90a_rebuild.py, or by cuda_rebuild.py for the H100, never by this tool.
"""
import ast
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def sha(b: bytes) -> str:
    """The SHA-256 of `b` in hex."""
    return hashlib.sha256(b).hexdigest()


def given_digest(given: dict, op_file: bytes) -> str:
    """The digest of everything the compiler is given: `given` in sorted compact JSON, then the op file's bytes."""
    return sha(json.dumps(given, sort_keys=True, separators=(',', ':')).encode() + b'\0' + op_file)


def op_of(text: str, name: str) -> ast.FunctionDef:
    """The one function `name` of the op file, without its decorators (they only register it with vLLM)."""
    found = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f'{len(found)} functions named {name}')
    found[0].decorator_list = []
    return found[0]


PLAIN = (ast.Expression, ast.Call, ast.Name, ast.Load, ast.BinOp, ast.Add, ast.Constant, ast.Subscript, ast.Tuple)


def ops_of(given: dict) -> list:
    """The names of the ops that the recipe compiles."""
    return [given['op']] if isinstance(given['op'], str) else given['op']


def chain(given: dict) -> ast.Expression:
    """The expression that chains the recipe's ops. Refused: a name that is no op, input or constant of the recipe, an op or input that it
    leaves out, and any other code."""
    tree = ast.parse(given['program'], mode='eval')
    for n in ast.walk(tree):
        call = isinstance(n, ast.Call) and (n.keywords or not isinstance(n.func, ast.Name) or n.func.id not in ops_of(given))
        if call or isinstance(n, ast.BinOp) and not isinstance(n.op, ast.Add) or not isinstance(n, PLAIN):
            raise ValueError(f'the program has {ast.unparse(n)!r}, which is no call of its ops and no sum')
        if isinstance(n, ast.Constant) and n.value not in (0, 1):
            raise ValueError(f'the program has the number {n.value!r}')
    used, known = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}, {*ops_of(given), *given['inputs'], *given['constants']}
    if used != known:
        raise ValueError(f'the program and its ops, inputs and constants differ in {sorted(used ^ known)}')
    return tree


def dtype_of(given: dict, name: str) -> str:
    """The type of input `name`: the one that all have, or its own."""
    return given['dtype'] if isinstance(given['dtype'], str) else given['dtype'][name]


def example_of(given: dict, extent: str) -> int:
    """The size of `extent` while the kernel is made. Two extents of one size could be taken for one."""
    return given['example_rows'] if isinstance(given['example_rows'], int) else given['example_rows'][extent]


def ours_faults(given: dict, op_file: bytes) -> list:
    """What is wrong with an op file of ours: it names an input without a type, or a name that is neither PyTorch, an input, a constant nor its own."""
    if 'image_path' in given:
        return []
    words = {n for shape in given['inputs'].values() for n in shape if isinstance(n, str)}
    sizes = [example_of(given, n) for n in words]
    bad = [] if len(set(sizes)) == len(sizes) else [f'two of the extents {sorted(words)} have one size']
    bad += [f'input {n} has no type' for n in given['inputs'] if not isinstance(given['dtype'], str) and n not in given['dtype']]
    op = op_of(op_file.decode(), ops_of(given)[0])
    known = {'torch', *given['inputs'], *given['constants']} | {n.id for n in ast.walk(op) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for n in ast.walk(op):
        if isinstance(n, (ast.Import, ast.ImportFrom)) or isinstance(n, ast.Name) and n.id not in known:
            bad.append(f'{ast.unparse(n)!r} in an op of ours is neither PyTorch nor an input')
    return bad


def results(given: dict) -> str:
    """What the compiled function returns of `out`, the program's value: all as it comes, or `outputs` of it in their order."""
    order = given.get('outputs')
    if order is None:
        return 'out'
    if not order or sorted(set(order)) != sorted(order) or not all(type(i) is int and 0 <= i < 8 for i in order):
        raise ValueError(f'outputs {order}: not the numbers of results, each once')
    return ', '.join(f'out[{i}]' for i in order) + ','


def faults(recipe: Path) -> list:
    """What the committed files say against `recipe`: empty when they agree."""
    r, src = json.loads(recipe.read_text()), recipe.parent
    kernels, bad = src.parent.parent, []
    op_file = (kernels / r['given']['op_file']).read_bytes()
    if given_digest(r['given'], op_file) != r['given_sha256']:
        bad.append('what the compiler is given is not what the source was generated from: generate it again')
    for op in ops_of(r['given']):
        op_of(op_file.decode(), op)
    bad += ours_faults(r['given'], op_file)
    if 'program' in r['given']:
        try:
            chain(r['given'])
            results(r['given'])
        except (ValueError, SyntaxError) as e:
            bad.append(str(e))
    elif len(ops_of(r['given'])) != 1:
        bad.append('several ops and no program that chains them')
    if sha((src / f'{r["module"]}.py').read_bytes()) != r['source_sha256']:
        bad.append('the generated source is not the recipe\'s')
    spec = json.loads((kernels / 'specs' / f'{r["entry"]}.json').read_text())
    if r.get('kernel', spec['kernel']) != spec['kernel']:
        bad.append(f'the spec builds {spec["kernel"]}, the recipe is of {r["kernel"]}')
    said = {'source_sha256': spec['source_sha256'], 'module': spec['module'], 'num_warps': spec['num_warps'],
            'num_stages': spec['num_stages'], **{k: v for k, v in spec['params'].items() if not isinstance(v, str)}}
    want = {'source_sha256': r['source_sha256'], 'module': r['module'], **r['choice']}
    if said != want:
        bad.append(f'the spec builds with {said}, the recipe says {want}')
    quickest = min(r.get('timed', []), key=lambda t: sum(t['ms']), default={}).get('choice')
    if r['choice'] not in r['tuner_picks'] and r['choice'] != quickest:
        bad.append('the fixed choice is none the tuner picked, nor the quickest of those timed')
    return bad


def function_of(given: dict, op_text: str, scope: dict):
    """The one function that is compiled, over the recipe's inputs in their order. `scope`: what the ops' text reads, `torch` and `Tensor`.
    The chain is a function of its own before the compiler sees it: it cannot follow an `eval`, and would compile each op by itself."""
    ops, constants = ops_of(given), given['constants']
    exec(compile(ast.Module([op_of(op_text, op) for op in ops], []), given['op_file'], 'exec'), scope)  # the ops, as vLLM wrote them
    if 'program' not in given:
        op = scope[ops[0]]
        return lambda *a: op(*a, **constants)
    text = f'def chained({", ".join(given["inputs"])}):\n    out = {ast.unparse(chain(given))}\n    return {results(given)}\n'
    exec(compile(text, 'program', 'exec'), scope | constants, scope)
    return scope['chained']


def generated(r: dict, op_text: str, cache: Path) -> tuple:
    """Compiles the op in this image: (the generated source, the tuner's pick)."""
    os.environ['TORCHINDUCTOR_CACHE_DIR'], os.environ['TRITON_CACHE_DIR'] = str(cache), str(cache / 'triton')
    import torch
    import triton
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    g = r['given']
    have = {'torch': torch.__version__, 'torch_git': torch.version.git_version, 'triton': triton.__version__}
    if have != {k: g[k] for k in have}:
        raise ValueError(f'this image has {have}, the recipe names {[g[k] for k in have]}')
    one_function = function_of(g, op_text, {'torch': torch, 'Tensor': torch.Tensor})
    inputs = []
    for name, shape in g['inputs'].items():
        t = torch.rand([example_of(g, n) if isinstance(n, str) else n for n in shape], device='cuda').to(getattr(torch, dtype_of(g, name)))
        for d, n in enumerate(shape):
            if isinstance(n, str):
                torch._dynamo.mark_dynamic(t, d)
        inputs.append(t)
    parts = [g.get('split', {}).get(name) for name in g['inputs']]

    def compiled(*a):
        return one_function(*(t.split(p, dim=-1)[0] if p else t for t, p in zip(a, parts)))

    picks, run = [], CachingAutotuner.run

    def launch(self, *a, **k):
        out = run(self, *a, **k)
        [left] = self.launchers  # after the first launch the tuner keeps the chosen one alone, also when there was no other
        picks.append((self.fn.__name__, {**left.config.kwargs, 'num_warps': left.config.num_warps, 'num_stages': left.config.num_stages}))
        return out

    CachingAutotuner.run = launch
    torch.compile(compiled, backend=g['backend'], options=g['options'] or None)(*inputs)
    texts = [(p, p.read_text()) for p in cache.rglob('*.py')]
    # Beside each kernel's own file the cache holds the wrapper that calls it, with the kernel's text in it.
    one = [(p, t) for p, t in texts if t.count('\ndef triton_') == 1 and 'def call(' not in t]
    return the_one([t for _, t in one], picks, r)


def the_one(texts: list, picks: list, r: dict) -> tuple:
    """Of the generated `texts` and the launches `picks`, each with its kernel's name, those of the recipe's `kernel`, or the only ones where it names none."""
    if 'kernel' in r:
        texts, picks = [t for t in texts if f'\ndef {r["kernel"]}(' in t], [p for p in picks if p[0] == r['kernel']]
    if len(texts) != 1:
        raise ValueError(f'{len(texts)} generated kernels, expected one')
    if len(picks) != 1:
        raise ValueError(f'{len(picks)} launches, expected one')
    return texts[0], {k: picks[0][1][k] for k in r['choice']}


def generate(out: Path, recipe: Path) -> int:
    """Generates the source again into `out`; 0 when it is the committed one."""
    r = json.loads(recipe.read_text())
    op_file = (recipe.parent.parent.parent / r['given']['op_file']).read_bytes()
    import importlib.util
    if 'image_path' in r['given']:
        image = Path(importlib.util.find_spec('vllm').origin).parent.parent / r['given']['image_path']
        if image.read_bytes() != op_file:
            raise ValueError(f'the image\'s {r["given"]["image_path"]} is not the vendored file')
    cache = out / 'cache'
    shutil.rmtree(cache, ignore_errors=True)
    cache.mkdir(parents=True)
    text, pick = generated(r, op_file.decode(), cache)
    (out / f'{r["module"]}.py').write_text(text)
    got = sha(text.encode())
    print(f'given {given_digest(r["given"], op_file)}\nsource {got}\ntuner pick {json.dumps(pick)}')
    if got != r['source_sha256']:
        print(f'REFUSED  the generated source is not the recipe\'s {r["source_sha256"]}')
        return 1
    print('OK       the generated source is the committed one')
    return 0


def main(argv: list) -> int:
    """See the module's text."""
    if argv[:1] == ['--check'] and len(argv) > 1:
        bad = [f'{Path(p).name}: {f}' for p in argv[1:] for f in faults(Path(p))]
        print('\n'.join(f'REFUSED  {b}' for b in bad) or f'OK       {len(argv) - 1} recipes')
        return 1 if bad else 0
    if len(argv) == 2 and not argv[0].startswith('-'):
        return generate(Path(argv[0]), Path(argv[1]))
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
