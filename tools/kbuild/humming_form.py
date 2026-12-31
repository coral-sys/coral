"""The Humming entries of a CUDA kernels directory (`"compiler": "humming"`), for cuda_rebuild.py.

Humming writes a kernel's C++ text from a config that its tuner picks for a layer, a number of rows and the card, and compiles it with NVRTC. A
spec says which kernel it wants of a call: `"call"`, a name in the directory's `calls.json` (the layers, the activation, the form, the card's
facts), and `"kernel"`, `[layer, rows]`, or `["act", rows]` for the step between the two products. humming_worker.py makes them all in one run of
the interpreter that toolchains.json pins under `humming`. What a manifest says of the kernel comes from the object's own constants.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gfx90a_rebuild import sha  # noqa: E402

# The parameters of `humming(..)` (include/humming/kernel/humming.cuh), in order: name, the kind when it is given, its multiple, and the
# constant of the object that says it is given. One that is not given is null. `TMA` before a name's constant: a tensor map when that one is 1.
# `locks` is a pointer in every build. One whose blocks never share a tile (`USE_STREAM_K` 0, `LOCKS` 0 in its manifest) does not read it: Humming's launcher gives it null, and a
# contract may give it the words that the other builds take turns by.
PRODUCT = [('A', 'ptr', 16, None), ('B', 'ptr', 16, None), ('C', 'ptr', 16, None), ('AS', 'ptr', 16, 'HAS_INPUT_SCALE'), ('AS2', 'ptr', 16, 'HAS_INPUT_SCALE_2'),
           ('BS', 'ptr', 16, None), ('BZP', 'ptr', 16, 'HAS_ZERO_POINT'), ('Bias', 'ptr', 16, 'HAS_BIAS'), ('BS2', 'ptr', 16, 'HAS_TENSOR_WEIGHT_SCALE'),
           ('sorted_ids_ptr', 'ptr', 16, 'IS_INDEXED_GEMM'), ('expert_ids_ptr', 'ptr', 4, 'IS_INDEXED_GEMM'),
           ('num_tokens_padded_ptr', 'ptr', 4, 'IS_INDEXED_GEMM'), ('expert_layout_ptr', 'ptr', 8, 'IS_GROUPED_GEMM'),
           ('tensor_map_buffer', 'ptr', 64, 'USE_TMA_C'), ('locks', 'ptr', 4, None), ('shape_m', 'u32', 1, None), ('top_k', 'u32', 1, None),
           ('use_int64_expert_layout', 'bool', 1, None)]
TMA = {'A': 'USE_TMA_A', 'B': 'USE_TMA_B', 'C': 'USE_TMA_C', 'AS': 'USE_TMA_AS', 'AS2': 'USE_TMA_AS2', 'BS': 'USE_TMA_BS', 'BZP': 'USE_TMA_BZP', 'Bias': 'USE_TMA_BIAS',
       'BS2': 'USE_TMA_BS2'}
# The parameters of `process_input_kernel(..)` (include/humming/kernel/process_input.cuh) for one text a row, one scale a group: the others are null.
ACT = [('input', 'ptr', 16), ('output', 'ptr', 16), ('static_tensor_scales', 'null', 1), ('output_scales', 'ptr', 16), ('token_scales', 'null', 1),
       ('expert_tokens', 'null', 1), ('scatter_idx', 'null', 1), ('num_valid_tokens', 'null', 1), ('num_input_rows', 'u64', 1), ('num_output_rows', 'u64', 1),
       ('max_tokens_per_expert', 'u32', 1), ('group_scale_stride', 'u64', 1), ('use_int64_expert_tokens', 'bool', 1), ('use_int64_scatter_idx', 'bool', 1),
       ('use_int64_num_valid_tokens', 'bool', 1)]
# What a manifest says of an object's build, and what the worker reads for it.
PRODUCT_SAYS = ['BLOCK_SHAPE_M', 'BLOCK_SHAPE_N', 'BLOCK_SHAPE_K', 'PROBLEM_SHAPE_N', 'PROBLEM_SHAPE_K', 'NUM_EXPERTS', 'INPUT_SCALE_GROUP_SIZE',
                'WEIGHT_SCALE_GROUP_SIZE', 'NUM_STAGES', 'NUM_CTAS_PER_SM']
ACT_SAYS = ['HIDDEN_SIZE', 'QUANT_GROUP_SIZE', 'TOKENS_PER_BLOCK']
ACT_FIXED = {'LAYOUT': 0, 'OUTPUT_PACKING': 1, 'SEPARATE_OUTPUTS': 0, 'TWO_STAGE': 0, 'QUANTIZATION_PHASE': 0}
READ = sorted({*PRODUCT_SAYS, *(x[3] for x in PRODUCT if x[3]), *TMA.values(), 'SMEM_SIZE', 'NUM_THREADS', 'USE_STREAM_K', 'NUM_STREAM_K_LOCKS_PER_TILE', 'USE_PDL', 'IS_GROUPED_CONTIGUOUS_GEMM',
               'MULTI_CAST_SIZE_A', 'MULTI_CAST_SIZE_B', 'USE_FUSED_E8M0_SCALE', 'USE_PACKED_K_LAYOUT'})
ACT_READ = sorted({*ACT_SAYS, *ACT_FIXED, 'NUM_THREADS', 'USE_PDL', 'USE_TILE_PARTITION', 'COLUMNS_PER_TASK'})


def call_of(spec: dict, kernels: Path) -> dict:
    """The call that a spec names, from the directory's `calls.json`."""
    calls = json.loads((kernels / 'calls.json').read_text())
    if spec['call'] not in calls:
        raise ValueError(f'{spec["entry"]}: calls.json has no {spec["call"]!r}')
    return calls[spec['call']]


def sms_of(call: dict, sms: int) -> int:
    """The processors that a launch's blocks are for: the tuner's number, or all of the card's."""
    return sms or call['device']['sm_count']


def locks_of(said: dict, sms: int) -> int:
    """The words of the lock buffer that a launch needs (csrc/launcher/tensor.h, check_tensor_locks), for blocks that share no cluster."""
    blocks = sms * said['NUM_CTAS_PER_SM']
    return (blocks + blocks // 10) * said['NUM_STREAM_K_LOCKS_PER_TILE'] if said['USE_STREAM_K'] else 0


def lines_of(entry: str, call: dict, k: dict) -> tuple:
    """(param lines, const lines, shared bytes) of a kernel, by its object's constants `k['constants']`. Refused: a form that no entry has."""
    said = k['constants']
    if said['USE_PDL']:
        raise ValueError(f'{entry}: a launch that may overlap the one before it')
    if k['layer'] == 'act':
        other = {n: said[n] for n, v in ACT_FIXED.items() if said[n] != v}
        if other:
            raise ValueError(f'{entry}: an input step of another form: {other}')
        # A block takes whole texts, or a part of one (csrc/launcher/process_input.h, launch_process_input_main).
        parts = -(-said['HIDDEN_SIZE'] // said['COLUMNS_PER_TASK']) if said['USE_TILE_PARTITION'] else 1
        more = [f'const CLAMP {call["activation"]["clamp"]}', f'const BLOCKS_PER_ROW {parts}']
        return [f'param {n} {kind} {by}' for n, kind, by in ACT], sorted([f'const {n} {said[n]}' for n in ACT_SAYS] + more), 0
    if said['MULTI_CAST_SIZE_A'] * said['MULTI_CAST_SIZE_B'] != 1:
        raise ValueError(f'{entry}: blocks that share a cluster')
    if not (said['IS_INDEXED_GEMM'] or said['IS_GROUPED_CONTIGUOUS_GEMM']):
        raise ValueError(f'{entry}: a form that is neither indexed nor grouped in one piece')
    if not (said['USE_FUSED_E8M0_SCALE'] and said['USE_PACKED_K_LAYOUT']):
        raise ValueError(f'{entry}: another stored form of the weights than the loader writes')
    params = []
    for n, kind, by, given in PRODUCT:
        if given and not said[given]:
            params.append(f'param {n} null 1')
        elif n in TMA and said[TMA[n]]:
            params.append(f'param {n} tmap 16')
        else:
            params.append(f'param {n} {kind} {by}')
    sms = sms_of(call, k['sms'])
    consts = [f'const {n} {said[n]}' for n in PRODUCT_SAYS] + [f'const SMS {sms}', f'const LOCKS {locks_of(said, sms)}']
    return params, sorted(consts), said['SMEM_SIZE']


def provenance(spec: dict, kernels: Path, chains: dict) -> list:
    """An entry's provenance lines, all from the spec and the tree: the digest of the C++ text that was compiled, the compiler, the digest of every
    pinned wheel's SHA-256 (sorted), and the digest of the call with the kernel's place in it."""
    pin = chains['humming'][spec['humming']]
    wheels = sha(''.join(sorted(r['wheel_sha256'] + '\n' for r in pin['wheels'].values())).encode())
    call = sha(json.dumps([call_of(spec, kernels), spec['kernel']], sort_keys=True).encode())
    return [f'provenance source humming/{spec["kernel"][0]} {spec["source_sha256"]}', f'provenance compiler humming {spec["humming"]} nvrtc {pin["nvrtc"]} sm_90a',
            f'provenance humming-wheels {wheels}', f'provenance call {spec["call"]}/{spec["kernel"][0]}/{spec["kernel"][1]} {call}']


def build(spec: dict, kernels: Path, py: str, cache: dict) -> dict:
    """The facts of the kernel that `spec` names, with its bytes under `object`. The worker runs once a call, for every spec of the directory that names it."""
    key = ('humming', spec['call'])
    if key not in cache:
        call = call_of(spec, kernels)
        specs = [json.loads(p.read_text()) for p in sorted((kernels / 'specs').glob('*.json'))]
        wanted = sorted({tuple(s['kernel']) for s in [*specs, spec] if s.get('compiler') == 'humming' and s['call'] == spec['call']})
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'req.json').write_text(json.dumps({**call, 'out': f'{tmp}/out', 'build': wanted, 'jobs': min(4, os.cpu_count() or 1)}))
            env = {'HOME': tmp, 'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': ''}
            r = subprocess.run([py, '-I', str(Path(__file__).with_name('humming_worker.py')), f'{tmp}/req.json'], capture_output=True, text=True, env=env, cwd=tmp)
            if r.returncode != 0:
                raise ValueError(f'humming build failed: {r.stderr.strip().splitlines()[-1:] or r.returncode}')
            made = json.loads(r.stdout)
            for k in made['kernels'].values():
                k['object'] = Path(k['object']).read_bytes()
            cache[key] = {at: made['kernels'][name] | {'layer': at.split('@')[0], 'sms': made['sms'][at]} for at, name in made['chosen'].items()}
    k = cache[key][f'{spec["kernel"][0]}@{spec["kernel"][1]}']
    if k['source_sha256'] != spec['source_sha256']:
        raise ValueError(f'the text that Humming writes is {k["source_sha256"]}, not the spec\'s')
    return k


def derivable_problems(spec: dict, kernels: Path, chains: dict, text: str, shared: int) -> list:
    """What a committed manifest gets wrong of the lines that need no build: the header, the names of the parameters and of the constants, the
    shared memory that a launch needs, all of it, and the provenance."""
    entry, lines = spec['entry'], text.splitlines()
    problems = []

    def held(what: str, got: list, want: list) -> None:
        if got != want:
            problems.append(f'{entry}: {what} {got} are not the rendered {want}')

    act = spec['kernel'][0] == 'act'
    held('header', [x for x in lines[:4] if not x.startswith(('symbol ', 'code-sha256 '))], ['coral-code-object 1', f'entry {entry}', 'target cuda:sm_90a:32'])
    held('parameters', [x.split()[1] for x in lines if x.startswith('param ')], [x[0] for x in (ACT if act else PRODUCT)])
    held('constants', [x.split()[1] for x in lines if x.startswith('const ')], sorted([*ACT_SAYS, 'BLOCKS_PER_ROW', 'CLAMP'] if act else [*PRODUCT_SAYS, 'SMS', 'LOCKS']))
    held('shared memory', [x for x in lines if x.startswith('family shared-need ')], [f'family shared-need {shared}'] if shared else [])
    held('provenance', [x for x in lines if x.startswith('provenance ')], provenance(spec, kernels, chains))
    return problems
