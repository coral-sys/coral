#!/usr/bin/env python3
"""Compile Humming kernels as vLLM's calls make them, on a host without a card.

    PYTHON -I humming_worker.py REQUEST.json

Runs inside the Humming build interpreter (a fresh CPython 3.12 venv with the wheels that the set's toolchains.json pins under `humming`),
one process a request, with no GPU, no driver and no network.

Humming writes a kernel's source from a config, and its tuner picks the config from the layer, the number of rows and a few facts of the card.
This worker calls that verbatim code. Three things are replaced, in the loaded modules only, never in the source files:

- the card's facts (`humming.device`): answered from the request's `device` block, the H100 that the objects are for;
- `torch.cuda.current_device` and `torch.cuda.device`, and the CUDA folder, which is the pinned wheels' and never one of this host;
- the step after the compile that loads the object with the driver: the object's own constants are read from its bytes here.

REQUEST: {"out": dir, "device": {...}, "cuda": version, "layers": {name: {"shape_n", "shape_k"}}, "num_experts", "activation": {"clamp", "hidden_size"},
"form": "grouped_contiguous" (vLLM's choice for whole experts) or "indexed", "build": [[layer or "act", routed rows of a launch] ...] or "all", "jobs": n}. The
formats are those of vLLM v0.34.0 for FP4 experts on sm_90: `quant_key_to_input_schema(kFp8Dynamic128Sym)` and Humming's own `Mxfp4WeightSchema`; the
activation is its clamped SiLU of the gate, times the clamped up.

Prints one JSON object: {"plan": {layer: [[rows above, rows up to, name, processors, tuning] ...]}, "chosen": {"layer@rows": name}, "sms": {"layer@rows": processors},
"kernels": {name: {...}}}. Exits 1 when anything fails.
"""
import contextlib
import hashlib
import json
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from humming_form import ACT_READ, READ  # noqa: E402

FP8_GROUP = 128  # vLLM runs the checkpoint's FP8 inputs of the experts in groups of 128 on sm_90
# vLLM's `ClampedSiLU` as it writes it for Humming, C being the clamp (model_executor/layers/fused_moe/experts/fused_humming_moe.py).
CLAMPED_SILU = """[](float a, float b) {
    const float gate = fminf(a, (C));
    const float up = fmaxf(fminf(b, (C)), -(C));
    const float activated_gate = gate / (1.f + expf(-(1.0f) * gate));
    return activated_gate * (up + (0.0f));
}(a, b)"""


def constants(data: bytes, names: list) -> dict:
    """The u32 values of the object's `extern "C" __constant__` words: symbol by symbol from its own symbol table; a name it lacks is an error."""
    off, size, num = struct.unpack_from('<Q', data, 40)[0], *struct.unpack_from('<HH', data, 58)
    sections = [struct.unpack_from('<IIQQQQIIQQ', data, off + i * size) for i in range(num)]
    out = {}
    for s in sections:
        if s[1] != 2:
            continue
        strings = sections[s[6]]
        for at in range(s[4], s[4] + s[5], s[9]):
            name, _info, _other, home, value, _size = struct.unpack_from('<IBBHQQ', data, at)
            start = strings[4] + name
            text = data[start:data.index(b'\0', start)].decode()
            if text in names and home < num:
                out[text] = 0 if sections[home][1] == 8 else struct.unpack_from('<I', data, sections[home][4] + value)[0]
    missing = [n for n in names if n not in out]
    if missing:
        raise ValueError(f'the object has no constant {missing}')
    return out


def stand_in(req: dict):
    """Humming with the request's card, the pinned wheels' CUDA folder and no driver."""
    os.environ.update(HUMMING_DISABLE_PARALLEL_BUILD='1', HUMMING_COMPILER='nvrtc', HUMMING_CACHE_DIR=str(Path(req['out']) / 'cache'),
                      HUMMING_TMP_DIR=str(Path(req['out']) / 'tmp'))
    for name in ('HUMMING_DEBUG_KERNEL', 'HUMMING_TEST_TUNING_SOURCE', 'PYTEST_CURRENT_TEST', 'CUDA_HOME', 'CUDA_PATH', 'CXX'):
        os.environ.pop(name, None)
    import torch
    torch.version.cuda = req['cuda']
    torch.cuda.current_device = lambda: 0
    torch.cuda.device = lambda _device=None: contextlib.nullcontext()
    import humming.utils.cuda as cuda
    cuda.find_all_cuda_paths = cuda._find_nvidia_pypi_cuda_paths
    import humming.device as device
    facts = req['device']

    class Card:
        def __init__(self, index=0):
            self.index = max(index, 0)

        def __getattr__(self, name):
            return facts[name]

    device._get_device_info_extension = lambda: type('Facts', (), {'_DeviceInfo': Card})
    import humming
    return humming


def main(argv: list) -> int:
    req = json.loads(Path(argv[0]).read_text())
    Path(req['out']).mkdir(parents=True, exist_ok=False)
    stand_in(req)
    from humming import dtypes
    from humming.config import ActivationType, ProcessInputProblemConfig
    from humming.kernel.humming import HummingKernel
    from humming.kernel.process_input import ProcessInputKernel, ProcessInputScaleKernel
    from humming.schema import HummingInputSchema, Mxfp4WeightSchema
    from humming.transform import prepare_layer_config
    from humming.tune import get_heuristics_class, get_heuristics_config
    from humming.tune.process_input import get_process_input_tuning_intervals
    from humming.utils.cubin import get_cubin_kernel_names
    import torch

    for cls in (HummingKernel, ProcessInputKernel):
        cls.register_kernel = lambda self: None  # the driver's step; what it reads is read below
    form = req.get('form', 'grouped_contiguous')  # or `indexed`, vLLM's VLLM_HUMMING_MOE_GEMM_TYPE
    compute = {'use_batch_invariant': False, 'use_f16_accum': False, 'gemm_type': form}
    given = HummingInputSchema(a_dtype=dtypes.float8e4m3, input_scale_group_size=FP8_GROUP, input_scale_dtype=dtypes.float32,
                               input_quant_mode='dynamic_group')
    weights = Mxfp4WeightSchema().to_humming_schema(torch.bfloat16)
    specs, plan, layers = {}, {}, {}

    def label(kind: str, cls, config: dict) -> str:
        text = json.dumps({k: str(v) for k, v in config.items()}, sort_keys=True)
        name = f'{kind}_{hashlib.sha256(text.encode()).hexdigest()[:12]}'
        specs[name] = (cls, config)
        return name

    for name, shape in req['layers'].items():
        layer = prepare_layer_config(shape['shape_n'], shape['shape_k'], weights, given, num_experts=req['num_experts'], pad_n_to_multiple=256,
                                     pad_k_to_multiple=128, torch_dtype=torch.bfloat16, device=0)
        layers[name] = json.loads(layer.to_str())
        rows = get_heuristics_config(layer_config=layer, use_f16_accum=False, use_batch_invariant=False, gemm_type=form)
        plan[name] = []
        for low, high, tuning in rows:
            config = json.loads(layer.to_str()) | compute | tuning
            sms = config.pop('num_sms', 0)
            plan[name].append([low, high, label(name, HummingKernel, config), sms, dict(tuning)])
        if get_heuristics_class(0).should_use_pdl_for_input(layer, 1):
            raise ValueError('sm_90 rounds inputs without PDL in Humming 0.1.19; this tuner says otherwise')
    act = req['activation']
    problem = ProcessInputProblemConfig(input_dtype=dtypes.bfloat16, hidden_size=act['hidden_size'], quant_mode='dynamic_group',
                                        quant_dtype='float8e4m3', quant_group_size=FP8_GROUP, group_scale_dtype='float32',
                                        activation_type=ActivationType('binary_split'), activation_impl=CLAMPED_SILU.replace('C', f'{float(act["clamp"])}f'), hadamard_block_size=None,
                                        layout='normal', scatter_width=1, zero_invalid=False, use_m_major_input_scale=False)
    plan['act'] = []
    for low, high, tuning in get_process_input_tuning_intervals(problem, False):
        if tuning.two_stage or tuning.use_tile_partition and problem.quant_mode.dynamic_scale_mode == 'group_token':
            raise ValueError('an input step of two launches: this worker knows one')
        row = [low, high, label('act', ProcessInputKernel, problem.to_dict() | tuning.to_dict()), 0, dict(tuning.to_dict())]
        if plan['act'] and plan['act'][-1][1] == low and plan['act'][-1][2] == row[2]:
            plan['act'][-1][1] = high
        else:
            plan['act'].append(row)
    asked = {}
    for name, rows in [] if req['build'] == 'all' else req['build']:
        found = [r for r in plan[name] if r[0] < rows and (rows <= r[1] or r[1] <= 0)]
        if len(found) != 1:
            raise ValueError(f'{len(found)} kernels of {name} for {rows} rows')
        asked[f'{name}@{rows}'] = found[0]
    wanted = list(specs) if req['build'] == 'all' else [r[2] for r in asked.values()]

    def build(name: str) -> tuple:
        cls, config = specs[name]
        kernel = cls(**config)
        path = Path(kernel.kernel_filename)
        data = path.read_bytes()
        names = get_cubin_kernel_names(path)
        if len(names) != 1:
            raise ValueError(f'{name}: {len(names)} kernels in one object')
        said = constants(data, READ if cls is HummingKernel else ACT_READ)
        if cls is HummingKernel and said['SMEM_SIZE'] != kernel.estimated_smem_size:
            raise ValueError(f'{name}: {said["SMEM_SIZE"]} bytes of shared memory in the object, {kernel.estimated_smem_size} by the tuner')
        return name, {'object': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'symbol': names[0],
                      'source_sha256': hashlib.sha256(kernel.code.encode()).hexdigest(), 'expression': ' '.join(kernel.kernel_expr.split()),
                      'constants': said, 'command': json.loads((path.parent / 'cmdline.json').read_text())}

    with ThreadPoolExecutor(req['jobs']) as pool:
        kernels = dict(pool.map(build, dict.fromkeys(wanted)))
    print(json.dumps({'layers': layers, 'plan': plan, 'chosen': {at: r[2] for at, r in asked.items()}, 'sms': {at: r[3] for at, r in asked.items()}, 'kernels': kernels}, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
