#!/usr/bin/env python3
"""Write the CUDA text of vLLM's TileLang hyper-connection kernels, on a host without a card and without a CUDA compiler.

    PYTHON -I tilelang_worker.py REQUEST.json

Runs inside the TileLang build interpreter: a fresh CPython 3.12 venv with the wheels that the set's tilelang.requirements.txt pins. No gate runs it: it is
run by hand when a text is to be made or held again, and the texts of vLLM v0.34.0 are in the set's src/inst.
TileLang turns a Python function into one CUDA C++ text and hands that to nvcc. The text is what this worker keeps: an nvcc entry builds it.

vLLM's file (`vllm/model_executor/kernels/mhc/tilelang_kernels.py`) is imported verbatim, with the four vLLM modules that it reads, from the folder
REQUEST["vllm"]; a file that is not v0.34.0's, by its SHA-256, is refused. Replaced, in the loaded modules only: vLLM's platform (a CUDA card of sm_90), torch's answers on the card (sm_90, `sm_count`), the CUDA
folder, which nothing here reads, and TileLang's last step: `lower` runs without the device compile and the text is taken from its result.

REQUEST: {"vllm": dir, "out": dir, "sm_count": n, "hidden_size", "hc_mult", "eps": {...}, "rows": [step sizes]}. For each step size it asks vLLM's own classes for the
kernels of the mix out of one layer and into the next, and writes each text once as OUT/<name>_<first 12 of its SHA-256>.cu. `hc_prenorm` is the
projection that vLLM runs where DeepGEMM is not there, one split; `mhc_pre` of one split is the kernel behind it.
Prints {"rows": {size: [name ...]}, "texts": {name: sha256}}.
"""
import hashlib
import json
import sys
import types
from pathlib import Path


# vLLM v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca: what is imported from the request's folder.
VLLM = {
    'vllm/model_executor/kernels/mhc/tilelang_kernels.py': '1cf58ea6d51dd56f886b0a9571dc0ad9d75a0a908fd68b1c2d6d28234bd13d55',
    'vllm/model_executor/warmup/jit_warmup.py': '32de784ebe335149129563dbccc54cbdadf4641925659e0f01a07ff218169d19',
    'vllm/model_executor/warmup/jit_warmup_tilelang_helper.py': '6a473790e0f80c1e209fc52fb90aa8549490d7018f2bb442915156bcb0afe4a3',
    'vllm/tilelang_utils/__init__.py': '69ca819bbf68aa4e0ffdf6aff2995a3b8cd91c10a92922c051a165c9c625e726',
    'vllm/utils/math_utils.py': '33a8fa109989654855abdc32c48e499349caf8339a5642f06b4d625572e472b1',
}


def others(vllm: Path) -> list:
    """The files of `VLLM` that are not there with their bytes."""
    return [f for f, s in VLLM.items() if not (vllm / f).is_file() or hashlib.sha256((vllm / f).read_bytes()).hexdigest() != s]


class Taken(Exception):
    """The text is written; TileLang's own compile is not wanted."""


def main(argv: list) -> int:
    req = json.loads(Path(argv[0]).read_text())
    if other := others(Path(req['vllm'])):
        print(f'REFUSED  not the files of vLLM v0.34.0: {other}')
        return 1
    out = Path(req['out'])
    out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.cuda.is_available = lambda: True
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_capability = lambda _device=None: (9, 0)
    torch.cuda.get_device_properties = lambda _device=None: types.SimpleNamespace(multi_processor_count=req['sm_count'])
    from tilelang.contrib import nvcc
    nvcc.find_cuda_path = lambda: '/nonexistent'
    platforms = types.ModuleType('vllm.platforms')
    platforms.current_platform = types.SimpleNamespace(is_cuda=lambda: True, is_rocm=lambda: False, is_arch_support_pdl=lambda: True,
                                                       has_device_capability=lambda capability: capability <= 90)
    imports = types.ModuleType('vllm.utils.import_utils')
    imports.has_tilelang = lambda: True
    sys.path.insert(0, req['vllm'])
    sys.modules.update({'vllm.platforms': platforms, 'vllm.utils.import_utils': imports})
    import tilelang
    import vllm.model_executor.kernels.mhc.tilelang_kernels as mhc

    lower, texts, asked = tilelang.lower, {}, []

    def text_only(*args, **kwargs):
        if str(kwargs['target'].attrs['arch']) != 'sm_90a':
            raise ValueError(f'the target is {kwargs["target"]}, not sm_90a')
        source = lower(*args, **(kwargs | {'enable_host_codegen': False, 'enable_device_compile': False})).kernel_source
        name = f'{asked[-1]}_{hashlib.sha256(source.encode()).hexdigest()[:12]}'
        (out / f'{name}.cu').write_text(source)
        texts[name] = hashlib.sha256(source.encode()).hexdigest()
        raise Taken(name)

    tilelang.lower = text_only
    done = {}

    def take(what: str, kernel, key) -> str:
        if (what, key) not in done:
            asked.append(what)
            try:
                kernel.compile(key)
            except Taken as t:
                done[what, key] = str(t)
            else:
                raise ValueError(f'{what}: TileLang wrote no text')
        return done[what, key]

    hidden, hc, eps = req['hidden_size'], req['hc_mult'], req['eps']
    rows = {}
    for n in req['rows']:
        names = []
        config = mhc.mhc_fused_post_pre_split_config(n, hidden, hc)
        if config is not None:
            names.append(take('mhc_fused', mhc._MHC_FUSED_TILELANG_KERNEL,
                              mhc.MhcFusedTileLangKernel.CompileKey(hidden_size=hidden, hc_mult=hc, n_splits=config[1], tile_n=config[0], n_thr=config[2])))
            splits = config[1]
        else:
            names.append(take('mhc_post', mhc._MHC_POST_TILELANG_KERNEL, mhc.MhcPostTileLangKernel.CompileKey(hidden_size=hidden, hc_mult=hc)))
            splits = mhc.compute_num_split(64, hc * hidden, mhc.cdiv(n, 64))
        prenorm = mhc._HC_PRENORM_GEMM_TILELANG_KERNEL
        names.append(take('hc_prenorm', prenorm, prenorm.dispatch(num_tokens=n, hc_hidden_size=hc * hidden, hidden_size=hidden, hc_mult=hc, n_out=hc * (hc + 2))))
        for first, split in ((False, splits), (False, 1), (True, mhc.compute_num_split(64, hidden, mhc.cdiv(n, 64)))):
            key = mhc.MhcPreBigFuseTileLangKernel.CompileKey(hidden_size=hidden, hc_mult=hc, n_splits=split, use_norm_weight=True, is_broadcast=first,
                                                             rms_eps=eps['rms'], hc_pre_eps=eps['hc'], hc_sinkhorn_eps=eps['hc'], hc_post_mult_value=2.0,
                                                             sinkhorn_repeat=req['sinkhorn'], norm_eps=eps['rms'])
            names.append(take('mhc_pre_first' if first else 'mhc_pre', mhc._MHC_PRE_BIG_FUSE_TILELANG_KERNEL, key))
        names.append(take('hc_head', mhc._HC_HEAD_FUSED_TILELANG_KERNEL,
                          mhc.HcHeadFusedTileLangKernel.CompileKey(hidden_size=hidden, hc_mult=hc, rms_eps=eps['rms'], hc_eps=eps['hc'])))
        rows[n] = names
    print(json.dumps({'rows': rows, 'texts': texts}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
