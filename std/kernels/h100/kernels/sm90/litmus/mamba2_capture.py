"""Records the Triton specializations vLLM's own JIT builds for the Mamba-2 kernels, as vLLM launches them.

Runs inside the vLLM 0.33.0 image on one GPU: serves a Mamba-2 checkpoint with vLLM in-process (greedy, a few
prompts, CUDA graphs on), then reads every compiled variant out of the JIT caches of the vendored modules' kernels
(mamba_ssm, causal_conv1d, layernorm_gated, ssd_*). For each it prints one JSON line with the kernel name, the
signature with its specializations, the constants, warps, stages, shared memory and the cubin's SHA-256, and, for
each autotuned kernel, the config vLLM's autotuner picked per key (it benchmarks every candidate at the first launch,
so the JIT caches also hold the candidates it rejected). The specs in ../specs/mamba2_*.json state these values:
the reference JIT's specializations.

With `--custom-ops +mixer2_gated_rms_norm` vLLM runs the gated norm's eager path (`rms_norm_gated`, the Triton
`_layer_norm_fwd_1pass_kernel`) instead of its default (`forward_native`, compiled by Inductor). With `--bench` it also
times a decode-heavy batch (64 prompts of 128 tokens, 256 new tokens each, after one warm-up) and prints a BENCH line,
so the two paths can be compared end to end.

Usage: python3 mamba2_capture.py <checkpoint dir> [--max-tokens N] [--custom-ops OPS] [--bench]
"""
import hashlib
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import triton  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402


def jit_functions(mod):
    seen = {}
    for name in dir(mod):
        obj = getattr(mod, name)
        fn = obj
        while fn is not None and not isinstance(fn, triton.runtime.jit.JITFunction):
            fn = getattr(fn, "fn", None)
        if fn is not None:
            seen[id(fn)] = (name, fn)
    return list(seen.values())


def variants(fn):
    for dev, cache in getattr(fn, "device_caches", {}).items():
        kernels = cache[0] if isinstance(cache, tuple) else cache
        for key, k in kernels.items():
            yield dev, key, k


def describe(name, k):
    md = k.metadata
    src = getattr(k, "src", None)
    out = {
        "kernel": name,
        "name": getattr(md, "name", None),
        "num_warps": getattr(md, "num_warps", None),
        "num_stages": getattr(md, "num_stages", None),
        "shared": getattr(md, "shared", None),
        "cubin_sha256": hashlib.sha256(k.asm["cubin"]).hexdigest() if "cubin" in k.asm else None,
    }
    if src is not None:
        out["signature"] = {str(a): str(t) for a, t in getattr(src, "signature", {}).items()}
        out["constexprs"] = {str(a): repr(v) for a, v in getattr(src, "constexprs", getattr(src, "constants", {})).items()}
        out["attrs"] = repr(getattr(src, "attrs", None))
    return out


def main():
    path = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 16
    ops = sys.argv[sys.argv.index("--custom-ops") + 1].split(",") if "--custom-ops" in sys.argv else []
    llm = LLM(model=path, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.3, max_num_seqs=64,
              runner="generate", hf_overrides={"architectures": ["Mamba2ForCausalLM"]}, enable_prefix_caching=False,
              compilation_config={"custom_ops": ops} if ops else None)
    words = "the state space model reads one token at a time and keeps a fixed size state per request".split()
    # Prompt lengths around and on multiples of 16, so every length-dependent specialization vLLM's JIT makes shows.
    prompts = [" ".join(words[i % len(words)] for i in range(n)) for n in (1, 5, 15, 16, 17, 31, 32, 64, 100, 255, 256, 300)]
    outs = llm.generate(prompts, SamplingParams(max_tokens=n, temperature=0.0))
    for o in outs:
        print("GEN", json.dumps({"prompt": o.prompt, "tokens": list(o.outputs[0].token_ids)}))
    if "--bench" in sys.argv:
        import time
        batch = [" ".join(words[(i + j) % len(words)] for i in range(128)) for j in range(64)]
        sp = SamplingParams(max_tokens=256, temperature=0.0, ignore_eos=True)
        llm.generate(batch, sp)
        t0 = time.perf_counter()
        res = llm.generate(batch, sp)
        dt = time.perf_counter() - t0
        toks = sum(len(r.outputs[0].token_ids) for r in res)
        print("BENCH", json.dumps({"custom_ops": ops, "requests": 64, "new_tokens": toks, "seconds": round(dt, 3),
                                   "tokens_per_s": round(toks / dt, 1)}), flush=True)
    from vllm.model_executor.layers.mamba.ops import (causal_conv1d, layernorm_gated, mamba_ssm, ssd_bmm,
                                                       ssd_chunk_scan, ssd_chunk_state, ssd_combined,
                                                       ssd_state_passing)
    for mod in (mamba_ssm, causal_conv1d, layernorm_gated, ssd_bmm, ssd_chunk_scan, ssd_chunk_state, ssd_combined,
                ssd_state_passing):
        for name, fn in jit_functions(mod):
            for _dev, _key, k in variants(fn):
                print("JIT", json.dumps({"module": mod.__name__.rsplit(".", 1)[-1], **describe(name, k)}), flush=True)
        for name in dir(mod):
            obj = getattr(mod, name)
            if isinstance(obj, triton.runtime.autotuner.Autotuner):
                for key, cfg in obj.cache.items():
                    print("TUNED", json.dumps({"module": mod.__name__.rsplit(".", 1)[-1], "kernel": name, "key": repr(key),
                                               "kwargs": {k: repr(v) for k, v in cfg.kwargs.items()},
                                               "num_warps": cfg.num_warps, "num_stages": cfg.num_stages}), flush=True)


if __name__ == "__main__":
    main()
