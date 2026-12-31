"""Records the Triton build of vLLM's gated RMS norm (`rms_norm_gated`, `_layer_norm_fwd_1pass_kernel`) at
mamba2-130m's decode shapes, as vLLM's Mixer2RMSNormGated.forward_cuda calls it: x the SSD output [M, 1536]
(contiguous), z the gate (a slice of the input projection row, row stride 3352), weight [1536], eps 1e-5,
norm_before_gate False, one group (n_groups 1).

Inside a served model vLLM traces this call into its compiled graph, so the module's own JIT cache never sees it
(mamba2_capture.py --custom-ops +mixer2_gated_rms_norm records no variant); this script calls the same function
eagerly, which is the source a pinned entry adopts. Prints one JIT line per compiled variant, as mamba2_capture.py.

Usage: python3 mamba2_norm_capture.py
"""
import json

import torch
from vllm.model_executor.layers.mamba.ops import layernorm_gated
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated

from mamba2_capture import describe, jit_functions, variants


def main():
    torch.manual_seed(0)
    for m in (1, 8, 64, 128):
        proj = torch.randn(m, 3352, dtype=torch.bfloat16, device="cuda")
        z = proj[:, :1536]
        x = torch.randn(m, 1536, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(1536, dtype=torch.bfloat16, device="cuda")
        rms_norm_gated(x, w, None, z=z, eps=1e-5, norm_before_gate=False)
    torch.cuda.synchronize()
    for name, fn in jit_functions(layernorm_gated):
        for _dev, _key, k in variants(fn):
            print("JIT", json.dumps({"module": "layernorm_gated", **describe(name, k)}), flush=True)


if __name__ == "__main__":
    main()
