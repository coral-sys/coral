# vLLM 0.34 attention output gate for H100 (sm_90)

The sm_90 code objects of vLLM 0.34.0's Triton kernel that applies Qwen3.6's attention output gate, adopted verbatim.
On CUDA, vLLM's Qwen3.5/3.6 model (`vllm/models/qwen3_5/nvidia/model.py`) runs eagerly with CUDA graphs, not under
torch.compile. Its decoder layer sets `use_fused_output_gate`, so after each full-attention layer's attention,
`Qwen3NextAttention.forward` (`vllm/model_executor/models/qwen3_next.py`) calls `fused_sigmoid_gate_mul(attn_output,
gate)`: one launch of `_fused_sigmoid_gate_mul_kernel`, `out = x * sigmoid(gate)` in f32, stored bf16, into a fresh
output that `o_proj` reads. With a BF16 `o_proj` the FP8 branch is off (`QUANT_FP8` false).

- `src/vllm034_tree/`: the verbatim `vllm/kernels/triton/fused_sigmoid_gate_mul.py` (provenance in `UPSTREAM.toml`) and
  this project's import shims, so the Triton AOT build imports the module without torch.
- `specs/<entry>.json`: the build recipe of each entry (vLLM's launch rule: `hidden <= 4096` gives `BLOCK` 1024 and 4
  warps).
- `manifests/<entry>.manifest`: written by `tools/kbuild/cuda_rebuild.py --write`.
- `sass/<entry>.sass`: the SASS listings (written by `coral-sass-listing`, as `sm90-fa3/README.md` describes).
- `toolchains.json`: Triton 3.8.0 from PyPI.

Entries (2):

- `sigmoid_gate_mul_bf16_h4096`: Qwen3.6-35B-A3B on one GPU, 16 query heads of 256.
- `sigmoid_gate_mul_bf16_h2048`: two GPUs, one rank: 8 query heads of 256.

Launch: grid `(rows, hidden / 1024, 1)`, 128 threads; `x`, `gate` and `out` are `[rows][hidden]` bf16 at the row strides
passed (each a multiple of 16), `scale_ptr` unread (vLLM passes `x`). The kernel takes no row count: every launched row is
computed, and reads and writes only its own row.
