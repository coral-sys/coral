# vLLM 0.34 position kernels for H100 (sm_90)

The sm_90 code objects of vLLM 0.34.0's Triton kernel that prepares Qwen3.6's attention inputs, adopted verbatim.
On CUDA, vLLM's Qwen3.5/3.6 model (`vllm/models/qwen3_5/nvidia/model.py`, through
`Qwen3NextAttention._project_qkv_gate` in `vllm/model_executor/models/qwen3_next.py`) runs this one kernel for every
full-attention layer: it splits the fused projection row into query, gate and key heads, applies the per-head
Gemma-style RMS norm (weight `1 + w`) to queries and keys, rotates the first `rotary_dim` values of each head
(NeoX rotate-half, cosines and sines read from the cos/sin cache at row `positions[t]`) and copies the gate.
vLLM's `enable_qk_norm_rope_fusion` pass and its CUDA `fused_qknorm_rope_kernel.cu` are off at every optimization
level on CUDA and are not what vLLM runs here.

- `src/vllm034_tree/`: the verbatim `vllm/model_executor/layers/fused_qk_norm_rope.py` (provenance in
  `UPSTREAM.toml`) and this project's import shims, so the Triton AOT build imports the module without torch.
- `specs/<entry>.json`: the build recipe of each entry (vLLM's launch constants and the integer specializations its
  Triton JIT applies at Qwen3.6's strides).
- `manifests/<entry>.manifest`: written by `tools/kbuild/cuda_rebuild.py --write` (code-sha256 of the cubin, block,
  shared memory, arguments, constants, provenance, `abi` lines read from the object).
- `toolchains.json`: Triton 3.8.0 from PyPI.

Entries (2):

- `qknr_rope_gate_bf16_qh16_kvh2_d256_r64`: Qwen3.6-35B-A3B on one GPU, 16 query and 2 KV heads of 256, projection
  row 9216.
- `qknr_rope_gate_bf16_qh8_kvh1_d256_r64`: two GPUs, one rank: 8 query and 1 KV head, projection row 4608.

Launch: grid `(rows, q_heads + kv_heads, 1)`, 128 threads. Every pointer is 16-byte aligned; every stride argument is
a multiple of 16 except `positions_stride_t`, which is built in as 1. The kernel reads cos/sin row `positions[t]`
unchecked, so every position, padded rows included, must be below the cache's rows. Padded rows past the step's real tokens are computed like real rows and written inside the
outputs' `rows` extent; they never fault.

Both entries have one contract, `norm_rotary` in `h100-rows`, `norm_rotary.rs`.
