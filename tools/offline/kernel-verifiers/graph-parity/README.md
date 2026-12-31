# graph-parity

Per-kernel parity of Coral's pinned GPU code objects against the reference engine's own launch, on the GPU.

`fa3_graph_parity.py` checks FlashAttention-3 (`std/kernels/h100/kernels/sm90-fa3`). It captures vLLM's FA3 call into
a CUDA graph, clones the graph, and replaces each kernel node's function with Coral's function from the pinned cubin.
The node's parameter blobs, grid, block and shared memory stay as vLLM set them. Both graphs then replay. Swapping
only the code means any difference in output or time comes from the code object, not from how Coral packs
arguments; Coral's argument packing is checked by the clean SIMT reader and lowering tests instead.

It reports, per case:
- whether the outputs are bit-equal, and the max difference of each against an fp32 reference;
- whether a second replay of Coral's graph gives the same bytes (CUDA graph capture and replay);
- the graph replay time of each, as a median over 200 replays, and their ratio.

Inputs: the cubins built by `tools/kbuild/cuda_rebuild.py` (digests equal to the manifests), the manifests, and a
Python environment with vLLM (it imports `vllm.vllm_flash_attn`). Run it on one GPU with a whole-run timeout; the
script's docstring lists the flags and cases.

Results on H100 (vLLM 0.34.0, Qwen3.6 shapes): all 12 cases are bit-equal to vLLM's launch, and their times are 0.99
to 1.02x vLLM's. Capping the split count at 32 costs 0 to 0.9% against FA3's own choice of 64 or 128 splits, so the
clean bind passes `num_splits = 32`.
