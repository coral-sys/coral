# GPU kernel plugins

One data directory per device (`h100/`, `mi210/`, and `cpu-ref/` for the CPU reference device): the adopted kernels,
their build specs and manifests. `mi210/` is also a crate, `coral-kernel-mi210` (`mi210/src/`): the MI210 kernel
catalog, one file a contract (`src/contracts/`). `h100/` is one too, `coral-kernel-h100`, for the kernels there that have a
contract; its builds (`h100-builds/`) and its contracts (each other `h100-<name>/` with a `src/contracts`) are crates of their own, so that they build side by side. Two crates serve every device crate:

- `contract-forms/` (`coral-kernel-contract-forms`): the attributes a kernel contract is written with.
- `contract-parts/` (`coral-kernel-contract-parts`): what kernels compute, written once for every device.

Adopted kernel sources are byte-for-byte copies and are never edited. The table names some of the sets; most folders under
`h100/kernels/` have a README that says what they hold.

| Path | What it is |
| --- | --- |
| `mi210/kernels/gfx90a/` | the gfx90a kernels: sources, build specs, build manifests, toolchains |
| `h100/kernels/sm90-qwen/` | the same Qwen3.6 kernels built for sm_90 |
| `h100/kernels/sm90/` | the sm_90 fused-MoE kernels (DeepSeek-V2-Lite expert-parallel BF16, block-FP8) |
| `h100/kernels/sm90-qwen-fp8/` | the FP8 Qwen3.6 sm_90 kernels |
| `h100/kernels/sm90-hadamard/` | vLLM's hadacore Walsh-Hadamard kernel for the Hadamard rotation rule's rotated sites, adopted directly from vLLM |
| `h100/kernels/sm90-vllm-gate/` | vLLM 0.34's fused sigmoid-gate multiply (Triton) for Qwen3.6's attention output gate, adopted directly from vLLM |
| `h100/kernels/sm90-vllm-pos/` | vLLM 0.34's fused QK norm, partial RoPE and gate split (Triton) for Qwen3.6's full-attention layers, adopted directly from vLLM |
| `h100/kernels/sm90-vllm-spec/` | vLLM 0.34's MTP drafter kernels (Triton): the draft inputs, the drafter lane's KV slots and the greedy pick, adopted directly from vLLM |
| `h100/kernels/sm90-sampler/` | the device sampler `sample_bf16` (the sampling op) and the MoE router's top-k ranked by logit, built alone |
| `h100/kernels/sm90-logits/` | the logits permute after the two-rank vocabulary all-gather (sm_90a), the CUDA build of the gfx90a `coral_logits_permute`, at Qwen3.6's, Llama 3.1 8B's and Gemma 3 27B's shares |
| `h100/kernels/sm90-fa3/` | vLLM's FlashAttention-3 varlen forward (sm_90a) for DeepSeek-V2-Lite's MLA prefill, with the CUTLASS headers it includes |

An H100 set whose vendored header equals another set's at the same upstream version holds a link to that file, so each
header has one copy and every build path and tree digest stays its own set's. Headers that two or more sets read stand in
`h100/vendor/`, by project and version: PyTorch 2.14.0, vLLM 0.34.0, FlashInfer 0.7.3, what CUTLASS 4.2.1 and FlashAttention-3's
CUTLASS have alike, and the HIP shim of our own kernels. A header that only one set reads stays with that set.

A build manifest (`kernels/*/manifests/<entry>.manifest`) records the `code-sha256` of the object its build produced.
That line is the only record of the digest: `tools/offline/kernel-verifiers/schema/kv_schema.py` pins each kernel whose
symbol names a manifest entry to it.

Paths inside the copies still name their old places, since the files are verbatim:

- The READMEs under `*/kernels/` name the paths and tools of the tree they were copied from.

## What a launch may write over

A contract gives each thing that a kernel is handed a buffer of its own. A plan is refused if two of them share a byte (`roles_apart`, `plan/devices/src/declared/fits.rs`), by the lengths that the contract states;
those are held against the contract's own reads and writes (`keeps_lengths`, `lengths.rs` beside it). Two buffers that are only read may stand as columns of the same rows. So whoever writes a contract has one thing to
decide: **a kernel that works in place gets one buffer, named for each argument or read and written through one.** Name it so only where the vendor's text or the source bears it. Nothing checks that; it is trusted with the
contract (trust assumption `kernel-declarations`). A field of a struct is an argument like any other.

The served contracts that hand a written buffer to two arguments, and why they may:

| Contract | Arguments | Why |
| --- | --- | --- |
| `gated_delta_step`, `gated_delta_step_in_place` (H100) | `h0`, `ht` | vLLM's own form: its packed step loads through the one and stores through the other, a request's row alone (`h100/kernels/sm90-qwen/gdn_v034.family`) |
| `gated_delta_prompt`, `gated_delta_drafts_and_runs` (H100) | `g_init_state`, `g_state`, fields of structs | FlashInfer loads a request's state before it stores one: "so read and write rows may alias" (`delta_rule_sm90.py`) |
| `fp8_head`, `fp8_matmul1`, `fp8_matmul2`, `fp8_matmul3` (H100) | `gmem_d`, `tensor_map_d` | the output as a pointer and as a tensor map; the kernel stores a block through one of them (`fp8_gemm_impl.cuh`) |
| `kv_write` (both cards), `kv_write_slid` (MI210) | the keys' and the values' cache | two columns of a page, which must not meet; the H100's source marks the pointers `__restrict__` (`cache_kernels.cu`). The two outputs are held apart by `views_apart` (`plan/units/src/value_cells.rs`) |

Rows of one store that several requests read and write are held apart by the contract's facts (`written_rows`, `rows_started_from` and `rows_of_drafts`, `contract-parts/src/recurrent.rs`), which each step's tables have to meet. NCCL and RCCL
reduce in place where both pointers are equal; NVIDIA's pages say nothing of buffers that overlap in part, and no contract asks for it.
