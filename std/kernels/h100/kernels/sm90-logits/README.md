# Logits permute for H100 (sm_90a)

After a vocabulary-parallel head of W ranks, each rank holds its share of every logits row. NCCL's all-gather writes the
shares rank-major (`[W][rows][VH]`: rank 0's rows, then rank 1's); the pick reads whole rows (`[rows][W * VH]`). This
kernel makes that copy, as vLLM's `tensor_model_parallel_all_gather` does after `all_gather_into_tensor` (a movedim
and reshape, which PyTorch runs as its strided copy kernel, so there is no kernel to adopt). Every output value is one
input value, bit for bit.

- `src/logits_permute.cu`: `coral_logits_permute`, the CUDA build of the MI210 kernel
  (`std/kernels/mi210/kernels/gfx90a/src/logits_permute.hip`): the same body, only the runtime header differs. One
  256-thread block per (row, rank); 16-byte copies when `VH % 8 == 0` (every entry here).
- `specs/<entry>.json`: one entry per vocabulary share, all the same source: `logits_permute_bf16_w2_vh124160`
  (Qwen3.6-35B-A3B, vocabulary 248320), `_vh64128` (Llama 3.1 8B, 128256), `_vh131104` (Gemma 3 27B, 262208), and over four ranks
  `logits_permute_bf16_w4_vh32320` (DeepSeek-V4-Flash, 129280).
  nvcc 13.1, `-arch=sm_90a -O3` (target `cuda:90a`).
- `manifests/<entry>.manifest`: written by `tools/kbuild/cuda_rebuild.py --write` in the pinned image
  (`toolchains.json`); a second build in compare mode matched. The four entries are one cubin (`code-sha256
  3355ead1...`): the share and the number of ranks are launch words, bound per entry. The fourth's manifest is a copy of the third's under its
  own name. The litmus has not run its shape; DeepSeek-V4-Flash's server on four H100s launches it.
- `logits.family`: what each parameter means (`in` read, `out` written, `vh` and `world` bound to the entry's share
  and ranks), for two ranks the same lines as the gfx90a `logits.family`. `contract-scaffold sync` reads it.
- The contract is in `h100-rows`, `collective.rs`: the gather and this copy as one. No row of it has Gemma's share.
- `litmus/logits_permute_litmus.cu`: the hardware check of one cubin at one share on one H100 (CUDA driver API,
  loaded from the pinned bytes): the oracle under two poisons, input unchanged, guard values past both extents and a
  graph replay equal to the eager launch, at 1 to 1024 rows. Controls, each caught: an oracle reading the shares at
  the wrong shard stride (the gather read as if row-major; at more than one row), a rank-swapped oracle, a launch of
  rank 0's blocks only, a share word 8 short, and a changed guard value. `litmus/h100-2026-12-16.log`: all three
  shares on one H100 80GB, every arm passed and every control caught.

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-logits
nvcc -O2 -o lit std/kernels/h100/kernels/sm90-logits/litmus/logits_permute_litmus.cu -lcuda && ./lit OUT/<entry>.cubin <VH>
```
