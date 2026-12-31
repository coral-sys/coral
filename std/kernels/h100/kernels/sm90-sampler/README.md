# The device sampler for H100 (sm_90), built alone

One own kernel, the full-precision sampler `sample_bf16`.

## sample_bf16

The sampling op (`coral_spec` `ops::sample`) over bf16 logits rows in f32, one 1024-thread block per row: greedy first
maximum, else min-p, top-k and top-p cuts and the exponential race over Philox4x32-10 draws; -1 for no candidate, -2
for a non-finite logit. One vendor-neutral source for both targets: `std/kernels/mi210/kernels/gfx90a/src/sample.cuh`
under its CUDA front end `sample.cu` beside it (32-lane warp shuffles; every reduction is an integer sum or a total
order, so the warp width changes no token). The MI210 build is `sample.hip` from the same header.

- `specs/sample_bf16.json`: nvcc 13.1 (`toolchains.json`), `-x cu -cubin -arch=sm_90 -O3`, the header listed under
  `headers`.
- `specs/sample_bf16_mut_log_not_log1p.json`: a planted control, the same source under `SAMPLE_MUT_LOG_NOT_LOG1P`; no contract calls it and no server opens it.
- `manifests/sample_bf16*.manifest`: written by `tools/kbuild/cuda_rebuild.py --write` in the pinned image; a second
  build in compare mode matched every digest. One object per build (the defines differ).
- Contract: `sampler` in `std/kernels/h100-rows/src/contracts/rows/sample.rs`, at the vocabularies of Llama 3.1 8B, DeepSeek-V2-Lite,
  Qwen3.6 and DeepSeek-V4-Flash. Every served H100 target opens `sample_bf16`.
- `sample.family`: what each parameter means; `tools/contract-scaffold` reads the pointers' formats there.
