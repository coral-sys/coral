# vLLM 0.34's SiLU with the rounding to FP8, for H100 (sm_90)

Two entries, the two kernels of vLLM v0.34.0's `fused_silu_mul_block_quant.cu`, unedited: `vllm034_silu_mul_fp8_bf16_g128` (`silu_and_mul_per_block_quant_vec_kernel`) for many
rows, and `vllm034_silu_mul_fp8_bf16_g128_few` (`silu_and_mul_per_block_quant_kernel`) for few. They calculate the same. Between the two products of a mixture of experts on FP8 weights it takes the place of
two launches, `silu(gate) * up` and the rounding of what that gives. For each 128 numbers of a row, in f32: `r = gate * sigmoid(gate) * up`, one scale `s = max(max |r| / 448, 1 / (448 * 512))`
(`min_scaling_factor`, `utils.cuh`: a group's largest number counts as `1/512` at least, where vLLM's rounding of a row is given `1e-10`; form 2 of `coral/quant-fp8-e4m3`), and
`q = e4m3(clamp(r / s, -448, 448))`. The two launches round `r` to 16 bits in between, these do not, so their codes may differ in the last place.

- Input: rows of `gate | up`, bf16, `2 * hidden_size` wide, at 16 bytes. Output: `hidden_size` codes a row, at 8 bytes, and `hidden_size / 128` scales in f32, row by row.
- Launch, many: grid `(ceil(rows * groups * 16 / 256), 1, 1)`, 256 threads. Few: grid `(rows, groups, 1)`, 128 threads, a block a group; it reads `groups` from its grid. Neither asks for shared memory.
  `scale_ub` is null. No row reads another.
- vLLM takes the first from 3,072 groups a launch on, and the second below that. A step of Qwen3.6 has four groups for each of nine choices a row, so the first from 86 rows on.
- `src/`: vLLM's file and what it includes (`UPSTREAM.toml`), a set of its own, since a file more in `../sm90-vllm034-moe` would give each build there another digest.
- `specs/`, `manifests/`: the recipes, and what `tools/kbuild/cuda_rebuild.py --write` wrote.
