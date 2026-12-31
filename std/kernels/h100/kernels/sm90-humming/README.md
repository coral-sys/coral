# The FP4 experts of DeepSeek-V4-Flash on the H100 (sm_90a), by Humming

An expert is `down(silu(min(gate x, 10)) * clamp(up x, -10, 10))`, its weights FP4 codes with a power-of-two scale for 32 of them, its inputs FP8 in groups of 128. This set has
the kernels that vLLM v0.34.0 runs for that on an H100, for 64 experts on a GPU.

| Entry | Kernel | Steps |
| --- | --- | --- |
| `v4_fp4_up_ix_m40_n128_k128_s4`, `v4_fp4_down_ix_..` | Humming's `humming<..>`: rows of FP8 times FP4 weights, gate and up together (4096 to 4096), and down (2048 to 4096) | 1 to 8 choices of a step |
| `.._m8_n256_k128_s4` | the same, tiles of 8 rows | 9 to 320 |
| `.._m24_n256_k128_s4` | the same, tiles of 24 rows, for a piece of a prompt of 512 rows | 705 to 1,088 |
| `.._m40_n256_k128_s4` | the same, tiles of 40 rows, for 1,024 rows | 1,489 to 2,112 |
| `.._m56_n128_k128_s4` | the same, tiles of 56 rows, whose blocks share no tile, for 2,048 rows | 2,913 to 3,072 |
| `.._m112_n128_k128_s4` | the same, tiles of 112 rows, whose blocks share no tile either, for 4,096 rows | 5,953 to 6,272 |
| `v4_silu_fp8_d2048_r4`, `_r8`, `_r528` | Humming's `process_input_kernel<..>`: the clamped SiLU of the gate, times the clamped up, rounded to FP8 | 4 to 7, 8 to 527, 528 and more choices |
| `vllm034_moe_mul_sum_bf16_k6_h4096` | vLLM's `moe_fused_mul_sum_kernel` (Triton): six results, each times its share, added | any |

The numbers are the tuner's, for this form, of the choices that fall on one GPU: 1.5 a row of a step where four GPUs share the experts. For the grouped form it picks other tiles at 705 choices and more.

The rounding of a step's rows and the order of its choices by expert are kernels of `sm90-fp8-linear` (`act8_rm_bf16_e4m3_g128_ue8m0`) and `sm90-vllm034-moe`
(`vllm034_moe_align_i32`, `vllm034_moe_sort_i32`).

## The form
`ix`: Humming's indexed form. A product reads its rows where they lie, through the list that vLLM's align and sort write, so nothing is moved between the launches. vLLM takes
the other form, grouped, on GPUs that hold whole experts, and this one when `VLLM_HUMMING_MOE_GEMM_TYPE=indexed` is set.

## The weights
Humming reads the codes in tiles of 64 by 64, a code's sign away from its size, and the scales turned round and counted from a least one. `coral_op_quant::humming::tiles` says where each bit
stands; `tiled_bytes` beside it makes both arrays from the checkpoint's bytes when a server loads them. No number of the checkpoint changes by it.

## The build
Humming writes a kernel's C++ text from a config, which its tuner picks for the layer, the number of rows and the GPU, and compiles it with NVRTC. `calls.json` states the layers
and the GPU's facts, a spec one kernel of that call. `tools/kbuild/humming_worker.py` runs Humming's own code on them, with no GPU and no driver. `toolchains.json` pins
every wheel; Humming's headers are in its wheel and nowhere here. By the same way the grouped form gave 75 objects with the bytes of those that a vLLM server had made on an H100.

    python3 -I coral/tools/kbuild/cutedsl_venv.py THIS_DIRECTORY 0.1.19 VENV --compiler humming
    python3 -I coral/tools/kbuild/cuda_rebuild.py OUT --kernels THIS_DIRECTORY --humming 0.1.19=VENV/bin/python --triton 3.8.0=VENV/bin/python

What a manifest says of a product's build comes from the object's own constants. `LOCKS` are the words that its blocks take turns by (`check_tensor_locks`, `csrc/launcher/tensor.h`):
each has to be 0 before a launch, and is 0 behind it. A build with 0 of them reads none; it takes the pointer all the same. `SMS` are the processors that a launch has blocks for, all of an H100's.

vLLM gives the tensor map of the codes in words of 32 bits, 64 a row. The specs give it in bytes, 256 a row: the kernel begins each transfer at column 0 (`loader_b.cuh`), so the same
bytes move.
