# The two products of Qwen3.6's experts on FP8 weights, in kernels of this project (sm_90a)

- `src/experts_two.cu`: `experts_up_fp8_h2048_i512_t128` (gate and up, `silu(gate) * up`, its rounding to FP8 with a scale for each 128 numbers) and `experts_down_fp8_h2048_i512_t128` (down, times the
  choice's weight, rounded to 16 bits at the choice's own row), for tiles of 128 rows of one expert. vLLM's sum of the nine stands behind them. Contract: `h100-experts-fp8`, `experts_in_two_fp8.rs`.
- `src/mma.h`: the multiplier's instruction, for 128 columns.

**A sum is taken out of the multiplier behind each 128 numbers of its depth**: each block of 128 begins at 0, and its result times the block's scale is added in 32 bits, as the trust row `h100-fp8-sums` says of
every FP8 kernel here. The multiplier keeps 14 digits of a running sum and cuts toward 0. Over the whole depth, on rows and weights that lean one way, a sum that stays inside it falls short by 0.8 % in the
middle numbers.

Both products need 384 threads, of which 128 load and 256 multiply: 168 registers a thread as built (`-maxrregcount=168`), which `setmaxnreg` shares out as 72 and 216. A build that says another number of registers is wrong.
`up` makes the gate and up one behind the other, for the sums of both and one product fill the 216.
They take 215,136 and 196,976 bytes of shared memory, so one block runs on a core. A block takes its pieces by its own number and waits for no other block; its waits inside end by a trap.
