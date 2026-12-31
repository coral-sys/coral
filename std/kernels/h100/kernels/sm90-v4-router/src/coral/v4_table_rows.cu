// The numbers that a checkpoint's table has for the words of a step (own; sm_90 library entry v4_table_rows_i32), for the first layers of DeepSeek-V4-Flash, whose experts are named by the
// word. This kernel is this project's and not vLLM's, whose kernel reads the whole table by the word, in 32-bit numbers, and takes the place of a score from each number unchecked. The file has
// them in 64 bits, and nothing says of a weight what its numbers are; behind this launch it is said.
//   chosen[t * width + k] = table[tok[t] * width + k], its low bits by `mask` alone, so 0 to mask: the same number where it was that
//   rows[t]               = t: the row of `chosen` that is row t's, for a kernel that finds it by a word
// Each tok[t] has to name a row of the table: nothing is checked. Grid (rows), block 32.

extern "C" __global__ void __launch_bounds__(32)
    coral_v4_table_rows(const int* __restrict__ tok, const long long* __restrict__ table, int* __restrict__ chosen, int* __restrict__ rows, int width, int mask) {
    const int t = blockIdx.x;
    for (int k = threadIdx.x; k < width; k += 32) chosen[(long long)t * width + k] = (int)(table[(long long)tok[t] * width + k] & mask);
    if (threadIdx.x == 0) rows[t] = t;
}
