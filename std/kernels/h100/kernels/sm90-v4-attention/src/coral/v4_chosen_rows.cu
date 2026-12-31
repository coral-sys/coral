// The rows of a pool that a choice of entries names, for DeepSeek-V4-Flash's attention (own; sm_90 library entry v4_chosen_rows_i32). One GPU chooses, and the others get its numbers by a
// gather. vLLM's kernel for this step (ComputeGlobalTopkIndicesAndLensKernel) does not fit:
//   1. each of its GPUs chooses for itself, so it takes a number as it comes and forms the address of a page from it, whatever it is;
//   2. here the number comes from another GPU, and a contract can say no fact of what a call over several GPUs brings;
//   3. so whoever reads the number has to bound it itself, and a launch for that alone would stand in each of 21 layers;
//   4. it also wants two arrays a row that our step does not have.
//
// Row t of request r, starts[r] <= t < starts[r + 1], has closed[t] closed blocks at its position (v4_index_rows_i32 counts them, once a step), and number m names the entry of block m. The
// pages hold `each` entries:
//   list[t * columns + j]     with m = choice[t * columns + j]: table[r * table_row + m / each] * each + m % each where 0 <= m < closed[t], else -1
// A row of no request has no closed block and gets -1 throughout. So no page is read that is not the row's own, whatever `choice` holds. The other tables are not checked: the contract says what
// they hold.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_chosen_rows(const int* __restrict__ choice, const int* __restrict__ starts, const int* __restrict__ closed, const int* __restrict__ table, int* __restrict__ list, int requests,
                         int table_row, int each, int columns) {
    const int t = blockIdx.x;
    // The last request whose rows begin at t or before: those without a row have the start of the next.
    int r = 0, behind = requests;
    while (behind - r > 1) {
        const int mid = r + (behind - r) / 2;
        if (starts[mid] <= t) r = mid;
        else behind = mid;
    }
    const int blocks = closed[t];
    for (int j = threadIdx.x; j < columns; j += 128) {
        const int m = choice[(long long)t * columns + j];
        list[(long long)t * columns + j] = m >= 0 && m < blocks ? table[(long long)r * table_row + m / each] * each + m % each : -1;
    }
}
