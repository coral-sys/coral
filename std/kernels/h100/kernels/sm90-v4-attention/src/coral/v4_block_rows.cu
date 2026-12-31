// The numbers of the kept rows that a block of guessed words attends to, for the drafter of DeepSeek-V4-Flash by FlashMLA (own; sm_90 library entry v4_block_rows_i32). vLLM has a kernel for it
// (sparse_swa.py, ComputeDSparkNoncausalSWAIndicesKernel), which names the rows in the store and takes two arrays more that its host makes at every step: each row's request, and which rows are in use. This one
// takes what a step of ours has, `starts`, `lens` and `first_row`, and names the rows in the copy that v4_block_copy.cu makes of them: a run of `columns` rows for each request.
//
// Request r has the rows t = starts[r] .. starts[r + 1] - 1, the last positions of its lens[r]. All of them read the same kept rows, whatever their own position: the `before` positions in front
// of the first, or as many as there are from position first_row[r] on, and those of the whole block, also the ones behind a row. What stands in front of first_row[r] was not made for this
// request's text, so no list names it. first_row[r] is 0 or more, and no more than the block's first position.
//   counts[t]                 how many they are
//   list[t * columns + j]     the j-th of them: row r * columns + j of the copy; -1 from counts[t] on
// A row of no request gets a count of 0 and -1 throughout. That a block and `before` have room in `columns` is not checked: `counts` is cut there.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_block_rows(const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ first_row, int* __restrict__ list,
                        int* __restrict__ counts, int requests, int before, int columns) {
    const int t = blockIdx.x;
    // The last request whose rows begin at t or before: those without a row have the start of the next.
    int r = 0, behind = requests;
    while (behind - r > 1) {
        const int mid = r + (behind - r) / 2;
        if (starts[mid] <= t) r = mid;
        else behind = mid;
    }
    const bool owned = starts[r] <= t && t < starts[r + 1];
    const int end = owned ? lens[r] : 0, front = end - (starts[r + 1] - starts[r]) - before;
    const int from = !owned ? 0 : front > first_row[r] ? front : first_row[r];
    const int count = end - from < 0 ? 0 : end - from < columns ? end - from : columns;
    for (int j = threadIdx.x; j < columns; j += 128) list[(long long)t * columns + j] = j < count ? r * columns + j : -1;
    if (threadIdx.x == 0) counts[t] = count;
}
