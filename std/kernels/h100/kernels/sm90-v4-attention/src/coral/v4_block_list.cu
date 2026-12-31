// The numbers of the kept rows that a row of a step attends to, for DeepSeek-V4-Flash's attention by FlashMLA (own; sm_90 library entry v4_block_list_i32). vLLM has a kernel for the
// window's rows alone (_compute_swa_indices_and_lens_kernel) and takes three arrays for it that its host makes at every step. This one takes what a step of ours has: `starts`, `lens`
// and the pages of each request.
//
// Something is kept once in `every` positions: a row of the window at each (1), an entry at the last of 4 or of 128. A page holds `each` of them, so it spans every * each positions.
// Row t of request r, starts[r] <= t < starts[r + 1], stands at position p = lens[r] - starts[r + 1] + t. Up to there (p + 1) / every are kept, numbered from 0, its own among them where
// p ends a block. Row t gets the last `columns` of these, or all:
//   counts[t]                 how many they are
//   list[t * columns + j]     the j-th of them, number m: table[r * table_row + m / each] * each + m % each; -1 from counts[t] on
//   ends[t]                   the place in the pool for what row t itself keeps, for a kernel that takes one or -1: slots[t] is its position's place in a pool of positions, of which a
//                             page holds each * every, so where slots[t] ends a block it is slots[t] / every; else -1, and where slots[t] is below 0
//   cells[t]                  for a launch that counts a request's pages from its first position and takes one place in the tables a row: r * cells_row - first[r], so that this and the
//                             number of a page's first position over the page's positions name the page's cell. It may be below 0; with a page that is held the sum is not
// Where a request gives old pages back, `first[r]` says how many: its row of the table begins with the next one. That is so of the table that `list` reads and of the one that `cells`
// counts in. A step has two tables more for such requests, and with them the list begins where they say: `low[t]` is the first position that row t reads, and `listed[r]` how many
// positions the pages that are left have. No number of a row behind these is listed, and a row that would begin on a page that has left gets 0 in `cells`.
// A row of no request gets a count of 0 and -1 throughout, and 0 in `cells`. `ends` with `slots`, `cells`, `first`, `low`, `listed`, and `list` with `counts` and
// `table` may be null, `lens` where `list` is. That a row reads no more than `columns` is not checked: the contract says what the tables hold, and `counts` is cut there.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_block_list(const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ table, int* __restrict__ list, int* __restrict__ counts,
                        long long* __restrict__ ends, int* __restrict__ cells, const int* __restrict__ first, const long long* __restrict__ slots,
                        const int* __restrict__ low, const int* __restrict__ listed, int requests, int table_row, int every, int each, int columns, int cells_row) {
    const int t = blockIdx.x;
    // The last request whose rows begin at t or before: those without a row have the start of the next.
    int r = 0, behind = requests;
    while (behind - r > 1) {
        const int mid = r + (behind - r) / 2;
        if (starts[mid] <= t) r = mid;
        else behind = mid;
    }
    const bool owned = starts[r] <= t && t < starts[r + 1];
    const int gone = first ? first[r] : 0;
    if (list) {
        const int* pages = table + (long long)r * table_row;
        const int kept = (owned ? lens[r] - starts[r + 1] + t + 1 : 0) / every;
        const int asked = low && owned ? kept - low[t] / every : kept;
        const int count = asked < 0 ? 0 : asked < columns ? asked : columns, from = kept - count;
        // The numbers that the pages which are left have places for end here.
        const int behind_all = listed ? gone * each + listed[r] / every : kept;
        for (int j = threadIdx.x; j < columns; j += 128) {
            const int m = from + j;
            list[(long long)t * columns + j] = j < count && m < behind_all ? pages[m / each - gone] * each + m % each : -1;
        }
        if (threadIdx.x == 0) counts[t] = count;
    }
    if (ends && threadIdx.x == 0) ends[t] = slots[t] >= 0 && slots[t] % every == every - 1 ? slots[t] / every : -1;
    if (cells && threadIdx.x == 0) {
        bool here = owned && (!lens || lens[r] - starts[r + 1] + t >= 0);
        here = here && (!low || low[t] >= gone * each * every) && (!listed || listed[r] - starts[r + 1] + t >= 0);
        cells[t] = here ? r * cells_row - gone : 0;
    }
}
