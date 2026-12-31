// Which pages of a store a step of prompts reads, for the unpacking in front of FlashMLA's attention over unpacked rows (own; sm_90 library entry v4_unpack_pages_i32). vLLM has none: it unpacks whole texts by their table of pages.
//
// Something is kept once in `every` positions, `each` of them a page, as v4_block_list_i32 counts them. The rows of request r, starts[r] <= t < starts[r + 1], stand at the last positions of lens[r]; each reads the last `columns` that
// are kept up to it, or all of them where `columns` is 0. So together they read the numbers from `low` to `behind`, the first row's first and the last row's last, and with them these pages:
//   pages[s]    page table[r * table_row + m / each - first[r]] of the store, for each page that r reads, r by r and page by page, from s = 0 on; page 0 from `count` on, which is nobody's
//   from[r]     what to add to a number's page m / each to have its place in `pages`: the places taken before r, less r's first page. 0 for a request without a row
//   count[0]    how many pages all requests read. More than `most` have no place, and a row whose page has none would lose its nearest positions without a word: then the launch stops the program with an error (__trap), and no result comes of the step.
//               Whoever launches it makes room for all, `most`: x rows of a request that read `columns` positions each stand on (x + columns - 2) / each + 2 pages at the most, rounded down
// `low`[t], the first position that row t reads, says where a request's first row begins, and `first` and `listed` how far the pages reach that are left: first[r] have left, and those behind them hold listed[r] positions. All three may be
// null: then a request's first row begins `columns` before its end, and no page was given back. `pages` and `from` may be null for a launch that counts alone. Grid 1, block 128; the shared words are the requests' first pages and the places before them, REQUESTS of each at the most.

#define REQUESTS 64

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_unpack_pages(const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ table, const int* __restrict__ first, const int* __restrict__ low, const int* __restrict__ listed, int* __restrict__ pages, int* __restrict__ from, int* __restrict__ count,
                          int requests, int table_row, int every, int each, int columns, int most) {
    __shared__ int page_0[REQUESTS], before[REQUESTS + 1];
    if (threadIdx.x == 0) {
        int all = 0;
        for (int r = 0; r < requests; r++) {
            const int rows = starts[r + 1] - starts[r], first_row = (lens[r] - rows + 1) / every;
            const int kept = rows > 0 && listed ? (first ? first[r] : 0) * each + listed[r] / every : lens[r] / every;
            const int from_row = rows > 0 && low ? low[starts[r]] / every : columns && first_row > columns ? first_row - columns : 0;
            page_0[r] = from_row / each, before[r] = all;
            if (rows > 0 && kept > from_row) all += (kept - 1) / each - from_row / each + 1;
            if (from) from[r] = rows > 0 ? before[r] - page_0[r] : 0;
        }
        before[requests] = all;
        if (all > most) __trap();
        count[0] = all;
    }
    if (!pages) return;
    __syncthreads();
    // Every thread has its own places, one in 128, and walks the requests once beside them.
    int r = 0;
    for (int s = threadIdx.x; s < most; s += 128) {
        while (r < requests && s >= before[r + 1]) r++;
        pages[s] = r < requests ? table[(long long)r * table_row + page_0[r] + s - before[r] - (first ? first[r] : 0)] : 0;
    }
}
