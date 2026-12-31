// What the index of DeepSeek-V4-Flash's attention needs once a step for each row of the step (own; sm_90 library entry v4_index_rows_i32). DeepGEMM's scorer over pages takes a length and a
// row of page numbers for each query row; a step of ours has `starts`, `lens` and the pages of each REQUEST. vLLM has a kernel that brings words and pages to the rows
// (_indexer_decode_metadata_kernel), but it counts words, and the division by a block behind it is a call of its library.
//
// Row t of request r, starts[r] <= t < starts[r + 1], stands at position p = lens[r] - starts[r + 1] + t. The blocks of `every` positions that are closed there, (p + 1) / every, its own
// among them where p ends one, each have an entry:
// The entries of a row lie `each` a page. This call is for the pages i of the row with i % parts = part, one GPU's share of them; parts 1 and part 0 is the whole row:
//   closed[t]                             how many entries they have, and no fewer than `least`
//   counts[t]                             how many they have, and no more than `columns`: how many of them a choice of `columns` takes
//   pages[t * (table_row / parts) + i]    table[r * table_row + i * parts + part]
// `least` is 1 for DeepGEMM's scorer: its loader fetches the query of row q + 1 as it begins row q, and its scheduler steps over rows of length 0, so a row behind an empty one would be scored by the empty
// one's query (sm90_fp8_paged_mqa_logits.cuh, sm90_paged_mqa_logits.cuh). What it scores for a row without entries is the page that the table names there, and nobody reads the score: `counts` has the 0.
// A row of no request gets 0 throughout; page 0 is no request's. Each of `closed`, `counts` and `pages` may be null, `pages` with `table`. `table_row` is a multiple of `parts`. Nothing is checked: the
// contract says what the tables hold.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_index_rows(const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ table, int* __restrict__ closed, int* __restrict__ counts,
                        int* __restrict__ pages, int requests, int table_row, int every, int columns, int each, int parts, int part, int least) {
    const int t = blockIdx.x;
    // The last request whose rows begin at t or before: those without a row have the start of the next.
    int r = 0, behind = requests;
    while (behind - r > 1) {
        const int mid = r + (behind - r) / 2;
        if (starts[mid] <= t) r = mid;
        else behind = mid;
    }
    const bool owned = starts[r] <= t && t < starts[r + 1];
    if (threadIdx.x == 0) {
        const int all = owned ? (lens[r] - starts[r + 1] + t + 1) / every : 0;
        // Whole turns over the parts, and what the last one leaves for this part.
        const int turns = all / (each * parts), left = all - turns * each * parts - part * each;
        const int blocks = turns * each + (left < 0 ? 0 : left < each ? left : each);
        if (closed) closed[t] = owned && blocks < least ? least : blocks;
        if (counts) counts[t] = blocks < columns ? blocks : columns;
    }
    const int mine = table_row / parts;
    if (pages)
        for (int i = threadIdx.x; i < mine; i += 128) pages[(long long)t * mine + i] = owned ? table[(long long)r * table_row + i * parts + part] : 0;
}
