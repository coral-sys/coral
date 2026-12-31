// The list of a block of FlashMLA's attention with four rows a block (four.cuh), for DeepSeek-V4-Flash's layers that read every entry (own; sm_90 library entry v4_four_places_i32). It names
// unpacked rows (v4_unpack_rows_bf16): the window's pages of `page` rows, `behind` in all, and behind them the entries' pages of `page_2` rows, `rows_2` in all.
//
// A block has rows of ONE request alone: request r has ceil(rows / 4) blocks, the last with what is left, behind those of the requests before it. A block behind all of them has no row. Rows t0 to t0 + n - 1 stand at positions one behind the
// other; row i reads the last `window` positions up to its own, and every entry closed there. The list has each place once, in the order of the text, with the rows that read it:
//   list[g * (columns + 1) + j]         bit 28 + i: row t0 + i reads it; below them the place. 0 where nobody reads: a page that was left out, and from lengths[g] on
//   list[g * (columns + 1) + columns]   8 x t0 + n
//   lengths[g]                          how many places are looked at, at most `columns`, which is a multiple of 128
// `every` 0: the layers without entries, whose `from_2` is null. Grid (rows / 4 + requests), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_four_places(const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ from, const int* __restrict__ from_2, int* __restrict__ list, int* __restrict__ lengths, int requests, int window, int page, int behind,
                         int every, int page_2, int rows_2, int columns) {
    int g = blockIdx.x, r = 0;
    while (r < requests && g >= (starts[r + 1] - starts[r] + 3) / 4) g -= (starts[r + 1] - starts[r] + 3) / 4, r++;
    const bool owned = r < requests;
    const int t0 = owned ? starts[r] + 4 * g : 0, left = owned ? starts[r + 1] - t0 : 0, n = left < 4 ? left : 4;
    // Row i has read[i] = kept + i positions before it, its own among them.
    const int kept = owned ? lens[r] - starts[r + 1] + t0 + 1 : 0, last = kept + n - 1, low = kept > window ? kept - window : 0, near = owned ? last - low : 0, closed = owned && every ? last / every : 0;
    const int all = near + closed, count = all < columns ? all : columns;
    int* mine = list + (long long)blockIdx.x * (columns + 1);
    for (int j = threadIdx.x; j < columns; j += 128) {
        unsigned word = 0;
        if (j < count) {
            const int m = j < near ? low + j : j - near;
            const long long place = j < near ? (long long)(from[r] + m / page) * page + m % page : (long long)(from_2[r] + m / page_2) * page_2 + m % page_2;
            unsigned who = 0;
            for (int i = 0; i < n; i++) who |= (j < near ? m < kept + i && m >= kept + i - window : m < (kept + i) / every) ? 1u << i : 0;
            if (place >= 0 && place < (j < near ? behind : rows_2)) word = who << 28 | (unsigned)(j < near ? place : behind + place);
        }
        mine[j] = (int)word;
    }
    if (threadIdx.x == 0) lengths[blockIdx.x] = count, mine[columns] = 8 * t0 + n;
}
