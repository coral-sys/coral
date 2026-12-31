// The entries of DeepSeek-V4-Flash that a step of prompts reads, unpacked to bf16 for FlashMLA's attention over unpacked rows (own; sm_90 library entry v4_unpack_chosen_bf16). vLLM's unpacks every entry of a text (dequantize_and_gather_k_cache).
//
// This launch is for piece `piece` of the step, `piece_rows` rows of it, whose row of `from` v4_unpacked_from_i32 wrote. Place n of the result, behind `behind` rows of it, is of request r: with k places of r before it,
//   where all its entries are unpacked      entry k
//   where each row has places of its own    entry choice[t * columns + k % columns] of row t, the k / columns-th that r has in the piece; a number below 0 or not under closed[t] leaves the place as it was
// Entry m of request r is row m % each of page table[r * table_row + m / each], as v4_unpack_rows_bf16 has a row: 448 codes of FP8 and 64 numbers of bf16, and 8 bytes of powers of two a row behind all rows of the page. Nothing is rounded.
// Places from from[piece][requests] on are left as they were: all of them where an earlier piece unpacked the whole step. Grid (rows / 32), block 128, a thread for four numbers.
// A block does its rows one behind the other, so 128 of them take four times as long, and of 16 the many blocks cost more (H100: 114, 54 and 70 us a layer behind 124,000 positions).

#define ROWS_A_BLOCK 32

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_unpack_chosen(const unsigned char* __restrict__ pool, const int* __restrict__ table, const int* __restrict__ starts, const int* __restrict__ closed, const int* __restrict__ choice, const int* __restrict__ from,
                           unsigned long long* __restrict__ out, int requests, int rows, int table_row, int each, int columns, int behind, long long page_bytes, int piece, int piece_rows) {
    from += (long long)piece * (requests + 1);
    const int i = threadIdx.x, used = from[requests], end = used < rows ? used : rows, first = blockIdx.x * ROWS_A_BLOCK, first_row = piece * piece_rows;
    if (first >= end) return;
    const auto begins = [&](int r) { return from[r] < 0 ? -1 - from[r] : from[r]; };  // that of `requests` is no place but their count
    int r = 0;
    for (int n = first; n < end && n < first + ROWS_A_BLOCK; n++) {
        while (r + 1 < requests && n >= begins(r + 1)) r++;
        const int k = n - begins(r);
        int m = k;
        if (from[r] < 0) {
            const int t = (starts[r] > first_row ? starts[r] : first_row) + k / columns;
            m = choice[(long long)t * columns + k % columns];
            if (m < 0 || m >= closed[t]) continue;
        }
        const unsigned char *page = pool + table[(long long)r * table_row + m / each] * page_bytes, *row = page + (long long)(m % each) * 576;
        unsigned long long four = 0;
        if (i < 112) {
            const unsigned codes = ((const unsigned*)row)[i];
            const float power = __int_as_float((int)page[(long long)each * 576 + (m % each) * 8 + i / 16] << 23);
            for (int b = 0; b < 4; b++) {
                const unsigned c = codes >> 8 * b & 255, e = c >> 3 & 15, f = c & 7;
                float x = e ? __uint_as_float((e + 120) << 23 | f << 20) : (float)f * 0x1p-9f;
                if ((c & 127) == 127) x = __uint_as_float(0x7fc00000);
                four |= (unsigned long long)((__float_as_uint(x * power) >> 16 | (c & 128) << 8) & 0xffff) << 16 * b;
            }
        } else four = ((const unsigned long long*)(row + 448))[i - 112];
        out[((long long)behind + n) * 128 + i] = four;
    }
}
