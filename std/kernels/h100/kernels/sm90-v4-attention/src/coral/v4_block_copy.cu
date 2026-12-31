// The kept rows that a block of guessed words of DeepSeek-V4-Flash's drafter attends to, copied out of the store as they are, a run for each request (own; sm_90 library entry v4_block_copy_fp8). FlashMLA has no
// argument for a request's first row, and is given no table of pages; so this launch reads the store by them, and FlashMLA reads the copy by the list of v4_block_rows.cu.
//
// Request r has the rows t = starts[r] .. starts[r + 1] - 1 of the step, the last positions of its lens[r]. Its block reads the `before` positions in front of the first of them, or as many as there are from
// position first_row[r] on, and those of the block: count of them, from position `from` on, as v4_block_rows.cu counts them.
//   row j < count of run r      position m = from + j: row m % page of page table[r * table_row + m / page], 576 bytes, and the 8 bytes of its scales
//   row j of the others         zeros, so that all of the copy is written: FlashMLA loads one row for each place of its list that names none, and masks it
// A run has the form of a page of `columns` rows: 576 bytes a row, and behind all of them 8 a row. No number is changed. That a block and `before` have room in `columns` is not checked: `count` is cut there.
// Grid (requests, columns / 32), block 128, a thread for eight bytes.

#define ROW 576
#define SCALES 8
#define ROWS_A_BLOCK 32
#define WORDS ((ROW + SCALES) / 8)

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_block_copy(const unsigned char* __restrict__ pool, const int* __restrict__ table, const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ first_row,
                        unsigned char* __restrict__ out, int table_row, int page, int before, int columns, long long page_bytes) {
    const int r = blockIdx.x, own = starts[r + 1] - starts[r];
    const int end = own > 0 ? lens[r] : 0, front = end - own - before;
    const int from = own <= 0 ? 0 : front > first_row[r] ? front : first_row[r];
    const int count = end - from < 0 ? 0 : end - from < columns ? end - from : columns;
    const int* pages = table + (long long)r * table_row;
    unsigned char* run = out + (long long)r * columns * (ROW + SCALES);
    for (int n = threadIdx.x; n < ROWS_A_BLOCK * WORDS; n += 128) {
        const int j = blockIdx.y * ROWS_A_BLOCK + n / WORDS, w = n % WORDS;
        if (j >= columns) return;
        unsigned long long eight = 0;
        if (j < count) {
            const int m = from + j;
            const unsigned char* kept = pool + pages[m / page] * page_bytes;
            eight = *(const unsigned long long*)(w < ROW / 8 ? kept + (long long)(m % page) * ROW + w * 8 : kept + (long long)page * ROW + (m % page) * SCALES);
        }
        *(unsigned long long*)(w < ROW / 8 ? run + (long long)j * ROW + w * 8 : run + (long long)columns * ROW + j * SCALES) = eight;
    }
}
