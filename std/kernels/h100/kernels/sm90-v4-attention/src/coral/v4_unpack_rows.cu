// Kept rows of DeepSeek-V4-Flash unpacked to bf16, page by page, for FlashMLA's attention over unpacked rows (own; sm_90 library entry v4_unpack_rows_bf16). vLLM's does the same for whole texts (dequantize_and_gather_k_cache).
//
// A page has `each` rows of 576 bytes, 448 codes of FP8 (E4M3) and 64 numbers of bf16, and behind all of them 8 bytes a row, of which seven say the powers of two of 64 codes each, 2^(byte - 127). Row n of the result is row n % each of page
// pages[n / each], 512 numbers. A code has four bits that count, so its product with a power of two is a bf16 number: nothing is rounded. Rows of pages from count[0] on are left as they were.
// `closed` is given for a store of entries, whose pages are named request by request and each from its first on: closed[t] entries are kept up to row t of the step, and the rows of request r end at starts[r + 1]. The rows of a request's last
// page behind those of its last row are nobody's, and are left as they were too. `closed` null: every row of a page is unpacked.
// The result begins `behind` rows into `out`, so that two stores' rows stand in one table.
// Grid (rows / 16), block 128, a thread for four numbers.

#define ROWS_A_BLOCK 16

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_unpack_rows(const unsigned char* __restrict__ pool, const int* __restrict__ pages, const int* __restrict__ count, const int* __restrict__ starts, const int* __restrict__ closed, unsigned long long* __restrict__ out, int requests, int rows, int each, int behind, long long page_bytes) {
    const int i = threadIdx.x, used = count[0] * each, end = used < rows ? used : rows;
    // The request whose page row n is of, the rows on the pages before it, and how many entries it has.
    const auto entries = [&](int r) { return r < requests && starts[r + 1] > starts[r] ? closed[starts[r + 1] - 1] : 0; };
    int r = 0, before = 0, own = closed ? entries(0) : 0;
    for (int n = blockIdx.x * ROWS_A_BLOCK; n < end && n < (int)(blockIdx.x + 1) * ROWS_A_BLOCK; n++) {
        if (closed) {
            for (int past; r < requests && n >= (past = before + (own + each - 1) / each * each); own = entries(++r)) before = past;
            if (n - before >= own) continue;
        }
        const unsigned char *page = pool + pages[n / each] * page_bytes, *row = page + (long long)(n % each) * 576;
        unsigned long long four = 0;
        if (i < 112) {
            const unsigned codes = ((const unsigned*)row)[i];
            const float power = __int_as_float((int)page[(long long)each * 576 + (n % each) * 8 + i / 16] << 23);
            for (int k = 0; k < 4; k++) {
                const unsigned c = codes >> 8 * k & 255, e = c >> 3 & 15, m = c & 7;
                float x = e ? __uint_as_float((e + 120) << 23 | m << 20) : (float)m * 0x1p-9f;
                if ((c & 127) == 127) x = __uint_as_float(0x7fc00000);
                four |= (unsigned long long)((__float_as_uint(x * power) >> 16 | (c & 128) << 8) & 0xffff) << 16 * k;
            }
        } else four = ((const unsigned long long*)(row + 448))[i - 112];
        out[((long long)behind + n) * 128 + i] = four;
    }
}
