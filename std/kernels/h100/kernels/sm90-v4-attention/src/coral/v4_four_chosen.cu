// The list of a block of FlashMLA's attention with four rows a block (four.cuh), where an index chose the entries, for DeepSeek-V4-Flash (own; sm_90 library entry v4_four_chosen_i32). It runs in each layer.
//
// The step goes in pieces of `piece_rows` rows; piece s has the blocks s x (piece_rows / 4 + requests) and on. In a piece a request has ceil(its rows there / 4) blocks, as in v4_four_places_i32, so no block has rows of two requests. The window's
// places come first, by who reads them. Then the entries that a row of the block chose: row t the first counts[t] of its `chosen` numbers, IN ANY ORDER, for v4_last_choice_i32 writes them part by part. Where from_2[s][r] is 0 or above all entries
// of the request are unpacked, and one that several rows chose stands once, with the bits of all of them, in the order of the text; below 0 each row has places of its own, and each number stands for itself. A number below 0 or not under
// closed[t], and a place outside, is left out.
//   list, lengths    as v4_four_places_i32 has them; `columns` is a multiple of 128 and at least the window, 3 and four choices
// An entry has a bit for each row of the block in shared memory, 65,536 entries at a time: a text of 262,144 tokens goes in one turn.
// Grid (rows / 4 + rows / piece_rows * requests), block 128.

// How many the threads before `id` have, and in `all` how many all have.
static __device__ __forceinline__ int v4_behind(int (&before)[2][128], int id, int have, int& all) {
    before[0][id] = have;
    __syncthreads();
    int side = 0;
    for (int step = 1; step < 128; step *= 2, side ^= 1) {
        before[side ^ 1][id] = before[side][id] + (id >= step ? before[side][id - step] : 0);
        __syncthreads();
    }
    const int mine = before[side][id] - have;
    all = before[side][127];
    __syncthreads();
    return mine;
}

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_four_chosen(const int* __restrict__ choice, const int* __restrict__ starts, const int* __restrict__ lens, const int* __restrict__ closed, const int* __restrict__ counts, const int* __restrict__ from, const int* __restrict__ from_2,
                         int* __restrict__ list, int* __restrict__ lengths, int requests, int window, int page, int behind, int rows_2, int chosen, int piece_rows, int columns) {
    constexpr int SPAN = 65536;
    __shared__ unsigned int bits[4][SPAN / 32];
    __shared__ int before[2][128];
    const int per = piece_rows / 4 + requests, s = blockIdx.x / per, lo = s * piece_rows, hi = lo + piece_rows, id = threadIdx.x;
    int g = blockIdx.x % per, r = 0, begin = 0, end = 0;
    for (; r < requests; r++) {
        begin = starts[r] > lo ? starts[r] : lo, end = starts[r + 1] < hi ? starts[r + 1] : hi;
        const int blocks = end > begin ? (end - begin + 3) / 4 : 0;
        if (g < blocks) break;
        g -= blocks;
    }
    const bool owned = r < requests;
    const int t0 = owned ? begin + 4 * g : 0, left = owned ? end - t0 : 0, n = left < 4 ? left : 4, from_r = owned ? from_2[(long long)s * (requests + 1) + r] : 0;
    const int kept = owned ? lens[r] - starts[r + 1] + t0 + 1 : 0, last = kept + n - 1, low = kept > window ? kept - window : 0, near = owned ? last - low : 0;
    int* mine = list + (long long)blockIdx.x * (columns + 1);
    for (int j = id; j < near; j += 128) {
        const int m = low + j;
        const long long place = (long long)(from[r] + m / page) * page + m % page;
        unsigned int who = 0;
        for (int i = 0; i < n; i++) who |= m < kept + i && m >= kept + i - window ? 1u << i : 0;
        mine[j] = place >= 0 && place < behind ? (int)(who << 28 | (unsigned int)place) : 0;
    }
    // Number q of the block's 4 x chosen, or -1.
    const auto number = [&](int q) {
        const int i = q / chosen, k = q % chosen, t = t0 + i, m = i < n && k < counts[t] ? choice[(long long)t * chosen + k] : -1;
        return m >= 0 && m < closed[t] ? m : -1;
    };
    int all = near, more = 0;
    if (from_r < 0) {
        const int share = (4 * chosen + 127) / 128, first = id * share, stop = first + share < 4 * chosen ? first + share : 4 * chosen;
        const auto place = [&](int q) { return behind + (-1ll - from_r + (long long)(t0 + q / chosen - begin) * chosen + q % chosen); };
        int have = 0;
        for (int q = first; q < stop; q++) have += number(q) >= 0 && place(q) < (long long)behind + rows_2;
        int to = all + v4_behind(before, id, have, more);
        for (int q = first; q < stop; q++)
            if (number(q) >= 0 && place(q) < (long long)behind + rows_2 && to < columns) mine[to++] = (int)(1u << (28 + q / chosen) | (unsigned int)place(q));
        all += more;
    } else {
        // No row of the block has more entries than its last.
        const int most = n ? closed[t0 + n - 1] : 0, entries = most < rows_2 - from_r ? most : rows_2 - from_r;
        for (int base = 0; base < entries; base += SPAN) {
            const int here = entries - base < SPAN ? entries - base : SPAN, words = (here + 31) / 32, share = (words + 127) / 128;
            for (int i = 0; i < n; i++)
                for (int w = id; w < words; w += 128) bits[i][w] = 0;
            __syncthreads();
            for (int q = id; q < 4 * chosen; q += 128) {
                const int m = number(q) - base;
                if (m >= 0 && m < here) atomicOr(&bits[q / chosen][m / 32], 1u << (m % 32));
            }
            __syncthreads();
            const int first = id * share, stop = first + share < words ? first + share : words;
            int have = 0;
            for (int w = first; w < stop; w++) {
                unsigned int any = 0;
                for (int i = 0; i < n; i++) any |= bits[i][w];
                have += __popc(any);
            }
            int to = all + v4_behind(before, id, have, more);
            for (int w = first; w < stop; w++) {
                unsigned int any = 0;
                for (int i = 0; i < n; i++) any |= bits[i][w];
                for (; any; any &= any - 1) {
                    const int b = __ffs(any) - 1;
                    unsigned int who = 0;
                    for (int i = 0; i < n; i++) who |= (bits[i][w] >> b & 1u) << i;
                    if (to < columns) mine[to++] = (int)(who << 28 | (unsigned int)(behind + from_r + base + 32 * w + b));
                }
            }
            all += more;
            __syncthreads();
        }
    }
    for (int j = all / 128 * 128 + id; j < columns; j += 128)
        if (j >= all) mine[j] = 0;
    if (id == 0) lengths[blockIdx.x] = all < columns ? all : columns, mine[columns] = 8 * t0 + n;
}
