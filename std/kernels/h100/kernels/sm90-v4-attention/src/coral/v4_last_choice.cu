// The last choice of DeepSeek-V4-Flash's index, by what each of `parts` GPUs chose from its share (own; sm_90 library entry v4_last_choice_i32). vLLM shares this choice over no GPUs, so it has no such
// step, and its choices of the best do not fit: each takes a row of scores in one run and gives places in an order that its atomics decide, so two GPUs could not each make the same one.
//
// `in` is what an all-gather leaves: `parts` blocks of `rows` rows, a row of `columns` numbers of entries and then `columns` scores (v4_part_entries_f32). A place whose number is below 0 is empty.
//   list[t * columns ..]    the numbers of the `columns` full places of row t with the highest scores, in the order of the places, part by part; -1 behind them where fewer are full
// Scores are compared as they stand, -0 equal to 0; of equal ones the lower place is taken. **Every GPU gets the same numbers in the same order from the same bytes.** No address is made of a number.
// parts * columns is 2,048 or less.
// Grid (rows), block 1024.

// Two places a thread: i and i + 1024. So 32 places that follow each other are one warp's, and it counts them by its votes.
#define EACH 2

// Higher for a higher score, 0 for an empty place alone.
static __device__ __forceinline__ unsigned int v4_key(float number, float score) {
    if (!(number >= 0.0f)) return 0u;
    const unsigned int bits = __float_as_uint(score + 0.0f);
    const unsigned int key = bits >> 31 ? ~bits : bits | 0x80000000u;
    return key ? key : 1u;
}

extern "C" __global__ void __launch_bounds__(1024)
    coral_v4_last_choice(const float* __restrict__ in, int* __restrict__ list, int rows, int parts, int columns) {
    // Of each 32 places: how many are above the last key, and from bit 16 on how many have it.
    __shared__ unsigned int counts[EACH * 32];
    const long long t = blockIdx.x;
    const int i = threadIdx.x, lane = i % 32, warp = i / 32;
    unsigned int key[EACH];
    float number[EACH], score[EACH];
    for (int e = 0; e < EACH; e++) {
        const int place = i + e * 1024, part = place / columns, at = place % columns;
        const float* row = in + (part * (long long)rows + t) * 2 * columns;
        number[e] = part < parts ? row[at] : -1.0f;
        score[e] = part < parts ? row[columns + at] : 0.0f;
    }
    for (int e = 0; e < EACH; e++) key[e] = v4_key(number[e], score[e]);
    // The highest key that `columns` places reach, bit by bit; 0 where no more than these are full, for then every full place is taken.
    int full = 0;
    for (int e = 0; e < EACH; e++) full += __syncthreads_count(key[e] != 0u);
    unsigned int last = 0u;
    for (int bit = 31; bit >= 0 && full > columns; bit--) {
        const unsigned int more = last | (1u << bit);
        int reach = 0;
        for (int e = 0; e < EACH; e++) reach += __syncthreads_count(key[e] >= more);
        if (reach < columns) continue;
        last = more;
        if (reach == columns) break;
    }
    unsigned int over[EACH], same[EACH];
    for (int e = 0; e < EACH; e++) {
        over[e] = __ballot_sync(0xffffffffu, key[e] > last);
        same[e] = __ballot_sync(0xffffffffu, key[e] == last && last);
        if (lane == 0) counts[warp + e * 32] = __popc(over[e]) | __popc(same[e]) << 16;
    }
    __syncthreads();
    // What the places before these 32 have, and what all have.
    unsigned int before[EACH], all = 0u;
    for (int e = 0; e < EACH; e++) {
        const unsigned int has = counts[lane + e * 32];
        before[e] = all + (lane < warp ? has : 0u);
        all += has;
    }
    for (int step = 16; step; step /= 2) {
        for (int e = 0; e < EACH; e++) before[e] += __shfl_xor_sync(0xffffffffu, before[e], step);
        all += __shfl_xor_sync(0xffffffffu, all, step);
    }
    // Every place above the last key is taken, and of those with this key the lower ones, until the row is full.
    const int above = all & 0xffffu, equals = all >> 16, free = columns - above, taken = above + (equals < free ? equals : free);
    for (int e = 0; e < EACH; e++) {
        const unsigned int bit = 1u << lane, below = bit - 1u;
        const int higher = (before[e] & 0xffffu) + __popc(over[e] & below), equal = (before[e] >> 16) + __popc(same[e] & below);
        if (over[e] & bit) list[t * columns + higher + (equal < free ? equal : free)] = (int)number[e];
        else if ((same[e] & bit) && equal < free) list[t * columns + higher + equal] = (int)number[e];
    }
    for (int place = i; place < columns; place += 1024)
        if (place >= taken) list[t * columns + place] = -1;
}
