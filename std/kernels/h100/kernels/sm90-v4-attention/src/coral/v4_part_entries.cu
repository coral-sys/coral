// What one GPU's choice over its share of a row's pages gives to all, for DeepSeek-V4-Flash's attention (own; sm_90 library entry v4_part_entries_f32). vLLM shares this choice over no GPUs, so it has
// no such step.
//
// The entries of a row lie `each` a page, and this GPU has the pages i with i % parts = part (v4_index_rows_i32 lists them). `choice` has places in the row of those pages, as vLLM's choice of the
// best gives them, -1 behind the last, and `scores` is what it chose by. With m = choice[t * columns + j], place m is entry ((m / each) * parts + part) * each + m % each of the whole row:
//   out[t * 2 * columns + j]              that number, exact in f32 below 2^24
//   out[t * 2 * columns + columns + j]    scores[t * stride + m], bit for bit
// Where m is below 0 or the entry is none of the row's closed[t], the two are -1 and 0. closed[t] counts the entries of the WHOLE row, and is no more than stride * parts: so no score is read that is
// not the row's own, whatever `choice` holds.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_part_entries(const int* __restrict__ choice, const float* __restrict__ scores, const int* __restrict__ closed, float* __restrict__ out, int stride, int each, int parts, int part,
                          int columns) {
    const long long t = blockIdx.x;
    const int all = closed[t];
    for (int j = threadIdx.x; j < columns; j += 128) {
        const int m = choice[t * columns + j];
        // In 64 bits: a place that is none may be any number.
        const long long entry = ((long long)(m / each) * parts + part) * each + m % each;
        const bool named = m >= 0 && entry < all;
        out[(2 * t) * columns + j] = named ? (float)entry : -1.0f;
        out[(2 * t + 1) * columns + j] = named ? scores[t * stride + m] : 0.0f;
    }
}
