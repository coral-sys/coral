// What a pass of a draft head starts from: the word's row of the model's table and a row of the model side by side, not normed (own; sm_90 library entry draft_head_input_bf16).
// vLLM makes it with a lookup and a concat of PyTorch, two launches and a buffer between them; the kernel of ours that joins such rows (mtp_in) norms both.
//
//   out[t * 2 * width + e]         = table[ids[t] * width + e]
//   out[t * 2 * width + width + e] = row[t * width + e]
// A word outside the table gives zeros for its half: a row past the live ones may hold any number, and nothing is read by it.
// `width` is a multiple of 4 and every buffer of rows starts at a multiple of 8 bytes: four numbers go at once.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_draft_head_input(const int* __restrict__ ids, const unsigned short* __restrict__ table,
                           const unsigned short* __restrict__ row, unsigned short* __restrict__ out, int vocab, int width) {
    const long long t = blockIdx.x, words = width / 4;
    const int id = ids[t];
    const bool there = id >= 0 && id < vocab;
    const unsigned long long* of_word = reinterpret_cast<const unsigned long long*>(table) + (there ? id : 0) * words;
    const unsigned long long* of_row = reinterpret_cast<const unsigned long long*>(row) + t * words;
    unsigned long long* to = reinterpret_cast<unsigned long long*>(out) + 2 * t * words;
    for (long long i = threadIdx.x; i < words; i += 128) {
        to[i] = there ? of_word[i] : 0ull;
        to[words + i] = of_row[i];
    }
}
