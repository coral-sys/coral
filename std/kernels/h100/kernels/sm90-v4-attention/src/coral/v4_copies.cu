// Equal copies of a row: what the first layer of DeepSeek-V4-Flash starts from, the embedded word four times (own; sm_90 library entry v4_copies_bf16). It does not fit vLLM's kernel for this:
//   1. vLLM has it in one kernel with the first layer's mixing (mhc_fused_first_layer), which takes the row and not its copies;
//   2. that kernel reads the mixing's matrix added up over the copies, a weight that no checkpoint has;
//   3. a gather of the rows by a list needs a list that somebody writes, and a plan has nobody for it.
//
//   copies[(t * count + c) * width + e] = x[t * width + e]
// `width` is a multiple of 4 and both buffers start at a multiple of 8 bytes: four numbers go at once.
// Grid (rows), block 128.

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_copies(const unsigned short* __restrict__ x, unsigned short* __restrict__ copies, int width, int count) {
    const long long t = blockIdx.x, words = width / 4;
    const unsigned long long* from = reinterpret_cast<const unsigned long long*>(x) + t * words;
    unsigned long long* to = reinterpret_cast<unsigned long long*>(copies) + t * count * words;
    for (long long i = threadIdx.x; i < words; i += 128) {
        const unsigned long long four = from[i];
        for (int c = 0; c < count; c++) to[c * words + i] = four;
    }
}
