// How many numbers of the other cards' lists are not the first card's (own; sm_90 library entry v4_lists_unlike_i32). When each card chooses DeepSeek-V4-Flash's experts itself, two right choices may differ
// where two scores lie close, and then the cards' parts of a sum are not of one choice. So a step ends with this count, and a word goes out behind a 0 alone. This kernel is this project's and not vLLM's.
//   unlike[0] = the number of (c, l, t, k) with 1 <= c < cards, l < layers, t < starts[requests], t < rows, k < top_k and
//               lists[((c * layers + l) * rows + t) * top_k + k] != lists[(l * rows + t) * top_k + k]
// `lists` is what a gather leaves: card behind card, of each its layers, of each its rows. The rows at `starts[requests]` and behind it are of no request, and what they choose reaches no word.
// Grid 1, block 1024: one word is written, once, so nothing has to be 0 before.

extern "C" __global__ void __launch_bounds__(1024)
    coral_v4_lists_unlike(const int* __restrict__ lists, const int* __restrict__ starts, int* __restrict__ unlike, int requests, int cards, int layers, int rows, int top_k) {
    __shared__ int all;
    if (threadIdx.x == 0) all = 0;
    __syncthreads();
    const int live = starts[requests];
    const long long of_card = (long long)layers * rows * top_k;
    int mine = 0;
    for (long long i = threadIdx.x; i < of_card; i += 1024) {
        if (i / top_k % rows >= live) continue;
        for (int c = 1; c < cards; c++) mine += lists[c * of_card + i] != lists[i];
    }
    if (mine) atomicAdd(&all, mine);
    __syncthreads();
    if (threadIdx.x == 0) unlike[0] = all;
}
