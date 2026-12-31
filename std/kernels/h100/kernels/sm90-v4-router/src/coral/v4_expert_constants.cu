// The whole numbers that DeepSeek-V4-Flash's experts read and no step changes (own; sm_90 library entry v4_expert_constants_i32). This kernel is this project's and not vLLM's,
// which keeps these tables on the card from its start. Here one launch at the head of a step writes them, so that the host sends none of them.
//   locks[i]   = 0                          for i < num_locks: Humming's blocks take turns by them, and each product needs them 0 and leaves them 0
//   own[e]     = e - from, or -1            for e < experts: the place of expert e among this GPU's, which has `count` of them from number `from` on
//   factors[e] = factor                     for e < count: the bits of an f32, by which each product multiplies expert e's numbers
// It reads no buffer. Grid 1, block 1024: a thread writes every 1024th word of each table.

extern "C" __global__ void __launch_bounds__(1024)
    coral_v4_expert_constants(int* __restrict__ locks, int* __restrict__ own, int* __restrict__ factors, int num_locks, int experts, int from, int count, int factor) {
    for (int i = threadIdx.x; i < num_locks; i += 1024) locks[i] = 0;
    for (int e = threadIdx.x; e < experts; e += 1024) own[e] = e >= from && e - from < count ? e - from : -1;
    for (int e = threadIdx.x; e < count; e += 1024) factors[e] = factor;
}
