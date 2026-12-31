// The experts that the rows of a step have chosen, as the kernels behind take them (own; sm_90 library entry v4_live_choices_i32). A captured step has a fixed number of rows, and those of no request choose
// experts too, from numbers that an earlier step left. vLLM takes them out where the router chooses, by a mask that its host makes at every step: such a row has no expert, -1. This launch does it by
// what a step of ours has, the rows at which its requests start, and holds each choice in range beside it, since on all cards but one it came over from another.
//
//   chosen[t * top_k + k] = ids[t * top_k + k]   where t < starts[requests], the rows in use, and the number is one of `experts`; else -1
// The kernels that count, order and sum the experts leave a number below 0 out (moe_align_sum_kernels.cu, moe_fused_mul_sum.py).
// Grid (rows), block 32; top_k is 32 at the most.

extern "C" __global__ void __launch_bounds__(32)
    coral_v4_live_choices(const int* __restrict__ ids, const int* __restrict__ starts, int* __restrict__ chosen, int requests, int top_k, int experts) {
    const int t = blockIdx.x, k = threadIdx.x;
    if (k >= top_k) return;
    const int id = ids[t * top_k + k];
    chosen[t * top_k + k] = t < starts[requests] && 0 <= id && id < experts ? id : -1;
}
