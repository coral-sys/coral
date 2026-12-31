// FlashMLA's attention for prompts with 64 heads over four rows of one request with 16 heads each: four.cuh is their phase1.cuh with 18 edited lines (UPSTREAM.toml has each), built as they build theirs. The launch is the contract's.
#include "four.cuh"

using Four = legacy::sm90::prefill::sparse_four::KernelTemplate<512, true>;
static_assert(sizeof(Four::SharedMemoryPlan) == 214480);

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&legacy::sm90::prefill::sparse_four::sparse_attn_fwd_kernel<Four>);
}
