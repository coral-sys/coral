// One instance of a template of vLLM v0.34.0, named so that the compiler makes it: the best 512 of a row by one block.
// Not a file of theirs: csrc/cooperative_topk.cu and csrc/topk.cu name the same instances among others, each beside the host code that launches it.
#include "persistent_topk.cuh"

static void __instantiate_kernel() {
    [[maybe_unused]] auto ptr = reinterpret_cast<void*>(&vllm::filtered_topk::FilteredTopKUnifiedKernel<float, int32_t, 4, 512, false, false>);
}
