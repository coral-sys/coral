// One instance of a template of vLLM v0.34.0, named so that the compiler makes it: the best 512 of a row by a cluster of 8 blocks.
// Not a file of theirs: csrc/cooperative_topk.cu and csrc/topk.cu name the same instances among others, each beside the host code that launches it.
#include "cooperative_topk.cuh"

static void __instantiate_kernel() {
    [[maybe_unused]] auto ptr = reinterpret_cast<void*>(&vllm::cooperative::cooperative_topk_cs8<512, float>);
}
