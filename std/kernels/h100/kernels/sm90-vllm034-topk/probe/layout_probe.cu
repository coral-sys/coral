// The by-value struct of the three cooperative kernels, from the pinned compiler. A host program, never shipped or loaded: tools/kbuild/cuda_rebuild.py builds it in the nvcc image that
// toolchains.json pins, with the entries' flags and include trees, runs it, and writes structs/<entry>.fields from what it prints: each field's path, kind, offset and size, as nvcc lays out
// vllm::cooperative::CooperativeTopKParams<512, float> (csrc/cooperative_topk.cuh). The structured binding compiles only with exactly one name a member, so no member can be left out.
#include "cooperative_topk.cuh"
#include <cstddef>
#include <cstdio>

namespace ct = vllm::cooperative;
using P = ct::CooperativeTopKParams<512, float>;

// What each launch asks the driver for (csrc/cooperative_topk.cu:94-102); the entries' specs repeat it.
static_assert(ct::kSmemSize8<float> == 156416, "the shared memory of a cluster of 8");
static_assert(ct::kSmemSize4<float> == 221952, "the shared memory of a cluster of 4");
static_assert(ct::kSmemSize2<float> == 221952, "the shared memory of a cluster of 2");

[[maybe_unused]] static void whole(P const& p) {
    [[maybe_unused]] auto const& [input, output, lengths, tie_ws, num_rows, stride] = p;
}

int main() {
    std::printf("[");
    char const* first = "";
    for (char const* e : {"topk_cs8_k512_f32", "topk_cs4_k512_f32", "topk_cs2_k512_f32"}) {
        std::printf("%s\n  {\"entry\": \"%s\", \"size\": %zu, \"align\": %zu, \"what\": \"CooperativeTopKParams struct\", \"sizes\": {\"params\": %zu}, \"leaves\": [", first, e, sizeof(P), alignof(P), sizeof(P));
#define LEAF(f, kind, end) std::printf("\n    [\"params." #f "\", \"" kind "\", %zu, %zu]" end, offsetof(P, f), sizeof(P::f));
        LEAF(input, "ptr", ",") LEAF(output, "ptr", ",") LEAF(lengths, "ptr", ",") LEAF(tie_ws, "ptr", ",") LEAF(num_rows, "uint", ",") LEAF(stride, "uint", "")
        std::printf("]}");
        first = ",";
    }
    std::printf("\n]\n");
    return 0;
}
