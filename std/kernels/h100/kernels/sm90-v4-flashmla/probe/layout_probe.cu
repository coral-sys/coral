// The by-value struct layouts of flashmla_v4_sparse_h64, from the pinned compiler. A host program, never shipped or loaded: tools/kbuild/cuda_rebuild.py builds it in the nvcc
// image that toolchains.json pins, with the entry's flags and include trees, runs it, and writes structs/<entry>.fields from what it prints: each field's path, kind, offset and
// size, as nvcc lays out FlashMLA's csrc/params.h and the kernel's TmaParams. That type comes from the same expressions as KernelTemplate::run
// (csrc/cuda_kernels/legacy/sm90/decode/sparse/splitkv_mla.cuh); nothing is encoded or launched. Every member has a line: ALL_OF binds a struct's members by name, and the
// compiler refuses the probe when one is left out.
#include "cuda_kernels/legacy/sm90/decode/sparse/splitkv_mla.cuh"
#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
using namespace legacy::sm90::decode::sparse;

namespace {

struct Leaf {
    std::string path, kind;
    size_t offset, size;
    std::string param;
};

using Kernel = KernelTemplate<ModelType::V4, 64>;

// A template, so that nothing of it is compiled into the program: it is asked for its type alone.
template <typename Kernel>
auto tma_params_of(SparseAttnDecodeParams &params) {
    auto shape_Q = make_shape(params.h_q, params.d_qk, params.s_q, params.b);
    auto tma_Q = cute::make_tma_copy(SM90_TMA_LOAD{},
        make_tensor(make_gmem_ptr((bf16*)params.q), make_layout(shape_Q, make_stride(params.stride_q_h_q, _1{}, params.stride_q_s_q, params.stride_q_b))),
        typename Kernel::SmemLayoutQ{});
    typename Kernel::template TmaParams<decltype(shape_Q), decltype(tma_Q)> tp = {shape_Q, tma_Q, CUtensorMap{}};
    return tp;
}

// EACH(M, a, b, n1, n2, ..) is M(a, b, n1) M(a, b, n2) .., for up to 256 names.
#define PARENS ()
#define X1(...) X2(X2(X2(X2(__VA_ARGS__))))
#define X2(...) X3(X3(X3(X3(__VA_ARGS__))))
#define X3(...) X4(X4(X4(X4(__VA_ARGS__))))
#define X4(...) X5(X5(X5(X5(__VA_ARGS__))))
#define X5(...) __VA_ARGS__
#define EACH(M, a, b, ...) X1(EACH_1(M, a, b, __VA_ARGS__))
#define EACH_1(M, a, b, n, ...) M(a, b, n) __VA_OPT__(EACH_2 PARENS(M, a, b, __VA_ARGS__))
#define EACH_2() EACH_1
// ALL_OF(struct, names..): the structured binding compiles only with exactly one name a member, each name once.
#define ALL_OF(object, ...) { [[maybe_unused]] auto const& [__VA_ARGS__] = object; }

// A pointer is a `ptr`; elements_probe.cu, which takes this file in whole, says what it is to.
#ifndef POINTER_KIND
#define POINTER_KIND(T, member) "ptr"
#endif

template <class T>
std::string kind_of([[maybe_unused]] char const* member) {
    if constexpr (std::is_same_v<T, bool>) return "bool";
    else if constexpr (std::is_enum_v<T>) return kind_of<std::underlying_type_t<T>>(member);
    else if constexpr (std::is_same_v<T, float>) return "f32";
    // Not is_pointer: a `T* __restrict__` is none to it.
    else if constexpr (std::is_convertible_v<T, void const*> && !std::is_array_v<T>) return POINTER_KIND(T, member);
    else {
        static_assert(std::is_integral_v<T> && std::is_signed_v<T>, "a member of a kind the probe does not know: add it");
        return "int";
    }
}

#define FIELD(S, unused, f) ls.push_back({"params." #f, kind_of<std::remove_cv_t<decltype(S::f)>>(#f), offsetof(S, f), sizeof(S::f), "params"});
// Every member of struct S, in order: the names give the fields, and ALL_OF refuses a list that is not the whole struct.
#define MEMBERS(S, ...) [[maybe_unused]] auto whole = [](S const& s) ALL_OF(s, __VA_ARGS__); EACH(FIELD, S, , __VA_ARGS__)

bool first = true;

// `sizes`: each struct parameter's bytes, given only because every member of each is in `ls` (fields_text of
// cuda_rebuild.py writes the bytes no leaf has as padding).
void emit(char const* entry, std::vector<std::pair<char const*, size_t>> const& sizes, size_t align, char const* what,
          std::vector<Leaf> const& ls) {
    std::printf("%s\n  {\"entry\": \"%s\", \"size\": %zu, \"align\": %zu, \"what\": \"%s\", \"sizes\": {",
                first ? "" : ",", entry, sizes[0].second, align, what);
    for (size_t i = 0; i < sizes.size(); ++i)
        std::printf("%s\"%s\": %zu", i ? ", " : "", sizes[i].first, sizes[i].second);
    std::printf("}, \"leaves\": [");
    first = false;
    for (size_t i = 0; i < ls.size(); ++i)
        std::printf("%s\n    [\"%s\", \"%s\", %zu, %zu, \"%s\"]", i ? "," : "", ls[i].path.c_str(), ls[i].kind.c_str(),
                    ls[i].offset, ls[i].size, ls[i].param.c_str());
    std::printf("]}");
}

}  // namespace

int main() {
    std::printf("[");
    using D = SparseAttnDecodeParams;
    std::vector<Leaf> ls;
    MEMBERS(D, b, s_q, h_q, h_kv, d_qk, d_v, sm_scale, sm_scale_div_log2, num_blocks, page_block_size, topk, model_type, extra_model_type, q, kv, indices, topk_length,
            attn_sink, lse, out, extra_num_blocks, extra_page_block_size, extra_topk, extra_kv, extra_indices, extra_topk_length, stride_q_b, stride_q_s_q, stride_q_h_q,
            stride_kv_block, stride_kv_row, stride_indices_b, stride_indices_s_q, stride_lse_b, stride_lse_s_q, stride_o_b, stride_o_s_q, stride_o_h_q,
            stride_extra_kv_block, stride_extra_kv_row, stride_extra_indices_b, stride_extra_indices_s_q, num_sm, stream, enable_split_kv, lse_accum, o_accum,
            stride_lse_accum_split, stride_lse_accum_s_q, stride_o_accum_split, stride_o_accum_s_q, stride_o_accum_h_q, tile_scheduler_metadata_ptr, num_splits_ptr,
            num_sm_parts)
    using TP = decltype(tma_params_of<Kernel>(std::declval<D&>()));
    alignas(TP) static unsigned char buf[sizeof(TP)];
    TP* p = reinterpret_cast<TP*>(buf);
    auto at = [&](void const* a) { return (size_t)((unsigned char const*)a - buf); };
    auto t = [&](std::string path, char const* kind, size_t off, size_t size) { ls.push_back({"tma_params." + path, kind, off, size, "tma_params"}); };
    ALL_OF(*p, shape_Q, tma_Q, tensor_map_o)
    // shape_Q = (h_q, d_qk, s_q, b). The descriptor's aux_params_ member is empty.
    t("shape_Q.0", "int", at(&cute::get<0>(p->shape_Q)), 4); t("shape_Q.1", "int", at(&cute::get<1>(p->shape_Q)), 4);
    t("shape_Q.2", "int", at(&cute::get<2>(p->shape_Q)), 4); t("shape_Q.3", "int", at(&cute::get<3>(p->shape_Q)), 4);
    t("tma_Q.tma_desc", "tensormap", at(p->tma_Q.get_tma_descriptor()), 128);
    t("tensor_map_o", "tensormap", at(&p->tensor_map_o), 128);
    static_assert(sizeof(p->tma_Q.aux_params_) == 1, "the descriptor's aux params hold no runtime value");
    // What KernelTemplate::run asks the driver for; the entry's spec repeats it.
    static_assert(sizeof(Kernel::SharedMemoryPlan) == 208896, "the shared memory of a launch");
    emit("flashmla_v4_sparse_h64", {{"params", sizeof(D)}, {"tma_params", sizeof(TP)}}, alignof(D), "SparseAttnDecodeParams and TmaParams structs", ls);
    std::printf("\n]\n");
    return 0;
}
