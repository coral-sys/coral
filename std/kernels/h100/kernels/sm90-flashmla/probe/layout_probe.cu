// The by-value struct layouts of the sm90-flashmla entries, from the pinned compiler. A host program, never shipped or
// loaded: tools/kbuild/cuda_rebuild.py builds it in the nvcc image toolchains.json pins (the entries' flags, defines and
// include trees) and runs it, and writes each entry's field table, structs/<entry>.fields (what the clean reader reads
// for a b<n> parameter), so no offset is written by hand.
// It prints, as JSON, each entry's struct parameters: their size and alignment and every field's path, kind, offset and
// size, as nvcc lays out FlashMLA's csrc/params.h and, for the decode kernel's TmaParams, CuTe's TMA copy atoms. The
// TmaParams type comes from the same expressions as run_flash_splitkv_mla_kernel
// (csrc/cuda_kernels/legacy/sm90/decode/dense/splitkv_mla.cuh); nothing is encoded or launched. Every member has a
// line, the host-only cudaStream_t `stream` (read by no instruction) too: ALL_OF binds a struct's members by
// name, and the compiler refuses the probe when one is left out.
#include "cuda_kernels/legacy/sm90/decode/dense/splitkv_mla.cuh"
#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
using namespace legacy::sm90::decode::dense;

namespace {

struct Leaf {
    std::string path, kind;
    size_t offset, size;
    std::string param;
};

template <typename InputT, int HEAD_DIM_K>
auto tma_params_of(DenseAttnDecodeParams &params) {
    using T = Traits<InputT, HEAD_DIM_K>;
    auto shape_Q = make_shape(params.q_seq_per_hk, params.d, params.h_k, params.b);
    auto tma_Q = cute::make_tma_copy(SM90_TMA_LOAD{},
        make_tensor(make_gmem_ptr((InputT*)params.q_ptr), make_layout(shape_Q, make_stride(params.q_row_stride, _1{}, params.q_head_stride, params.q_batch_stride))),
        tile_to_shape(GMMA::Layout_K_SW128_Atom<InputT>{}, Shape<Int<T::BLOCK_SIZE_M>, Int<T::HEAD_DIM_K>>{}));
    auto shape_K = make_shape(Int<T::PAGE_BLOCK_SIZE>{}, Int<T::HEAD_DIM_K>{}, params.h_k, params.num_blocks);
    auto tma_K = cute::make_tma_copy(SM90_TMA_LOAD{},
        make_tensor(make_gmem_ptr((InputT*)params.k_ptr), make_layout(shape_K, make_stride(params.k_row_stride, _1{}, params.k_head_stride, params.k_batch_stride))),
        tile_to_shape(GMMA::Layout_K_SW128_Atom<InputT>{}, Layout<Shape<Int<T::PAGE_BLOCK_SIZE>, Int<64>>, Stride<Int<T::HEAD_DIM_K>, _1>>{}));
    auto shape_O = make_shape(params.q_seq_per_hk, params.d_v, params.h_k, params.b);
    auto tma_O = cute::make_tma_copy(SM90_TMA_STORE{},
        make_tensor(make_gmem_ptr((InputT*)params.o_ptr), make_layout(shape_O, make_stride(params.o_row_stride, _1{}, params.o_head_stride, params.o_batch_stride))),
        tile_to_shape(GMMA::Layout_K_SW128_Atom<InputT>{}, Shape<Int<T::BLOCK_SIZE_M>, Int<T::HEAD_DIM_V>>{}));
    TmaParams<decltype(shape_Q), decltype(tma_Q), decltype(shape_K), decltype(tma_K), decltype(shape_O), decltype(tma_O)> tp = {
        shape_Q, tma_Q, shape_K, tma_K, shape_O, tma_O};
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
    {
        using G = GetDecodeSchedMetaParams;
        std::vector<Leaf> ls;
        MEMBERS(G, b, s_q, block_size_topk, fixed_overhead_num_blocks, num_sm_parts, topk, extra_topk, topk_length,
                extra_topk_length, seqlens_k_ptr, tile_scheduler_metadata_ptr, num_splits_ptr, stream)
        emit("flashmla_sched_meta", {{"params", sizeof(G)}}, alignof(G), "GetDecodeSchedMetaParams struct", ls);
    }
    {
        using D = DenseAttnDecodeParams;
        std::vector<Leaf> ls;
        MEMBERS(D, b, s_q, q_seq_per_hk, d, d_v, h_q, h_k, num_blocks, q_head_per_hk, is_causal, scale_softmax,
                scale_softmax_log2, q_ptr, k_ptr, o_ptr, softmax_lse_ptr, q_batch_stride, k_batch_stride, o_batch_stride,
                q_row_stride, k_row_stride, o_row_stride, q_head_stride, k_head_stride, o_head_stride, block_table,
                block_table_batch_stride, page_block_size, seqlens_k_ptr, tile_scheduler_metadata_ptr, num_sm_parts,
                num_splits_ptr, total_num_splits, softmax_lseaccum_ptr, oaccum_ptr, stream)
        using TP = decltype(tma_params_of<cutlass::bfloat16_t, 576>(std::declval<DenseAttnDecodeParams&>()));
        alignas(TP) static unsigned char buf[sizeof(TP)];
        TP* p = reinterpret_cast<TP*>(buf);
        auto at = [&](void const* a) { return (size_t)((unsigned char const*)a - buf); };
        auto t = [&](std::string path, char const* kind, size_t off, size_t size) {
            ls.push_back({"tma_params." + path, kind, off, size, "tma_params"});
        };
        ALL_OF(*p, shape_Q, tma_Q, shape_K, tma_K, shape_O, tma_O)
        // shape_Q = (q_seq_per_hk, d, h_k, b); shape_K = (Int<64>, Int<576>, h_k, num_blocks), whose two static modes
        // take no bytes; shape_O = (q_seq_per_hk, d_v, h_k, b). The descriptors' aux_params_ members are empty.
        t("shape_Q.0", "int", at(&cute::get<0>(p->shape_Q)), 4); t("shape_Q.1", "int", at(&cute::get<1>(p->shape_Q)), 4);
        t("shape_Q.2", "int", at(&cute::get<2>(p->shape_Q)), 4); t("shape_Q.3", "int", at(&cute::get<3>(p->shape_Q)), 4);
        t("tma_Q.tma_desc", "tensormap", at(p->tma_Q.get_tma_descriptor()), 128);
        t("shape_K.2", "int", at(&cute::get<2>(p->shape_K)), 4); t("shape_K.3", "int", at(&cute::get<3>(p->shape_K)), 4);
        t("tma_K.tma_desc", "tensormap", at(p->tma_K.get_tma_descriptor()), 128);
        t("shape_O.0", "int", at(&cute::get<0>(p->shape_O)), 4); t("shape_O.1", "int", at(&cute::get<1>(p->shape_O)), 4);
        t("shape_O.2", "int", at(&cute::get<2>(p->shape_O)), 4); t("shape_O.3", "int", at(&cute::get<3>(p->shape_O)), 4);
        t("tma_O.tma_desc", "tensormap", at(p->tma_O.get_tma_descriptor()), 128);
        static_assert(sizeof(p->tma_Q.aux_params_) == 1 && sizeof(p->tma_K.aux_params_) == 1 &&
                          sizeof(p->tma_O.aux_params_) == 1,
                      "the descriptors' aux params hold no runtime value");
        emit("flashmla_decode_bf16_d576", {{"params", sizeof(D)}, {"tma_params", sizeof(TP)}}, alignof(D),
             "DenseAttnDecodeParams and TmaParams structs", ls);
    }
    {
        using C = CombineParams;
        std::vector<Leaf> ls;
        MEMBERS(C, b, s_q, h_q, d_v, lse, out, stride_lse_b, stride_lse_s_q, stride_o_b, stride_o_s_q, stride_o_h_q,
                lse_accum, o_accum, stride_lse_accum_split, stride_lse_accum_s_q, stride_o_accum_split,
                stride_o_accum_s_q, stride_o_accum_h_q, tile_scheduler_metadata_ptr, num_splits_ptr, num_sm_parts,
                attn_sink, stream)
        emit("flashmla_combine_bf16_s160", {{"params", sizeof(C)}}, alignof(C), "CombineParams struct", ls);
    }
    std::printf("\n]\n");
    return 0;
}
