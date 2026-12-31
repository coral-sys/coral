// The by-value Params layouts of the sm90-fa3 entries, from the pinned compiler. A host program, never shipped or
// loaded: tools/kbuild/cuda_rebuild.py builds it in the nvcc image toolchains.json pins (the entries' flags and defines)
// and runs it.
// For each entry it prints, as JSON, the layout nvcc gives that instantiation's Params: size, alignment, and every
// leaf field's path, kind, offset and size, walked through CuTe's tuples. The builder turns that into each entry's
// field table, structs/<entry>.fields (what the clean reader reads for a b<n> parameter), so no offset is written by
// hand.
// Each configuration repeats the type computation of run_flash_fwd (flash_fwd_launch_template.h) or
// run_flash_fwd_combine (flash_fwd_combine_launch_template.h) at the entry's template arguments. The scheduler-metadata
// kernel (prepare_varlen_num_blocks_kernel) takes no Params struct but two by-value cutlass::FastDivmod parameters,
// blockm_divmod and blockn_divmod: its table names each leaf's own parameter.
#include "flash_fwd_launch_template.h"
#include "flash_fwd_combine_launch_template.h"
#include <cstdio>
#include <set>
#include <string>
#include <vector>
#include <type_traits>
namespace {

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

// ---- the leaf walk -------------------------------------------------------------------------------------------------

struct Leaf {
    std::string path, kind;
    size_t offset, size;
};

template <class T>
concept HasTmaDesc = requires(T t) { t.tma_desc_; t.aux_params_; };

template <class T>
void walk(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, T const& x);

template <class T, size_t... I>
void walk_tuple(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, T const& x,
            std::index_sequence<I...>) {
    (walk(out, path + "." + std::to_string(I), base, cute::get<I>(x)), ...);
}

template <class T>
void walk(std::vector<Leaf>& out, std::string const& path, unsigned char const* base, T const& x) {
    size_t const off = size_t(reinterpret_cast<unsigned char const*>(&x) - base);
    if constexpr (cute::is_static<T>::value && std::is_empty_v<T>) {
        // A compile-time constant (cute::C<N>, a static layout or swizzle): no bytes.
    } else if constexpr (std::is_enum_v<T>) {
        out.push_back({path, "enum", off, sizeof(T)});
    } else if constexpr (std::is_same_v<T, bool>) {
        out.push_back({path, "bool", off, sizeof(T)});
    } else if constexpr (std::is_same_v<T, float>) {
        out.push_back({path, "f32", off, sizeof(T)});
    } else if constexpr (std::is_integral_v<T>) {
        out.push_back({path, std::is_signed_v<T> ? "int" : "uint", off, sizeof(T)});
    } else if constexpr (std::is_pointer_v<T> || std::is_same_v<T, std::nullptr_t>) {
        out.push_back({path, "ptr", off, sizeof(T)});
    } else if constexpr (std::is_same_v<T, cutlass::FastDivmod>) {
        ALL_OF(x, divisor, multiplier, shift_right)
        walk(out, path + ".divisor", base, x.divisor);
        walk(out, path + ".multiplier", base, x.multiplier);
        walk(out, path + ".shift_right", base, x.shift_right);
    } else if constexpr (std::is_same_v<T, dim3>) {
        ALL_OF(x, x_, y_, z_)
        walk(out, path + ".x", base, x.x);
        walk(out, path + ".y", base, x.y);
        walk(out, path + ".z", base, x.z);
    } else if constexpr (std::is_same_v<T, CUtensorMap>) {
        out.push_back({path, "tensormap", off, sizeof(T)});
    } else if constexpr (HasTmaDesc<T>) {
        // CuTe's TMA copy: the descriptor, then its auxiliary parameters, here all compile-time (the gmem strides are
        // static); the rest of the object, up to its 128-byte alignment, is padding.
        static_assert(cute::is_static<std::remove_cvref_t<decltype(x.aux_params_.g_stride_)>>::value,
                  "TMA auxiliary parameters with run-time values: walk them");
        walk(out, path + ".tma_desc", base, x.tma_desc_);
        walk(out, path + ".g_stride", base, x.aux_params_.g_stride_);
    } else if constexpr (cute::is_tuple<T>::value) {
        walk_tuple(out, path, base, x, std::make_index_sequence<cute::tuple_size<T>::value>{});
    } else {
        static_assert(sizeof(T) == 0, "a Params field of a kind the walk does not know: add it");
    }
}

#define FIELD(part, unused, name) walk(out, #part "." #name, base, p.part.name);
// Every member of p.part, in order: the names give the fields, and ALL_OF refuses a list that is not the whole struct.
#define MEMBERS(part, ...) ALL_OF(p.part, __VA_ARGS__) EACH(FIELD, part, , __VA_ARGS__)

template <class P>
std::vector<Leaf> leaves(P const& p) {
    std::vector<Leaf> out;
    unsigned char const* base = reinterpret_cast<unsigned char const*>(&p);
    ALL_OF(p, mainloop, epilogue, hw_info, scheduler)
    // CollectiveMainloopFwdSm90::Params
    MEMBERS(mainloop, ptr_Q, shape_Q, stride_Q, shape_Q_packed, stride_Q_packed, ptr_K, shape_K, stride_K, ptr_V,
            headdim_v, stride_V, ptr_K_new, shape_K_new, stride_K_new, ptr_V_new, stride_V_new, ptr_Qv,
            stride_Qv, shape_Qv_packed, stride_Qv_packed, ptr_rotary_cos, shape_rotary, stride_rotary_cos,
            ptr_rotary_sin, stride_rotary_sin, is_rotary_interleaved, ptr_pagetable, shape_pagetable,
            stride_pagetable, page_size_divmod, blockN_per_page_size_divmod, qhead_per_khead_divmod, tma_load_Q,
            tma_load_K, tma_load_V, tma_load_K_new, tma_load_V_new, tma_load_Qv, softmax_scale_log2,
            ptr_q_descale, ptr_k_descale, ptr_v_descale, stride_q_descale, stride_k_descale, stride_v_descale,
            softcap_val, window_size_left, window_size_right, num_splits, kv_batch_idx, cu_seqlens_q,
            cu_seqlens_k, cu_seqlens_k_new, seqused_q, seqused_k, leftpad_k, seqlens_rotary, ptr_S_aux,
            cp_world_size, cp_rank, cp_tot_seqused_k)
    // CollectiveEpilogueFwd::Params
    MEMBERS(epilogue, ptr_O, shape_O, stride_O, shape_O_packed, stride_O_packed, ptr_O_partial, stride_O_partial,
            stride_O_partial_packed, ptr_LSE, stride_LSE, shape_LSE_packed, stride_LSE_packed, ptr_LSE_partial,
            stride_LSE_partial, stride_LSE_partial_packed, qhead_per_khead_divmod, tma_store_O, cu_seqlens,
            seqused)
    // cutlass::KernelHardwareInfo
    MEMBERS(hw_info, device_id, sm_count, max_active_clusters, cluster_shape, cluster_shape_fallback)
    // VarlenDynamicPersistentTileScheduler::Params
    MEMBERS(scheduler, num_head, num_batch, qhead_per_khead, seqlen, head_divmod, nsplits_divmod,
            tile_count_semaphore, cu_seqlens, seqused, num_splits_dynamic_ptr, prepare_seqlen_q_ptr,
            varlen_batch_idx_ptr, num_nheads_in_l2_ptr)
    return out;
}

template <class P>
std::vector<Leaf> combine_leaves(P const& p) {
    std::vector<Leaf> out;
    unsigned char const* base = reinterpret_cast<unsigned char const*>(&p);
    ALL_OF(p, params, scheduler_params)
    MEMBERS(params, b, ptr_O_partial, shape_O_partial, stride_O_partial, ptr_LSE_partial, shape_LSE_partial,
            stride_LSE_partial, ptr_O, stride_O, ptr_LSE, stride_LSE, seqlen_divmod, head_divmod, cu_seqlens,
            seqused, num_splits_dynamic_ptr, varlen_batch_idx_ptr, semaphore_to_reset)
    MEMBERS(scheduler_params, b, num_heads, num_heads_kv, pack_gqa, cu_seqlens_q, seqused_q, prepare_seqlen_q_ptr,
            algo)
    return out;
}

}  // namespace

static bool first = true;
template <class P>
void emit(char const* entry, std::vector<Leaf> const& ls, char const* what = nullptr,
          std::vector<std::string> const* params = nullptr) {
    std::printf("%s\n  {\"entry\": \"%s\", \"size\": %zu, \"align\": %zu, ", first ? "" : ",", entry, sizeof(P), alignof(P));
    // Each struct parameter's bytes, given only because every member of each is in `ls` (fields_text of
    // cuda_rebuild.py writes the bytes no leaf has as padding).
    std::set<std::string> names{"params"};
    if (params) names = {params->begin(), params->end()};
    std::printf("\"sizes\": {");
    for (auto const& n : names) std::printf("%s\"%s\": %zu", n == *names.begin() ? "" : ", ", n.c_str(), sizeof(P));
    std::printf("}, ");
    if (what) std::printf("\"what\": \"%s\", ", what);
    std::printf("\"leaves\": [");
    first = false;
    for (size_t i = 0; i < ls.size(); ++i) {
        std::printf("%s\n    [\"%s\", \"%s\", %zu, %zu", i ? "," : "", ls[i].path.c_str(), ls[i].kind.c_str(), ls[i].offset, ls[i].size);
        if (params) std::printf(", \"%s\"", (*params)[i].c_str());
        std::printf("]");
    }
    std::printf("]}");
}

template <int kHeadDim, int kHeadDimV, bool Is_causal, bool Is_local, bool PagedKVNonTMA, bool PackGQA, bool Split, int kBlockH,
          bool HasQv = false, bool Use_one_mma_wg = false>
void attn(char const* entry) {
    using Element = cutlass::bfloat16_t;
    using ElementOut = cutlass::bfloat16_t;
    using ElementS = cutlass::bfloat16_t;
    constexpr bool Has_softcap = false, Varlen = true, AppendKV = false, OnlyQv = false, V_colmajor = false;
    constexpr int ClusterM = 1;
    static constexpr std::tuple<int, int, bool, bool> t = tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element), V_colmajor, PagedKVNonTMA, Has_softcap, Use_one_mma_wg);
    static constexpr int kBlockM = std::get<0>(t), kBlockN = std::get<1>(t);
    static constexpr bool MmaPV_is_RS = std::get<2>(t), IntraWGOverlap = std::get<3>(t);
    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using ClusterShape = cute::Shape<Int<ClusterM>, _1, _1>;
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm90<2, ClusterShape, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::Sm90, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, OnlyQv, MmaPV_is_RS, IntraWGOverlap, PackGQA, Split, V_colmajor, ElementS, kBlockH>;
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, cutlass::arch::Sm90, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, false, kBlockH>;
    using Scheduler = flash::VarlenDynamicPersistentTileScheduler<kBlockM, kBlockN, CollectiveMainloop::NumMmaThreads, CollectiveMainloop::NumProducerThreads, Split, PackGQA, true, Is_causal || Is_local, false, true>;
    using AttnKernel = flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;
    using P = typename AttnKernel::Params;
    P p{};
    emit<P>(entry, leaves(p));
}

template <int kBlockM, int kBlockK, int kLogMaxSplits>
void combine(char const* entry) {
    using CombineKernel = flash::FlashAttnFwdCombine<cute::Shape<Int<kBlockM>, Int<kBlockK>>, kLogMaxSplits, 256, 1, false, true, cutlass::bfloat16_t, float, cutlass::arch::Sm90>;
    using P = typename CombineKernel::Params;
    alignas(P) unsigned char buf[sizeof(P)] = {};
    P const& p = *reinterpret_cast<P const*>(buf);
    emit<P>(entry, combine_leaves(p));
}

// prepare_varlen_num_blocks_kernel's two by-value FastDivmod parameters (flash_prepare_scheduler.cu): each leaf at
// its offset inside its own parameter.
void prepare(char const* entry) {
    std::vector<Leaf> out;
    std::vector<std::string> params;  // each leaf's own parameter
    cutlass::FastDivmod d{};
    unsigned char const* base = reinterpret_cast<unsigned char const*>(&d);
    for (char const* name : {"blockm_divmod", "blockn_divmod"}) {
        walk(out, name, base, d);
        params.resize(out.size(), name);
    }
    emit<cutlass::FastDivmod>(entry, out, "FastDivmod parameters", &params);
}

int main() {
    std::printf("[");
    attn<192, 128, true, false, false, false, false, 1>("fa3_fwd_hd192_vd128_bf16_causal");
    attn<192, 128, false, false, false, false, false, 1>("fa3_fwd_hd192_vd128_bf16_full");
    attn<256, 256, true, false, true, true, true, 1>("fa3_fwd_hd256_bf16_paged_split_causal");
    attn<256, 256, false, false, true, true, true, 1>("fa3_fwd_hd256_bf16_paged_split_full");
    attn<256, 256, true, false, true, true, false, 8>("fa3_fwd_hd256_bf16_paged_causal_g8");
    attn<256, 256, false, false, true, true, false, 8>("fa3_fwd_hd256_bf16_paged_full_g8");
    // DeepSeek MLA decode (vLLM's FlashAttnMLAImpl.forward_mqa): q_pe and the rotary key (head dim 64), the absorbed
    // query as qv and the latent as v (head dim 512), split, paged without TMA, PackGQA.
    attn<64, 512, true, false, true, true, true, 1, true>("fa3_fwd_hd64_vd512_bf16_paged_split_causal");
    attn<64, 512, false, false, true, true, true, 1, true>("fa3_fwd_hd64_vd512_bf16_paged_split_full");
    // Llama 3.1 8B (32 query and 8 KV heads, head dim 128), paged without TMA, PackGQA; m64: one MMA warpgroup.
    attn<128, 128, true, false, true, true, true, 1, false, true>("fa3_fwd_hd128_bf16_paged_split_causal_m64");
    attn<128, 128, true, false, true, true, true, 1>("fa3_fwd_hd128_bf16_paged_split_causal");
    attn<128, 128, true, false, true, true, false, 1, false, true>("fa3_fwd_hd128_bf16_paged_causal_m64");
    attn<128, 128, true, false, true, true, false, 4>("fa3_fwd_hd128_bf16_paged_causal_g4");
    combine<8, 128, 5>("fa3_combine_bf16_k128_s32");
    combine<8, 128, 6>("fa3_combine_bf16_k128_s64");
    for (char const* e : {"fa3_prepare_varlen_w1", "fa3_prepare_varlen_w2", "fa3_prepare_varlen_w4",
                      "fa3_prepare_varlen_w8", "fa3_prepare_varlen_w16", "fa3_prepare_varlen_w32"}) {
        prepare(e);
    }
    std::printf("\n]\n");
    return 0;
}
