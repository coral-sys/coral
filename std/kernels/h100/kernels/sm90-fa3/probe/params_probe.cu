// The golden Params of the paged sm90-fa3 entries, from FA3's own host code. A host program, never shipped or loaded:
// probe/golden.sh builds it in the nvcc image toolchains.json pins (the entries' flags) and runs it; it prints
// probe/params.golden.json, which the tests of coral-kernel-h100 read.
//
// For a spread of vLLM paged varlen calls (FlashAttentionImpl.forward on H100: q [T, Hq, D], K and V pools
// [pages, 16, Hkv, D], cu_seqlens_q, seqused_k, an i32 block table, max_seqlen_q/k, the scale, causal, num_splits from
// the step, the scheduler metadata passed in) it holds:
// - fill_params: hopper/flash_api.cpp mha_fwd's setup of Flash_fwd_params (set_params_fprop, then the paged, split,
//   scheduler-metadata and out_accum steps), in mha_fwd's order;
// - params_of: run_flash_fwd (flash_fwd_launch_template.h) from its first line up to the kernel launch, copied line for
//   line; AttnKernel::to_underlying_arguments, FA3's and CUTLASS's code, builds the Params;
// - combine_of: run_flash_fwd_combine (flash_fwd_combine_launch_template.h) the same way.
// It prints each call's inputs, the Params bytes (every leaf on a zero image) and every cuTensorMapEncodeTiled call
// CuTe makes (recorded by this file's definition of that symbol, which writes a 128-byte tag in place of the
// descriptor: byte j of call k is (k * 16 + j) mod 256, so that the bytes of a descriptor in the printed Params say
// which call made it).
#include "flash_fwd_launch_template.h"
#include "flash_fwd_combine_launch_template.h"

#include <cstdint>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace {

// ---- cuTensorMapEncodeTiled, recorded ----------------------------------------------------------------------------

struct TmaCall {
    int type, rank;
    uint64_t addr;
    uint64_t dims[5], strides[5];
    uint32_t box[5], elem_strides[5];
    int interleave, swizzle, l2, oob;
};
std::vector<TmaCall> tma_calls;

}  // namespace

extern "C" CUresult CUDAAPI cuTensorMapEncodeTiled(
        CUtensorMap* map, CUtensorMapDataType type, cuuint32_t rank, void* addr, const cuuint64_t* dims,
        const cuuint64_t* strides, const cuuint32_t* box, const cuuint32_t* elem_strides, CUtensorMapInterleave il,
        CUtensorMapSwizzle sw, CUtensorMapL2promotion l2, CUtensorMapFloatOOBfill oob) {
    TmaCall c{};
    c.type = int(type);
    c.rank = int(rank);
    c.addr = uint64_t(reinterpret_cast<uintptr_t>(addr));
    for (cuuint32_t i = 0; i < rank && i < 5; ++i) {
        c.dims[i] = dims[i];
        c.box[i] = box[i];
        c.elem_strides[i] = elem_strides[i];
        if (i + 1 < rank) { c.strides[i] = strides[i]; }
    }
    c.interleave = int(il);
    c.swizzle = int(sw);
    c.l2 = int(l2);
    c.oob = int(oob);
    // The tag: byte j of call k's descriptor is (k * 16 + j) mod 256.
    unsigned char* m = reinterpret_cast<unsigned char*>(map);
    int const k = int(tma_calls.size());
    for (int j = 0; j < 128; ++j) { m[j] = static_cast<unsigned char>((k * 16 + j) & 0xff); }
    tma_calls.push_back(c);
    return CUDA_SUCCESS;
}

namespace {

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
        walk(out, path + ".divisor", base, x.divisor);
        walk(out, path + ".multiplier", base, x.multiplier);
        walk(out, path + ".shift_right", base, x.shift_right);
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

#define FIELD(part, name) walk(out, #part "." #name, base, p.part.name)

template <class P>
std::vector<Leaf> leaves(P const& p) {
    std::vector<Leaf> out;
    unsigned char const* base = reinterpret_cast<unsigned char const*>(&p);
    // mainloop (CollectiveMainloopFwdSm90::Params), in declaration order
    FIELD(mainloop, ptr_Q); FIELD(mainloop, shape_Q); FIELD(mainloop, stride_Q);
    FIELD(mainloop, shape_Q_packed); FIELD(mainloop, stride_Q_packed);
    FIELD(mainloop, ptr_K); FIELD(mainloop, shape_K); FIELD(mainloop, stride_K);
    FIELD(mainloop, ptr_V); FIELD(mainloop, headdim_v); FIELD(mainloop, stride_V);
    FIELD(mainloop, ptr_K_new); FIELD(mainloop, shape_K_new); FIELD(mainloop, stride_K_new);
    FIELD(mainloop, ptr_V_new); FIELD(mainloop, stride_V_new);
    FIELD(mainloop, ptr_Qv); FIELD(mainloop, stride_Qv); FIELD(mainloop, shape_Qv_packed);
    FIELD(mainloop, stride_Qv_packed);
    FIELD(mainloop, ptr_rotary_cos); FIELD(mainloop, shape_rotary); FIELD(mainloop, stride_rotary_cos);
    FIELD(mainloop, ptr_rotary_sin); FIELD(mainloop, stride_rotary_sin); FIELD(mainloop, is_rotary_interleaved);
    FIELD(mainloop, ptr_pagetable); FIELD(mainloop, shape_pagetable); FIELD(mainloop, stride_pagetable);
    FIELD(mainloop, page_size_divmod); FIELD(mainloop, blockN_per_page_size_divmod);
    FIELD(mainloop, qhead_per_khead_divmod);
    FIELD(mainloop, tma_load_Q); FIELD(mainloop, tma_load_K); FIELD(mainloop, tma_load_V);
    FIELD(mainloop, tma_load_K_new); FIELD(mainloop, tma_load_V_new); FIELD(mainloop, tma_load_Qv);
    FIELD(mainloop, softmax_scale_log2);
    FIELD(mainloop, ptr_q_descale); FIELD(mainloop, ptr_k_descale); FIELD(mainloop, ptr_v_descale);
    FIELD(mainloop, stride_q_descale); FIELD(mainloop, stride_k_descale); FIELD(mainloop, stride_v_descale);
    FIELD(mainloop, softcap_val); FIELD(mainloop, window_size_left); FIELD(mainloop, window_size_right);
    FIELD(mainloop, num_splits); FIELD(mainloop, kv_batch_idx);
    FIELD(mainloop, cu_seqlens_q); FIELD(mainloop, cu_seqlens_k); FIELD(mainloop, cu_seqlens_k_new);
    FIELD(mainloop, seqused_q); FIELD(mainloop, seqused_k); FIELD(mainloop, leftpad_k);
    FIELD(mainloop, seqlens_rotary); FIELD(mainloop, ptr_S_aux);
    FIELD(mainloop, cp_world_size); FIELD(mainloop, cp_rank); FIELD(mainloop, cp_tot_seqused_k);
    // epilogue (CollectiveEpilogueFwd::Params)
    FIELD(epilogue, ptr_O); FIELD(epilogue, shape_O); FIELD(epilogue, stride_O);
    FIELD(epilogue, shape_O_packed); FIELD(epilogue, stride_O_packed);
    FIELD(epilogue, ptr_O_partial); FIELD(epilogue, stride_O_partial); FIELD(epilogue, stride_O_partial_packed);
    FIELD(epilogue, ptr_LSE); FIELD(epilogue, stride_LSE); FIELD(epilogue, shape_LSE_packed);
    FIELD(epilogue, stride_LSE_packed);
    FIELD(epilogue, ptr_LSE_partial); FIELD(epilogue, stride_LSE_partial); FIELD(epilogue, stride_LSE_partial_packed);
    FIELD(epilogue, qhead_per_khead_divmod); FIELD(epilogue, tma_store_O);
    FIELD(epilogue, cu_seqlens); FIELD(epilogue, seqused);
    // hw_info (cutlass::KernelHardwareInfo)
    FIELD(hw_info, device_id); FIELD(hw_info, sm_count); FIELD(hw_info, max_active_clusters);
    FIELD(hw_info, cluster_shape.x); FIELD(hw_info, cluster_shape.y); FIELD(hw_info, cluster_shape.z);
    FIELD(hw_info, cluster_shape_fallback.x); FIELD(hw_info, cluster_shape_fallback.y);
    FIELD(hw_info, cluster_shape_fallback.z);
    // scheduler (VarlenDynamicPersistentTileScheduler::Params)
    FIELD(scheduler, num_head); FIELD(scheduler, num_batch); FIELD(scheduler, qhead_per_khead);
    FIELD(scheduler, seqlen); FIELD(scheduler, head_divmod); FIELD(scheduler, nsplits_divmod);
    FIELD(scheduler, tile_count_semaphore); FIELD(scheduler, cu_seqlens); FIELD(scheduler, seqused);
    FIELD(scheduler, num_splits_dynamic_ptr); FIELD(scheduler, prepare_seqlen_q_ptr);
    FIELD(scheduler, varlen_batch_idx_ptr); FIELD(scheduler, num_nheads_in_l2_ptr);
    return out;
}


template <class P>
std::vector<Leaf> combine_leaves(P const& p) {
    std::vector<Leaf> out;
    unsigned char const* base = reinterpret_cast<unsigned char const*>(&p);
    FIELD(params, b); FIELD(params, ptr_O_partial); FIELD(params, shape_O_partial); FIELD(params, stride_O_partial);
    FIELD(params, ptr_LSE_partial); FIELD(params, shape_LSE_partial); FIELD(params, stride_LSE_partial);
    FIELD(params, ptr_O); FIELD(params, stride_O); FIELD(params, ptr_LSE); FIELD(params, stride_LSE);
    FIELD(params, seqlen_divmod); FIELD(params, head_divmod);
    FIELD(params, cu_seqlens); FIELD(params, seqused); FIELD(params, num_splits_dynamic_ptr);
    FIELD(params, varlen_batch_idx_ptr); FIELD(params, semaphore_to_reset);
    FIELD(scheduler_params, b); FIELD(scheduler_params, num_heads); FIELD(scheduler_params, num_heads_kv);
    FIELD(scheduler_params, pack_gqa); FIELD(scheduler_params, cu_seqlens_q); FIELD(scheduler_params, seqused_q);
    FIELD(scheduler_params, prepare_seqlen_q_ptr); FIELD(scheduler_params, algo);
    return out;
}


void hex(std::string& s, unsigned char const* p, size_t n) {
    static char const* d = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
}


// ---- one vLLM paged call ------------------------------------------------------------------------------------------

struct Call {
    int device, num_sm, b, total_q, num_pages, width, max_seqlen_q, max_seqlen_k, causal, num_splits, hq, hkv, d;
    float softmax_scale;
    uint64_t q, k, v, out, lse, cu_seqlens_q, seqused_k, page_table, sched, oaccum, lseaccum;
};

int round_multiple(int x, int m) { return (x + m - 1) / m * m; }
constexpr int kPrepareMaxBatches1Cta = 992;  // flash_api.cpp PREPARE_VARLEN_MAX_BATCHES_1CTA

// mha_fwd (flash_api.cpp) for the call: q [total_q, hq, d], K and V pools [num_pages, 16, hkv, d], out [total_q, hq,
// d], all contiguous; block table [b, width] contiguous; window (-1, -1) as vLLM passes for full attention.
void fill_params(Call const& a, Flash_fwd_params& params) {
    params = {};
    int const batch_size = a.b, seqlen_q = a.max_seqlen_q, seqlen_k = a.max_seqlen_k;
    int const num_heads = a.hq, num_heads_k = a.hkv, head_size = a.d, head_size_v = a.d, page_size = 16;
    bool is_causal = a.causal != 0;
    int window_size_left = -1, window_size_right = -1;
    if (window_size_left >= seqlen_k - 1) { window_size_left = -1; }
    if (window_size_right >= seqlen_q - 1) { window_size_right = -1; }
    if (seqlen_q == 1 && window_size_left == -1 && window_size_right == -1) {
        if ((head_size <= 64 || head_size > 128) /* paged */) { is_causal = false; }
    }
    if (is_causal) { window_size_right = 0; }
    is_causal = window_size_left < 0 && window_size_right == 0;
    // set_params_fprop
    params.is_bf16 = true;
    params.is_e4m3 = false;
    params.q_ptr = reinterpret_cast<void*>(a.q);
    params.k_ptr = reinterpret_cast<void*>(a.k);
    params.v_ptr = reinterpret_cast<void*>(a.v);
    params.q_row_stride = int64_t(num_heads) * head_size;
    params.k_row_stride = int64_t(num_heads_k) * head_size;
    params.v_row_stride = int64_t(num_heads_k) * head_size;
    params.q_head_stride = head_size;
    params.k_head_stride = head_size;
    params.v_head_stride = head_size;
    params.v_dim_stride = 1;
    params.o_ptr = reinterpret_cast<void*>(a.out);
    params.o_row_stride = int64_t(num_heads) * head_size_v;
    params.o_head_stride = head_size_v;
    // cu_seqlens_k is null: the K and V batch strides are the page strides.
    params.k_batch_stride = int64_t(page_size) * num_heads_k * head_size;
    params.v_batch_stride = int64_t(page_size) * num_heads_k * head_size;
    params.cu_seqlens_q = reinterpret_cast<int*>(a.cu_seqlens_q);
    params.cu_seqlens_k = nullptr;
    params.seqused_q = nullptr;
    params.seqused_k = reinterpret_cast<int*>(a.seqused_k);
    params.softmax_lse_ptr = reinterpret_cast<void*>(a.lse);
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = round_multiple(seqlen_q, 128);
    params.seqlen_k_rounded = round_multiple(seqlen_k, 128);
    params.d = head_size;
    params.d_rounded = head_size <= 64 ? 64 : head_size <= 96 ? 96 : head_size <= 128 ? 128 : head_size <= 192 ? 192 : 256;
    params.scale_softmax = a.softmax_scale;
    params.softcap = 0.f;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = uint8_t(255);
    params.rp_dropout = 1.f;
    params.is_causal = window_size_left < 0 && window_size_right == 0;
    params.is_local = (window_size_left >= 0 || window_size_right >= 0) && !params.is_causal;
    if (window_size_left < 0 && window_size_right >= 0) { window_size_left = seqlen_k - 1; }
    if (window_size_left >= 0 && window_size_right < 0) { window_size_right = seqlen_q - 1; }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.arch = 90;
    params.num_sm = a.num_sm;
    // mha_fwd after set_params_fprop
    params.total_q = a.total_q;
    params.total_k = batch_size * page_size;
    params.b_k = batch_size;  // page_table.size(0)
    params.dv = head_size_v;
    params.dv_rounded = params.d_rounded;
    params.page_table = reinterpret_cast<int*>(a.page_table);
    params.page_table_batch_stride = a.width;
    params.page_size = page_size;
    params.num_pages = a.num_pages;
    bool const use_prepare_varlen = true;
    params.prepare_varlen_pdl = use_prepare_varlen && params.b <= kPrepareMaxBatches1Cta;
    params.num_splits_dynamic_ptr = reinterpret_cast<int*>(1);
    params.pagedkv_tma = false;  // page_size 16 is not a multiple of kBlockN (get_pagedkv_tma)
    params.num_splits = a.num_splits;
    params.pack_gqa = true;      // paged without TMA (get_pack_gqa), and PACKGQA_ONLY with d == dv
    bool const use_dynamic_split = use_prepare_varlen && params.b <= kPrepareMaxBatches1Cta && params.num_splits > 1;
    if (use_prepare_varlen && params.b > kPrepareMaxBatches1Cta) { params.num_splits = 1; }
    bool const scheduler_needs_semaphore = true;
    params.varlen_sort_batches = false;
    params.head_swizzle = params.is_causal || params.is_local;
    int b_rounded = round_multiple(params.b, 4);
    int num_prepare_batch_vectors = use_prepare_varlen ? 1 : 0;
    if (use_dynamic_split) { num_prepare_batch_vectors += 1; }
    if (params.varlen_sort_batches) { num_prepare_batch_vectors += 1; }
    if (params.head_swizzle) { num_prepare_batch_vectors += 1; }
    int sort_offset = b_rounded * (use_dynamic_split ? 2 : 1);
    int head_swizzle_offset = b_rounded * (num_prepare_batch_vectors - 1);
    int tile_count_semaphore_offset = b_rounded * num_prepare_batch_vectors;
    params.skip_scheduler_metadata_computation = true;
    int* const md = reinterpret_cast<int*>(a.sched);
    params.prepare_seqlen_q_ptr = use_prepare_varlen ? md : nullptr;
    params.num_splits_dynamic_ptr = use_prepare_varlen && use_dynamic_split ? md + b_rounded : nullptr;
    params.varlen_batch_idx_ptr = use_prepare_varlen && params.varlen_sort_batches ? md + sort_offset : nullptr;
    params.num_nheads_in_l2_ptr = use_prepare_varlen && params.head_swizzle ? md + head_swizzle_offset : nullptr;
    params.tile_count_semaphore = scheduler_needs_semaphore ? md + tile_count_semaphore_offset : nullptr;
    params.tile_count_semaphore_offset = tile_count_semaphore_offset;
    params.rotary_dim = 0;
    if (params.num_splits > 1) {
        params.is_fp32 = false;
        params.oaccum_ptr = reinterpret_cast<void*>(a.oaccum);
        params.softmax_lseaccum_ptr = reinterpret_cast<void*>(a.lseaccum);
        params.oaccum_split_stride = int64_t(num_heads) * a.total_q * head_size_v;
        params.oaccum_row_stride = head_size_v;
        params.oaccum_head_stride = int64_t(a.total_q) * head_size_v;
        params.lseaccum_split_stride = int64_t(num_heads) * a.total_q;
        params.lseaccum_head_stride = a.total_q;
    }
    params.cp_world_size = 1;
    params.cp_rank = 0;
}

std::string call_json(Call const& a) {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
        "{\"device\":%d,\"num_sm\":%d,\"b\":%d,\"total_q\":%d,\"num_pages\":%d,\"width\":%d,\"max_seqlen_q\":%d,"
        "\"max_seqlen_k\":%d,\"causal\":%d,\"num_splits\":%d,\"hq\":%d,\"hkv\":%d,\"d\":%d,\"softmax_scale_bits\":%u,"
        "\"q\":%llu,\"k\":%llu,\"v\":%llu,\"out\":%llu,\"lse\":%llu,\"cu_seqlens_q\":%llu,\"seqused_k\":%llu,"
        "\"page_table\":%llu,\"sched\":%llu,\"oaccum\":%llu,\"lseaccum\":%llu}",
        a.device, a.num_sm, a.b, a.total_q, a.num_pages, a.width, a.max_seqlen_q, a.max_seqlen_k, a.causal, a.num_splits,
        a.hq, a.hkv, a.d, *reinterpret_cast<uint32_t const*>(&a.softmax_scale), (unsigned long long)a.q,
        (unsigned long long)a.k, (unsigned long long)a.v, (unsigned long long)a.out, (unsigned long long)a.lse,
        (unsigned long long)a.cu_seqlens_q, (unsigned long long)a.seqused_k, (unsigned long long)a.page_table,
        (unsigned long long)a.sched, (unsigned long long)a.oaccum, (unsigned long long)a.lseaccum);
    return buf;
}

bool first_case = true;

template <class P>
void emit_case(char const* entry, std::string const& call, P const& kp, std::vector<Leaf> const& ls, dim3 grid,
               int shared) {
    std::vector<unsigned char> image(sizeof(P), 0);
    for (Leaf const& l : ls) {
        std::memcpy(image.data() + l.offset, reinterpret_cast<unsigned char const*>(&kp) + l.offset, l.size);
    }
    std::string bytes;
    hex(bytes, image.data(), image.size());
    std::printf("%s\n  {\"entry\":\"%s\",\"call\":%s,\"grid\":[%u,%u,%u],\"shared\":%d,\"tma\":[",
                first_case ? "" : ",", entry, call.c_str(), grid.x, grid.y, grid.z, shared);
    for (size_t i = 0; i < tma_calls.size(); ++i) {
        TmaCall const& c = tma_calls[i];
        std::printf("%s{\"type\":%d,\"rank\":%d,\"addr\":%llu,\"dims\":[", i ? "," : "", c.type, c.rank,
                    (unsigned long long)c.addr);
        for (int j = 0; j < c.rank; ++j) { std::printf("%s%llu", j ? "," : "", (unsigned long long)c.dims[j]); }
        std::printf("],\"strides\":[");
        for (int j = 0; j + 1 < c.rank; ++j) { std::printf("%s%llu", j ? "," : "", (unsigned long long)c.strides[j]); }
        std::printf("],\"box\":[");
        for (int j = 0; j < c.rank; ++j) { std::printf("%s%u", j ? "," : "", c.box[j]); }
        std::printf("],\"elem_strides\":[");
        for (int j = 0; j < c.rank; ++j) { std::printf("%s%u", j ? "," : "", c.elem_strides[j]); }
        std::printf("],\"interleave\":%d,\"swizzle\":%d,\"l2\":%d,\"oob\":%d}", c.interleave, c.swizzle, c.l2, c.oob);
    }
    std::printf("],\"params_hex\":\"%s\"}", bytes.c_str());
    first_case = false;
}

template <int Arch, int kHeadDim, int kHeadDimV, int ClusterM, typename Element, typename ElementOut,
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool PagedKVNonTMA, bool AppendKV, bool HasQv, bool OnlyQv,
          bool PackGQA, bool Split, bool V_colmajor, bool Use_one_mma_wg, int kBlockH=1>
void params_of(Flash_fwd_params &params, int dev, char const* entry, std::string const& call_json) {
    static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;
    static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;
    using ArchTag = std::conditional_t<Arch >= 90, cutlass::arch::Sm90, cutlass::arch::Sm80>;
    using ElementS = cutlass::bfloat16_t;
    static constexpr std::tuple<int, int, bool, bool> kBlockMN_RS_IntraWGOverlap = tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element) /*element_size*/, V_colmajor, PagedKVNonTMA, Has_softcap, Use_one_mma_wg);
    static constexpr int kBlockM = std::get<0>(kBlockMN_RS_IntraWGOverlap);
    static constexpr int kBlockN = std::get<1>(kBlockMN_RS_IntraWGOverlap);
    static constexpr bool MmaPV_is_RS = std::get<2>(kBlockMN_RS_IntraWGOverlap);
    static constexpr bool IntraWGOverlap = std::get<3>(kBlockMN_RS_IntraWGOverlap);
    static constexpr int kStages = 2;
    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using ClusterShape = cute::Shape<Int<ClusterM>, _1, _1>;
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm90<kStages, ClusterShape, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::Sm90, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, OnlyQv, MmaPV_is_RS, IntraWGOverlap, PackGQA, Split, V_colmajor, ElementS, kBlockH>;
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV, kBlockH>;
    static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
    static constexpr bool LPT = Is_causal || Is_local;
    static constexpr bool Sort = false;
    using Scheduler = flash::VarlenDynamicPersistentTileScheduler<kBlockM, kBlockN, CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, true /*WarpSpecialized*/, LPT, Sort, true /*Prepared*/>;
    using AttnKernel = flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;

    bool const is_varlen_q = params.cu_seqlens_q;
    bool const is_varlen_k = params.cu_seqlens_k;
    bool const is_varlen_k_new = params.cu_seqlens_knew;
    int seqlen_q = !is_varlen_q ? params.seqlen_q : params.total_q;
    int batch_q = !is_varlen_q ? params.b : 1;
    int batch_k = !is_varlen_k ? (params.kv_batch_idx ? params.b_k : params.b) : 1;
    typename CollectiveMainloop::StrideV v_strides =
        cute::conditional_return<!V_colmajor>(
            make_stride(params.v_row_stride, _1{}, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0),
            make_stride(_1{}, params.v_dim_stride, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0));
    typename CollectiveMainloop::Arguments mainloop_args {
        static_cast<Element const*>(params.q_ptr),
        {seqlen_q, params.d, params.h, batch_q},  // shape_Q
        {params.q_row_stride, _1{}, params.q_head_stride, !is_varlen_q ? params.q_batch_stride : 0},  // stride_Q
        static_cast<Element*>(params.k_ptr),
        {!params.page_table ? (!is_varlen_k ? params.seqlen_k : params.total_k) : params.page_size,
         params.d, params.h_k, !params.page_table ? batch_k : params.num_pages},  // shape_K
        {params.k_row_stride, _1{}, params.k_head_stride, !is_varlen_k ? params.k_batch_stride : 0},  // stride_K
        static_cast<Element*>(params.v_ptr),
        params.dv,  // headdim_v
        v_strides,  // stride_V
        static_cast<Element const*>(params.knew_ptr),
        {!is_varlen_k_new ? params.seqlen_knew : params.total_knew, params.d, params.h_k, !is_varlen_k_new ? params.b : 1},  // shape_K_new
        {params.knew_row_stride, _1{}, params.knew_head_stride, !is_varlen_k_new ? params.knew_batch_stride : 0},  // stride_K_new
        static_cast<Element const*>(params.vnew_ptr),
        {params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0}, // stride_V_new
        static_cast<Element const*>(params.qv_ptr),
        {params.qv_row_stride, _1{}, params.qv_head_stride, !is_varlen_q ? params.qv_batch_stride : 0},  // stride_Qv
        static_cast<Element const*>(params.rotary_cos_ptr),
        {params.seqlen_k, params.rotary_dim / 2},  // shape_rotary, the seqlen shape doesn't matter
        {params.rotary_dim / 2, _1{}},  // stride_rotary_cos
        static_cast<Element const*>(params.rotary_sin_ptr),
        {params.rotary_dim / 2, _1{}},  // stride_rotary_sin
        params.is_rotary_interleaved,
        params.page_table,
        {params.kv_batch_idx ? params.b_k : params.b, !params.page_table ? 0 : params.seqlen_k / params.page_size}, // shape_page_table
        {params.page_table_batch_stride, _1{}},  // stride_page_table
        params.scale_softmax,
        params.q_descale_ptr, params.k_descale_ptr, params.v_descale_ptr,
        {params.q_descale_batch_stride, params.q_descale_head_stride},
        {params.k_descale_batch_stride, params.k_descale_head_stride},
        {params.v_descale_batch_stride, params.v_descale_head_stride},
        params.window_size_left, params.window_size_right,
        params.softcap,
        params.num_splits,
        params.kv_batch_idx,
        params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
        params.seqused_q, params.seqused_k,
        params.leftpad_k, params.seqlens_rotary,
        static_cast<ElementS const*>(params.s_aux_ptr),
        params.cp_world_size, params.cp_rank, params.cp_tot_seqused_k
    };
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<ElementOut*>(params.o_ptr),
        {seqlen_q, params.dv, params.h, batch_q, params.num_splits},  // shape_O
        {params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0, 0}, // stride_O
        static_cast<float*>(params.oaccum_ptr),
        {params.oaccum_row_stride, _1{}, params.oaccum_head_stride, !is_varlen_q ? params.oaccum_batch_stride : 0, params.oaccum_split_stride}, // stride_O_partial
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, 0},  // stride_LSE
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, params.h * seqlen_q * batch_q},  // stride_LSE_partial
        params.h_k,
        params.cu_seqlens_q, params.seqused_q
    };
    int qhead_per_khead = !PackGQA ? 1 : cutlass::ceil_div(params.h, params.h_k);
    int num_blocks_m = cutlass::ceil_div(params.seqlen_q * qhead_per_khead, get<0>(TileShape_MNK{}));
    num_blocks_m = cutlass::round_up(num_blocks_m, size<0>(ClusterShape{}));
    typename flash::TileSchedulerArguments scheduler_args {
        num_blocks_m, !PackGQA ? params.h : params.h_k, params.b, params.num_splits,
        params.h / params.h_k,
        params.seqlen_q,
        params.seqlen_k, params.d, params.dv, sizeof(Element),
        params.tile_count_semaphore, params.cu_seqlens_q, params.seqused_q,
        params.num_splits_dynamic_ptr,
        params.prepare_seqlen_q_ptr,
        params.varlen_batch_idx_ptr,
        params.num_nheads_in_l2_ptr,
        params.cp_world_size,
        params.cp_rank,
    };
    int device = dev;
    tma_calls.clear();
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
        mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
    });
    emit_case(entry, call_json, kernel_params, leaves(kernel_params), AttnKernel::get_grid_shape(kernel_params),
              int(AttnKernel::SharedStorageSize));
}

// run_flash_fwd_combine (flash_fwd_combine_launch_template.h) up to the launch, at run_mha_fwd_combine's choice for a bf16
// output of head dim V above 64 and at most 32 splits: kBlockM 8, kBlockK 128, kLogMaxSplits 5, varlen.
void combine_of(Flash_fwd_params params, std::string const& call_json) {
    params.is_bf16 = true;
    constexpr int kBlockM = 8, kBlockK = 128, kLogMaxSplits = 5;
    constexpr bool IsEvenK = false, Varlen = true;
    using Element = cutlass::bfloat16_t;
    using ElementPartial = float;
    using ArchTag = cutlass::arch::Sm90;
    using TileShape_MK = cute::Shape<Int<kBlockM>, Int<kBlockK>>;
    using CombineKernel = flash::FlashAttnFwdCombine<TileShape_MK, kLogMaxSplits, 256 /*kNThreads*/, 1 /*AlignmentLSE*/,
                                                     IsEvenK, Varlen, Element, ElementPartial, ArchTag>;
    typename CombineKernel::Arguments args {
        params.b,
        static_cast<ElementPartial const*>(params.oaccum_ptr),
        {!Varlen ? params.seqlen_q : params.total_q, params.dv, params.num_splits, params.h, !Varlen ? params.b : 1},  // shape_O_partial
        {params.oaccum_row_stride, _1{}, params.oaccum_split_stride, params.oaccum_head_stride, !Varlen ? params.oaccum_batch_stride : 0},  // stride_O_partial
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {!Varlen ? params.seqlen_q : params.total_q, params.num_splits, params.h, !Varlen ? params.b : 1},  // shape_LSE_partial
        {_1{}, params.lseaccum_split_stride, params.lseaccum_head_stride, !Varlen ? params.lseaccum_batch_stride : 0},  // stride_LSE_partial
        static_cast<Element*>(params.o_ptr),
        {params.o_row_stride, _1{}, params.o_head_stride, !Varlen ? params.o_batch_stride : 0},  // stride_O
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, !Varlen ? params.seqlen_q : params.total_q, !Varlen ? params.h * params.seqlen_q : 0},  // stride_LSE
        params.cu_seqlens_q, params.seqused_q, params.num_splits_dynamic_ptr, params.varlen_batch_idx_ptr, params.tile_count_semaphore
    };
    typename CombineKernel::SchedulerArguments scheduler_args  {
        params.b, params.seqlen_q, params.total_q, params.h, params.h_k, params.dv, params.pack_gqa,
        params.cu_seqlens_q, params.seqused_q, params.prepare_seqlen_q_ptr
    };
    typename CombineKernel::Params kernel_params = {
        CombineKernel::to_underlying_arguments(args),
        CombineKernel::TileScheduler::to_underlying_arguments(scheduler_args)
    };
    tma_calls.clear();
    emit_case("fa3_combine_bf16_k128_s32", call_json, kernel_params, combine_leaves(kernel_params),
              CombineKernel::TileScheduler::get_grid_shape(scheduler_args), int(CombineKernel::SharedStorageSize));
}

using bf = cutlass::bfloat16_t;

// ---- one vLLM dense varlen call (DeepSeek MLA prefill: the hd192 / vd128 entries) ---------------------------------

// FlashAttnPrefillBackend._flash_attn_varlen_diff_headdims (vllm/v1/attention/backends/mla/prefill/flash_attn.py): q
// [total_q, h, 192] and k [total_k, h, 192] contiguous, v [total_k, h, 128] at row stride v_row and head stride v_head
// (vLLM passes the v half of the kv_b_proj output: 4096 and 256 at 16 heads), cu_seqlens_q and cu_seqlens_k, no page
// table, no scheduler metadata, causal for new tokens and not causal for a context chunk, one split.
struct CallD {
    int device, num_sm, b, total_q, total_k, max_seqlen_q, max_seqlen_k, causal, h;
    int64_t v_row, v_head;
    float softmax_scale;
    uint64_t q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, sched;
};

void fill_dense(CallD const& a, Flash_fwd_params& params) {
    params = {};
    int const batch_size = a.b, seqlen_q = a.max_seqlen_q, seqlen_k = a.max_seqlen_k;
    int const num_heads = a.h, num_heads_k = a.h, head_size = 192, head_size_v = 128;
    bool is_causal = a.causal != 0;
    int window_size_left = -1, window_size_right = -1;
    if (window_size_left >= seqlen_k - 1) { window_size_left = -1; }
    if (window_size_right >= seqlen_q - 1) { window_size_right = -1; }
    if (seqlen_q == 1 && window_size_left == -1 && window_size_right == -1) { is_causal = false; }  // not paged
    if (is_causal) { window_size_right = 0; }
    params.is_bf16 = true;
    params.is_e4m3 = false;
    params.q_ptr = reinterpret_cast<void*>(a.q);
    params.k_ptr = reinterpret_cast<void*>(a.k);
    params.v_ptr = reinterpret_cast<void*>(a.v);
    params.q_row_stride = int64_t(num_heads) * head_size;
    params.k_row_stride = int64_t(num_heads_k) * head_size;
    params.v_row_stride = a.v_row;
    params.q_head_stride = head_size;
    params.k_head_stride = head_size;
    params.v_head_stride = a.v_head;
    params.v_dim_stride = 1;
    params.o_ptr = reinterpret_cast<void*>(a.out);
    params.o_row_stride = int64_t(num_heads) * head_size_v;
    params.o_head_stride = head_size_v;
    params.cu_seqlens_q = reinterpret_cast<int*>(a.cu_seqlens_q);
    params.cu_seqlens_k = reinterpret_cast<int*>(a.cu_seqlens_k);
    params.seqused_q = nullptr;
    params.seqused_k = nullptr;
    params.softmax_lse_ptr = reinterpret_cast<void*>(a.lse);
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = round_multiple(seqlen_q, 128);
    params.seqlen_k_rounded = round_multiple(seqlen_k, 128);
    params.d = head_size;
    params.d_rounded = 192;
    params.scale_softmax = a.softmax_scale;
    params.softcap = 0.f;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = uint8_t(255);
    params.rp_dropout = 1.f;
    params.is_causal = window_size_left < 0 && window_size_right == 0;
    params.is_local = (window_size_left >= 0 || window_size_right >= 0) && !params.is_causal;
    if (window_size_left < 0 && window_size_right >= 0) { window_size_left = seqlen_k - 1; }
    if (window_size_left >= 0 && window_size_right < 0) { window_size_right = seqlen_q - 1; }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.arch = 90;
    params.num_sm = a.num_sm;
    params.total_q = a.total_q;
    params.total_k = a.total_k;
    params.b_k = batch_size;
    params.dv = head_size_v;
    params.dv_rounded = 128;
    params.page_table = nullptr;
    params.num_splits = 1;
    params.pack_gqa = false;  // h == h_k, and d != dv
    bool const use_prepare_varlen = true;
    params.prepare_varlen_pdl = use_prepare_varlen && params.b <= kPrepareMaxBatches1Cta;
    params.varlen_sort_batches = false;
    params.head_swizzle = params.is_causal || params.is_local;
    int b_rounded = round_multiple(params.b, 4);
    int num_prepare_batch_vectors = 1 + (params.head_swizzle ? 1 : 0);
    int head_swizzle_offset = b_rounded * (num_prepare_batch_vectors - 1);
    int tile_count_semaphore_offset = b_rounded * num_prepare_batch_vectors;
    int* const md = reinterpret_cast<int*>(a.sched);
    params.prepare_seqlen_q_ptr = md;
    params.num_splits_dynamic_ptr = nullptr;
    params.varlen_batch_idx_ptr = nullptr;
    params.num_nheads_in_l2_ptr = params.head_swizzle ? md + head_swizzle_offset : nullptr;
    params.tile_count_semaphore = md + tile_count_semaphore_offset;
    params.tile_count_semaphore_offset = tile_count_semaphore_offset;
    params.rotary_dim = 0;
    params.cp_world_size = 1;
    params.cp_rank = 0;
}

std::string calld_json(CallD const& a) {
    char buf[1024];
    std::snprintf(buf, sizeof buf,
        "{\"device\":%d,\"num_sm\":%d,\"b\":%d,\"total_q\":%d,\"total_k\":%d,\"max_seqlen_q\":%d,"
        "\"max_seqlen_k\":%d,\"causal\":%d,\"h\":%d,\"v_row\":%lld,\"v_head\":%lld,\"softmax_scale_bits\":%u,"
        "\"q\":%llu,\"k\":%llu,\"v\":%llu,\"out\":%llu,\"lse\":%llu,\"cu_seqlens_q\":%llu,\"cu_seqlens_k\":%llu,"
        "\"sched\":%llu}",
        a.device, a.num_sm, a.b, a.total_q, a.total_k, a.max_seqlen_q, a.max_seqlen_k, a.causal, a.h,
        (long long)a.v_row, (long long)a.v_head, *reinterpret_cast<uint32_t const*>(&a.softmax_scale),
        (unsigned long long)a.q, (unsigned long long)a.k, (unsigned long long)a.v, (unsigned long long)a.out,
        (unsigned long long)a.lse, (unsigned long long)a.cu_seqlens_q, (unsigned long long)a.cu_seqlens_k,
        (unsigned long long)a.sched);
    return buf;
}

// run_mha_fwd's dispatch for these calls: Arch 90, bf16, head dims 192 / 128, Varlen, not paged, no PackGQA (h ==
// h_k), one split, V row-major, kBlockH 1; the mask from is_causal.
void run_dense(CallD const& a) {
    Flash_fwd_params params;
    fill_dense(a, params);
    std::string const cj = calld_json(a);
    if (params.is_causal) {
        params_of<90, 192, 128, 1, bf, bf, true, false, false, true, false, false, false, false, false, false, false, false, 1>(
            params, a.device, "fa3_fwd_hd192_vd128_bf16_causal", cj);
    } else {
        params_of<90, 192, 128, 1, bf, bf, false, false, false, true, false, false, false, false, false, false, false, false, 1>(
            params, a.device, "fa3_fwd_hd192_vd128_bf16_full", cj);
    }
}

// run_mha_fwd's dispatch for these calls: Arch 90, bf16, head dim 256, PagedKVNonTMA, PackGQA, Varlen, V row-major,
// no softcap, Qv, append or cluster, Use_one_mma_wg false at head dim 256; Split from num_splits > 1; the mask from
// is_causal; kBlockH 1 when split, else PACK_GQA_BLOCK_SWITCH of hq / hkv.
void run(Call const& a) {
    Flash_fwd_params params;
    fill_params(a, params);
    std::string const cj = call_json(a);
    if (a.d != 256 || a.hq / a.hkv != 8) { std::fprintf(stderr, "unsupported call\n"); std::exit(1); }
    if (params.num_splits > 1) {
        if (params.is_causal) {
            params_of<90, 256, 256, 1, bf, bf, true, false, false, true, true, false, false, false, true, true, false, false, 1>(
                params, a.device, "fa3_fwd_hd256_bf16_paged_split_causal", cj);
        } else {
            params_of<90, 256, 256, 1, bf, bf, false, false, false, true, true, false, false, false, true, true, false, false, 1>(
                params, a.device, "fa3_fwd_hd256_bf16_paged_split_full", cj);
        }
        combine_of(params, cj);
    } else {
        if (!params.is_causal) { std::fprintf(stderr, "no one-split full entry\n"); std::exit(1); }
        params_of<90, 256, 256, 1, bf, bf, true, false, false, true, true, false, false, false, true, false, false, false, 8>(
            params, a.device, "fa3_fwd_hd256_bf16_paged_causal_g8", cj);
    }
}

}  // namespace

int main() {
    // A spread of calls: run counts (1 to 992 and past it), token totals, maximum lengths (1: FA3's switch to the
    // not-causal kernel), both head shapes (TP1 16/2, TP2 8/1), splits 32 and 1, distinct addresses and SM counts.
    std::vector<Call> cs;
    uint64_t const base = 0x7f0000000000ull;
    float const sc = 0.0625f;  // 1 / sqrt(256)
    auto add = [&](int dev, int sm, int b, int tq, int pages, int width, int mq, int mk, int causal, int splits, int hq,
                   int hkv, float scale, int salt) {
        uint64_t const s = base + uint64_t(salt) * 0x100000000ull;
        cs.push_back({dev, sm, b, tq, pages, width, mq, mk, causal, splits, hq, hkv, 256, scale, s + 0x00000000,
                      s + 0x10000000, s + 0x20000000, s + 0x30000000, s + 0x40000000, s + 0x50000000, s + 0x50010000,
                      s + 0x50020000, s + 0x50100000, s + 0x60000000, s + 0x70000000});
    };
    add(0, 132, 4, 64, 4096, 2048, 61, 32768, 1, 32, 16, 2, sc, 0);       // mixed: 3 decode rows and a 61-row prefill
    add(0, 132, 256, 256, 8192, 2048, 1, 32768, 1, 32, 16, 2, sc, 1);    // pure decode: the not-causal kernel
    add(1, 132, 8, 512, 2048, 512, 128, 8192, 1, 32, 8, 1, sc, 2);       // TP2
    add(0, 132, 2, 2048, 4096, 2048, 2000, 32768, 1, 1, 16, 2, sc, 3);   // a big prefill step: one split, g8
    add(0, 132, 1000, 1500, 9000, 64, 300, 1024, 1, 32, 16, 2, sc, 4);   // past 992 runs: FA3 forces one split
    add(2, 114, 37, 333, 777, 40, 100, 640, 1, 32, 8, 1, 0.07f, 5);      // odd sizes, another SM count and scale
    add(0, 132, 64, 64, 1024, 256, 1, 4096, 1, 32, 8, 1, sc, 6);         // TP2 pure decode
    add(0, 132, 3, 1024, 512, 128, 1000, 2048, 1, 1, 8, 1, sc, 7);       // TP2 one split
    std::printf("[");
    for (Call const& c : cs) { run(c); }
    // The hd192 / vd128 dense calls: new-token prompts (causal) and context chunks (not causal), with v strided as
    // vLLM passes it (row 4096, head 256 at 16 heads) and dense (row h x 128, head 128).
    std::vector<CallD> ds;
    float const sd = 0.0721687836f;  // 1 / sqrt(192)
    auto addd = [&](int b, int tq, int tk, int mq, int mk, int causal, int h, int64_t vr, int64_t vh, int salt) {
        uint64_t const s = base + uint64_t(salt) * 0x100000000ull;
        ds.push_back({0, 132, b, tq, tk, mq, mk, causal, h, vr, vh, sd, s + 0x00000000, s + 0x10000000,
                      s + 0x20000080, s + 0x30000000, s + 0x40000000, s + 0x50000000, s + 0x50010000, s + 0x50100000});
    };
    addd(1, 4096, 4096, 4096, 4096, 1, 16, 4096, 256, 20);     // one 4K prompt, vLLM's strided v
    addd(3, 1500, 1500, 1000, 1000, 1, 16, 4096, 256, 21);     // three prompts
    addd(2, 512, 8192, 256, 4096, 0, 16, 4096, 256, 22);       // a context chunk, not causal
    addd(1, 4096, 4096, 4096, 4096, 1, 16, 16 * 128, 128, 23);  // dense v
    addd(2, 512, 8192, 256, 4096, 0, 16, 16 * 128, 128, 24);   // dense v, context chunk
    addd(1, 2048, 2048, 2048, 2048, 1, 8, 8 * 128, 128, 25);   // 8 heads (TP2), dense v
    for (CallD const& c : ds) { run_dense(c); }
    std::printf("\n]\n");
    return 0;
}
