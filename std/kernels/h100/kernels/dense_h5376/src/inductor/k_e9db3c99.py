
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 65536, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*i64', 'in_ptr3': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=132, cc=90, major=9, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__to_copy_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'tiling_scores': {'x': 0, 'r0_': 83886848}, 'kernel_num_gb': 0.167805184, 'kernel_flop': 0, 'backend_hash': '03172E6127E8FE10B6890F45680EE3C5F2D9396F1CBB9EB2BB227060CB2FDCA4', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__to_copy_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_view_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x0 = (xindex % 16)
    x1 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (4096 + r0_2 + 128*x0 + 8192*x1), xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tmp1 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp7 = (r0_2).to(tl.int32)
    tmp8 = tl.full([1, 1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (r0_2).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1, 1], 64, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr0 + (4096 + 128*x0 + 8192*x1 + (r0_2)), tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tl.full([1, 1], 128.0, tl.float32)
    tmp17 = (tmp6 / tmp16)
    tmp18 = tl.full([1, 1], 1e-06, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tmp15 * tmp20
    tmp22 = tl.load(in_ptr1 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tl.full([1, 1], 1.0, tl.float32)
    tmp25 = tmp23 + tmp24
    tmp26 = tmp21 * tmp25
    tmp27 = tmp26.to(tl.float32)
    tmp28 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = (tl.full([1, 1], 1048576, tl.int32)).to(tl.int32)
    tmp30 = tmp28 + tmp29
    tmp31 = tmp28 < 0
    tmp32 = tl.where(tmp31, tmp30, tmp28)
    tl.device_assert(((0 <= tl.broadcast_to(tmp32, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp32, [XBLOCK, R0_BLOCK]) < 1048576)) | ~(tmp13 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp32, [XBLOCK, R0_BLOCK]) < 1048576")
    tmp34 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp32 + (r0_2), [XBLOCK, R0_BLOCK])), tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp35 = tmp27 * tmp34
    tmp36 = tl.load(in_ptr0 + (4160 + 128*x0 + 8192*x1 + (r0_2)), tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp37 = tmp36.to(tl.float32)
    tmp38 = tmp37 * tmp20
    tmp39 = tl.load(in_ptr1 + (tl.broadcast_to(64 + (r0_2), [XBLOCK, R0_BLOCK])), tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tmp40 + tmp24
    tmp42 = tmp38 * tmp41
    tmp43 = tmp42.to(tl.float32)
    tmp44 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp32 + (r0_2), [XBLOCK, R0_BLOCK])), tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp35 - tmp45
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp13, tmp46, tmp47)
    tmp49 = tmp7 >= tmp12
    tmp50 = tl.full([1, 1], 128, tl.int64)
    tmp51 = tmp7 < tmp50
    tmp52 = tl.load(in_ptr0 + (4160 + 128*x0 + 8192*x1 + ((-64) + r0_2)), tmp49 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp53 = tmp52.to(tl.float32)
    tmp54 = tl.full([1, 1], 128.0, tl.float32)
    tmp55 = (tmp6 / tmp54)
    tmp56 = tl.full([1, 1], 1e-06, tl.float32)
    tmp57 = tmp55 + tmp56
    tmp58 = libdevice.rsqrt(tmp57)
    tmp59 = tmp53 * tmp58
    tmp60 = tl.load(in_ptr1 + (tl.broadcast_to(64 + ((-64) + r0_2), [XBLOCK, R0_BLOCK])), tmp49 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp61 = tmp60.to(tl.float32)
    tmp62 = tl.full([1, 1], 1.0, tl.float32)
    tmp63 = tmp61 + tmp62
    tmp64 = tmp59 * tmp63
    tmp65 = tmp64.to(tl.float32)
    tmp66 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), tmp49 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = (tl.full([1, 1], 1048576, tl.int32)).to(tl.int32)
    tmp68 = tmp66 + tmp67
    tmp69 = tmp66 < 0
    tmp70 = tl.where(tmp69, tmp68, tmp66)
    tl.device_assert(((0 <= tl.broadcast_to(tmp70, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp70, [XBLOCK, R0_BLOCK]) < 1048576)) | ~(tmp49 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp70, [XBLOCK, R0_BLOCK]) < 1048576")
    tmp72 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp70 + ((-64) + r0_2), [XBLOCK, R0_BLOCK])), tmp49 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp73 = tmp65 * tmp72
    tmp74 = tl.load(in_ptr0 + (4096 + 128*x0 + 8192*x1 + ((-64) + r0_2)), tmp49 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp75 = tmp74.to(tl.float32)
    tmp76 = tmp75 * tmp58
    tmp77 = tl.load(in_ptr1 + (tl.broadcast_to((-64) + r0_2, [XBLOCK, R0_BLOCK])), tmp49 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp78 = tmp77.to(tl.float32)
    tmp79 = tmp78 + tmp62
    tmp80 = tmp76 * tmp79
    tmp81 = tmp80.to(tl.float32)
    tmp82 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp70 + ((-64) + r0_2), [XBLOCK, R0_BLOCK])), tmp49 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp83 = tmp81 * tmp82
    tmp84 = tmp73 + tmp83
    tmp85 = tl.full(tmp84.shape, 0.0, tmp84.dtype)
    tmp86 = tl.where(tmp49, tmp84, tmp85)
    tmp87 = tl.where(tmp13, tmp48, tmp86)
    tl.store(out_ptr1 + (r0_2 + 128*x3), tmp87, xmask)
