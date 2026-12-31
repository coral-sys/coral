
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i64', 'in_ptr0': '*bf16', 'in_ptr1': '*i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='hip', index=0, multi_processor_count=104, cc='gfx90a', major=9, regs_per_multiprocessor=131072, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=64), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__to_copy_abs_argmax_eq_gather_index_mul_ne_scalar_tensor_select_unsqueeze_where_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'tiling_scores': {'x': 32768, 'r0_': 131072000}, 'add_persistent_rblock': True, 'backend_hash': '759C44ED302839DB6C6B8579A08550FB5FB9268B2AC554EAAA44673B63511911', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 32, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'is_hip': True}
)
@triton.jit
def triton_red_fused__to_copy_abs_argmax_eq_gather_index_mul_ne_scalar_tensor_select_unsqueeze_where_0(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 32000
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp8 = tl.full([XBLOCK, R0_BLOCK], float("-inf"), tl.float32)
    _tmp8_index = tl.full([XBLOCK, R0_BLOCK], 2147483647, tl.int32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK, num_stages = 2):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 32000*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0 == tmp0
        tmp2 = tl_math.abs(tmp0)
        tmp3 = tl.full([1, 1], float("inf"), tl.float32)
        tmp4 = tmp2 != tmp3
        tmp5 = tmp1 & tmp4
        tmp6 = tl.where(tmp5, tmp0, tmp3)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        _tmp8_next, _tmp8_index_next = triton_helpers.maximum_with_index(
            _tmp8, _tmp8_index, tmp7, rindex
        )
        _tmp8 = tl.where(r0_mask & xmask, _tmp8_next, _tmp8)
        _tmp8_index = tl.where(r0_mask & xmask, _tmp8_index_next, _tmp8_index)
    tmp8_val, tmp8_idx = triton_helpers.max_with_index(_tmp8, _tmp8_index, 1)
    tmp8 = tmp8_idx[:, None]
    tl.device_assert(((0 <= tmp8) & (tmp8 < 32000)) | ~(xmask), "index out of bounds: 0 <= tmp8 < 32000")
    tmp10 = tl.load(in_ptr0 + (tmp8 + 32000*x0), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp11 = tmp10 == tmp10
    tmp12 = tl_math.abs(tmp10)
    tmp13 = tl.full([1, 1], float("inf"), tl.float32)
    tmp14 = tmp12 != tmp13
    tmp15 = tmp11 & tmp14
    tmp16 = (tl.full([1, 1], 32000, tl.int32)).to(tl.int32)
    tmp17 = tmp8 + tmp16
    tmp18 = tmp8 < 0
    tmp19 = tl.where(tmp18, tmp17, tmp8)
    tl.device_assert(((0 <= tmp19) & (tmp19 < 32000)) | ~(xmask), "index out of bounds: 0 <= tmp19 < 32000")
    tmp21 = tl.load(in_ptr1 + (tmp19), xmask, eviction_policy='evict_last')
    tmp22 = tmp21.to(tl.int64)
    tmp23 = tl.full([1, 1], -2, tl.int64)
    tmp24 = tl.where(tmp15, tmp22, tmp23)
    tl.store(in_out_ptr0 + (x0), tmp24, xmask)
