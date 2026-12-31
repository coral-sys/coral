
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i32', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='hip', index=1, multi_processor_count=104, cc='gfx90a', major=9, regs_per_multiprocessor=131072, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=64), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_all_reduce_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 33570816}, 'kernel_num_gb': 0.033570816, 'kernel_flop': 0, 'backend_hash': '759C44ED302839DB6C6B8579A08550FB5FB9268B2AC554EAAA44673B63511911', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 32, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'is_hip': True},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_all_reduce_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2048
    x0 = (xindex % 2048)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 124160, tl.int32)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 248320, tl.int32)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = tmp0 >= tmp3
    tmp7 = tmp6 & tmp4
    tmp8 = tmp5 | tmp7
    tmp9 = tmp8 == 0
    tmp10 = tmp8.to(tl.int64)
    tmp11 = tmp0.to(tl.int64)
    tmp12 = tmp5.to(tl.int64)
    tmp13 = tl.full([1], 124160, tl.int64)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp7.to(tl.int64)
    tmp16 = tmp15 * tmp13
    tmp17 = tmp14 + tmp16
    tmp18 = tmp11 - tmp17
    tmp19 = tmp10 * tmp18
    tl.device_assert(((0 <= tmp19) & (tmp19 < 124160)) | ~(xmask), "index out of bounds: 0 <= tmp19 < 124160")
    tmp21 = tl.load(in_ptr1 + (x0 + 2048*tmp19), xmask).to(tl.float32)
    tmp22 = tl.full([1], 0.0, tl.float32)
    tmp23 = tl.where(tmp9, tmp22, tmp21)
    tl.store(out_ptr0 + (x2), tmp23, xmask)
