
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='hip', index=0, multi_processor_count=104, cc='gfx90a', major=9, regs_per_multiprocessor=131072, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=64), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (2,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (3,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (4,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_add_cat_clone_mul_rms_norm_slice_split_split_with_sizes_sub_unsqueeze_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 14, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 22151552}, 'kernel_num_gb': 0.021627392, 'kernel_flop': 0, 'backend_hash': '759C44ED302839DB6C6B8579A08550FB5FB9268B2AC554EAAA44673B63511911', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 32, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'is_hip': True},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_cat_clone_mul_rms_norm_slice_split_split_with_sizes_sub_unsqueeze_view_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 8)
    x2 = xindex // 512
    x3 = xindex // 64
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 32, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tmp6.to(tl.int1)
    tmp8 = tl.load(in_ptr0 + (512*x1 + 4608*x2 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tl.load(in_ptr1 + (x3), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 256.0, tl.float32)
    tmp12 = (tmp10 / tmp11)
    tmp13 = tl.full([1], 1e-06, tl.float32)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.rsqrt(tmp14)
    tmp16 = tmp9 * tmp15
    tmp17 = tl.load(in_ptr2 + (x0), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp16 * tmp20
    tmp22 = tmp21.to(tl.float32)
    tmp23 = tl.load(in_ptr3 + (32*x2 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.load(in_ptr0 + (32 + 512*x1 + 4608*x2 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp26 = tmp25.to(tl.float32)
    tmp27 = tmp26 * tmp15
    tmp28 = tl.load(in_ptr2 + (32 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp29 = tmp28.to(tl.float32)
    tmp30 = tmp29 + tmp19
    tmp31 = tmp27 * tmp30
    tmp32 = tmp31.to(tl.float32)
    tmp33 = tl.load(in_ptr4 + (32*x2 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp24 - tmp34
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp7, tmp35, tmp36)
    tmp38 = tmp0 >= tmp5
    tmp39 = tl.full([1], 64, tl.int64)
    tmp40 = tmp0 < tmp39
    tmp41 = tmp38.to(tl.int1)
    tmp42 = tl.load(in_ptr0 + (32 + 512*x1 + 4608*x2 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp43 = tmp42.to(tl.float32)
    tmp44 = tl.load(in_ptr1 + (x3), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.full([1], 256.0, tl.float32)
    tmp46 = (tmp44 / tmp45)
    tmp47 = tl.full([1], 1e-06, tl.float32)
    tmp48 = tmp46 + tmp47
    tmp49 = tl.rsqrt(tmp48)
    tmp50 = tmp43 * tmp49
    tmp51 = tl.load(in_ptr2 + (32 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp52 = tmp51.to(tl.float32)
    tmp53 = tl.full([1], 1.0, tl.float32)
    tmp54 = tmp52 + tmp53
    tmp55 = tmp50 * tmp54
    tmp56 = tmp55.to(tl.float32)
    tmp57 = tl.load(in_ptr3 + (32*x2 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp58 = tmp56 * tmp57
    tmp59 = tl.load(in_ptr0 + (512*x1 + 4608*x2 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp60 = tmp59.to(tl.float32)
    tmp61 = tmp60 * tmp49
    tmp62 = tl.load(in_ptr2 + ((-32) + x0), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp63 = tmp62.to(tl.float32)
    tmp64 = tmp63 + tmp53
    tmp65 = tmp61 * tmp64
    tmp66 = tmp65.to(tl.float32)
    tmp67 = tl.load(in_ptr4 + (32*x2 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp68 = tmp66 * tmp67
    tmp69 = tmp58 + tmp68
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp41, tmp69, tmp70)
    tmp72 = tl.where(tmp6, tmp37, tmp71)
    tl.store(out_ptr0 + (x0 + 256*x3), tmp72, xmask)
