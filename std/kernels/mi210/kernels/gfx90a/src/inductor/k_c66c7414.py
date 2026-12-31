
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'in_ptr5': '*fp32', 'in_ptr6': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*bf16', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'xnumel_2': 'i32', 'xnumel_3': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='hip', index=1, multi_processor_count=104, cc='gfx90a', major=9, regs_per_multiprocessor=131072, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=64), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (3,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (4,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (5,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (6,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 4, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None, 'no_x_dim_2': False, 'xnumel_2': None, 'no_x_dim_3': False, 'xnumel_3': None}, 'kernel_name': 'triton_poi_fused_6', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': '759C44ED302839DB6C6B8579A08550FB5FB9268B2AC554EAAA44673B63511911', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 32, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'is_hip': True}
)
@triton.jit
def triton_poi_fused_6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel_0, xnumel_1, xnumel_2, xnumel_3, XBLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(xnumel_2, XBLOCK)
    num_xblocks_3 = num_xblocks_2 + tl.cdiv(xnumel_3, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_0
        x0 = (xindex % 64)
        x1 = xindex // 64
        tmp0 = (x0).to(tl.int32)
        tmp1 = tl.full([1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = (x0).to(tl.int64)
        tmp4 = (tmp3).to(tl.int64)
        tmp5 = tl.full([1], 32, tl.int64)
        tmp6 = tmp4 < tmp5
        tmp7 = tmp6.to(tl.int1)
        tmp8 = tl.load(in_ptr0 + (4096 + 4608*x1 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tl.load(in_ptr1 + (x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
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
        tmp23 = tl.load(in_ptr3 + (32*x1 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp24 = tmp22 * tmp23
        tmp25 = tl.load(in_ptr0 + (4128 + 4608*x1 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp26 = tmp25.to(tl.float32)
        tmp27 = tmp26 * tmp15
        tmp28 = tl.load(in_ptr2 + (32 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp29 = tmp28.to(tl.float32)
        tmp30 = tmp29 + tmp19
        tmp31 = tmp27 * tmp30
        tmp32 = tmp31.to(tl.float32)
        tmp33 = tl.load(in_ptr4 + (32*x1 + (x0)), tmp7 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp34 = tmp32 * tmp33
        tmp35 = tmp24 - tmp34
        tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
        tmp37 = tl.where(tmp7, tmp35, tmp36)
        tmp38 = tmp0 >= tmp5
        tmp39 = tl.full([1], 64, tl.int64)
        tmp40 = tmp0 < tmp39
        tmp41 = tmp38.to(tl.int1)
        tmp42 = tl.load(in_ptr0 + (4128 + 4608*x1 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp43 = tmp42.to(tl.float32)
        tmp44 = tl.load(in_ptr1 + (x1), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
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
        tmp57 = tl.load(in_ptr3 + (32*x1 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp58 = tmp56 * tmp57
        tmp59 = tl.load(in_ptr0 + (4096 + 4608*x1 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp60 = tmp59.to(tl.float32)
        tmp61 = tmp60 * tmp49
        tmp62 = tl.load(in_ptr2 + ((-32) + x0), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp63 = tmp62.to(tl.float32)
        tmp64 = tmp63 + tmp53
        tmp65 = tmp61 * tmp64
        tmp66 = tmp65.to(tl.float32)
        tmp67 = tl.load(in_ptr4 + (32*x1 + ((-32) + x0)), tmp41 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp68 = tmp66 * tmp67
        tmp69 = tmp58 + tmp68
        tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
        tmp71 = tl.where(tmp41, tmp69, tmp70)
        tmp72 = tl.where(tmp6, tmp37, tmp71)
        tl.store(out_ptr0 + (x0 + 256*x1), tmp72, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_1
        x2 = (xindex % 192)
        x3 = xindex // 192
        tmp73 = tl.load(in_ptr0 + (4160 + x2 + 4608*x3), xmask).to(tl.float32)
        tmp75 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
        tmp82 = tl.load(in_ptr2 + (64 + x2), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp74 = tmp73.to(tl.float32)
        tmp76 = tl.full([1], 256.0, tl.float32)
        tmp77 = (tmp75 / tmp76)
        tmp78 = tl.full([1], 1e-06, tl.float32)
        tmp79 = tmp77 + tmp78
        tmp80 = tl.rsqrt(tmp79)
        tmp81 = tmp74 * tmp80
        tmp83 = tmp82.to(tl.float32)
        tmp84 = tl.full([1], 1.0, tl.float32)
        tmp85 = tmp83 + tmp84
        tmp86 = tmp81 * tmp85
        tmp87 = tmp86.to(tl.float32)
        tl.store(out_ptr1 + (x2 + 256*x3), tmp87, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_2
        x4 = (xindex % 64)
        x5 = ((xindex // 64) % 8)
        x6 = xindex // 512
        x7 = xindex // 64
        tmp88 = (x4).to(tl.int32)
        tmp89 = tl.full([1], 0, tl.int64)
        tmp90 = tmp88 >= tmp89
        tmp91 = (x4).to(tl.int64)
        tmp92 = (tmp91).to(tl.int64)
        tmp93 = tl.full([1], 32, tl.int64)
        tmp94 = tmp92 < tmp93
        tmp95 = tmp94.to(tl.int1)
        tmp96 = tl.load(in_ptr0 + (512*x5 + 4608*x6 + (x4)), tmp95 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp97 = tmp96.to(tl.float32)
        tmp98 = tl.load(in_ptr5 + (x7), tmp95 & xmask, eviction_policy='evict_last', other=0.0)
        tmp99 = tl.full([1], 256.0, tl.float32)
        tmp100 = (tmp98 / tmp99)
        tmp101 = tl.full([1], 1e-06, tl.float32)
        tmp102 = tmp100 + tmp101
        tmp103 = tl.rsqrt(tmp102)
        tmp104 = tmp97 * tmp103
        tmp105 = tl.load(in_ptr6 + (x4), tmp95 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp106 = tmp105.to(tl.float32)
        tmp107 = tl.full([1], 1.0, tl.float32)
        tmp108 = tmp106 + tmp107
        tmp109 = tmp104 * tmp108
        tmp110 = tmp109.to(tl.float32)
        tmp111 = tl.load(in_ptr3 + (32*x6 + (x4)), tmp95 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp112 = tmp110 * tmp111
        tmp113 = tl.load(in_ptr0 + (32 + 512*x5 + 4608*x6 + (x4)), tmp95 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp114 = tmp113.to(tl.float32)
        tmp115 = tmp114 * tmp103
        tmp116 = tl.load(in_ptr6 + (32 + (x4)), tmp95 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp117 = tmp116.to(tl.float32)
        tmp118 = tmp117 + tmp107
        tmp119 = tmp115 * tmp118
        tmp120 = tmp119.to(tl.float32)
        tmp121 = tl.load(in_ptr4 + (32*x6 + (x4)), tmp95 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp122 = tmp120 * tmp121
        tmp123 = tmp112 - tmp122
        tmp124 = tl.full(tmp123.shape, 0.0, tmp123.dtype)
        tmp125 = tl.where(tmp95, tmp123, tmp124)
        tmp126 = tmp88 >= tmp93
        tmp127 = tl.full([1], 64, tl.int64)
        tmp128 = tmp88 < tmp127
        tmp129 = tmp126.to(tl.int1)
        tmp130 = tl.load(in_ptr0 + (32 + 512*x5 + 4608*x6 + ((-32) + x4)), tmp129 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp131 = tmp130.to(tl.float32)
        tmp132 = tl.load(in_ptr5 + (x7), tmp129 & xmask, eviction_policy='evict_last', other=0.0)
        tmp133 = tl.full([1], 256.0, tl.float32)
        tmp134 = (tmp132 / tmp133)
        tmp135 = tl.full([1], 1e-06, tl.float32)
        tmp136 = tmp134 + tmp135
        tmp137 = tl.rsqrt(tmp136)
        tmp138 = tmp131 * tmp137
        tmp139 = tl.load(in_ptr6 + (32 + ((-32) + x4)), tmp129 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp140 = tmp139.to(tl.float32)
        tmp141 = tl.full([1], 1.0, tl.float32)
        tmp142 = tmp140 + tmp141
        tmp143 = tmp138 * tmp142
        tmp144 = tmp143.to(tl.float32)
        tmp145 = tl.load(in_ptr3 + (32*x6 + ((-32) + x4)), tmp129 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp146 = tmp144 * tmp145
        tmp147 = tl.load(in_ptr0 + (512*x5 + 4608*x6 + ((-32) + x4)), tmp129 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp148 = tmp147.to(tl.float32)
        tmp149 = tmp148 * tmp137
        tmp150 = tl.load(in_ptr6 + ((-32) + x4), tmp129 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp151 = tmp150.to(tl.float32)
        tmp152 = tmp151 + tmp141
        tmp153 = tmp149 * tmp152
        tmp154 = tmp153.to(tl.float32)
        tmp155 = tl.load(in_ptr4 + (32*x6 + ((-32) + x4)), tmp129 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp156 = tmp154 * tmp155
        tmp157 = tmp146 + tmp156
        tmp158 = tl.full(tmp157.shape, 0.0, tmp157.dtype)
        tmp159 = tl.where(tmp129, tmp157, tmp158)
        tmp160 = tl.where(tmp94, tmp125, tmp159)
        tl.store(out_ptr2 + (x4 + 256*x7), tmp160, xmask)
    elif pid < num_xblocks_3:
        pid_offset = pid - num_xblocks_2
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_3
        x10 = xindex // 1536
        x8 = (xindex % 192)
        x9 = ((xindex // 192) % 8)
        x11 = xindex // 192
        tmp161 = tl.load(in_ptr0 + (64 + x8 + 512*x9 + 4608*x10), xmask).to(tl.float32)
        tmp163 = tl.load(in_ptr5 + (x11), xmask, eviction_policy='evict_last')
        tmp170 = tl.load(in_ptr6 + (64 + x8), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp162 = tmp161.to(tl.float32)
        tmp164 = tl.full([1], 256.0, tl.float32)
        tmp165 = (tmp163 / tmp164)
        tmp166 = tl.full([1], 1e-06, tl.float32)
        tmp167 = tmp165 + tmp166
        tmp168 = tl.rsqrt(tmp167)
        tmp169 = tmp162 * tmp168
        tmp171 = tmp170.to(tl.float32)
        tmp172 = tl.full([1], 1.0, tl.float32)
        tmp173 = tmp171 + tmp172
        tmp174 = tmp169 * tmp173
        tmp175 = tmp174.to(tl.float32)
        tl.store(out_ptr3 + (x8 + 256*x11), tmp175, xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((4096, 4608), (4608, 1), device='cuda:1', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 1, 1), (1, 4096, 4096), device='cuda:1', dtype=torch.float32)
    arg_2 = rand_strided((256,), (1,), device='cuda:1', dtype=torch.bfloat16)
    arg_3 = rand_strided((4096, 32), (32, 1), device='cuda:1', dtype=torch.bfloat16)
    arg_4 = rand_strided((4096, 32), (32, 1), device='cuda:1', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096, 8, 1), (8, 1, 32768), device='cuda:1', dtype=torch.float32)
    arg_6 = rand_strided((256,), (1,), device='cuda:1', dtype=torch.bfloat16)
    arg_7 = rand_strided((4096, 1, 64), (256, 256, 1), device='cuda:1', dtype=torch.bfloat16)
    arg_8 = rand_strided((4096, 1, 192), (256, 256, 1), device='cuda:1', dtype=torch.bfloat16)
    arg_9 = rand_strided((4096, 8, 64), (2048, 256, 1), device='cuda:1', dtype=torch.bfloat16)
    arg_10 = rand_strided((4096, 8, 192), (2048, 256, 1), device='cuda:1', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9, arg_10, 262144, 786432, 2097152, 6291456,


def call(args):
    with torch.cuda._DeviceGuard(1):
        torch.cuda.set_device(1)
        raw_stream1 = get_raw_stream(1)
        triton_poi_fused_6.run(*args, stream=raw_stream1)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(1):
        torch.cuda.set_device(1)
        return triton_poi_fused_6.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.053250048
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
