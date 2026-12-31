
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.reduction(
    size_hints={'x': 65536, 'r0_': 128},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*i64', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'out_ptr1': '*bf16', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='hip', index=0, multi_processor_count=104, cc='gfx90a', major=9, regs_per_multiprocessor=131072, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=64), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (4,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (5,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (6,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 2, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None}, 'kernel_name': 'triton_red_fused_2', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': '9794054978A4B49DA2CD2049980A8D0E9239A7CA635E04A0F28EEDABE5264D2A', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 32, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'is_hip': True}
)
@triton.jit
def triton_red_fused_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr3, xnumel_0, xnumel_1, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 128
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x0 = (xindex % 16)
        x1 = xindex // 16
        _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x3 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK, num_stages = 2):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp0 = tl.load(in_ptr0 + (r0_2 + 128*x0 + 4096*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp1 = tmp0.to(tl.float32)
            tmp2 = tmp1 * tmp1
            tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
            tmp5 = _tmp4 + tmp3
            _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
        tmp4 = tl.sum(_tmp4, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK, num_stages = 2):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp6 = (r0_2).to(tl.int32)
            tmp7 = tl.full([1, 1], 0, tl.int64)
            tmp8 = tmp6 >= tmp7
            tmp9 = (r0_2).to(tl.int64)
            tmp10 = (tmp9).to(tl.int64)
            tmp11 = tl.full([1, 1], 64, tl.int64)
            tmp12 = tmp10 < tmp11
            tmp13 = tmp12.to(tl.int1)
            tmp14 = tl.load(in_ptr0 + (128*x0 + 4096*x1 + (r0_2)), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp15 = tmp14.to(tl.float32)
            tmp16 = tl.full([1, 1], 128.0, tl.float32)
            tmp17 = (tmp4 / tmp16)
            tmp18 = tl.full([1, 1], 1e-06, tl.float32)
            tmp19 = tmp17 + tmp18
            tmp20 = tl.rsqrt(tmp19)
            tmp21 = tmp15 * tmp20
            tmp22 = tl.load(in_ptr1 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp23 = tmp22.to(tl.float32)
            tmp24 = tl.full([1, 1], 1.0, tl.float32)
            tmp25 = tmp23 + tmp24
            tmp26 = tmp21 * tmp25
            tmp27 = tmp26.to(tl.float32)
            tmp28 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0)
            tmp29 = (tl.full([1, 1], 131072, tl.int32)).to(tl.int32)
            tmp30 = tmp28 + tmp29
            tmp31 = tmp28 < 0
            tmp32 = tl.where(tmp31, tmp30, tmp28)
            tl.device_assert(((0 <= tl.broadcast_to(tmp32, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp32, [XBLOCK, R0_BLOCK]) < 131072)) | ~(r0_mask & tmp13 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp32, [XBLOCK, R0_BLOCK]) < 131072")
            tmp34 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp32 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp35 = tmp27 * tmp34
            tmp36 = tl.load(in_ptr0 + (64 + 128*x0 + 4096*x1 + (r0_2)), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp37 = tmp36.to(tl.float32)
            tmp38 = tmp37 * tmp20
            tmp39 = tl.load(in_ptr1 + (tl.broadcast_to(64 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp40 = tmp39.to(tl.float32)
            tmp41 = tmp40 + tmp24
            tmp42 = tmp38 * tmp41
            tmp43 = tmp42.to(tl.float32)
            tmp44 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp32 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp13 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp45 = tmp43 * tmp44
            tmp46 = tmp35 - tmp45
            tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
            tmp48 = tl.where(tmp13, tmp46, tmp47)
            tmp49 = tmp6 >= tmp11
            tmp50 = tl.full([1, 1], 128, tl.int64)
            tmp51 = tmp6 < tmp50
            tmp52 = tmp49.to(tl.int1)
            tmp53 = tl.load(in_ptr0 + (64 + 128*x0 + 4096*x1 + ((-64) + r0_2)), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp54 = tmp53.to(tl.float32)
            tmp55 = tl.full([1, 1], 128.0, tl.float32)
            tmp56 = (tmp4 / tmp55)
            tmp57 = tl.full([1, 1], 1e-06, tl.float32)
            tmp58 = tmp56 + tmp57
            tmp59 = tl.rsqrt(tmp58)
            tmp60 = tmp54 * tmp59
            tmp61 = tl.load(in_ptr1 + (tl.broadcast_to(64 + ((-64) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp62 = tmp61.to(tl.float32)
            tmp63 = tl.full([1, 1], 1.0, tl.float32)
            tmp64 = tmp62 + tmp63
            tmp65 = tmp60 * tmp64
            tmp66 = tmp65.to(tl.float32)
            tmp67 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0)
            tmp68 = (tl.full([1, 1], 131072, tl.int32)).to(tl.int32)
            tmp69 = tmp67 + tmp68
            tmp70 = tmp67 < 0
            tmp71 = tl.where(tmp70, tmp69, tmp67)
            tl.device_assert(((0 <= tl.broadcast_to(tmp71, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp71, [XBLOCK, R0_BLOCK]) < 131072)) | ~(r0_mask & tmp52 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp71, [XBLOCK, R0_BLOCK]) < 131072")
            tmp73 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp71 + ((-64) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp74 = tmp66 * tmp73
            tmp75 = tl.load(in_ptr0 + (128*x0 + 4096*x1 + ((-64) + r0_2)), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp76 = tmp75.to(tl.float32)
            tmp77 = tmp76 * tmp59
            tmp78 = tl.load(in_ptr1 + (tl.broadcast_to((-64) + r0_2, [XBLOCK, R0_BLOCK])), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp79 = tmp78.to(tl.float32)
            tmp80 = tmp79 + tmp63
            tmp81 = tmp77 * tmp80
            tmp82 = tmp81.to(tl.float32)
            tmp83 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp71 + ((-64) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp52 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp84 = tmp82 * tmp83
            tmp85 = tmp74 + tmp84
            tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
            tmp87 = tl.where(tmp52, tmp85, tmp86)
            tmp88 = tl.where(tmp12, tmp48, tmp87)
            tl.store(out_ptr1 + (r0_2 + 128*x3), tmp88, r0_mask & xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 128
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x4 = (xindex % 8)
        x5 = xindex // 8
        _tmp93 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x7 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK, num_stages = 2):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_6 = r0_index
            tmp89 = tl.load(in_ptr0 + (2048 + r0_6 + 128*x4 + 4096*x5), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp90 = tmp89.to(tl.float32)
            tmp91 = tmp90 * tmp90
            tmp92 = tl.broadcast_to(tmp91, [XBLOCK, R0_BLOCK])
            tmp94 = _tmp93 + tmp92
            _tmp93 = tl.where(r0_mask & xmask, tmp94, _tmp93)
        tmp93 = tl.sum(_tmp93, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK, num_stages = 2):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_6 = r0_index
            tmp95 = (r0_6).to(tl.int32)
            tmp96 = tl.full([1, 1], 0, tl.int64)
            tmp97 = tmp95 >= tmp96
            tmp98 = (r0_6).to(tl.int64)
            tmp99 = (tmp98).to(tl.int64)
            tmp100 = tl.full([1, 1], 64, tl.int64)
            tmp101 = tmp99 < tmp100
            tmp102 = tmp101.to(tl.int1)
            tmp103 = tl.load(in_ptr0 + (2048 + 128*x4 + 4096*x5 + (r0_6)), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp104 = tmp103.to(tl.float32)
            tmp105 = tl.full([1, 1], 128.0, tl.float32)
            tmp106 = (tmp93 / tmp105)
            tmp107 = tl.full([1, 1], 1e-06, tl.float32)
            tmp108 = tmp106 + tmp107
            tmp109 = tl.rsqrt(tmp108)
            tmp110 = tmp104 * tmp109
            tmp111 = tl.load(in_ptr4 + (tl.broadcast_to(r0_6, [XBLOCK, R0_BLOCK])), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp112 = tmp111.to(tl.float32)
            tmp113 = tl.full([1, 1], 1.0, tl.float32)
            tmp114 = tmp112 + tmp113
            tmp115 = tmp110 * tmp114
            tmp116 = tmp115.to(tl.float32)
            tmp117 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK])), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0)
            tmp118 = (tl.full([1, 1], 131072, tl.int32)).to(tl.int32)
            tmp119 = tmp117 + tmp118
            tmp120 = tmp117 < 0
            tmp121 = tl.where(tmp120, tmp119, tmp117)
            tl.device_assert(((0 <= tl.broadcast_to(tmp121, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp121, [XBLOCK, R0_BLOCK]) < 131072)) | ~(r0_mask & tmp102 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp121, [XBLOCK, R0_BLOCK]) < 131072")
            tmp123 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp121 + (r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp124 = tmp116 * tmp123
            tmp125 = tl.load(in_ptr0 + (2112 + 128*x4 + 4096*x5 + (r0_6)), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp126 = tmp125.to(tl.float32)
            tmp127 = tmp126 * tmp109
            tmp128 = tl.load(in_ptr4 + (tl.broadcast_to(64 + (r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp129 = tmp128.to(tl.float32)
            tmp130 = tmp129 + tmp113
            tmp131 = tmp127 * tmp130
            tmp132 = tmp131.to(tl.float32)
            tmp133 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp121 + (r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp102 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp134 = tmp132 * tmp133
            tmp135 = tmp124 - tmp134
            tmp136 = tl.full(tmp135.shape, 0.0, tmp135.dtype)
            tmp137 = tl.where(tmp102, tmp135, tmp136)
            tmp138 = tmp95 >= tmp100
            tmp139 = tl.full([1, 1], 128, tl.int64)
            tmp140 = tmp95 < tmp139
            tmp141 = tmp138.to(tl.int1)
            tmp142 = tl.load(in_ptr0 + (2112 + 128*x4 + 4096*x5 + ((-64) + r0_6)), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp143 = tmp142.to(tl.float32)
            tmp144 = tl.full([1, 1], 128.0, tl.float32)
            tmp145 = (tmp93 / tmp144)
            tmp146 = tl.full([1, 1], 1e-06, tl.float32)
            tmp147 = tmp145 + tmp146
            tmp148 = tl.rsqrt(tmp147)
            tmp149 = tmp143 * tmp148
            tmp150 = tl.load(in_ptr4 + (tl.broadcast_to(64 + ((-64) + r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp151 = tmp150.to(tl.float32)
            tmp152 = tl.full([1, 1], 1.0, tl.float32)
            tmp153 = tmp151 + tmp152
            tmp154 = tmp149 * tmp153
            tmp155 = tmp154.to(tl.float32)
            tmp156 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK])), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0)
            tmp157 = (tl.full([1, 1], 131072, tl.int32)).to(tl.int32)
            tmp158 = tmp156 + tmp157
            tmp159 = tmp156 < 0
            tmp160 = tl.where(tmp159, tmp158, tmp156)
            tl.device_assert(((0 <= tl.broadcast_to(tmp160, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp160, [XBLOCK, R0_BLOCK]) < 131072)) | ~(r0_mask & tmp141 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp160, [XBLOCK, R0_BLOCK]) < 131072")
            tmp162 = tl.load(in_ptr3 + (tl.broadcast_to(128*tmp160 + ((-64) + r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp163 = tmp155 * tmp162
            tmp164 = tl.load(in_ptr0 + (2048 + 128*x4 + 4096*x5 + ((-64) + r0_6)), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp165 = tmp164.to(tl.float32)
            tmp166 = tmp165 * tmp148
            tmp167 = tl.load(in_ptr4 + (tl.broadcast_to((-64) + r0_6, [XBLOCK, R0_BLOCK])), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp168 = tmp167.to(tl.float32)
            tmp169 = tmp168 + tmp152
            tmp170 = tmp166 * tmp169
            tmp171 = tmp170.to(tl.float32)
            tmp172 = tl.load(in_ptr3 + (tl.broadcast_to(64 + 128*tmp160 + ((-64) + r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp141 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp173 = tmp171 * tmp172
            tmp174 = tmp163 + tmp173
            tmp175 = tl.full(tmp174.shape, 0.0, tmp174.dtype)
            tmp176 = tl.where(tmp141, tmp174, tmp175)
            tmp177 = tl.where(tmp101, tmp137, tmp176)
            tl.store(out_ptr3 + (r0_6 + 128*x7), tmp177, r0_mask & xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.int64)
    arg_3 = rand_strided((131072, 128), (128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096, 16, 128), (2048, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((4096, 8, 128), (1024, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, 65536, 32768,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        raw_stream0 = get_raw_stream(0)
        triton_red_fused_2.run(*args, stream=raw_stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_2.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.251724288
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
