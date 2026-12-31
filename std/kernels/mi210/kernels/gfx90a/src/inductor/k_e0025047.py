
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr1': '*bf16', 'out_ptr3': '*bf16', 'ks0': 'i64', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='hip', index=0, multi_processor_count=104, cc='gfx90a', major=9, regs_per_multiprocessor=131072, max_threads_per_multi_processor=2048, max_threads_per_block=1024, warp_size=64), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16], ['tt.pointer_range', 32]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 2, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None}, 'kernel_name': 'triton_poi_fused_2', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': '9794054978A4B49DA2CD2049980A8D0E9239A7CA635E04A0F28EEDABE5264D2A', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 32, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'is_hip': True}
)
@triton.jit
def triton_poi_fused_2(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr3, ks0, xnumel_0, xnumel_1, XBLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_0
        x2 = xindex // 512
        x3 = (xindex % 512)
        x0 = (xindex % 128)
        x1 = ((xindex // 128) % 4)
        x4 = xindex
        tmp0 = tl.load(in_ptr0 + (2048 + x3 + 3072*x2), xmask).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (x0 + 128*x2), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp21 = tl.load(in_ptr2 + (x0 + 128*x2), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp2 = tmp0 * tmp1
        tmp3 = (x0).to(tl.int32)
        tmp4 = tl.full([1], 0, tl.int64)
        tmp5 = tmp3 >= tmp4
        tmp6 = (x0).to(tl.int64)
        tmp7 = (tmp6).to(tl.int64)
        tmp8 = tl.full([1], 64, tl.int64)
        tmp9 = tmp7 < tmp8
        tmp10 = tmp9.to(tl.int1)
        tmp11 = tl.load(in_ptr0 + (2112 + 128*x1 + 3072*x2 + (x0)), tmp10 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp12 = -tmp11
        tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
        tmp14 = tl.where(tmp10, tmp12, tmp13)
        tmp15 = tmp3 >= tmp8
        tmp16 = tl.full([1], 128, tl.int64)
        tmp17 = tmp3 < tmp16
        tmp18 = tmp15.to(tl.int1)
        tmp19 = tl.load(in_ptr0 + (2048 + 128*x1 + 3072*x2 + ((-64) + x0)), tmp18 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp20 = tl.where(tmp9, tmp14, tmp19)
        tmp22 = tmp20 * tmp21
        tmp23 = tmp2 + tmp22
        tl.store(out_ptr1 + (x4), tmp23, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_1
        x7 = xindex // 2048
        x8 = (xindex % 2048)
        x5 = (xindex % 128)
        x6 = ((xindex // 128) % 16)
        x9 = xindex
        tmp24 = tl.load(in_ptr0 + (x8 + 3072*x7), xmask).to(tl.float32)
        tmp25 = tl.load(in_ptr1 + (x5 + 128*x7), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp45 = tl.load(in_ptr2 + (x5 + 128*x7), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp26 = tmp24 * tmp25
        tmp27 = (x5).to(tl.int32)
        tmp28 = tl.full([1], 0, tl.int64)
        tmp29 = tmp27 >= tmp28
        tmp30 = (x5).to(tl.int64)
        tmp31 = (tmp30).to(tl.int64)
        tmp32 = tl.full([1], 64, tl.int64)
        tmp33 = tmp31 < tmp32
        tmp34 = tmp33.to(tl.int1)
        tmp35 = tl.load(in_ptr0 + (64 + 128*x6 + 3072*x7 + (x5)), tmp34 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp36 = -tmp35
        tmp37 = tl.full(tmp36.shape, 0.0, tmp36.dtype)
        tmp38 = tl.where(tmp34, tmp36, tmp37)
        tmp39 = tmp27 >= tmp32
        tmp40 = tl.full([1], 128, tl.int64)
        tmp41 = tmp27 < tmp40
        tmp42 = tmp39.to(tl.int1)
        tmp43 = tl.load(in_ptr0 + (128*x6 + 3072*x7 + ((-64) + x5)), tmp42 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp44 = tl.where(tmp33, tmp38, tmp43)
        tmp46 = tmp44 * tmp45
        tmp47 = tmp26 + tmp46
        tl.store(out_ptr3 + (x9), tmp47, xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((2048, 3072), (3072, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((1, 2048, 128), (262144, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((1, 2048, 128), (262144, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048, 4, 128), (512, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((2048, 16, 128), (2048, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = 2048
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, 1048576, 4194304,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        raw_stream0 = get_raw_stream(0)
        triton_poi_fused_2.run(*args, stream=raw_stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_2.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.044040192
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
