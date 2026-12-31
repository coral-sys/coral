#!/usr/bin/env python3
"""Write the build specs of DeepGEMM's sm90 block-FP8 GEMM (`sm90_fp8_gemm_1d2d_impl`) for a kernels directory, from
DeepGEMM's own config heuristic, so the kernels vLLM JIT-compiles at run time are built ahead of time by
cuda_rebuild.py.

    python3 -I deepgemm_sm90.py DIR [--check]

DIR holds `deepgemm.json`: DeepGEMM's release, the SM count (`num_sms`), the token-count buckets M and the (N, K)
shapes with the model sites that run them. For each shape and bucket this tool runs the heuristic vLLM's
`fp8_gemm_nt` runs (DeepGEMM `csrc/jit_kernels/heuristics/sm90.hpp` `SM90ArchSpec` with `common.hpp`
`get_best_config`, ported below for one case only: `GemmType::Normal`, `KernelType::Kernel1D2D`, E4M3 A and B, bf16 D,
K-major A and B, no accumulation, `compiled_dims` "nk", `block_n_multiple_of` 1). Each distinct config is one entry:
- `src/inst/sm90_fp8_gemm_1d2d_n<N>_k<K>.cu`, one translation unit per shape that instantiates the shape's configs
  with the text of DeepGEMM's JIT template (`SM90FP8Gemm1D2DRuntime::compile_and_launch`, one `reinterpret_cast` per
  config instead of one per JIT compile);
- `specs/<entry>.json`, the spec cuda_rebuild.py compiles: DeepGEMM's JIT nvcc flags, block `128 + math threads`,
  the shared memory the heuristic's pipeline config asks for, the kernel's nine parameters and the buckets it serves.

With a `swapab` section, `deepgemm.json` also yields the M < 32 kernels: FlashInfer's `fp8_blockscale_gemm_sm90`
runs TensorRT-LLM's DeepGEMM fork (`deep_gemm/fp8_gemm_impl.cuh`, `fp8_gemm_kernel_swapAB`), JIT-compiled with nvcc,
for every M below 32 (`gemm_dispatch`'s `m_threshold`). Its config comes from `deep_gemm::jit::get_best_gemm_config`
with the weight's N as M and the token count as N (`swap_ab` true), ported below; each distinct config over
M = 1..31 is one entry (`dgswab_*`, unit `src/inst/fp8_gemm_kernel_swapAB_n<N>_k<K>.cu`, the text of
`deep_gemm::jit::generateKernel`).

Both kinds' entries are also written, with the M range each serves, to `picks.txt` (the pick table a catalog reads,
one `<entry> <rows_lo> <rows_hi>` line each). Their declarations are not written here: the Rust contracts in
`std/kernels/h100-products/src/contracts/products/` are their only source, and that
crate's tests check that its table names the entries `picks.txt` names.

`--check` writes nothing and exits 1 when a file differs from what this tool would write (or a spec or translation
unit it would not write exists); without it, such stale files are removed. Stdlib only; never imported by serving.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

SMEM_CAPACITY = 232448  # SM90ArchSpec::smem_capacity
MAX_STAGES = 16  # get_pipeline_config's kNumMaxStages
BLOCK_K = 128  # 128 * 8 / bits(E4M3)
TMA_THREADS = 128
ENTRY_PREFIX = 'dg1d2d_'
SWAB_PREFIX = 'dgswab_'
SWAB_FLAGS = ['-std=c++17', '--ptxas-options=-allow-expensive-optimizations=true',
              '--ptxas-options=--register-usage-level=10', '--diag-suppress=161,174,177,940',
              '-D__FORCE_INCLUDE_CUDA_FP16_HPP_FROM_FP16_H__=1', '-D__FORCE_INCLUDE_CUDA_BF16_HPP_FROM_BF16_H__=1',
              '--expt-relaxed-constexpr', '--expt-extended-lambda',
              '--compiler-options=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi']
SWAB_PARAMS = [['gmem_d', 'ptr', 16], ['scales_a', 'ptr', 16], ['problem_input', 'b16', 1],
               ['tensor_map_a', 'b128', 1], ['tensor_map_b', 'b128', 1], ['tensor_map_scales_b', 'b128', 1],
               ['tensor_map_d', 'b128', 1]]
FLAGS = ['-std=c++20', '--compiler-options=-O3', '--ptxas-options=--register-usage-level=10',
         '--compiler-options=-fPIC', '--compiler-options=-fconcepts', '--expt-relaxed-constexpr',
         '--expt-extended-lambda', '--diag-suppress=39,161,174,177,186,940',
         '--compiler-options=-Wno-deprecated-declarations,-Wno-abi']
PARAMS = [['sfb', 'ptr', 16], ['grouped_layout', 'null', 1], ['shape_m', 'u32', 1], ['shape_n', 'u32', 1],
          ['shape_k', 'u32', 1], ['tensor_map_a', 'b128', 1], ['tensor_map_b', 'b128', 1],
          ['tensor_map_d', 'b128', 1], ['tensor_map_sfa', 'b128', 1]]


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def align(a: int, b: int) -> int:
    return cdiv(a, b) * b


def swizzle(block: int, elem: int) -> int:
    """get_swizzle_mode: the largest of 128, 64, 32, 16 bytes dividing the block's inner row."""
    return next(m for m in (128, 64, 32, 16) if (block * elem) % m == 0)


def stages(k: int, bm: int, bn: int) -> tuple:
    """get_pipeline_config: (shared memory bytes, stages)."""
    extra = align(bm * bn * 2, 1024) + MAX_STAGES * 8 * 2
    extra += align(cdiv(k, BLOCK_K) * 4 * (1 if BLOCK_K % bn == 0 else 2), 8)  # 1D2D's whole-K B scales
    per_stage = bm * BLOCK_K + bn * BLOCK_K + align(bm * 4, 128)
    n = min((SMEM_CAPACITY - extra) // per_stage, MAX_STAGES)
    return extra + n * per_stage, n


def said_need(cfg: dict, kernel: str, need_bytes: int) -> dict:
    """The spec's `shared_need`, where the set's deepgemm.json gives the source lines that show it."""
    lines = cfg.get('shared_need_lines', {}).get(kernel)
    return {'shared_need': {'bytes': need_bytes, 'lines': lines}} if lines else {}


def candidates(m: int, k: int, sms: int, groups: int = 1) -> list:
    """get_layout_candidates: (block_m, block_n, cluster_m, cluster_n) in DeepGEMM's enumeration order. A product in groups has no cluster."""
    bms = [64, 128] + ([16] if m <= 16 else []) + ([32] if m <= 32 else []) + [256]
    out = []
    for cm in (1, 2):
        for cn in (1, 2):
            if cm * cn > (1 if groups > 1 else 2) or sms % (cm * cn):
                continue
            for bm in bms:
                for bn in range(16, 193, 16):
                    if bn > BLOCK_K and bn % (bn - BLOCK_K) and BLOCK_K % (bn - BLOCK_K):
                        continue
                    if bm > 128 and bn > 128:
                        continue
                    if swizzle(BLOCK_K, 1) % 64:
                        continue
                    n = stages(k, bm, bn)[1]
                    if n < 3 or (bm * bn < 128 * 192 and n < 4):
                        continue
                    out.append((bm, bn, cm, cn))
    return out


def f32(x: float) -> float:
    return struct.unpack('f', struct.pack('f', x))[0]


def cycles(m: int, n: int, k: int, sms: int, lay: tuple, groups: int = 1) -> int:
    """get_layout_info's cycle estimate (integer arithmetic as in C++; the wave efficiency is a float)."""
    bm, bn, cm, cn = lay
    blocks = cdiv(m, bm) * cdiv(n, bn) * groups
    waves = cdiv(blocks, sms)
    l2_bw, l1_bw = int(min(64.0 * sms, 8e6 / 1.3e3)), 128 * sms
    cd = bm * bn * 2
    l2 = (k * (bm // cn + bn // cm) + cd) * blocks // l2_bw
    l1 = (k * (bm + bn) + k * (max(64, bm) + bn) + cd + cd) * blocks // l1_bw
    # int64 / float in C++: the int64 converted to float, a float division, truncated back to int64
    c = int(f32(f32(float(max(l1, l2))) / f32(blocks / (waves * sms))))
    return 2 ** 63 - 1 if cm * cn > 1 and waves <= 1 else c


def best(m: int, n: int, k: int, sms: int, groups: int = 1) -> dict:
    """get_best_config: the first candidate with the fewest estimated cycles, and the configs derived from it."""
    cs = candidates(m, k, sms, groups)
    lay = cs[0]
    for c in cs[1:]:
        if cycles(m, n, k, sms, c, groups) < cycles(m, n, k, sms, lay, groups):
            lay = c
    bm, bn, cm, cn = lay
    smem, n_stages = stages(k, bm, bn)
    return {'block_m': bm, 'block_n': bn, 'swizzle_a': swizzle(BLOCK_K, 1), 'swizzle_b': swizzle(BLOCK_K, 1),
            'swizzle_d': swizzle(bn, 2), 'stages': n_stages, 'math_threads': 128 if bm <= 64 else 256,
            'multicast': cm * cn, 'multicast_on_a': cn > 1, 'smem': smem, 'groups': groups}


def template_text(n: int, k: int, c: dict, sms: int) -> str:
    """The template arguments DeepGEMM's JIT writes (`compile_and_launch`'s format arguments, in order)."""
    return ', '.join(str(v) for v in [
        'cute::UMMA::Major::K', 0, n, k, c['groups'], c['block_m'], c['block_n'], BLOCK_K, c['swizzle_a'], c['swizzle_b'],
        c['swizzle_d'], c['stages'], TMA_THREADS, c['math_threads'], c['multicast'],
        'true' if c['multicast_on_a'] else 'false', sms, 'GemmType::Batched' if c['groups'] > 1 else 'GemmType::Normal', 'cutlass::bfloat16_t'])


def symbol(n: int, k: int, c: dict, sms: int) -> str:
    """The Itanium-mangled name of one instantiation (substitutions: S_ deep_gemm, S0_ the template, S1_-S3_
    cute::UMMA::Major's prefixes, S4_ deep_gemm::GemmType, S5_/S6_ cutlass::bfloat16_t's, S7_ float*, S8_ int*, S9_
    CUtensorMap_st, the type cute::TmaDescriptor names)."""
    u = [0, n, k, c['groups'], c['block_m'], c['block_n'], BLOCK_K, c['swizzle_a'], c['swizzle_b'], c['swizzle_d'],
         c['stages'], TMA_THREADS, c['math_threads'], c['multicast']]
    args = 'LN4cute4UMMA5MajorE0E' + ''.join(f'Lj{v}E' for v in u) + f'Lb{int(c["multicast_on_a"])}E'
    args += f'Lj{sms}ELNS_8GemmTypeE{4 if c["groups"] > 1 else 0}EN7cutlass10bfloat16_tE'
    return f'_ZN9deep_gemm23sm90_fp8_gemm_1d2d_implI{args}EEvPfPijjj14CUtensorMap_stS9_S9_S9_'


def entry_name(n: int, k: int, c: dict) -> str:
    cl = 'c1' if c['multicast'] == 1 else ('c2a' if c['multicast_on_a'] else 'c2b')
    parts = f'g{c["groups"]}_' if c['groups'] > 1 else ''
    return f'{ENTRY_PREFIX}{parts}n{n}_k{k}_b{c["block_m"]}x{c["block_n"]}_s{c["stages"]}_{cl}'


def tu_path(n: int, k: int, groups: int = 1) -> str:
    return f'src/inst/sm90_fp8_gemm_1d2d_{f"g{groups}_" if groups > 1 else ""}n{n}_k{k}.cu'


def tu_text(cfg: dict, n: int, k: int, configs: list) -> str:
    lines = [f'// Generated by tools/kbuild/deepgemm_sm90.py from deepgemm.json: never edit by hand.',
             f'// The kernels {cfg["upstream"]} JIT-compiles for vLLM\'s {"fp8_einsum" if configs[0]["groups"] > 1 else "fp8_gemm_nt"} at N = {n}, K = {k}, one per '
             'config its sm90',
             '// heuristic picks at the buckets of deepgemm.json, in the text of DeepGEMM\'s JIT template '
             '(SM90FP8Gemm1D2DRuntime).',
             '#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>', '', 'using namespace deep_gemm;', '',
             'static void __instantiate_kernel() {']
    for i, c in enumerate(configs):
        lines.append(f'    auto ptr{i} = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_impl<'
                     f'{template_text(n, k, c, cfg["num_sms"])}>);')
    lines += ['};', '']
    return '\n'.join(lines)


def spec_of(cfg: dict, n: int, k: int, c: dict, buckets: list, sites: str, src_sha: str) -> dict:
    cl = ('no cluster' if c['multicast'] == 1 else
          f'a cluster of 2 along {"N, the A tile multicast" if c["multicast_on_a"] else "M, the B tile multicast"}')
    reason = (f'DeepGEMM sm90_fp8_gemm_1d2d_impl ({cfg["upstream"]}), the block-FP8 GEMM vLLM v0.34.0 runs on H100 '
              f'for M >= 32 (FlashInferFp8DeepGEMMDynamicBlockScaledKernel, fp8_gemm_nt) at N = {n}, K = {k} '
              f'({sites}): D[M, N] bf16 = sum over 128-wide K blocks of (A E4M3 . B E4M3) times SFA[m][kb] and '
              f'SFB[n / 128][kb]. The config DeepGEMM\'s sm90 heuristic picks on {cfg["num_sms"]} SMs at M in '
              f'{buckets}: block {c["block_m"]} x {c["block_n"]} x {BLOCK_K}, {c["stages"]} stages, '
              f'{c["math_threads"]} math threads, {cl}, swizzle A/B/D {c["swizzle_a"]}/{c["swizzle_b"]}/'
              f'{c["swizzle_d"]} bytes. Persistent grid of {cfg["num_sms"]} blocks (cluster dims {c["multicast"]}). '
              'M is a run-time argument (compiled_dims "nk"); A, B, D and SFA are read and written through the four '
              'by-value TMA descriptors fp8_gemm_nt encodes per launch (make_tma_a_desc, make_tma_b_desc, '
              'make_tma_cd_desc, make_tma_sf_desc of an MN-major SFA with its M stride a multiple of 4).')
    if c['groups'] > 1:
        reason = (f'DeepGEMM sm90_fp8_gemm_1d2d_impl ({cfg["upstream"]}) with GemmType::Batched, the product that vLLM v0.34.0\'s fp8_einsum("bhr,hdr->bhd") runs on H100 (sm90_fp8_bmm) at '
                  f'{c["groups"]} groups of N = {n}, K = {k} ({sites}): for each group h, D[M, h, N] bf16 = sum over 128-wide K blocks of (A[h] E4M3 . B[h] E4M3) times SFA[h][kb][m] and '
                  f'SFB[h][n / 128][kb]. The config DeepGEMM\'s sm90 heuristic picks on {cfg["num_sms"]} SMs at M in {buckets}: block {c["block_m"]} x {c["block_n"]} x {BLOCK_K}, {c["stages"]} stages, '
                  f'{c["math_threads"]} math threads; a product in groups has no cluster. A, B and D go through three-dimensional maps, the group outermost: A lies group after group, as vLLM\'s '
                  'rounding before it writes it, D row after row, the groups of a row beside each other. The scales of the groups stand one behind the other, in a map of two dimensions and an array.')
    return {'entry': entry_name(n, k, c), 'compiler': 'nvcc', 'reason': reason, 'file': tu_path(n, k, c['groups']),
            'source_sha256': src_sha, 'kernel': symbol(n, k, c, cfg['num_sms']), 'target': 'cuda:90a:32',
            'block': TMA_THREADS + c['math_threads'], 'shared': c['smem'],
            # its config asks for the two barriers of 16 stages, and its last one is that of stage `stages` (sm90_fp8_gemm_1d2d.cuh:122-124)
            **said_need(cfg, '1d2d', c['smem'] - (MAX_STAGES - c['stages']) * 8 * 2), 'includes': [],
            'trees': ['src/deepgemm/include', 'src/cutlass/include'], 'flags': FLAGS, 'params': PARAMS,
            'family': family_of(cfg, n, k, c), **({'cluster': [c['multicast'], 1, 1]} if c['multicast'] > 1 else {})}


def family_of(cfg: dict, n: int, k: int, c: dict) -> list:
    """The family block of one 1D2D entry: its words as fp8_gemm_nt passes them, with the four TMA descriptors' maps as
    DeepGEMM's host encodes them (make_tma_2d_desc: a swizzled box's inner extent is the swizzle's bytes over the element
    size; L2 promotion 256 bytes; no out-of-bounds fill). A cluster's rank 0 multicasts its whole box (tma_copy.cuh), so
    the boxes do not depend on the cluster. M (`rows`) is the one run-time dimension; N and K are the entry's."""
    bm, bn, swz_d, kb, g = c['block_m'], c['block_n'], c['swizzle_d'], k // BLOCK_K, c['groups']
    tma_m = 'mul(ceil(rows,4),4)'
    if g > 1:
        return [
            'dims rows',
            f'grid {cfg["num_sms"]} 1 1',
            f'launch_bounds {TMA_THREADS + c["math_threads"]}',
            f'param sfb buf read f32 row_major {g * (n // BLOCK_K) * kb}',
            'param grouped_layout null',
            'param shape_m u32 rows',
            f'param shape_n u32 {n}',
            f'param shape_k u32 {k}',
            f'param tensor_map_a tmap read fp8e4m3 row_major mul(rows,{g * k})',
            f'param tensor_map_b tmap read fp8e4m3 row_major {g * n * k}',
            f'param tensor_map_d tmap write bf16 row_major mul(rows,{g * n})',
            f'param tensor_map_sfa tmap read f32 row_major mul({tma_m},{g * kb})',
            f'tmap tensor_map_a u8 dims {k} rows {g} strides packed box {c["swizzle_a"]} {bm} 1 swizzle {c["swizzle_a"]}b l2 256b',
            f'tmap tensor_map_b u8 dims {k} {n} {g} strides packed box {c["swizzle_b"]} {bn} 1 swizzle {c["swizzle_b"]}b l2 256b',
            f'tmap tensor_map_d bf16 dims {n} rows {g} strides {2 * g * n} {2 * n} box {swz_d // 2} {bm} 1 swizzle {swz_d}b l2 256b',
            f'tmap tensor_map_sfa f32 dims {tma_m} {g * kb} strides packed box {bm} 1 swizzle none l2 256b',
            'end',
        ]
    return [
        'dims rows',
        f'grid {cfg["num_sms"]} 1 1',
        f'launch_bounds {TMA_THREADS + c["math_threads"]}',
        f'param sfb buf read f32 row_major {(n // BLOCK_K) * kb}',
        'param grouped_layout null',
        'param shape_m u32 rows',
        f'param shape_n u32 {n}',
        f'param shape_k u32 {k}',
        f'param tensor_map_a tmap read fp8e4m3 row_major mul(rows,{k})',
        f'param tensor_map_b tmap read fp8e4m3 row_major {n * k}',
        f'param tensor_map_d tmap write bf16 row_major mul(rows,{n})',
        f'param tensor_map_sfa tmap read f32 row_major mul({tma_m},{kb})',
        f'tmap tensor_map_a u8 dims {k} rows strides packed box {c["swizzle_a"]} {bm} swizzle {c["swizzle_a"]}b l2 256b',
        f'tmap tensor_map_b u8 dims {k} {n} strides packed box {c["swizzle_b"]} {bn} swizzle {c["swizzle_b"]}b l2 256b',
        f'tmap tensor_map_d bf16 dims {n} rows strides packed box {swz_d // 2} {bm} swizzle {swz_d}b l2 256b',
        f'tmap tensor_map_sfa f32 dims {tma_m} {kb} strides packed box {bm} 1 swizzle none l2 256b',
        'end',
    ]



# ---- TensorRT-LLM's DeepGEMM fork, swapAB (FlashInfer fp8_blockscale_gemm_sm90, M < 32) ----

def swab_smem(st: int, k: int, bm: int, bn: int) -> int:
    """get_smem_size(..., swap_ab = true)."""
    return (bn * bm * 2 + st * bm * BLOCK_K + st * align(bn * 4, 128) + st * bn * BLOCK_K
            + align(cdiv(k, BLOCK_K) * 4, 8) + st * 8 * 2)


def swab_best(n: int, m: int, k: int, sms: int) -> dict:
    """get_best_gemm_config(shape_m = n, shape_n = m, k, 1, sms, false, true): block, stages, multicast, smem."""
    bms, bns = [64 if n <= 64 else 128], list(range(16, 129, 8))
    def waves(bm, bn):
        return cdiv(cdiv(n, bm) * cdiv(m, bn), sms)
    def util(bm, bn):
        return ((cdiv(n, bm) * cdiv(m, bn)) % sms) or sms
    bbm = bbn = 0
    for bm in bms:
        for bn in bns:
            if bbm == 0 or waves(bm, bn) < waves(bbm, bbn):
                ok = True
            elif waves(bm, bn) == waves(bbm, bbn):
                u, bu = util(bm, bn), util(bbm, bbn)
                ok = u > bu or (u == bu and (bm > bbm or (bm == bbm and bn < bbn)))
            else:
                ok = False
            if ok:
                bbm, bbn = bm, bn
    st = next(x for x in ([6, 5, 4] if 128 % bbn else [8, 7, 6, 5, 4]) if swab_smem(x, k, bbm, bbn) <= SMEM_CAPACITY)
    mc = 2 if m >= 1024 and n % (bbm * 2) == 0 and sms % 2 == 0 else 1
    return {'block_m': bbm, 'block_n': bbn, 'stages': st, 'multicast': mc, 'smem': swab_smem(st, k, bbm, bbn)}


def swab_args(n: int, k: int, c: dict) -> list:
    return [n, k, c['block_m'], c['block_n'], BLOCK_K, 1, c['stages'], TMA_THREADS, 128, c['multicast']]


def swab_symbol(n: int, k: int, c: dict) -> str:
    """The mangled name (S_ deep_gemm, S0_ the template, S1_/S2_ NormalSchedulerSwapAB and its specialization, S3_
    NormalSchedulerInputSwapAB, S4_/S5_ __nv_bfloat16 and its pointer, S6_ float*, S7_ the InputType parameter, S8_
    CUtensorMap_st)."""
    a = ''.join(f'Lj{v}E' for v in swab_args(n, k, c))
    sched = ''.join(f'Lj{v}E' for v in [n, c['block_m'], c['block_n'], 1, c['multicast'], cdiv(n, c['block_m']), 16])
    return (f'_ZN9deep_gemm22fp8_gemm_kernel_swapABI{a}NS_21NormalSchedulerSwapABI{sched}EENS_26NormalSchedulerInput'
            'SwapABEEEvP13__nv_bfloat16PfT10_14CUtensorMap_stS8_S8_S8_')


def swab_entry(n: int, k: int, c: dict) -> str:
    return f'{SWAB_PREFIX}n{n}_k{k}_b{c["block_m"]}x{c["block_n"]}_s{c["stages"]}_c{c["multicast"]}'


def swab_tu_path(n: int, k: int) -> str:
    return f'src/inst/fp8_gemm_kernel_swapAB_n{n}_k{k}.cu'


def swab_tu_text(cfg: dict, n: int, k: int, configs: list) -> str:
    lines = ['// Generated by tools/kbuild/deepgemm_sm90.py from deepgemm.json: never edit by hand.',
             f'// The kernels {cfg["swapab"]["upstream"]} JIT-compiles for M < 32 at N = {n}, K = {k}, one per '
             'config get_best_gemm_config',
             '// (swap_ab) picks over M = 1..31, in the text of deep_gemm::jit::generateKernel (one SchedulerType and '
             'dummy_kernel per config).',
             '#ifdef __CUDACC_RTC__', '#ifndef NVRTC_JIT_COMPILATION', '#define NVRTC_JIT_COMPILATION', '#endif', '',
             '#include <deep_gemm/nvrtc_std.cuh>', '', '#else', '', '#include <string>', '#include <cuda.h>', '',
             '#endif', '', '#include <cuda_bf16.h>', '#include <cuda_fp8.h>', '#include <deep_gemm/nvrtc_cutlass.cuh>',
             '#include <deep_gemm/fp8_gemm_impl.cuh>', '', 'using namespace deep_gemm;']
    for i, c in enumerate(configs):
        sched = ', '.join(str(v) for v in [n, k, c['block_m'], c['block_n'], BLOCK_K, 1, c['multicast']])
        args = ', '.join(str(v) for v in swab_args(n, k, c))
        lines += ['', f'using SchedulerType{i} =', f'typename SchedulerSelectorSwapAB<GemmType::Normal, {sched}>::type;',
                  '', f'__global__ void dummy_kernel{i}() {{',
                  f'  void *ptr = (void *)&fp8_gemm_kernel_swapAB<{args}, SchedulerType{i}, NormalSchedulerInputSwapAB>;',
                  '}']
    return '\n'.join(lines) + '\n'


def swab_spec(cfg: dict, n: int, k: int, c: dict, ms: list, sites: str, src_sha: str) -> dict:
    threads = (1 if c['block_m'] == 64 else 2) * 128 + TMA_THREADS
    reason = (f'TensorRT-LLM\'s DeepGEMM fork fp8_gemm_kernel_swapAB ({cfg["swapab"]["upstream"]}), the block-FP8 GEMM '
              f'vLLM v0.34.0 runs on H100 for M < 32 (FlashInferFp8DeepGEMMDynamicBlockScaledKernel, FlashInfer '
              f'fp8_blockscale_gemm_sm90, gemm_dispatch\'s swapAB branch) at N = {n}, K = {k} ({sites}): the weight '
              f'is the GEMM\'s A (block_m over N) and the activations its B (block_n over M). '
              f'D[M, N] bf16 = sum over 128-wide K blocks of (act E4M3 . weight E4M3) times the activation scale '
              f'[kb][m] and the weight scale [n / 128][kb]. The config get_best_gemm_config(N, M, K, 1, '
              f'{cfg["num_sms"]}, false, true) picks for M in {ms[0]}..{ms[-1]}: block {c["block_m"]} x {c["block_n"]} '
              f'x {BLOCK_K}, {c["stages"]} stages, TMA multicast {c["multicast"]}. Persistent grid of '
              f'{cfg["num_sms"]} blocks of {threads} threads. M is run-time (problem_input.shape_n); the weight, '
              'activations, activation scales and D go through four by-value TMA descriptors runGemmSwapAB encodes '
              'per launch; the weight scales are a plain pointer.')
    return {'entry': swab_entry(n, k, c), 'compiler': 'nvcc', 'reason': reason, 'file': swab_tu_path(n, k),
            'source_sha256': src_sha, 'kernel': swab_symbol(n, k, c), 'target': 'cuda:90a:32', 'block': threads,
            'index64': {}, 'multiple': {'grouped_layout': [4, f'{SWAB_TREE}/deep_gemm/scheduler.cuh:64']},
            'shared': c['smem'],
            **said_need(cfg, 'swapab', c['smem']), 'includes': [], 'trees': [SWAB_TREE], 'flags': SWAB_FLAGS, 'params': SWAB_PARAMS,
            'family': swab_family(cfg, n, k, c, threads)}


def swab_family(cfg: dict, n: int, k: int, c: dict, threads: int) -> list:
    """The family block of one swapAB entry: its words as runGemmSwapAB passes them (gmem_d, the weight scales, the
    by-value NormalSchedulerInputSwapAB whose fields its `.fields` table gives, then the four descriptors), with the
    maps make_2d_tma_*_desc_swapAB encode (fp8_gemm.cuh: the weight row-major, the activations column-major with K
    inner, the activation scales [K / 128][align(M, 4)] row-major, D [M][N] with its box clamped to the problem; L2
    promotion 256 bytes, no out-of-bounds fill). M (`rows`) is the one run-time dimension, carried by
    problem_input.shape_n (offset 0)."""
    bm, bn, kb = c['block_m'], c['block_n'], k // BLOCK_K
    tma_m = 'mul(ceil(rows,4),4)'
    return [
        'dims rows',
        f'grid {cfg["num_sms"]} 1 1',
        f'launch_bounds {threads}',
        f'param gmem_d buf write bf16 row_major mul(rows,{n})',
        f'param scales_a buf read f32 row_major {(n // BLOCK_K) * kb}',
        'param problem_input blob 16',
        f'param tensor_map_a tmap read fp8e4m3 row_major {n * k}',
        f'param tensor_map_b tmap read fp8e4m3 row_major mul(rows,{k})',
        f'param tensor_map_scales_b tmap read f32 row_major mul({tma_m},{kb})',
        f'param tensor_map_d tmap write bf16 row_major mul(rows,{n})',
        f'tmap tensor_map_a u8 dims {k} {n} strides packed box {BLOCK_K} {bm} swizzle 128b l2 256b',
        f'tmap tensor_map_b u8 dims {k} rows strides packed box {BLOCK_K} {bn} swizzle 128b l2 256b',
        f'tmap tensor_map_scales_b f32 dims {tma_m} {kb} strides packed box {bn} 1 swizzle none l2 256b',
        f'tmap tensor_map_d bf16 dims {n} rows strides packed box {min(bm, n)} min({bn},rows) swizzle none l2 256b',
        'carry rows in problem_input 0',
        'end',
    ]


# The vendored FlashInfer v0.7.3 tree (src/UPSTREAM.toml): its csrc/nv_internal/tensorrt_llm (TensorRT-LLM's DeepGEMM
# fork and the fp8_blockscale_gemm module). The swapAB units include its deep_gemm headers.
SWAB_TREE = 'src/flashinfer/nv_internal/tensorrt_llm'




PROBE_JSON = 'probe/probe.json'
PROBE_SRC = 'probe/layout_probe.cu'
ELEMENTS_SRC = 'probe/elements_probe.cu'
# What the typed probe says instead of the layout probe's words: its head, and the pointer's kind with what the pointer is to.
TYPED = [('The by-value problem_input layout of the swapAB entries (NormalSchedulerInputSwapAB, deep_gemm/scheduler.cuh), from\n// the pinned compiler.',
          'What the pointer in the by-value problem_input of the swapAB entries is to (NormalSchedulerInputSwapAB,\n// deep_gemm/scheduler.cuh), from the pinned compiler.'),
         ('structs/<entry>.fields', 'structs/<entry>.elements'),
         ('#include <string>\n', '#include <string>\n#include <type_traits>\n'),
         ('int main() {\n', '''// The table's word for values of type T.
template <class T>
constexpr char const* word() {
  static_assert(std::is_same_v<T, int>, "a pointer to a type without a word: add it");
  return "i32";
}

int main() {
'''),
         ('[\\"grouped_layout\\", \\"ptr\\", %zu, %zu]', '[\\"grouped_layout\\", \\"ptr %s\\", %zu, %zu]'),
         ('                offsetof(NormalSchedulerInputSwapAB, grouped_layout)',
          '                word<std::remove_pointer_t<decltype(NormalSchedulerInputSwapAB::grouped_layout)>>(),\n'
          '                offsetof(NormalSchedulerInputSwapAB, grouped_layout)')]


def probe_files(cfg: dict) -> dict:
    """The struct layout probe (cuda_rebuild.py builds and runs it): probe/probe.json names a swapAB spec whose flags
    build it and the struct parameter; probe/layout_probe.cu prints, per swapAB entry, the layout the pinned nvcc gives
    NormalSchedulerInputSwapAB (its size, alignment and each field's offset), which becomes structs/<entry>.fields.
    probe/elements_probe.cu is the same program with the type of the pointer, which becomes structs/<entry>.elements."""
    entries = [r[0] for r in pick_rows(cfg) if r[1] == 'dgswab']
    if not entries:
        return {}
    probe = {'note': 'The struct layout probe (tools/kbuild/cuda_rebuild.py): built with this spec\'s nvcc flags in the '
                     'pinned image, run, and written as each swapAB entry\'s by-value problem_input field table, '
                     'structs/<entry>.fields; what its pointer is to, by the second source, as structs/<entry>.elements. '
                     'Generated by tools/kbuild/deepgemm_sm90.py.',
             'spec': entries[0], 'source': PROBE_SRC, 'elements': ELEMENTS_SRC, 'param': 'problem_input'}
    names = ',\n'.join(f'    "{e}"' for e in entries)
    src = f"""// Generated by tools/kbuild/deepgemm_sm90.py from deepgemm.json: never edit by hand.
// The by-value problem_input layout of the swapAB entries (NormalSchedulerInputSwapAB, deep_gemm/scheduler.cuh), from
// the pinned compiler. A host program, never shipped or loaded: tools/kbuild/cuda_rebuild.py builds it with a swapAB
// spec's flags in the nvcc image toolchains.json pins, runs it, and writes structs/<entry>.fields from its output.
#include <cstddef>
#include <cstdio>
#include <string>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <deep_gemm/nvrtc_cutlass.cuh>
#include <deep_gemm/fp8_gemm_impl.cuh>

using deep_gemm::NormalSchedulerInputSwapAB;

// A structured binding needs exactly one name a member: a member left out does not compile.
[[maybe_unused]] static void every_member(NormalSchedulerInputSwapAB const& s) {{
  [[maybe_unused]] auto const& [shape_n, grouped_layout] = s;
}}

int main() {{
  char const* entries[] = {{
{names}
  }};
  std::printf("[");
  bool first = true;
  for (char const* e : entries) {{
    std::printf("%s\\n  {{\\"entry\\": \\"%s\\", \\"size\\": %zu, \\"align\\": %zu, \\"what\\": \\"problem_input struct\\", "
                "\\"sizes\\": {{\\"problem_input\\": %zu}}, "
                "\\"leaves\\": [[\\"shape_n\\", \\"uint\\", %zu, %zu], [\\"grouped_layout\\", \\"ptr\\", %zu, %zu]]}}",
                first ? "" : ",", e, sizeof(NormalSchedulerInputSwapAB), alignof(NormalSchedulerInputSwapAB),
                sizeof(NormalSchedulerInputSwapAB),
                offsetof(NormalSchedulerInputSwapAB, shape_n), sizeof(NormalSchedulerInputSwapAB::shape_n),
                offsetof(NormalSchedulerInputSwapAB, grouped_layout), sizeof(NormalSchedulerInputSwapAB::grouped_layout));
    first = false;
  }}
  std::printf("\\n]\\n");
  return 0;
}}
"""
    typed = src
    for old, new in TYPED:
        if typed.count(old) != 1:
            raise ValueError(f'the layout probe has {old!r} {typed.count(old)} times')
        typed = typed.replace(old, new)
    return {PROBE_JSON: json.dumps(probe, indent=1) + '\n', PROBE_SRC: src, ELEMENTS_SRC: typed}


def swab_outputs(cfg: dict) -> dict:
    files = {}
    for s in (s for s in cfg['shapes'] if 'groups' not in s):
        n, k = s['n'], s['k']
        by_cfg = {}
        for m in range(1, cfg['swapab']['m_threshold']):
            c = swab_best(n, m, k, cfg['num_sms'])
            by_cfg.setdefault(json.dumps(c, sort_keys=True), (c, []))[1].append(m)
        tu = swab_tu_text(cfg, n, k, [c for c, _ in by_cfg.values()])
        files[swab_tu_path(n, k)] = tu
        src_sha = hashlib.sha256(tu.encode()).hexdigest()
        for c, ms in by_cfg.values():
            spec = swab_spec(cfg, n, k, c, ms, s['sites'], src_sha)
            files[f'specs/{spec["entry"]}.json'] = json.dumps(spec, indent=1) + '\n'
    return files


def rows_of(ms: list, all_ms: list, first: int) -> tuple:
    """The rows a config serves: from one past the bucket before its first (or `first`) to its last bucket; refused
    unless its buckets are consecutive in `all_ms` (a config serving two separate ranges would need two rows)."""
    i, j = all_ms.index(ms[0]), all_ms.index(ms[-1])
    if all_ms[i:j + 1] != ms:
        raise SystemExit(f'buckets {ms} are not consecutive in {all_ms}')
    return (all_ms[i - 1] + 1 if i > 0 else first), ms[-1]


def pick_rows(cfg: dict) -> list:
    """Every entry with the token rows it serves: `(entry, kind, rows_lo, rows_hi)`, the DeepGEMM configs over the
    buckets (the first from `m_threshold` with a `swapab` section), then the swapAB configs over M = 1 ..
    m_threshold - 1."""
    rows = []
    for s in cfg['shapes']:
        n, k = s['n'], s['k']
        by_cfg = {}
        for m in s.get('buckets', cfg['buckets']):
            c = best(m, n, k, cfg['num_sms'], s.get('groups', 1))
            by_cfg.setdefault(json.dumps(c, sort_keys=True), (c, []))[1].append(m)
        for c, ms in by_cfg.values():
            lo, hi = rows_of(ms, s.get('buckets', cfg['buckets']), cfg['swapab']['m_threshold'] if 'swapab' in cfg and 'groups' not in s else 1)
            rows.append((entry_name(n, k, c), 'dg1d2d', lo, hi))
    if 'swapab' in cfg:
        all_ms = list(range(1, cfg['swapab']['m_threshold']))
        for s in (s for s in cfg['shapes'] if 'groups' not in s):  # a product in groups has the one kernel at every M
            n, k = s['n'], s['k']
            by_cfg = {}
            for m in all_ms:
                c = swab_best(n, m, k, cfg['num_sms'])
                by_cfg.setdefault(json.dumps(c, sort_keys=True), (c, []))[1].append(m)
            for c, ms in by_cfg.values():
                lo, hi = rows_of(ms, all_ms, 1)
                rows.append((swab_entry(n, k, c), 'dgswab', lo, hi))
    return rows


def picks_text(cfg: dict) -> str:
    """`picks.txt`: the pick table a catalog reads, one `<entry> <rows_lo> <rows_hi>` line
    per entry, the token rows the heuristic picks it for."""
    out = ['# Generated by tools/kbuild/deepgemm_sm90.py from deepgemm.json: never edit by hand.',
           '# <entry> <rows_lo> <rows_hi>: the token counts the vendor heuristic picks the entry for.']
    out += [f'{r[0]} {r[2]} {r[3]}' for r in pick_rows(cfg)]
    return '\n'.join(out + [''])


def outputs(kernels: Path) -> dict:
    """Every file this tool writes under DIR, as {relative path: text}."""
    cfg = json.loads((kernels / 'deepgemm.json').read_text())
    files = {}
    for s in cfg['shapes']:
        n, k = s['n'], s['k']
        by_cfg = {}
        for m in s.get('buckets', cfg['buckets']):
            c = best(m, n, k, cfg['num_sms'], s.get('groups', 1))
            by_cfg.setdefault(json.dumps(c, sort_keys=True), (c, []))[1].append(m)
        configs = [c for c, _ in by_cfg.values()]
        tu = tu_text(cfg, n, k, configs)
        files[tu_path(n, k, s.get('groups', 1))] = tu
        src_sha = hashlib.sha256(tu.encode()).hexdigest()
        for c, ms in by_cfg.values():
            spec = spec_of(cfg, n, k, c, ms, s['sites'], src_sha)
            files[f'specs/{spec["entry"]}.json'] = json.dumps(spec, indent=1) + '\n'
    if 'swapab' in cfg:
        files.update(swab_outputs(cfg))
    files['picks.txt'] = picks_text(cfg)
    files.update(probe_files(cfg))
    return files


def main(argv: list) -> int:
    if not argv or argv[0].startswith('-'):
        print(__doc__)
        return 2
    kernels, check = Path(argv[0]), '--check' in argv[1:]
    want = outputs(kernels)
    have = {p.relative_to(kernels).as_posix() for p in [*(kernels / 'specs').glob(f'{ENTRY_PREFIX}*.json'),
                                                         *(kernels / 'specs').glob(f'{SWAB_PREFIX}*.json'),
                                                         *(kernels / 'src' / 'inst').glob('sm90_fp8_gemm_1d2d_*.cu'),
                                                         *(kernels / 'src' / 'inst').glob('fp8_gemm_kernel_swapAB_*.cu')]}
    stale = sorted(have - set(want))
    diff = [p for p, t in want.items() if not (kernels / p).exists() or (kernels / p).read_text() != t]
    if check:
        for p in diff + stale:
            print(f'DIFFERS  {p}')
        return 1 if diff or stale else 0
    for p in stale:
        (kernels / p).unlink()
    for p in diff:
        (kernels / p).parent.mkdir(parents=True, exist_ok=True)
        (kernels / p).write_text(want[p])
    print(f'{len(diff)} written, {len(stale)} removed, {len(want)} files')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
