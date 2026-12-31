#!/usr/bin/env python3
"""Bitwise parity of the sm90-fp8-linear GEMM entries with the reference engine's own launch.

Run with vLLM 0.34.0's Python (its image) on one H100, after `fp8_linear_litmus` ran with LITMUS_DUMP=DIR:

    DG_PRINT_CONFIGS=1 python3 vllm_parity.py DIR

For each dumped run (`gemm_<N>_<K>_<M>.*`, `swab_<N>_<K>_<M>.*`: the inputs and Coral's output), it launches the same
product the way vLLM 0.34.0 does on H100 for that token count, on the same E4M3 inputs and f32 scales:
- M >= 32 (`gemm_*`): DeepGEMM's `fp8_gemm_nt` through `vllm.utils.deep_gemm` (the activation scales as vLLM passes
  them, `[M][K / 128]`; DeepGEMM makes them MN-major itself);
- M < 32 (`swab_*`): FlashInfer 0.7.3's `fp8_blockscale_gemm_sm90` with FP8 input (its W8A8 path, the swapAB kernel),
  the activation scales in the MN-major TMA layout `[K / 128][align(M, 4)]` the kernel's scale descriptor reads.
Then it compares the bf16 outputs bit for bit and prints one line per run, `PARITY <stem> SAME` or
`PARITY <stem> DIFF <count> of <total>`. Exit 0 when every run is SAME, 1 otherwise. With DG_PRINT_CONFIGS=1 DeepGEMM
also prints the config it picks, for comparison with the entry's pick table.
"""

import sys
from pathlib import Path


def main(argv: list) -> int:
    import torch

    e4m3 = torch.float8_e4m3fn
    root = Path(argv[0])
    stems = sorted({p.name.rsplit(".", 1)[0] for p in root.glob("*_*_*_*.d")})
    if not stems:
        print(f"no dumped runs in {root}")
        return 1
    bad = 0
    for stem in stems:
        kind, n, k, m = stem.split("_")
        n, k, m = int(n), int(k), int(m)
        kb, tma_m = k // 128, -(-m // 4) * 4

        def load(part, dtype, shape):
            raw = torch.frombuffer(bytearray((root / f"{stem}.{part}").read_bytes()), dtype=torch.uint8)
            return raw.view(dtype).reshape(shape).cuda()

        a = load("a", e4m3, (m, k))
        sfa = load("sfa", torch.float32, (kb, tma_m))
        b = load("b", e4m3, (n, k))
        sfb = load("sfb", torch.float32, (n // 128, kb))
        ours = load("d", torch.bfloat16, (m, n))
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        if kind == "gemm":
            from vllm.utils.deep_gemm import fp8_gemm_nt

            print(f"== vllm fp8_gemm_nt N={n} K={k} M={m}", flush=True)
            fp8_gemm_nt((a, sfa[:, :m].t().contiguous()), (b, sfb), out, is_deep_gemm_e8m0_used=False)
        else:
            from flashinfer.gemm import fp8_blockscale_gemm_sm90

            fp8_blockscale_gemm_sm90(a, b, input_scale=sfa.contiguous(), weight_scale=sfb, out=out)
        torch.cuda.synchronize()
        diff = int((out.view(torch.int16) != ours.view(torch.int16)).sum().item())
        if diff:
            bad += 1
            print(f"PARITY {stem} DIFF {diff} of {m * n}", flush=True)
        else:
            print(f"PARITY {stem} SAME ({m * n} outputs)", flush=True)
    print(f"parity: {len(stems) - bad} SAME, {bad} DIFF")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
