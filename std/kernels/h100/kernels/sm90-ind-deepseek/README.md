# DeepSeek-V2-Lite's three norms for H100 (sm_90)

vLLM's own ops, unchanged, as PyTorch's compiler (Inductor) turns them into kernels. No line of a source is written or edited here.
**Generated for the MI210, compiled for sm_90. Their speed on an H100 is not measured.** Whether vLLM's compiler writes the same text on
an H100 is not known.

| Entry | What it computes | vLLM's op |
| --- | --- | --- |
| `ind_7f95a79b_sm90` | RMS norm of rows of 2,048 values | `rms_norm` |
| `ind_7a2f4f44_sm90` | RMS norm of the first 512 of each 576 values: the latent. The key part after it is not read. No contract: `sm90-ds-mla`'s `latent_in.cu` norms it now | `rms_norm` |
| `ind_d10fad7b_sm90` | residual add and RMS norm of rows of 2,048 values, the sum and the normed row both stored | `fused_add_rms_norm` |

All take bf16 and epsilon 1e-6. One program is `XBLOCK` rows; `xnumel` is the number of rows.

- `src/inductor/<module>.recipe.json` records everything the compiler was given: vLLM's file, the image, the options, the shapes.
  `tools/kbuild/inductor_op.py` checks it, and in that image on one MI210 generates the source again.
- The latent: vLLM splits each row of 576 inside its compiled graph and norms the first part where it lies (`layers/mla.py`, `kv_lora.split`),
  without a copy. The recipe's `split` does the same, so the source reads rows 576 apart and writes rows of 512. Such a short row is one block:
  this source has no `R0_BLOCK`.
- Block, warps and stages are the ones that Inductor launched on the MI210: 2 rows a program; 8 warps for the 2,048-wide norms, 1 for the latent. Its
  heuristic offers one candidate for these widths, so its tuner times nothing. Nobody has tuned them for the H100.
- `src/inductor/torch` is a link to the shared stand-in for PyTorch (`std/kernels/stand-ins`), which the sources import and do not use.

## Build

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-ind-deepseek --triton 3.8.0=$VENV/bin/python
```

The contracts are in `h100-rows`, `src/contracts/rows/{norm,add_norm}.rs`. They say `on: UNSERVED`, since Llama's catalog has none of them; DeepSeek-V2-Lite's
catalog has all three, and its server launches them.
