# The experts' first product with the gate at its end, for H100 (sm_90)

vLLM 0.34.0 multiplies a row by both halves of an expert's `gate_up` weight in one launch (`fused_moe_kernel`), writes both, and has a second launch (`act_and_mul_kernel`) write
`silu(gate) * up`. The kernel here does both in one launch. **It is vLLM's text with one switch more, `GATED`**; what does not stand under the switch is vLLM's own, and so are its compiler and its
flags.

- **What `GATED` changes:** a tile of the weight takes a gate's column and its partner's side by side, and the block writes the gated numbers, half as many. The weight lies as before.
- **The rounding is vLLM's:** both halves to 16 bits, `silu` to 16 bits, the product to 16 bits. On an NVIDIA H100 80GB HBM3 the gated numbers were the same 16 bits as those of vLLM's two launches
  in every case asked (16 to 4,096 rows, made-up weights of DeepSeek-V2-Lite's sizes).
- **What it gives:** the experts' part of 26 layers in 20.34 ms for 21.83 at 2,048 rows, and in 33.73 for 36.43 at 4,096, both on tiles of 128 by 256 (28 December 2026, one run).
- **It reads the weight by pointers alone:** a box of a tensor map cannot take two places of a row.

| Entry | Tile, rows by columns by depth | Used for |
| --- | --- | --- |
| `moe_gated_up_bf16_m16_n64_k128_w4_s4` | 16 by 64 by 128 | 2 to 32 rows |
| `moe_gated_up_bf16_m64_n128_k64_w8_s3` | 64 by 128 by 64 | 256 and 512 rows |
| `moe_gated_up_bf16_m128_n128_k64_w8_s3` | 128 by 128 by 64 | 768 rows |
| `moe_gated_up_bf16_m128_n256_k64_w8_s4` | 128 by 256 by 64 | 1,024 rows and more |

Contracts: `h100-experts`, `experts_halved_live.rs` and `experts_halved_wide.rs`.
