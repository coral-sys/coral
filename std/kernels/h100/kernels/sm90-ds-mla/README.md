# DeepSeek-V2-Lite MLA helper kernels for H100 (sm_90): FA3 prefill helpers and the rotary embedding

The project's own kernels around FlashAttention-3 in DeepSeek-V2-Lite's prefill (vLLM's non-absorbed MLA with chunked
context). Per context chunk they gather the chunk's cached latent rows (from the pool that keeps every layer's region
in one page, through vLLM's chunk plan), assemble each head's key from the latent and
the `kv_b` up-projection, and, on the first call only, rotate the query's rotary columns. vLLM does these steps with
PyTorch indexing and its rotary op, so there is no kernel to adopt.

Each is a library object of its own.

- `src/ds_mla_fa3.cu`: the three entries, `ds_mla_kgather`, `ds_mla_knope` and `ds_mla_qrope`. Each comment states the
  grid and block.
- `src/ds_mla_rope_pos.cu`: `ds_mla_rope_pos`, the mixed step's rotary embedding. vLLM v0.34 runs DeepSeek's rotation as torch
  ops compiled by Inductor (`DeepseekScalingRotaryEmbedding.forward_static`, GPT-J interleaved pairs), so there is no
  kernel to adopt. In place, per token row at its position (`pos`, one word a row): every query
  head's 64 rotary columns (`q [rows][heads][192]`, columns 128..192) and the latent key's (`kv [rows][576]`, columns
  512..576), by angle `p * inv_freq[i]` with cosine and sine times the YaRN gain, the rotation `ds_mla_qrope` applies
  (`inv_freq` is a table of 32 frequencies). Its own source file, so the three FA3 helpers keep their
  digests. No contract: `src/latent_in.cu` stands in its place.
- `src/latent_in.cu` (own): what a step does with a row's latent before it attends, one block a row: the latent's norm, the turn of `ds_mla_rope_pos` and vLLM's store into the
  row's cell of the page, for three launches. `ds_latent_in` turns the queries where they lie. `ds_latent_in_apart` is built from the same text for steps of up to 512 rows, in which one product
  gives the queries and the latent as one row of 3,648 numbers: it only reads that row and writes the queries to rows of 3,072. Contracts: `h100-attention`, `latent_in.rs`.
- `src/chosen_order.cu` (own): `chosen_order_e64_k6_s2`, the choice of six of 64 experts for each row of a step behind vLLM's router, and the lists of the rows of each expert, in one block. Contract:
  `h100-experts`, `experts_routed.rs`.
- `src/ds_mla_kpe.cu`: `ds_mla_kpe`, the prompt keys' rotary columns: each head's 64 rotary key columns
  (`k [rows][heads][192]`, columns 128..192) copied from the row's rotated latent key (`kv [rows][576]`, columns
  512..576). vLLM v0.34 does this copy with PyTorch at 16 heads (`_concat_k_nope_k_pe`; FlashInfer's `concat_mla_k`
  only at 128 heads), so there is no kernel to adopt; `ds_mla_knope` writes the other 128 columns.
- `src/moe_pick8_live.cu`: `moe_pick8_live_e64_k6` (own), a row's eight expert choices with their weights: the router's six and, after them, the two
  halves of the shared expert as experts 64 and 65 with weight 1. A row that no request has gets -1 for all eight, which vLLM's expert kernels
  take for no expert; one word says how many rows are live. It is `sm90-qwen`'s `moe_pick9_live.cu` without the shared expert's gate. vLLM's router can write the
  -1 itself, but not for the two choices after its own. Contracts: `h100-experts`, `experts_halved_live.rs` and `experts_halved_wide.rs`.

- `src/latent_sides.cu`, `src/latent_gather.cu`, `src/latent_keys.cu` (own): the helpers of a step in which some requests have more than 512 new rows. vLLM sends such a request to the
  attention over whole keys and all others to the one over latents, and decides it on the host. `latent_sides_t128` decides it on the card, by the same border, and says where each request's keys
  begin; one whose keys find no room among 40,960 stays with the latents. `latent_gather_p16` is `ds_mla_kgather` for those tables, and `latent_keys_d192` is `ds_mla_knope`; it writes zeros behind
  a request's last key, since the attention loads whole tiles. Contract: `h100-attention`, `latent_rows_long.rs`.

**Accuracy of the two rotations** (`ds_mla_rope_pos`, `ds_mla_qrope`), for a result `y` of the pair `(x0, x1)`:

`|o - y| <= h(o) + 2^-21 |gain| sqrt(x0^2 + x1^2)`, `h(o)` half a bf16 unit at the stored value `o`

- `y` takes the angle **as the kernel computes it, in f32**: `(float)p * inv_freq[i]`, rounded once (`ds_mla_rope_pos.cu:53`,
  `ds_mla_fa3.cu:83`). Against the exact angle the result is off by up to 0.34 % of the pair at positions up to 163,840.
- The second term is the f32 arithmetic before the store (`ds_mla_rope_pos.cu:54-55, 63-64`, `ds_mla_fa3.cu:84-86`): `cosf` and `sinf` 2 ulp
  each, the gain, each pair product and their sum rounded once, together `7 * 2^-24` of `|x0 c| + |x1 s|`, which is at most
  `|gain| sqrt(x0^2 + x1^2)`. The store then moves that f32 value by at most `h(o)`. The second term is what remains where the two products cancel: there no number of units of `y` is enough.

Held to an H100 on 24 December 2026, `ds_mla_rope_pos` as a build with the same arithmetic that read each position as the second
of two words, not as the entry itself: 14,343 cases of each, up to 8,192 rows, positions up to 163,840, gain
0.9. Worst share of the bound 0.99992 for both, all of it the last rounding. Every position one too high was refused, in 14,343 of
14,343. A bound of two units in the last place of the result fails by a factor of up to 65,450 where the
products cancel.

- `specs/<entry>.json`: the build recipe of each entry: nvcc, `-O3`, `sm_90`, no fast math (`ds_mla_qrope`'s and
  `ds_mla_rope_pos`'s `cosf`/`sinf` keep their documented accuracy). The source is pinned by SHA-256.
- `manifests/<entry>.manifest`: written by the build. Each holds the symbol, the pinned `code-sha256` (the whole
  cubin), the block, the arguments and provenance.
- `toolchains.json`: nvcc 13.1 in the `nvidia/cuda` devel image, pinned by digest.

Build through the kernel object builder (`tools/kbuild`, which runs nvcc in the pinned image with a fixed module id and
refuses any digest mismatch):

```
python3 -I tools/kbuild/cuda_rebuild.py OUT --kernels std/kernels/h100/kernels/sm90-ds-mla
```

The server of DeepSeek-V2-Lite (`h100-deepseek-v2`) launches `ds_latent_in`, `ds_latent_in_apart`, `chosen_order_e64_k6_s2`, `moe_pick8_live_e64_k6` and the three `latent_*` entries. `ds_mla_kgather`,
`ds_mla_knope`, `ds_mla_qrope`, `ds_mla_kpe` and `ds_mla_rope_pos` have no contract, so no server launches them.
