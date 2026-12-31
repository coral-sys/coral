# Vendored vLLM v0.35.0 attention (gfx90a AOT)

The files of vLLM's TRITON_ATTN unified attention and attention for vision encoders, and ROCM_ATTN's prefill kernel, at v0.35.0, the version the MI210
parity baseline serves
(`vllm/vllm-openai-rocm:v0.35.0`), verbatim (provenance and digests in `UPSTREAM.toml`):

| File | sha256 |
| --- | --- |
| `vllm/v1/attention/ops/triton_unified_attention.py` | `804f6414999a40053af64ed1a04113db97e1452b8c0b600d4c0067b83d4bbf8f` |
| `vllm/v1/attention/ops/triton_attention_helpers.py` | `329a61710b3397b4a94f6d9c3336251642effb692718e02771aef3154fd1ebcb` |
| `vllm/v1/attention/ops/prefix_prefill.py` | `c45b7be58f6246717aec8ed7d3257d5558dc405328e96dd02bfa9a5589111a9f` |
| `vllm/v1/attention/ops/triton_prefill_attention.py` | `0ab956d00b93071ad75ed104fff710ce569ec600f4ab6af19649b479c53b7a33` |

The MI210 attention entries at page 16 and the pictures' attention build from this tree (each spec's `path` is `src/vllm_tree_v035`),
and so do the prefill and split attention entries of the H100's `dense_h5376`. Every other file is a
symlink to the import shim of the same path in `../vllm_tree`, which holds vLLM 0.33 (a2bcb5657) for the other H100 entries
and the rest of the MI210 set. The KV write, `triton_reshape_and_cache_flash.py`, is byte-identical in 0.33 and 0.35
(sha256 `c04f325a7de8176462d7028dd28dad4fd7a2c3917556439fd245ea3a22621812`), so it is not copied here: its entries
build from `../vllm_tree`.
