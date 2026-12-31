# Vendored vLLM kernels (gfx90a AOT)

Verbatim files of vLLM `0.33.0rc1.dev806+ga2bcb5657`, copied from the ROCm image the MI250 parity
baseline runs (`vllm-openai-rocm-nightly-20261105.sif`, `/usr/local/lib/python3.12/dist-packages/vllm`):

| File | sha256 |
| --- | --- |
| `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` | `9915fb0fe69f3b1205eff1532cb51c4cb640badd4e1bdf8dddced89de6e2ed69` |
| `vllm/third_party/flash_linear_attention/ops/op.py` | `456da84fd12411cf53c96a90dd4f78f49afb454c3d51d2c524ea8e7106fe8ae5` |
| `vllm/third_party/flash_linear_attention/ops/utils.py` | `d6c90d36505e02086954c23ca4dd2fea82a69416d68ff1d0501e16b3148b5b0c` |
| `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` | `52f56188b2a08f1214dbe70e04235fb1260f94ffaaae2b5ab8f72f281643fad2` |
| `vllm/third_party/flash_linear_attention/ops/layernorm_guard.py` | `014fe7c612f4d5987c23fdb8a2734eb415ef5de0cbee66309c13c95149ac992a` |
| `vllm/third_party/flash_linear_attention/ops/chunk_delta_h.py` | `e900d52b8ab8e4479c21908176fd80b0ae6a4b8a194b213f02a029993d885d30` |
| `vllm/third_party/flash_linear_attention/ops/chunk_o.py` | `9b8476c16ac6fff9f0a99cac01e540f893bb1cc6cfa48347182386e399ab2133` |
| `vllm/third_party/flash_linear_attention/ops/chunk_scaled_dot_kkt.py` | `ae443be743a95b2b2fb8859d2ee8f9921887a50b1b33b5ede4058a8bb5438856` |
| `vllm/third_party/flash_linear_attention/ops/cumsum.py` | `00112b60f4e51ae1f8ee6aa4ce4b3f31fabfad6900e5381c2e205bf69702cb4d` |
| `vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py` | `b0ed133f08afe6dd47136cc31117e0b77bba86464bfce730b463115d8dcae3de` |
| `vllm/third_party/flash_linear_attention/ops/index.py` | `a4f8b2c052635cb519a80099e8a85411d1d5d6880b38f466788259bbe66b154d` |
| `vllm/third_party/flash_linear_attention/ops/solve_tril.py` | `a3cb75fc5b20ef2b1222201cd91f350b5db6a82efa53c9b1a76ae2907ba4e81b` |
| `vllm/third_party/flash_linear_attention/ops/wy_fast.py` | `e2becd3f207282e75f63a3fb3c69e2c865dfa66c35aa5c23997392bdaa97fc61` |
| `vllm/v1/attention/ops/triton_unified_attention.py` | `4f376e7a028866d3bff3c28839d0f9ea2e09257d1bfb2e0e666e2fd623bc2ff7` |
| `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` | `c04f325a7de8176462d7028dd28dad4fd7a2c3917556439fd245ea3a22621812` (fetched from the pinned commit on GitHub) |
| `vllm/v1/attention/ops/triton_attention_helpers.py` | `ef697fa4fa19c2543d9001c1db6cf6e8c5da22dd36ec5c1bc29f6a9ac8a59da9` (equal to the image's copy) |
| `vllm/vllm_flash_attn/flash_attn_interface.py` | `234b33a0816e5ddc91ae5a9ac7238dd33803bd086c92f97ab904720ce261bfc3` (vLLM 0.33.0's sdist, tag commit 4ba787ec99; never imported, and no build or tool reads it) |

Everything else under this directory (`__init__.py` files, `vllm/platforms`, `vllm/triton_utils`, `vllm/utils/platform_utils.py`,
`vllm/logger.py`, `vllm/utils/math_utils.py`, `vllm/platforms/rocm.py`, `vllm/utils/gpu_sync_debug.py`, `vllm/utils/torch_utils.py`,
`vllm/v1/attention/backends/utils.py`, `vllm/envs.py`, `vllm/v1/kv_cache_interface.py`, `vllm/model_executor/layers/quantization`, `vllm/model_executor/warmup`, `torch`, `einops`, `numpy`) is an import shim so the verbatim modules
import in the pinned Triton AOT environment, which has neither vLLM nor PyTorch. Shims run only at
build time and supply no kernel code: every constexpr is passed by the spec. `tools/kbuild/gfx90a_rebuild.py`
puts this directory on `sys.path` for specs with `"path": "src/vllm_tree"`, and `cuda_rebuild.py` for the H100 specs that name it.
A shim that the H100's builds take too is a link to `std/kernels/stand-ins`, which no card owns.
