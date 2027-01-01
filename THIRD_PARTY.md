# Third-party code in Coral

Every third-party file under `coral/` records its origin.

- Verbatim copies, and binaries compiled from or extracted out of upstream code, are never edited. The
  `UPSTREAM.toml` of their directory lists each one: repository, exact commit, upstream path, SPDX license and the
  sha256 of our bytes.
- A ported or modified file starts with two comment lines:
  `Upstream: <repo> @ <commit> <path>[, <path>...] (<SPDX>)` and `Changes: <what changed>`. A ported file whose
  bytes feed a pinned build identity (kernel source digests chained into code-object manifests) is instead a
  `kind = "ported"` entry of its directory's `UPSTREAM.toml` until the owning lane next re-blesses it.
- New vendored files land with their entry or header in the same PR. That entry is the only bookkeeping: never
  edit this file to list them. `tools/hygiene.py` (run by `tools/lint.sh`) checks that every entry names a file
  that exists and that a verbatim entry's `sha256` matches its bytes.

## By upstream project

The table is generated from every `UPSTREAM.toml`, one row per directory, repository and version, and is never
committed, so two pull requests that vendor files never conflict here. Print it with
`python3 tools/hygiene.py --third-party`; the release repository's copy of this file carries it in place of the
marker below. Each directory's `UPSTREAM.toml` header says what its files are for.

| Directory (its `UPSTREAM.toml`) | Repository | Version | License | Files |
| --- | --- | --- | --- | --- |
| `server/frontends/openai/src/text` | https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 | `7872f01b1d1f` | MIT | 1 ported |
| `std/drivers/pjrt` | https://github.com/jax-ml/jax | jaxlib 0.12.2 | Apache-2.0 | 1 ported |
| `std/drivers/pjrt` | https://github.com/openxla/xla | `7569bb963f90` | Apache-2.0 | 1 ported |
| `std/kernels/h100/kernels/sm90-fa3/probe` | https://github.com/vllm-project/flash-attention | `d8dca8f06c74` | BSD-3-Clause | 1 ported |
| `std/kernels/h100/kernels/sm90-fa3/src` | https://github.com/NVIDIA/cutlass | `62750a2b75c8` | BSD-3-Clause | 184 verbatim |
| `std/kernels/h100/kernels/sm90-fa3/src` | https://github.com/vllm-project/flash-attention | `d8dca8f06c74` | BSD-3-Clause | 33 verbatim |
| `std/kernels/h100/kernels/sm90-fi-gdn/src` | https://github.com/flashinfer-ai/flashinfer | `7eed401d3e41` | Apache-2.0 | 10 verbatim |
| `std/kernels/h100/kernels/sm90-fi-norm/src` | https://github.com/flashinfer-ai/flashinfer | flashinfer-python 0.7.3 (the version vLLM v0.34.0 pins in requirements/cuda.txt; PyPI wheel flashinfer_python-0.7.3-py3-none-any.whl, sha256 548a3ea1f9057025ace0a21b298824f8de049eb4b6c5c458f763309509e2ae40) | Apache-2.0 | 1 ported, 17 verbatim |
| `std/kernels/h100/kernels/sm90-flashmla/src` | https://github.com/NVIDIA/cutlass | `4faf1a1568cf` | BSD-3-Clause | 136 verbatim |
| `std/kernels/h100/kernels/sm90-flashmla/src` | https://github.com/vllm-project/FlashMLA | `847ef308bb7a` | MIT | 27 verbatim |
| `std/kernels/h100/kernels/sm90-fp8-linear/src` | https://github.com/NVIDIA/cutlass | commit f3fde58372d33e9a5650ba7b80fc48b3b49d40c8 (v4.2.1, DeepGEMM 82ca617e's third-party/cutlass submodule, installed into vllm/third_party/deep_gemm/include) | BSD-3-Clause | 58 verbatim |
| `std/kernels/h100/kernels/sm90-fp8-linear/src` | https://github.com/flashinfer-ai/flashinfer | v0.7.3, commit 775207deb34055667df89ed618fb4b06fc84de74 (the flashinfer-python==0.7.3 vLLM v0.34.0 requires; NVIDIA TensorRT-LLM's DeepGEMM fork, JIT include dir csrc/nv_internal/tensorrt_llm) | Apache-2.0 | 18 verbatim |
| `std/kernels/h100/kernels/sm90-fp8-linear/src` | https://github.com/pytorch/pytorch | v2.14.0, commit 2b3ec34829036a65cd9d1398ea72a0167dc37470 (the torch==2.14.0 vLLM v0.34.0 builds against, requirements/cuda.txt) | BSD-3-Clause | 25 verbatim |
| `std/kernels/h100/kernels/sm90-fp8-linear/src` | https://github.com/vllm-project/DeepGEMM | commit 82ca617e5879d0efb0aba5b91b1c81852588af6f (the GIT_TAG vLLM v0.34.0 pins in cmake/external_projects/deepgemm.cmake) | MIT | 17 verbatim |
| `std/kernels/h100/kernels/sm90-fp8-linear/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca | Apache-2.0 | 5 verbatim |
| `std/kernels/h100/kernels/sm90-hadamard/src` | https://github.com/vllm-project/vllm | `5f121cffb499` | BSD-3-Clause | 1 verbatim |
| `std/kernels/h100/kernels/sm90-humming/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 1 verbatim |
| `std/kernels/h100/kernels/sm90-moe-gate/src` | https://github.com/vllm-project/vllm | `62d4bc3c7e33` | Apache-2.0 | 1 ported |
| `std/kernels/h100/kernels/sm90-qwen/src` | https://github.com/vllm-project/vllm | `a2bcb5657a88` | Apache-2.0 | 1 ported |
| `std/kernels/h100/kernels/sm90-qwen/src/sglang_tree` | https://github.com/sgl-project/sglang | commit b9736a9efcceafeb3be75c9fc574c9015831c902 (main) | Apache-2.0 | 2 verbatim |
| `std/kernels/h100/kernels/sm90-qwen/src/vllm034` | https://github.com/vllm-project/vllm | `62d4bc3c7e33` | Apache-2.0 (4); Apache-2.0 AND BSD-3-Clause (1); Apache-2.0 AND MIT (1) | 6 verbatim |
| `std/kernels/h100/kernels/sm90-v4-attention/src` | https://github.com/pytorch/pytorch | v2.14.0 (the tag's file) | BSD-3-Clause | 2 verbatim |
| `std/kernels/h100/kernels/sm90-v4-attention/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 2 verbatim |
| `std/kernels/h100/kernels/sm90-v4-attention/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 6 verbatim |
| `std/kernels/h100/kernels/sm90-v4-flashmla-plan/src/plan` | https://github.com/vllm-project/FlashMLA | commit 847ef308bb7a6828c8117301f5a5a84a095a90e8 | MIT | 2 verbatim |
| `std/kernels/h100/kernels/sm90-v4-flashmla-prompt/src/four` | https://github.com/vllm-project/FlashMLA | commit 847ef308bb7a6828c8117301f5a5a84a095a90e8 | MIT | 3 ported |
| `std/kernels/h100/kernels/sm90-v4-flashmla-prompt/src/prompt` | https://github.com/NVIDIA/cutlass | commit 4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b | BSD-3-Clause | 18 verbatim |
| `std/kernels/h100/kernels/sm90-v4-flashmla-prompt/src/prompt` | https://github.com/vllm-project/FlashMLA | commit 847ef308bb7a6828c8117301f5a5a84a095a90e8 | MIT | 1 verbatim |
| `std/kernels/h100/kernels/sm90-v4-flashmla/src/v4` | https://github.com/NVIDIA/cutlass | commit 4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b | BSD-3-Clause | 3 verbatim |
| `std/kernels/h100/kernels/sm90-v4-flashmla/src/v4` | https://github.com/vllm-project/FlashMLA | commit 847ef308bb7a6828c8117301f5a5a84a095a90e8 | MIT | 8 verbatim |
| `std/kernels/h100/kernels/sm90-v4-index/src/index` | https://github.com/NVIDIA/cutlass | commit f3fde58372d33e9a5650ba7b80fc48b3b49d40c8 (v4.2.1, DeepGEMM 82ca617e's third-party/cutlass submodule, installed into vllm/third_party/deep_gemm/include) | BSD-3-Clause | 6 verbatim |
| `std/kernels/h100/kernels/sm90-v4-index/src/index` | https://github.com/vllm-project/DeepGEMM | commit 82ca617e5879d0efb0aba5b91b1c81852588af6f (the GIT_TAG vLLM v0.34.0 pins in cmake/external_projects/deepgemm.cmake) | MIT | 3 verbatim |
| `std/kernels/h100/kernels/sm90-v4-query/src` | https://github.com/Dao-AILab/quack | quack-kernels 0.6.5 (the version vLLM v0.34.0 pins in requirements/cuda.txt; PyPI wheel quack_kernels-0.6.5-py3-none-any.whl, sha256 df1ddd31366c82eb9692fe087c671209189dcbde53c909c81a865d4ee66b158d) | Apache-2.0 | 9 verbatim |
| `std/kernels/h100/kernels/sm90-v4-query/src` | https://github.com/vllm-project/vllm | v0.34.0 (PyPI wheel vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl, sha256 79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2) | Apache-2.0 (6); BSD-3-Clause (1) | 7 verbatim |
| `std/kernels/h100/kernels/sm90-v4-router/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 2 verbatim |
| `std/kernels/h100/kernels/sm90-v4-router/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 1 verbatim |
| `std/kernels/h100/kernels/sm90-vllm-cache/src` | https://github.com/pytorch/pytorch | torch 2.14.0 (the version vLLM v0.34.0 builds against: its pyproject.toml pins torch == 2.14.0), copied from the PyPI wheel torch-2.14.0-cp312-cp312-manylinux_2_28_x86_64.whl, sha256 fecffb58f51fd643d213acd68da21cc3fc19bea05a3bc64b4ee55128f47a4963 | BSD-3-Clause | 52 verbatim |
| `std/kernels/h100/kernels/sm90-vllm-cache/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca | Apache-2.0 | 20 verbatim |
| `std/kernels/h100/kernels/sm90-vllm-gate/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 1 verbatim |
| `std/kernels/h100/kernels/sm90-vllm-pos/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 1 verbatim |
| `std/kernels/h100/kernels/sm90-vllm-spec/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 4 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-mhc/src` | https://github.com/NVIDIA/cutlass | TileLang 0.1.12, copied from the PyPI wheel tilelang-0.1.12-cp38-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl, sha256 bbeb5573cbe2544a51a5c9a6cc737c5e3b5c2d95411caa3687fd9b08eb9d5f97 (vLLM v0.34.0 runs with it), its copy of CUTLASS | BSD-3-Clause | 20 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-mhc/src` | https://github.com/NVIDIA/cutlass | v4.2.1 | BSD-3-Clause | 1 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-mhc/src` | https://github.com/tile-ai/tilelang | TileLang 0.1.12, copied from the PyPI wheel tilelang-0.1.12-cp38-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl, sha256 bbeb5573cbe2544a51a5c9a6cc737c5e3b5c2d95411caa3687fd9b08eb9d5f97 (vLLM v0.34.0 runs with it) | MIT | 11 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-mhc/src` | https://github.com/vllm-project/DeepGEMM | commit 82ca617e5879d0efb0aba5b91b1c81852588af6f (the GIT_TAG vLLM v0.34.0 pins in cmake/external_projects/deepgemm.cmake) | MIT | 13 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-mhc/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 10 ported |
| `std/kernels/h100/kernels/sm90-vllm034-moe/src` | https://github.com/pytorch/pytorch | torch 2.14.0 (PyPI wheel torch-2.14.0-cp312-cp312-manylinux_2_28_x86_64.whl) | BSD-3-Clause | 55 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-moe/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca | Apache-2.0 | 12 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-silu-fp8/src` | https://github.com/pytorch/pytorch | torch 2.14.0 (PyPI wheel torch-2.14.0-cp312-cp312-manylinux_2_28_x86_64.whl) | BSD-3-Clause | 3 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-silu-fp8/src` | https://github.com/pytorch/pytorch | torch 2.14.0 (the version vLLM v0.34.0 builds against: its pyproject.toml pins torch == 2.14.0), copied from the PyPI wheel torch-2.14.0-cp312-cp312-manylinux_2_28_x86_64.whl, sha256 fecffb58f51fd643d213acd68da21cc3fc19bea05a3bc64b4ee55128f47a4963 | BSD-3-Clause | 52 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-silu-fp8/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca | Apache-2.0 | 16 verbatim |
| `std/kernels/h100/kernels/sm90-vllm034-topk/src` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file) | Apache-2.0 | 6 verbatim |
| `std/kernels/h100/kernels/sm90/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca | Apache-2.0 | 2 verbatim |
| `std/kernels/h100/kernels/sm90/src/vllm034_tree` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca (the tag's file, equal byte for byte to the vllm 0.34.0 install the Parity track's gen_fmoe.py runs) | Apache-2.0 | 1 verbatim |
| `std/kernels/h100/kernels/sm90/src/vllm_tree` | https://github.com/vllm-project/vllm | v0.33.0 (vllm-0.33.0.tar.gz, sha256 f4c33c2503d52bb411146afa9618a4f48bed68912f617e6803ac8d76e4c74112) | Apache-2.0 | 17 verbatim |
| `std/kernels/h100/vendor` | https://github.com/NVIDIA/cutlass | `62750a2b75c8` | BSD-3-Clause | 22 verbatim |
| `std/kernels/h100/vendor` | https://github.com/flashinfer-ai/flashinfer | FlashInfer 0.7.3, copied from the PyPI wheel flashinfer_python-0.7.3-py3-none-any.whl, sha256 548a3ea1f9057025ace0a21b298824f8de049eb4b6c5c458f763309509e2ae40 (vLLM v0.34.0's requirements/cuda.txt pins flashinfer-python==0.7.3) | Apache-2.0 | 3 verbatim |
| `std/kernels/h100/vendor` | https://github.com/pytorch/pytorch | torch 2.14.0 (PyPI wheel torch-2.14.0-cp312-cp312-manylinux_2_28_x86_64.whl) | BSD-3-Clause | 54 verbatim |
| `std/kernels/h100/vendor` | https://github.com/vllm-project/vllm | v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca | Apache-2.0 | 16 verbatim |
| `std/kernels/mi210/kernels/gfx90a/src` | https://github.com/vllm-project/vllm | `a2bcb5657a88` | Apache-2.0 | 2 ported |
| `std/kernels/mi210/kernels/gfx90a/src/vllm_rocm` | https://github.com/vllm-project/vllm | `a2bcb5657a88` | Apache-2.0 | 4 ported, 3 verbatim |
| `std/kernels/mi210/kernels/gfx90a/src/vllm_tree` | https://github.com/vllm-project/vllm | `4ba787ec9959` | Apache-2.0 AND BSD-3-Clause | 1 verbatim |
| `std/kernels/mi210/kernels/gfx90a/src/vllm_tree` | https://github.com/vllm-project/vllm | `62d4bc3c7e33` | Apache-2.0 | 1 verbatim |
| `std/kernels/mi210/kernels/gfx90a/src/vllm_tree` | https://github.com/vllm-project/vllm | `a2bcb5657a88` | Apache-2.0 (11); Apache-2.0 AND BSD-3-Clause (1); Apache-2.0 AND MIT (12) | 2 ported, 22 verbatim |
| `std/kernels/mi210/kernels/gfx90a/src/vllm_tree_v035` | https://github.com/vllm-project/vllm | `4cc0dd4cb95e` | Apache-2.0 | 4 verbatim |
| `std/lowerings/stablehlo` | https://github.com/vllm-project/tpu-inference | `8c924ec10350` | Apache-2.0 | 64 ported |
| `std/models/configs` | https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8 | `c653bba46dfa` | Apache-2.0 | 1 ported |
| `std/models/configs` | https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 | `7872f01b1d1f` | MIT | 1 ported, 2 verbatim |
| `tests/fixtures/text` | https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8 | `c653bba46dfa` | Apache-2.0 | 1 verbatim, 2 verbatim-gzip |
| `tests/fixtures/text/deepseek_v4` | https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 | `7872f01b1d1f` | MIT | 9 verbatim |
| `tools/tpubuild/kernels/upstream/tpu_inference/kernels/mla/v1` | https://github.com/vllm-project/tpu-inference | `8c924ec10350` | Apache-2.0 | 1 verbatim |
| `tools/tpubuild/kernels/upstream/tpu_inference/kernels/ragged_paged_attention/v3` | https://github.com/vllm-project/tpu-inference | `8c924ec10350` | Apache-2.0 | 2 verbatim |

1134 third-party files, every one listed in the `UPSTREAM.toml` of its directory.

Written by a compiler, and so in no `UPSTREAM.toml`: the 66 files `k_<8 hex digits>.py` and `k_<8 hex digits>_nf.py` in the folders
`src/inductor/` of four kernel sets. PyTorch's compiler TorchInductor (BSD-3-Clause) wrote them: 53 from code of vLLM (Apache-2.0), the
other 13 from functions of our own (`src/torch_ops/` in `std/kernels/mi210/kernels/gfx90a`). Five of the 53, the `_nf` ones, are changed by us,
and their heads say what changed. Neither license says whether a compiler's output falls under it, so both are named here; their texts are in
`LICENSES/`, and PyTorch's with its holders in the list below.

Written by a tool out of upstream's code, and listed: most of the TPU's pinned kernel texts, `std/lowerings/stablehlo/calls/*.mlir`. JAX and Pallas
wrote them, and the kernel's body in them is made of vLLM's tpu-inference (Apache-2.0, Copyright Google LLC); `std/lowerings/stablehlo/UPSTREAM.toml`
names the origin of each. The kernels themselves stand unchanged in `tools/tpubuild/kernels/upstream`.

**Google's TPU library, libtpu, is not here, and nothing of it may be added**: not `libtpu.so` or its wheel, whose license is the Google Cloud Platform
Terms of Service, and no program that it compiled (`*.pjrt`) or whole text that it printed of one. `tools/tpubuild/env` names its version and digest, and
whoever builds fetches it from its own package.

Not third-party despite the names: copies from this project's own engines, the vLLM and PyTorch import shims in
`std/kernels/stand-ins` (links to them stand in the kernel folders, and the `first_party` list of each `UPSTREAM.toml` names them), and kernels that reimplement an upstream algorithm without its
code. Code that only calls or `#include`s an
upstream library at build time (FlashInfer headers, XQA, cuBLASLt, TVM-FFI) vendors nothing; those libraries are
trust assumptions in `trust/assumptions/`.

## License texts

Coral itself is MIT-licensed: `LICENSE` here, the `license = "MIT"` every crate declares. `LICENSES/` holds the
texts of the third-party licenses above (Apache-2.0, LLVM-exception, MIT, BSD-3-Clause), each named by its SPDX id; the copyright
notices stay in the vendored files, which are never edited. Every publishable crate ships `LICENSE`, and a crate that
vendors third-party files also ships `LICENSES/<id>.txt` for each SPDX id its `UPSTREAM.toml` entries name, as links
into this directory. Today `coral-frontend-openai` alone does, for DeepSeek's test texts and chat template (MIT). The H100 and MI210 kernel trees
are not published as crates, and keep their own `LICENSES/` beside the vendored files. `tools/publish.py` checks both, and after
`cargo package` checks that each packaged archive holds the texts.

## Whose code it is: the MIT and BSD-3-Clause projects

Both licenses ask that the holder's line and the text go with the code. `LICENSES/MIT.txt` and `LICENSES/BSD-3-Clause.txt` are the
bare texts without a holder. The projects' own files are these, unchanged. The `repo` of an entry in an `UPSTREAM.toml` says which of
them it falls under.

MIT:

- FlashMLA, commit `847ef308bb7a6828c8117301f5a5a84a095a90e8`: `LICENSES/MIT.flashmla.txt`.
- DeepGEMM, commit `82ca617e5879d0efb0aba5b91b1c81852588af6f`: `LICENSES/MIT.deepgemm.txt`.
- TileLang 0.1.12: `LICENSES/MIT.tilelang.txt`.
- flash-linear-attention, whose code vLLM changed and holds in `vllm/third_party/flash_linear_attention/`:
  `LICENSES/MIT.flash-linear-attention.txt`. vLLM does not say which version it took. The text is that of 0.4.1, the last with the years
  that vLLM's files name. Each of our copies keeps vLLM's own line, "Copyright (c) 2023-2025, Songlin Yang, Yu Zhang".
- DeepSeek-V4-Flash, whose test texts are in `tests/fixtures/text/deepseek_v4`: `LICENSES/MIT.deepseek-v4-flash.txt`.

BSD-3-Clause, each in one of the kernel folders that have code of it:

- CUTLASS, commit `62750a2b75c802660e4894434dc55e839f322277`: `std/kernels/h100/kernels/sm90-fa3/src/cutlass/LICENSE.txt`.
- CUTLASS, commit `4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b`: `std/kernels/h100/kernels/sm90-flashmla/src/cutlass/LICENSE.txt`.
- CUTLASS 4.2.1: `std/kernels/h100/kernels/sm90-fp8-linear/src/cutlass/LICENSE.txt`; the copy that TileLang ships:
  `std/kernels/h100/kernels/sm90-vllm034-mhc/src/tilelang/LICENSE-cutlass.txt`.
- PyTorch 2.14.0: `std/kernels/h100/kernels/sm90-fp8-linear/src/torch/LICENSE`.
- flash-attention, commit `d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c`:
  `std/kernels/h100/kernels/sm90-fa3/src/flash-attention/LICENSE`.
- causal-conv1d, from which vLLM adapted its `causal_conv1d.py`: `LICENSES/BSD-3-Clause.causal-conv1d.txt`. vLLM does not say which
  version it took. The text is that of the project's main branch on 30 December 2026.
- The Hadamard kernel by Meta has its text in the file itself.

## Notices

Apache-2.0 asks in section 4(d) that the notices of a project's `NOTICE` file go with its code. Of the Apache-2.0 projects
whose files are here, FlashInfer alone has one. It stands unchanged in `LICENSES/`, once for each version that is used:

- `LICENSES/NOTICE.flashinfer-0.7.3.txt`, of 0.7.3 (commit `775207deb34055667df89ed618fb4b06fc84de74`), for the code in
  `std/kernels/h100/kernels/sm90-fi-norm`, `std/kernels/h100/kernels/sm90-fp8-linear` and `std/kernels/h100/vendor`.
- `LICENSES/NOTICE.flashinfer-7eed401d.txt`, of commit `7eed401d3e417b6e00d714f4ce4e6a7aa5ab1168`, for the code in
  `std/kernels/h100/kernels/sm90-fi-gdn`.
