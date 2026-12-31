#!/usr/bin/env bash
# Qwen3.6 35B A3B FP8, one H100, recorded coding sessions: Coral beside vLLM 0.34.0. README.md says what the environment has to name.
#   DRY_RUN=1 h100-qwen36-fp8.sh     the same run over stand-in servers on a CPU, in seconds
DEPLOYMENT=h100-qwen36-fp8
TITLE="Qwen3.6 35B A3B FP8, one H100, recorded coding sessions"
GPUS_PER_SERVER=1
SIDE_BY_SIDE=yes                       # one host holds both servers at once, each on GPUs of its own
POOL=qwen36 CONTEXT_TOKENS=40960 END_TOKENS=248046,248044
CORAL_HOST_GB=198 VLLM_HOST_GB=190    # free host memory that a start needs; Coral's asks for 197.2 GB before it loads
READY_SECONDS=900

# Coral with three draft tokens of the checkpoint's own drafter, up to 5 more from the request's own text behind them, and pages and recurrent states of earlier turns kept on the host.
CORAL_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID "CORAL_GPU_LEASE={CORAL_GPU_LEASE}" "SLURM_JOB_ID={SLURM_JOB_ID}")
CORAL_COMMAND=("{CORAL}" serve h100-qwen36-fp8-mtp "{CORAL_CHECKPOINT}" "127.0.0.1:{PORT}" --gpus "{GPUS}" --kernels "{CORAL_KERNELS}"
  --objects "{CORAL_OBJECTS}" --cuda "{CUDA}" --lt-root "{CUBLASLT}" --host-cache-pages 72000 --host-cache-states 1000 --max-copy-pages 256 --prefix-cache on
  --enable-prompt-tokens-details on)
CORAL_SAYS=("^h100-qwen36-fp8-mtp: [0-9]+ plans for 1 GPUs" "^h100-qwen36-fp8-mtp: up to 5 draft tokens a request from its own text behind those of the drafter"
  "^host cache for offloaded requests: 72000 pages, 1000 states")

# vLLM at the best that was found for these sessions: the same drafter with three tokens, 128 GiB on the host, a recurrent state kept every 4,352
# tokens. VLLM_USE_DEEP_GEMM_E8M0=0: the checkpoint's own FP8 scales, not rounded to powers of two.
# VLLM_KERNELS keeps what vLLM compiles at its first start, so that every later start is alike.
VLLM_ENV=("PATH={VLLM_NVCC}/bin:{VLLM_SETUP}/venv/bin:/usr/bin:/bin" "CUDA_HOME={VLLM_NVCC}" FLASHINFER_CUDA_ARCH_LIST=9.0a
  CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES={GPUS}" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_DEEP_GEMM_E8M0=0
  "TILELANG_CACHE_DIR={VLLM_KERNELS}/tilelang" "DG_JIT_CACHE_DIR={VLLM_KERNELS}/deep_gemm" "HUMMING_CACHE_DIR={VLLM_KERNELS}/humming-grouped"
  "TRITON_CACHE_DIR={VLLM_KERNELS}/triton" "VLLM_CACHE_ROOT={VLLM_KERNELS}/vllm" "FLASHINFER_WORKSPACE_BASE={VLLM_KERNELS}/flashinfer")
VLLM_FOLDERS=("{VLLM_KERNELS}/tilelang" "{VLLM_KERNELS}/deep_gemm" "{VLLM_KERNELS}/humming-grouped" "{VLLM_KERNELS}/triton" "{VLLM_KERNELS}/vllm" "{VLLM_KERNELS}/flashinfer")
VLLM_COMMAND=("{VLLM_SETUP}/venv/bin/vllm" serve "{MODEL_DIR}" --served-model-name model --host 127.0.0.1 --port "{PORT}" --dtype bfloat16
  --max-num-seqs 32 --enable-prefix-caching --enable-chunked-prefill --async-scheduling --enable-prompt-tokens-details --generation-config vllm
  --language-model-only --max-model-len 262144 --gpu-memory-utilization 0.88
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,40,48,56,64,128,256,512,768,1024,1536,2048,3072,4096,8192]}'
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_lm_head_quantization":"fp8"}' --kv-offloading-size 128
  --prefix-cache-retention-interval 4352 --max-num-batched-tokens 16384)
VLLM_SAYS=("GPU KV cache size: [0-9]+")

NOT_READY=""
. "$(dirname "${BASH_SOURCE[0]}")/lib/run_sweep.sh"
