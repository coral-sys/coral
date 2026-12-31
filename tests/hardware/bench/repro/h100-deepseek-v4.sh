#!/usr/bin/env bash
# DeepSeek V4 Flash, four H100s, recorded coding sessions: Coral beside vLLM 0.34.0. README.md says what the environment has to name.
#   DRY_RUN=1 h100-deepseek-v4.sh     the same run over stand-in servers on a CPU, in seconds
DEPLOYMENT=h100-deepseek-v4
TITLE="DeepSeek V4 Flash, four H100s, recorded coding sessions"
GPUS_PER_SERVER=4
SIDE_BY_SIDE=yes                       # one host holds both servers at once, each on GPUs of its own
POOL=v4 CONTEXT_TOKENS=40960 END_TOKENS=1
CORAL_HOST_GB=185 VLLM_HOST_GB=260    # free host memory that a start needs; Coral's held 179 GB at the most in three starts of 29 December 2026
READY_SECONDS=1500

# Coral as it is served, with its defaults: the model's own drafter, and draft tokens from the request's own text behind it.
CORAL_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID "CORAL_GPU_LEASE={CORAL_GPU_LEASE}" "SLURM_JOB_ID={SLURM_JOB_ID}")
CORAL_COMMAND=("{CORAL}" serve h100-deepseek4-drafts "{CORAL_CHECKPOINT}" "127.0.0.1:{PORT}" --gpus "{GPUS}" --kernels "{CORAL_KERNELS}"
  --objects "{CORAL_OBJECTS}" --cuda "{CUDA}" --lt-root "{CUBLASLT}" --nccl "{NCCL}" --tuner "{CORAL_NCCL_TUNER}" --prefix-cache on
  --enable-prompt-tokens-details on)
CORAL_SAYS=("^prefix cache[^:]*: on" "^h100-deepseek4-drafts: [0-9]+ plans for 4 GPUs")

# vLLM as it was judged on 28 December 2026: the model's own drafter with 7 tokens, requests with the longest cached prefix first. Its first start
# compiles kernels for minutes; VLLM_KERNELS keeps them, so that every later start is alike.
VLLM_ENV=("PATH={VLLM_NVCC}/bin:{VLLM_SETUP}/venv/bin:/usr/bin:/bin" "CUDA_HOME={VLLM_NVCC}" FLASHINFER_CUDA_ARCH_LIST=9.0a
  CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES={GPUS}" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  "TILELANG_CACHE_DIR={VLLM_KERNELS}/tilelang" "DG_JIT_CACHE_DIR={VLLM_KERNELS}/deep_gemm" "HUMMING_CACHE_DIR={VLLM_KERNELS}/humming-grouped"
  "TRITON_CACHE_DIR={VLLM_KERNELS}/triton" "VLLM_CACHE_ROOT={VLLM_KERNELS}/vllm" "FLASHINFER_WORKSPACE_BASE={VLLM_KERNELS}/flashinfer")
VLLM_FOLDERS=("{VLLM_KERNELS}/tilelang" "{VLLM_KERNELS}/deep_gemm" "{VLLM_KERNELS}/humming-grouped" "{VLLM_KERNELS}/triton" "{VLLM_KERNELS}/vllm" "{VLLM_KERNELS}/flashinfer")
VLLM_COMMAND=("{VLLM_SETUP}/venv/bin/vllm" serve "{MODEL_DIR}" --served-model-name model --trust-remote-code --tensor-parallel-size 4
  --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 --max-num-batched-tokens 8192 --max-num-seqs 32 --no-enable-flashinfer-autotune
  --enable-prefix-caching --enable-prompt-tokens-details --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
  --compilation-config '{"max_prefill_cudagraph_capture_tokens": 8192}' --max-model-len 524288 --kv-offloading-size 200
  --cache-aware-admission-window 32 --cache-aware-admission-threshold 0 --host 127.0.0.1 --port "{PORT}")
VLLM_SAYS=("GPU KV cache size: [0-9]+")

NOT_READY=""
. "$(dirname "${BASH_SOURCE[0]}")/lib/run_sweep.sh"
