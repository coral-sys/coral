#!/usr/bin/env bash
# DeepSeek V2 Lite Chat, one H100, recorded coding sessions: Coral beside vLLM 0.34.0. README.md says what the environment has to name.
#   DRY_RUN=1 h100-deepseek-v2-lite.sh     the same run over stand-in servers on a CPU, in seconds
DEPLOYMENT=h100-deepseek-v2-lite
TITLE="DeepSeek V2 Lite Chat, one H100, recorded coding sessions"
GPUS_PER_SERVER=1
SIDE_BY_SIDE=yes                       # one host holds both servers at once, each on GPUs of its own
POOL=dsv2_chat CONTEXT_TOKENS=40960 END_TOKENS=100001
CORAL_HOST_GB=92 VLLM_HOST_GB=60    # free host memory that a start needs
READY_SECONDS=900
export MOE_BLOCKS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/deepseek-v2-lite-moe-blocks

# Coral as it is served, with its defaults: draft tokens from the request's own text and from the answers to all requests, no trained draft model.
CORAL_ENV=(CUDA_DEVICE_ORDER=PCI_BUS_ID "CORAL_GPU_LEASE={CORAL_GPU_LEASE}" "SLURM_JOB_ID={SLURM_JOB_ID}")
CORAL_COMMAND=("{CORAL}" serve h100-deepseek-v2 "{CORAL_CHECKPOINT}" "127.0.0.1:{PORT}" --gpus "{GPUS}" --kernels "{CORAL_KERNELS}"
  --objects "{CORAL_OBJECTS}" --cuda "{CUDA}" --lt-root "{CUBLASLT}" --prefix-cache on --enable-prompt-tokens-details on)
CORAL_SAYS=("^h100-deepseek-v2: [0-9]+ plans for 1 GPUs" "^h100-deepseek-v2: up to 7 draft tokens a request from its own text, as many")

# vLLM at the best that was found for these sessions: draft tokens from repeated text (suffix), which searches the answers to other requests too, and
# block sizes for its expert product that its own kernel measured on this kind of GPU: it has none for this model.
# VLLM_KERNELS keeps what vLLM compiles at its first start, so that every later start is alike.
VLLM_ENV=("PATH={VLLM_NVCC}/bin:{VLLM_SETUP}/venv/bin:/usr/bin:/bin" "CUDA_HOME={VLLM_NVCC}" FLASHINFER_CUDA_ARCH_LIST=9.0a
  CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES={GPUS}" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "VLLM_TUNED_CONFIG_FOLDER={MOE_BLOCKS}"
  "TILELANG_CACHE_DIR={VLLM_KERNELS}/tilelang" "DG_JIT_CACHE_DIR={VLLM_KERNELS}/deep_gemm" "HUMMING_CACHE_DIR={VLLM_KERNELS}/humming-grouped"
  "TRITON_CACHE_DIR={VLLM_KERNELS}/triton" "VLLM_CACHE_ROOT={VLLM_KERNELS}/vllm" "FLASHINFER_WORKSPACE_BASE={VLLM_KERNELS}/flashinfer")
VLLM_FOLDERS=("{VLLM_KERNELS}/tilelang" "{VLLM_KERNELS}/deep_gemm" "{VLLM_KERNELS}/humming-grouped" "{VLLM_KERNELS}/triton" "{VLLM_KERNELS}/vllm" "{VLLM_KERNELS}/flashinfer")
VLLM_COMMAND=("{VLLM_SETUP}/venv/bin/vllm" serve "{MODEL_DIR}" --served-model-name model --host 127.0.0.1 --port "{PORT}" --dtype bfloat16
  --max-num-batched-tokens 16384 --enable-prefix-caching --enable-chunked-prefill --async-scheduling --enable-prompt-tokens-details
  --generation-config vllm --trust-remote-code --max-model-len 40960 --max-num-seqs 32 --gpu-memory-utilization 0.80 --block-size 16
  --speculative-config '{"method":"suffix","num_speculative_tokens":5}'
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,40,48,56,64,128,256,512,768,1024,1536,2048,3072,4096,8192]}')
VLLM_SAYS=("Using configuration from .*deepseek-v2-lite-moe-blocks/")

NOT_READY=""
. "$(dirname "${BASH_SOURCE[0]}")/lib/run_sweep.sh"
