#!/usr/bin/env bash
# Gemma 3 27B Instruct on two MI210s, a picture in every request: Coral beside vLLM 0.34.0. README.md says what the environment has to name.
#   DRY_RUN=1 mi210-gemma3-27b-images.sh     the same run over stand-in servers on a CPU, in seconds
DEPLOYMENT=mi210-gemma3-27b-images
TITLE="Gemma 3 27B Instruct, two MI210s, a drawn picture and a passage of SQuAD in each request"
GPUS_PER_SERVER=2
SIDE_BY_SIDE=yes                       # one host holds both servers at once, each on GPUs of its own
POOL=pictures CONTEXT_TOKENS=131068 END_TOKENS=1,106
CORAL_HOST_GB=80 VLLM_HOST_GB=60       # free host memory that a start needs
READY_SECONDS=900

# Coral as it is served, with its defaults: up to 5 draft tokens a request from the request's own text, none in a step that reads a picture.
CORAL_ENV=("ROCR_VISIBLE_DEVICES={GPUS}" "CORAL_GPU_LEASE={CORAL_GPU_LEASE}" "SLURM_JOB_ID={SLURM_JOB_ID}")
CORAL_COMMAND=("{CORAL}" serve mi210-gemma3-pictures "{CORAL_CHECKPOINT}" "127.0.0.1:{PORT}" --gpus "{RANKS}"
  --kernels "{CORAL_KERNELS}" --objects "{CORAL_OBJECTS}"
  --rocm "{ROCM}" --lt-root "{HIPBLASLT}" --rccl "{RCCL}" --tuner "{CORAL_RCCL_TUNER}"
  --enable-prompt-tokens-details on)
CORAL_SAYS=("^mi210-gemma3-pictures: [0-9]+ plans for 2 GPUs" "^mi210-gemma3-pictures: up to 5 draft tokens a request from its own text"
  "^prefix cache for sliding-window stores: on")

# vLLM at the best that was found for requests with pictures: the picture encoder in captured graphs, one draft token from repeated text (suffix)
# from 2 requests on, and our plugin that picks the way of the all-reduces, which Coral has by default.
VLLM_ENV=("ROCR_VISIBLE_DEVICES={GPUS}"
  "CORAL_COLL_BANDS=world=2;ar:0:163840:ring:ll;ar:163841:344064:tree:ll;ar:344065:max:ring:simple;ag:0:max:ring:simple;bc:0:max:ring:ll"
  NCCL_ALGO=ring,tree NCCL_PROTO=ll,simple NCCL_MIN_CTAS=32 NCCL_MAX_CTAS=32 NCCL_IB_DISABLE=1 "NCCL_TUNER_PLUGIN={VLLM_RCCL_TUNER}"
  RCCL_MSCCL_ENABLE=0 RCCL_MSCCLPP_ENABLE=0 ROCPROFILER_REGISTER_ENABLED=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV HF_HUB_OFFLINE=1 "VLLM_CACHE_ROOT={HOME}/vllm-cache")
VLLM_COMMAND=(apptainer exec --rocm -B "{MODEL_DIR}" -B "{VLLM_RCCL_TUNER}" -B "{HOME}" "{VLLM_IMAGE}" vllm serve "{MODEL_DIR}"
  --served-model-name model --host 127.0.0.1 --port "{PORT}"
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 131072 --gpu-memory-utilization 0.96
  --max-num-seqs 32 --max-num-batched-tokens 8192 --block-size 16 --enable-chunked-prefill --async-scheduling
  --enable-prefix-caching --enable-prompt-tokens-details
  --cache-aware-admission-window 32 --cache-aware-admission-threshold 0
  --attention-backend TRITON_ATTN
  --speculative-config '{"method":"suffix","num_speculative_tokens":1,"num_speculative_tokens_per_batch_size":[[1,1,0],[2,32,1]]}'
  --compilation-config '{"cudagraph_mm_encoder":true,"prefill_cudagraph_capture_token_sizes":[40,48,56,64],"decode_cudagraph_capture_request_sizes":[1,8,11,16,20,23,32]}')
VLLM_SAYS=("Successfully loaded external tuner plugin" "NCCL_ALGO set by environment to ring,tree" "NCCL_PROTO set by environment to ll,simple")

NOT_READY=""
. "$(dirname "${BASH_SOURCE[0]}")/lib/run_sweep.sh"
