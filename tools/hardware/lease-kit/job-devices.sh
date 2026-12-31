#!/usr/bin/env bash
# Give a batch job its leased GPUs. Source it in the job wrapper after exporting CORAL_GPU_LEASE:
#
#   export CORAL_GPU_LEASE=${SLURM_JOB_ID:?}
#   . job-devices.sh 0,1          # GPU indexes as rocm-smi numbers them
#
# Slurm copies the submitting shell's environment into the job, and login.sh hides every device there
# (HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES set and empty), so a job sees no GPU until this
# runs. It first checks the lease: CORAL_GPU_LEASE must equal SLURM_JOB_ID, else it returns 1 and the devices stay
# hidden. Then it sets ROCR_VISIBLE_DEVICES to the named GPUs' unique ids (rocm-smi's index, never HIP's order, which
# can run opposite; padded to ROCr's 16 hex digits, since rocm-smi drops leading zeros), unsets HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES, and exports JOB_GPUS (the indexes)
# and CORAL_REQUIRE_GPU_LEASE=1, by which a program of ours that loses the lease on its way opens no GPU.
# It also unsets LD_LIBRARY_PATH, LD_PRELOAD and LD_AUDIT: the login shell's modules set LD_LIBRARY_PATH, Slurm copies
# it in, and every pinned library open (the ROCm closure, hipBLASLt, RCCL) refuses a set loader variable.
# Returns 2 on bad usage or a GPU with no unique id. JOB_DEVICES_SMI replaces rocm-smi (the CPU test uses a stand-in).
job_devices() {
  local want=${1:-} smi=${JOB_DEVICES_SMI:-rocm-smi} g id ids=""
  case $want in '' | *[!0-9,]* | ,* | *, | *,,*)
    echo "job-devices: usage: . job-devices.sh <gpu index>[,<gpu index>...]" >&2
    return 2 ;;
  esac
  if [ -z "${SLURM_JOB_ID:-}" ] || [ "${CORAL_GPU_LEASE:-}" != "$SLURM_JOB_ID" ]; then
    echo "job-devices: CORAL_GPU_LEASE (${CORAL_GPU_LEASE:-unset}) is not this job (${SLURM_JOB_ID:-no job}): devices stay hidden" >&2
    return 1
  fi
  for g in ${want//,/ }; do
    id=$("$smi" -d "$g" --showuniqueid 2> /dev/null |
      awk -v k="GPU[$g]" 'index($0, k) == 1 && /Unique ID/ {s = $NF; sub(/^0x/, "", s); while (length(s) < 16) s = "0" s; print "GPU-" s; exit}')
    [ -n "$id" ] || { echo "job-devices: GPU $g has no unique id" >&2; return 2; }
    ids=${ids:+$ids,}$id
  done
  unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT
  export ROCR_VISIBLE_DEVICES=$ids JOB_GPUS=$want CORAL_REQUIRE_GPU_LEASE=1
}
job_devices "$@"
