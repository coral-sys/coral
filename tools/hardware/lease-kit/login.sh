#!/usr/bin/env bash
# The one entry to the MI210 cluster's login node: every HW worker runs remote commands through this, never plain ssh.
# That login node has GPUs of its own, and nothing of ours may open one outside a lease, so the remote shell starts
# with the devices hidden:
#   - HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES set and empty (no GPU for HIP or ROCr);
#   - CORAL_REQUIRE_GPU_LEASE=1 (Coral opens no GPU without a lease);
#   - `apptainer exec|run|shell|test` (a function, exported to child bash shells) adds --contain, so the container
#     gets a minimal /dev without /dev/kfd, plus the same empty variables inside, and refuses --rocm and --nv.
# Inside a Slurm job (SLURM_JOB_ID set) the apptainer function passes every call through unchanged. Slurm copies the
# submitting shell's environment into a job, so the empty variables reach it: a job wrapper sets its devices itself,
# after checking its lease (job-devices.sh). Until it does, the job sees no GPU.
#
#   login.sh [-t SECONDS] '<remote command>'      (default timeout 90 s: ssh sessions there have hung forever)
#
# The host, user and key come from a local file, never from git: CORAL_LOGIN_ENV, else
# ${XDG_CONFIG_HOME:-$HOME/.config}/coral-lease/login.env, a shell file setting LOGIN_HOST, LOGIN_USER and optionally
# LOGIN_KEY (a key path). CORAL_LOGIN_SSH replaces the ssh program (the CPU test uses a stand-in).
# Exit codes: the remote command's; 2 bad usage or no settings file; 124 the timeout.
set -u
die() { echo "login.sh: $*" >&2; exit 2; }
T=90
if [ "${1:-}" = "-t" ]; then
  T=${2:-}
  shift 2 || die "usage: login.sh [-t SECONDS] '<remote command>'"
fi
case $T in '' | *[!0-9]*) die "-t takes whole seconds, not '$T'" ;; esac
[ $# -gt 0 ] || die "usage: login.sh [-t SECONDS] '<remote command>'"
CFG=${CORAL_LOGIN_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/coral-lease/login.env}
[ -f "$CFG" ] || die "no settings file $CFG (LOGIN_HOST, LOGIN_USER, optional LOGIN_KEY); it stays out of git"
# shellcheck source=/dev/null
. "$CFG"
[ -n "${LOGIN_HOST:-}" ] && [ -n "${LOGIN_USER:-}" ] || die "$CFG must set LOGIN_HOST and LOGIN_USER"

# What the remote bash runs before the command, on one line: printf %q of a newline gives bash-only $'...' quoting,
# and the remote login shell need not be bash.
PRELUDE='export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= CORAL_REQUIRE_GPU_LEASE=1; apptainer() {
 if [ -n "${SLURM_JOB_ID:-}" ]; then command apptainer "$@"; return; fi;
 case ${1:-} in exec | run | shell | test) local verb=$1 a; shift;
 for a in "$@"; do case $a in --rocm | --nv) echo "login.sh: apptainer $a on the login node would open its GPUs; run it in a job" >&2; return 2 ;; esac; done;
 command apptainer "$verb" --contain --env HIP_VISIBLE_DEVICES=,ROCR_VISIBLE_DEVICES=,CUDA_VISIBLE_DEVICES= "$@" ;;
 *) command apptainer "$@" ;; esac; }; export -f apptainer;'
PRELUDE=${PRELUDE//$'\n'/}
REMOTE="bash -c $(printf '%q' "$PRELUDE $*")"
SSH=${CORAL_LOGIN_SSH:-ssh}
exec timeout -s KILL "$T" "$SSH" \
  -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
  -o LogLevel=ERROR -o StrictHostKeyChecking=accept-new \
  ${LOGIN_KEY:+-i "$LOGIN_KEY" -o IdentitiesOnly=yes} \
  "$LOGIN_USER@$LOGIN_HOST" "$REMOTE"
