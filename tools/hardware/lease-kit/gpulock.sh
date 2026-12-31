#!/usr/bin/env bash
# Per-GPU lock. Every vLLM or Coral launch on a lease node goes through it:
#   WHO=<your name> bash gpulock.sh <gpu list, e.g. 0 or 2,3> -- <command...>
# Holds flock -n on <lock dir>/gpu<i> for each GPU (LEASE_LOCKS, an existing dir, else LEASE_ROOT/locks).
# Refuses (exit 75) when any is held, printing the holder, and refuses a GPU that already runs a compute process not
# started through it (GPULOCK_IGNORE_APPS=1 overrides).
# Refuses (exit 2) when the locks dir is missing or a lock cannot be taken: it never runs a command unlocked.
# Sets CUDA_VISIBLE_DEVICES to the list, and CORAL_REQUIRE_GPU_LEASE=1, and runs the command, exiting with its code; the lock fds are inherited, so
# the lock is held until the command and every child it leaves exit. On exit, and on TERM or INT (passed on to the
# command first), each GPU's .who becomes "released by <WHO> <time>", so a free lock never names a holder (gpuwatch.py
# reads the flock as the truth either way).
. "$(dirname "$0")/lease-lib.sh"
[ $# -ge 3 ] && [ "$2" = "--" ] || { echo "usage: WHO=<name> gpulock.sh <gpus> -- <cmd...>" >&2; exit 2; }
G=$1; shift 2
[[ $G =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "gpulock: bad GPU list '$G' (want e.g. 0 or 2,3)" >&2; exit 2; }
WHO=${WHO:?gpulock: set WHO=<your name>}
L=$LOCKS
[ -d "$L" ] && [ -w "$L" ] || {
  echo "gpulock: lock dir $L missing or not writable; refusing to run unlocked. Fix: set LEASE_LOCKS=<an existing" \
    "writable lock dir every job on this node shares>, or LEASE_ROOT=<a dir holding locks/>, or run" \
    "bootstrap-node.sh dirs" >&2
  exit 2
}
have flock || { echo "gpulock: no flock on PATH; refusing to run unlocked" >&2; exit 2; }
for g in ${G//,/ }; do
  exec {fd}>> "$L/gpu$g" || { echo "gpulock: cannot open $L/gpu$g; refusing to run unlocked" >&2; exit 2; }
  if ! flock -n "$fd"; then
    echo "gpulock: GPU $g is held: $(cat "$L/gpu$g.who" 2> /dev/null || echo 'holder unknown')" >&2; exit 75
  fi
  if [ "${GPULOCK_IGNORE_APPS:-0}" != 1 ]; then
    apps=$(nvidia-smi -i "$g" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1) ||
      { echo "gpulock: nvidia-smi failed on GPU $g: $apps" >&2; exit 2; }
    [ -z "$apps" ] || { echo "gpulock: GPU $g already runs a process not under gpulock: $apps" >&2; exit 75; }
  fi
done
for g in ${G//,/ }; do
  printf 'WHO=%s pid=%s since=%s gpus=%s cmd=%s\n' "$WHO" "$$" "$(date -u +%FT%TZ)" "$G" "$*" > "$L/gpu$g.who"
  echo "$(date -u +%FT%TZ) GET gpu$g WHO=$WHO pid=$$ cmd=$*" >> "$L/log"
done
release() {
  for g in ${G//,/ }; do
    printf 'released by %s %s\n' "$WHO" "$(date -u +%FT%TZ)" > "$L/gpu$g.who"
    echo "$(date -u +%FT%TZ) PUT gpu$g WHO=$WHO pid=$$" >> "$L/log"
  done
}
CMD_PID=""
stop() { # $1 = the signal: passed on to the command, which then ends the wait below
  # A signal may come when the command runs and CMD_PID is not written yet: $! names it from its start. And for an
  # instant the new process is still this script, which would swallow the signal: it is passed on once that is over.
  local pid=${CMD_PID:-${!:-}} i
  for ((i = 0; i < 500; i++)); do
    [ -n "$pid" ] && cmp -s "/proc/$$/cmdline" "/proc/$pid/cmdline" || break
    sleep 0.01
  done
  [ -n "$pid" ] && kill "-$1" "$pid" 2> /dev/null && wait "$pid" 2> /dev/null
  exit $((128 + $2))
}
trap release EXIT
trap 'stop TERM 15' TERM
trap 'stop INT 2' INT
export CUDA_VISIBLE_DEVICES=$G GPULOCK_WHO=$WHO CORAL_REQUIRE_GPU_LEASE=1 # Coral opens no GPU of this node without a lease
# In the background so a signal reaches the trap at once; stdin stays the caller's (not /dev/null).
"$@" 0<&0 &
CMD_PID=$!
wait "$CMD_PID"
