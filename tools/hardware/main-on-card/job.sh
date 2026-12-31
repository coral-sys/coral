#!/usr/bin/env bash
# The node's part of main-on-card: main's served build on one MI210. run.sh submits it; README.md says what each line means.
#   job.sh JOB_DIR MINUTES
# JOB_DIR holds what.sh (the two builds, written by run.sh), site.sh (this cluster's paths), words.py, trace_check.py, stops.py and words.json.
# Start 1 is main's build: the reference tokens on the fresh server. Then the trace by turns: base, main, main, base, and on a machine
# that stands still often once more main, base. Each start is a cold server in an empty home and TMPDIR of its own, with no option.
# Prints one line an event into the job's output. Exit: 0 all done; 3 VOID: the node, an input or the base is at fault; 4 FAILED: main is.
set -uo pipefail
D=$(cd "${1:?JOB_DIR}" && pwd) MIN=${2:?MINUTES}
if [ -z "${MOC_INNER:-}" ]; then
  # Ends before Slurm does, so that the logs are home and the exit code is written. A TERM from outside goes on to the part inside.
  MOC_INNER=1 timeout -s TERM -k 30 $((MIN * 60 - 90)) bash "$0" "$D" "$MIN" &
  inner=$!
  trap 'kill -TERM "$inner" 2> /dev/null' TERM INT
  wait "$inner"
  rc=$?
  # A trap ends the first wait early.
  while kill -0 "$inner" 2> /dev/null; do wait "$inner"; rc=$?; done
  echo "$rc" > "$D/job.rc"
  exit "$rc"
fi
unset MOC_INNER
say() { echo "$(date -u +%H:%M:%SZ) $*"; }
void() { say "VOID: $1"; exit 3; }
failed() { say "FAILED: $1"; exit 4; }

# Everything that a server or the client writes stays in the node's memory while they run: a log on the shared file system
# makes a server slow for its whole life.
O=$(mktemp -d "${MOC_SHM:-/dev/shm}/main-on-card.XXXXXX") || void "no folder in the node's memory"
home="" temp="" watch="" with="" clock=""
# Takes at most about 12 s and the copy, so that it is through before the KILL 30 s after a TERM.
finish() {
  local rc=$?
  trap '' TERM INT
  [ -z "$clock" ] || kill "$clock" 2> /dev/null
  [ -z "$watch" ] || kill "$watch" 2> /dev/null
  if [ -n "$with" ]; then
    # Cut off in the middle: with-server.sh, the server and the client are one process group.
    kill -TERM -- "-$with" 2> /dev/null
    for _ in $(seq 20); do kill -0 -- "-$with" 2> /dev/null || break; sleep 0.5; done
    kill -KILL -- "-$with" 2> /dev/null && say "the server did not stop in 10 s and was killed"
  fi
  mkdir -p "$D/out" && cp -r "$O/." "$D/out/" || { say "NO LOGS: they did not come out of the node's memory"; rc=3; }
  rm -rf "$O" ${home:+"$home"} ${temp:+"$temp"}
  exit "$rc"
}
trap finish EXIT
trap 'say "VOID: stopped from outside or out of time"; exit 3' TERM INT

# what.sh: MAIN BASE (commits), {MAIN,BASE}_TREE (coral/ of that commit), _BIN, _SHA256, _OBJECTS.
# site.sh: CHECKPOINT ROCM LT_ROOT TRACE_DIR TRACE_CLIENT TRACE_CLIENT_SHA256 TOKENIZER, and what else this cluster needs.
# shellcheck source=/dev/null
. "$D/what.sh" && . "$D/site.sh" || void "what.sh or site.sh"
export CORAL_GPU_LEASE=${SLURM_JOB_ID:?not inside a Slurm job}
# shellcheck source=/dev/null
. "$MAIN_TREE/tools/hardware/lease-kit/job-devices.sh" 0 || void "no GPU of this job"
set -uo pipefail
for w in MAIN BASE; do
  b=${w}_BIN s=${w}_SHA256
  [ "$(sha256sum < "${!b}" | cut -c1-64)" = "${!s}" ] || void "the binary of $w is not the one that was named"
done
[ "$(sha256sum < "$TRACE_CLIENT" | cut -c1-64)" = "$TRACE_CLIENT_SHA256" ] || void "another trace client"
bench=$MAIN_TREE/tests/hardware/bench
python3 -I "$bench/bench_openai.py" pin --pin "$bench/traces/tracelab.pin.json" --trace "$TRACE_DIR/trace.csv" \
  --corpus "$TRACE_DIR/corpus_s1.txt" > "$O/pin.txt" 2>&1 || void "the trace is not the pinned one: $(tail -n 1 "$O/pin.txt")"

say "main $MAIN, base $BASE, job $SLURM_JOB_ID, node $(hostname -s), $(nproc) cores, kind ${SLURM_JOB_PARTITION:-not read}"
say "driver $(cat /sys/module/amdgpu/version 2> /dev/null || echo 'not read')"
say "firmware $(cat /sys/class/drm/card*/device/fw_version/mec_fw_version 2> /dev/null | sort -u | paste -sd, | grep . || echo 'not read')"

# The most memory used on a card of the node, looked at five times a second.
memory() {
  local most=0 v f
  while :; do
    for f in /sys/class/drm/card*/device/mem_info_vram_used; do
      v=$(cat "$f" 2> /dev/null) && [ "$v" -gt "$most" ] && { most=$v; echo "$most" > "$O/memory.txt"; }
    done
    sleep 0.2
  done
}

# receipts TREE: the kernel receipts' folder of a commit whose server reads one, which older commits have at the second place.
receipts() { if [ -d "$1/artifacts/receipts" ]; then echo "$1/artifacts/receipts"; else echo "$1/std/kernels/receipts"; fi; }

# free_port: the first one that nobody holds, from a place by the job's number, below those that Linux gives to outgoing connections
# (32768 and up). A port in use would make a good server look refused.
at=${MOC_AT:-127.0.0.1}   # the suite gives each of its runs an address of its own
free_port() {
  python3 -I - $((20000 + SLURM_JOB_ID % 10000)) "$at" <<'P'
import socket, sys
for port in range(int(sys.argv[1]), 32768):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((sys.argv[2], port))
        except OSError:
            continue
        print(port)
        break
P
}

# start NAME MAIN|BASE COMMAND...: one cold server of that build, the command, a stop by SIGTERM. The command finds LIVE_AT.
# Nothing of the job's environment reaches the server but the names below: it refuses many variables of ROCm and of compilers, and what a
# module or Slurm sets on a node says nothing about main.
start() {
  local name=$1 w=$2 rc
  shift 2
  local tree=${w}_TREE bin=${w}_BIN objects=${w}_OBJECTS read=()
  # Only an older server takes this option, and only such a build holds its text.
  LC_ALL=C grep -aqF -e --receipts "${!bin}" && read=(--receipts "$(receipts "${!tree}")")
  home=$(mktemp -d "${MOC_SHM:-/dev/shm}/main-on-card-home.XXXXXX") || void "no folder for an empty home"
  temp=$(mktemp -d "${MOC_SHM:-/tmp}/main-on-card-temp.XXXXXX") || void "no folder for its temporary files"
  local port
  port=$(free_port)
  [ -n "$port" ] || void "no free port"
  say "=== $name"
  setsid env -i PATH="$PATH" LANG=C.UTF-8 USER="${USER:-}" HOME="$home" TMPDIR="$temp" SLURM_JOB_ID="$SLURM_JOB_ID" CORAL_GPU_LEASE="$CORAL_GPU_LEASE" \
    ROCR_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES" bash "${!tree}/tests/hardware/live-server/with-server.sh" \
    --binary "${!bin}" --commit "${!w}" --target mi210 --checkpoint "$CHECKPOINT" --gpus 0 --at "$at:$port" \
    --log "$O/$name.server.log" --kernels "${!tree}/std/kernels/mi210/kernels" --objects "${!objects}" \
    --rocm "$ROCM" --lt-root "$LT_ROOT" "${read[@]}" \
    -- env HOME="$HOME" "$@" &
  with=$!
  wait "$with"
  rc=$?
  with=""
  say "$name: exit $rc; files left: $(find "$home" -type f | wc -l) in its home, $(find "$temp" -type f | wc -l) in its TMPDIR"
  rm -rf "$home" "$temp"
  home="" temp=""
  return "$rc"
}


memory &
watch=$!
start words MAIN python3 -I "$D/words.py" "$D/words.json"
rc=$?
kill "$watch"
watch=""
say "memory $(cat "$O/memory.txt" 2> /dev/null || echo 'not read')"
[ $rc = 0 ] || failed "words: with-server ended with $rc"
python3 -I "$D/stops.py" "$O/stops.txt" &
clock=$!
began=$SECONDS
i=0
longest=0
passes() {
  local w rc from
  for w in "$@"; do
    i=$((i + 1)) from=$SECONDS
    start "$i-$w" "$w" python3 -I "$D/trace_check.py" "$O/$i-$w" "$TRACE_CLIENT" "$TRACE_DIR" "$TOKENIZER" "${SETTLE_S:-5}" || {
      rc=$?
      [ "$w" = MAIN ] && failed "$i-$w: with-server ended with $rc"
      void "$i-$w: with-server ended with $rc"
    }
    [ $((SECONDS - from)) -le $longest ] || longest=$((SECONDS - from))
  done
}
passes BASE MAIN MAIN BASE
# On a machine that stands still often, one more pass of each, when the limit has room for both and MORE_S (a minute).
left=$((MIN * 60 - 90 - SECONDS))
if python3 -I "$D/stops.py" often "$O/stops.txt" $((SECONDS - began)); then
  if [ $left -gt $((2 * longest + ${MORE_S:-60})) ]; then
    say "the machine stands still often: one more pass of each"
    passes MAIN BASE
  else
    say "the machine stands still often, and $left s are too few for more passes"
  fi
fi
kill "$clock"
wait "$clock"
clock=""
say "ALL DONE after $SECONDS s"
