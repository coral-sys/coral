#!/usr/bin/env bash
# with-server.sh: starts a live `coral serve`, waits until it answers, runs one command against it, and stops the server by its PID.
#   with-server.sh --binary FILE --commit SHA --target NAME --checkpoint DIR --gpus LIST --at HOST:PORT --log FILE
#                  [--ready-s N] [--stop-s N] [--recording | --test-build] [serve's own options ...] -- COMMAND ...
# FILE is a binary that tools/hardware/lease-kit/node-build.sh kept, with its record FILE.served beside it, built from commit SHA (all
# 40 digits). tools/served_build_guard.sh is asked right before the start, and nothing starts when it refuses.
# --recording starts a test build instead, one with a recorder around its devices (`--cfg coral_record_calls`), which is never the served
# binary: it is refused when it has a record, or when it holds no recorder. --test-build starts one without a recorder that takes serve's
# flag --unverified-test-build (built with `--features coral-cli/unverified-test-build`): it is refused when it has a record, or when it
# does not know the flag. The first line here and in the log says what it is. Neither passes the flag: it is one of serve's own options.
# What decides the plan are the checkpoint, the GPUs (`0`, or `0,1`: rank i on the i-th) and serve's own options, which go to
# the server as they are. COMMAND finds the server in LIVE_AT (host:port) and LIVE_PID, and may stop it itself with SIGTERM.
# The caller picks the GPUs that the process may see, and holds their lease.
# Exit: 0 when the command and the server both ended with 0; else the command's code, or 70 when only the server's was not 0; 64 for a
# wrong call; 68 when the binary was refused; 69 when the server never answered; 71 when it had to be killed.
# Run it from a tree that has coral/tools beside coral/tests, as a checkout or a stage has. Test: test_with_server.py.
set -uo pipefail
bin="" commit="" target="" ckpt="" gpus="" at="" log="" ready_s=280 stop_s=40 test="" more=()
while [ $# -gt 0 ]; do
  case $1 in --) ;; --recording | --test-build) [ -z "$test" ] || { echo "with-server: $test and $1" >&2; exit 64; }; test=$1; shift; continue ;; --*) [ $# -ge 2 ] || { echo "with-server: $1 has no value" >&2; exit 64; } ;; esac
  case $1 in
    --binary) bin=$2; shift 2 ;;
    --commit) commit=$2; shift 2 ;;
    --target) target=$2; shift 2 ;;
    --checkpoint) ckpt=$2; shift 2 ;;
    --gpus) gpus=$2; shift 2 ;;
    --at) at=$2; shift 2 ;;
    --log) log=$2; shift 2 ;;
    --ready-s) ready_s=$2; shift 2 ;;
    --stop-s) stop_s=$2; shift 2 ;;
    --) shift; break ;;
    *) more+=("$1"); shift ;;
  esac
done
for v in bin commit target ckpt gpus at log; do
  [ -n "${!v}" ] || { echo "with-server: no value for $v" >&2; exit 64; }
done
[ $# -gt 0 ] || { echo "with-server: no command after --" >&2; exit 64; }

# An answer has to be this server's own.
answers() { curl -s -o /dev/null -m 2 --fail "http://$at/health"; }
if answers; then echo "with-server: something answers at $at already" >&2; exit 64; fi

refused() { echo "with-server: refused $bin: $1; nothing was started" >&2; exit 68; }
if [ -n "$test" ]; then
  [ ! -e "$bin.served" ] || refused "$test is for a test build, and this one has the record of a served binary"
  # The variable that names the recordings' directory: only the recorder's code reads it. The flag: only a build that takes it holds its text.
  if [ "$test" = --recording ]; then
    LC_ALL=C grep -aqF CORAL_RECORD_DIR "$bin" || refused "it holds no recorder"
    what="with-server: a RECORDING BUILD of $commit, a test build and not the served binary"
  else
    LC_ALL=C grep -aqF -e --unverified-test-build "$bin" || refused "it does not take --unverified-test-build"
    what="with-server: a TEST BUILD of $commit, not the served binary"
  fi
  echo "$what" | tee "$log"
else
  guard=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../tools" && pwd)/served_build_guard.sh
  bash "$guard" binary "$bin" "$commit" || refused "the guard's words are above"
  : > "$log"
fi
# These starts are on machines that others use too: none opens a GPU without a lease.
CORAL_REQUIRE_GPU_LEASE=1 "$bin" serve "$target" "$ckpt" "$at" --gpus "$gpus" "${more[@]}" >> "$log" 2>&1 &
pid=$!
alive() { kill -0 "$pid" 2> /dev/null; }
# The threads and what each waits in, then the end: a hang is told, not hidden.
end_hung() {
  echo "with-server: the server hangs $1; its threads:"
  for t in /proc/"$pid"/task/*; do echo "  $(cat "$t/comm") $(awk '{print $3}' "$t/stat") $(cat "$t/wchan" 2> /dev/null)"; done
  kill -KILL "$pid"
  killed=1
}
killed=0
trap 'alive && kill -TERM "$pid"' INT TERM
from=$SECONDS up=0
while alive; do
  answers && { up=1; break; }
  [ $((SECONDS - from)) -lt "$ready_s" ] || { end_hung "at its start"; break; }
  sleep 0.2
done
if [ $up = 0 ]; then
  wait "$pid"
  echo "with-server: no answer after $((SECONDS - from)) s; the server ended with $?; its log's end:"
  tail -n 15 "$log"
  exit $((killed ? 71 : 69))
fi
echo "with-server: PID $pid answers at $at after $((SECONDS - from)) s"
LIVE_AT=$at LIVE_PID=$pid "$@"
code=$?
if alive; then kill -TERM "$pid"; fi
from=$SECONDS
while alive; do
  [ $((SECONDS - from)) -lt "$stop_s" ] || { end_hung "at its stop"; break; }
  sleep 0.2
done
wait "$pid"
server=$?
echo "with-server: the command ended with $code, the server with $server"
[ $killed = 0 ] || exit 71
[ $code = 0 ] || exit $code
[ $server = 0 ] || exit 70
