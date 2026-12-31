#!/usr/bin/env bash
# node.sh RUN_DIR: one run of a round on its GPUs, which ROCR_VISIBLE_DEVICES names by their ids. A start of a test build: evidence for replays, for no kernel and no word.
# RUN_DIR has run.env (round.py lay), the program, its tree, plans.txt, copies.py and planted.py. The log is RUN_DIR/run.log, its last line the verdict:
#   ROUND GOOD   the program compared all cases that it was asked for, no round was odd, it closed well, and copies.py finds the saved copies equal, after it refused each planted change in this very run
#   ROUND BAD    a finding
#   ROUND VOID   the node or an input: nothing was judged
# Exit: 0, 1, 3. round.py judge reads the log again and trusts no word of it that it can count.
set -uo pipefail
D=$(cd "${1:?RUN_DIR}" && pwd)
exec > "$D/run.log" 2>&1
ulimit -c 0
end() { echo "ROUND $2"; exit "$1"; }
# shellcheck source=/dev/null
. "$D/run.env" || end 3 "VOID: no run.env"
for v in COMMIT TARGET PROGRAM SHA256 GPUS CASES OTHERS OPTIONS SECONDS_MOST CKPT OBJECTS ROCM LT_ROOT RCCL TUNER SCRATCH; do [ -n "${!v:-}" ] || end 3 "VOID: run.env says no $v"; done
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES STEPS
bad=$(env | grep -E '^(NCCL_|RCCL_|MSCCL_|CORAL_COLL_|HSA_)' | cut -d= -f1 | paste -sd,)
[ -z "$bad" ] || end 3 "VOID: variables set: $bad"
[ "$(tr ',' '\n' <<< "${ROCR_VISIBLE_DEVICES:-}" | grep -c .)" = "$GPUS" ] || end 3 "VOID: ROCR_VISIBLE_DEVICES does not name $GPUS GPUs"
[ "$(sha256sum < "$D/$PROGRAM" | cut -c1-64)" = "$SHA256" ] || end 3 "VOID: $PROGRAM is not the program that was named"
[ "$(cat "$D/coral/TREE_COMMIT" 2> /dev/null)" = "$COMMIT" ] || end 3 "VOID: the tree is not that of $COMMIT"
python3 -c 'import numpy' || end 3 "VOID: no numpy for the second judge"
Q=$(mktemp -d "$SCRATCH/copies.XXXXXX") || end 3 "VOID: no folder for the copies"
trap 'rm -rf "${Q:?}"' EXIT
free=$(df -B1 --output=avail "$Q" | tail -1)
[ "$free" -ge "${COPIES_LEAST:-60000000000}" ] || end 3 "VOID: $free bytes free for the copies"
echo "node $(hostname -s), job ${SLURM_JOB_ID:-none}, driver amdgpu $(cat /sys/module/amdgpu/version 2> /dev/null || echo not told), start $(date -u +%FT%TZ), commit $COMMIT, program ${SHA256:0:12}"
firmware() { cat /sys/class/drm/card*/device/fw_version/mec_fw_version 2> /dev/null | sed "s/^0x0*/0x/" | sort -u | paste -sd, | sed "s/,/, /g"; }
echo "firmware MEC of the node's GPUs: $(firmware | grep . || echo not told)"
errors() { for f in /sys/class/drm/card*/device/ras/*_err_count; do [ -r "$f" ] && echo "$f: $(paste -sd' ' "$f")"; done; }
before=$(errors)
several=""
[ "$GPUS" = 1 ] || several="--gpus $(seq -s, 0 $((GPUS - 1))) --rccl $RCCL --tuner $TUNER"
CASES=$CASES OTHERS=$OTHERS COPIES=$Q ROUNDS=${ROUNDS:-300} LIMIT=${LIMIT:-600} \
  GRAPH_ORDER="serve $TARGET $CKPT 127.0.0.1:0 --unverified-test-build --kernels $D/coral/std/kernels/mi210/kernels --objects $OBJECTS --rocm $ROCM --lt-root $LT_ROOT $several $OPTIONS" \
  timeout -k 30 "$SECONDS_MOST" "$D/$PROGRAM" captured_graphs_leave_what_their_launches_leave --exact --ignored --nocapture > "$D/program.log" 2>&1 &
run=$!
# The plans on the card have to be the commit's own, digest for digest: asked as soon as the program has named them. Others end the run before its rounds.
plans() { grep -oE '\] PLAN .*' "$D/program.log" | cut -c8- | LC_ALL=C sort; }
want=$(grep -c . "$D/plans.txt")
while kill -0 "$run" 2> /dev/null && [ "$(plans | grep -c .)" -lt "$want" ]; do sleep 1; done
sleep 1
if [ "$(plans)" != "$(cat "$D/plans.txt")" ]; then
  kill "$run" 2> /dev/null
  wait "$run"
  tail -n 20 "$D/program.log" | cut -c1-300
  end 1 "BAD: the plans are not the commit's own: $(plans | diff - "$D/plans.txt" | grep '^[<>]' | cut -c1-90 | head -4 | paste -sd';')"
fi
echo "PLANS: the $want of the commit, digest for digest"
wait "$run"
rc=$?
echo "program: exit $rc at $(date -u +%FT%TZ)"
[ "$before" = "$(errors)" ] && echo "memory error counters: unchanged" || end 1 "BAD: memory error counters changed"
[ $rc != 124 ] && [ $rc != 137 ] || end 1 "BAD: stopped after $SECONDS_MOST s"
# Asked for some cases alone, the program ends as PARTIAL by its own design. That end and no other is taken.
why=$(sed -n 's/.*\] FAILED: //p' "$D/program.log")
[ $rc = 101 ] && [ "$(wc -l <<< "$why")" = 1 ] && [[ $why == "PARTIAL: only "*" were asked for" ]] || end 1 "BAD: exit $rc: $(tail -n 1 <<< "$why" | cut -c1-260)"
grep -q 'closed: Ok' "$D/program.log" || end 1 "BAD: the program does not say that it closed well"
python3 "$D/copies.py" "$Q" "$CASES" "$GPUS" || { mkdir -p "$D/kept" && cp "$Q"/* "$D/kept/"; end 1 "BAD: the second judge; the copies are in kept/"; }
python3 "$D/planted.py" "$Q" "${CASES%%,*}" "$GPUS" || end 1 "BAD: the second judge does not refuse what was planted, so its word counts for nothing"
end 0 "GOOD: $CASES"
