#!/usr/bin/env bash
# The shared MI210 lease's hold job: it holds one whole node and does nothing else, so jobs join it with
# mi210-join.sh (srun --jobid=<id> --overlap) instead of each queueing its own allocation.
#
#   export MI210_LEASE_DIR=<lease dir> MI210_SUBMIT=<submit command, default sbatch>
#   export MI210_SUBMIT_ARGS="<its options: partition, nodes, the partition's longest time, job name, output file>"
#   $MI210_SUBMIT $MI210_SUBMIT_ARGS --export=ALL mi210-hold.sh
#
# On start it writes "<job id> <host> start=<UTC> end=<UTC>" to <lease dir>/current (the line mi210-join.sh reads).
# It then sleeps until MI210_RENEW_S (default 1800) before its own end and submits its successor the same way
# (MI210_SUBMIT and MI210_SUBMIT_ARGS, which --export=ALL carries into the job), so the successor is queued while this
# lease still lives, and sleeps out its time. A file <lease dir>/STOP ends the chain: no successor is submitted. It is
# never dropped on idle: a lease with no job joined keeps holding the node.
set -u
D=${MI210_LEASE_DIR:?mi210-hold: set MI210_LEASE_DIR}
SUBMIT=${MI210_SUBMIT:-sbatch}
RENEW_S=${MI210_RENEW_S:-1800}
JOB=${SLURM_JOB_ID:?mi210-hold: run as a batch job}
# The successor runs this script from where it was submitted, never from the batch system's spooled copy ($0 here),
# which goes with this job: MI210_HOLD_SCRIPT, else the job's own Command.
SCRIPT=${MI210_HOLD_SCRIPT:-$(scontrol show job "$JOB" | sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -n 1)}
mkdir -p "$D/logs"
end=$(squeue -h -j "$JOB" -o %e)
# squeue prints the end in the cluster's local time with no zone: read it in that zone, named explicitly
# (MI210_SLURM_TZ, else this node's own /etc/localtime zone), never in UTC or the submitting shell's TZ.
ZONE=${MI210_SLURM_TZ:-$(readlink -f /etc/localtime 2> /dev/null | sed -n 's|.*/zoneinfo/||p')}
[ -n "$ZONE" ] || { ZONE=UTC; echo "mi210-hold: no time zone for Slurm's times (set MI210_SLURM_TZ); reading them as UTC"; }
end_s=$(TZ=$ZONE date -d "$end" +%s 2> /dev/null || echo 0)
end_utc=$(date -u -d "@$end_s" +%FT%TZ)
echo "$JOB $(hostname -s) start=$(date -u +%FT%TZ) end=$end_utc" > "$D/current.new" && mv "$D/current.new" "$D/current"
echo "mi210-hold: lease $JOB on $(hostname -s) until $end_utc ($end $ZONE); successor at $RENEW_S s before"
left=$((end_s - $(date +%s) - RENEW_S))
if [ "$left" -gt 0 ]; then sleep "$left"; fi
if [ -e "$D/STOP" ]; then
  echo "mi210-hold: $D/STOP present: no successor"
else
  # shellcheck disable=SC2086
  $SUBMIT ${MI210_SUBMIT_ARGS:-} --export=ALL "$SCRIPT" >> "$D/logs/renew.log" 2>&1 &&
    echo "mi210-hold: successor submitted"
fi
rest=$((end_s - $(date +%s) - 60))
if [ "$rest" -gt 0 ]; then sleep "$rest"; fi
exit 0
