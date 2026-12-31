#!/usr/bin/env bash
# Join the shared MI210 lease: run one command on the lease's node with N GPUs locked for it and its host memory
# reserved, so several jobs share the one long-lived node without colliding.
#
#   mi210-join.sh [--lease DIR] (--gpus N | --gpu-ids I[,J...]) --mem-gb G [--label TEXT] [--wait-start] -- <cmd> [args...]
#
# --wait-start: wait for a lease that has not started yet (its <dir>/current), so a job can be queued for the start.
# <dir>/reserve ("<label> <minutes>"): the lease's first <minutes> are for jobs labeled <label> only; others wait
# (STALL "reserved") until the minutes pass or the reserved job succeeds, which removes the file (a failing one keeps it).
# <dir>/daily (lines "<label> <HH:MM>-<HH:MM> <gpu ids>", UTC; "<YYYY-MM-DD>T<HH:MM>-<HH:MM>" for that date only): every
# day (or that date) those GPUs are <label>'s in that window; from
# MI210_DAILY_LEAD_MIN (default 60) minutes before it until its end, other joins pick around them and a join naming one
# waits (STALL "daily"). A job already running on such a GPU keeps it (nothing is stopped).
# --lease DIR: the lease to join (default MI210_LEASE_DIR); with several shared leases, each has its own dir.
# --gpus N: any N free GPUs (1..4); --gpu-ids I,J: exactly those GPU indexes (rocm-smi's), e.g. --gpu-ids 3 for GPU 3
# alone. Exactly one of the two; a bare number is refused (it could mean either). --mem-gb G: the most host memory the
# command uses, in GB (a declaration, not enforced by the kernel). The lease dir holds `current` (the lease's
# "<job id> <host> ..." line, written by its hold script), the per-GPU locks gpuN.lock and their holders gpuN.who, and
# the memory ledger mem.budget. From a login node the script re-runs itself inside the lease
# (srun --jobid=<job> --overlap -N1 -n1); on the lease's node it runs the command directly.
#
# Inside the lease it
#   1. locks every GPU it needs under one picker lock (all or none, so two joins never each hold half), writing
#      "<label> <host> <pid> <start>" to gpuN.who;
#   2. reserves <host-mem-GB> in mem.budget under mem.lock while the node's live reservations plus it stay within
#      MI210_MEM_BUDGET_GB (default 460 of the node's 512; entries whose process is gone or that name another host are
#      dropped);
#   3. while it waits for either, prints "STALL <what> <seconds> held by: <holders>" every MI210_STALL_S seconds
#      (default 600, which the environment can only lower), and gives up after MI210_JOIN_WAIT_S (default 6 h) with
#      exit 75;
#   4. runs the command with ROCR_VISIBLE_DEVICES set to the locked GPUs' unique ids (GPUs named by their rocm-smi
#      index, never by HIP's order, which can run opposite; HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES unset),
#      MI210_GPUS (the indexes) and MI210_GPU_BUSES (their PCI buses) exported, and the lock descriptors closed, so no
#      daemon the command leaves behind keeps a GPU locked;
#   5. stops the command's whole process group (TERM, then KILL after MI210_KILL_GRACE_S, default 30: a child the
#      command left behind, or one a timeout of the wrapper alone would orphan), then releases its GPUs ("released by
#      <label> <time>" in gpuN.who) and its memory, and exits with the command's code.
# Exit codes: the command's; 2 bad usage or no lease; 75 the wait timed out.
set -uo pipefail
USAGE="usage: mi210-join.sh [--lease DIR] (--gpus N | --gpu-ids I[,J...]) --mem-gb G [--label TEXT] -- <cmd> [args...]
  --gpus N: any N free GPUs; --gpu-ids 3: exactly GPU 3 (a comma list names several)"
die() { echo "mi210-join: $*" >&2; exit 2; }
COUNT_ARG="" IDS_ARG="" MEM_GB="" LABEL="${USER:-user}-$$" INSIDE="" WAIT_START="" LEASE=${MI210_LEASE_DIR:-}
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) COUNT_ARG=${2:-}; shift 2 || die "$USAGE" ;;
    --gpu-ids) IDS_ARG=${2:-}; shift 2 || die "$USAGE" ;;
    --mem-gb) MEM_GB=${2:-}; shift 2 || die "$USAGE" ;;
    --label) LABEL=${2:-}; shift 2 || die "$USAGE" ;;
    --lease) LEASE=${2:-}; shift 2 || die "$USAGE" ;;
    --inside) INSIDE=1; shift ;;
    --wait-start) WAIT_START=1; shift ;;
    --) shift; break ;;
    *) die "'$1' is not an option (a bare number could be a count or an index: say --gpus or --gpu-ids)
$USAGE" ;;
  esac
done
[ $# -gt 0 ] || die "no command after --
$USAGE"
{ [ -n "$COUNT_ARG" ] && [ -z "$IDS_ARG" ]; } || { [ -z "$COUNT_ARG" ] && [ -n "$IDS_ARG" ]; } ||
  die "give exactly one of --gpus N and --gpu-ids I[,J...]
$USAGE"
[ -n "$MEM_GB" ] || die "--mem-gb G is required (the host memory the command uses)
$USAGE"
[[ $MEM_GB =~ ^[1-9][0-9]*$ ]] || die "--mem-gb '$MEM_GB' is not a positive whole number"
D=$LEASE
[ -n "$D" ] && [ -d "$D" ] || die "lease dir '$D' (--lease or MI210_LEASE_DIR) is not a lease dir"
NGPU=${MI210_NODE_GPUS:-4}
BUDGET=${MI210_MEM_BUDGET_GB:-460}
STALL_S=600
[ -n "${MI210_STALL_S:-}" ] && [ "$MI210_STALL_S" -lt 600 ] && STALL_S=$MI210_STALL_S
WAIT_S=${MI210_JOIN_WAIT_S:-21600}
# --wait-start: a lease that has not started (no <dir>/current yet) is waited for, up to MI210_START_WAIT_S (a day).
if [ -n "$WAIT_START" ]; then
  t0=$(date +%s) last=$t0
  until [ -s "$D/current" ]; do
    t=$(date +%s)
    [ $((t - t0)) -lt "${MI210_START_WAIT_S:-86400}" ] || { echo "mi210-join: no lease started in $D after $((t - t0)) s" >&2; exit 75; }
    if [ $((t - last)) -ge "$STALL_S" ]; then echo "STALL lease-start $((t - t0)) s ($LABEL waits for $D/current)" >&2; last=$t; fi
    sleep "${MI210_POLL_S:-20}"
  done
fi
[ -r "$D/current" ] || die "$D/current is missing: no live lease (--wait-start waits for one)"
read -r JOB LHOST LSTART _ < "$D/current"
LHOST=${LHOST%%.*}
LSTART_S=$(date -u -d "${LSTART#start=}" +%s 2> /dev/null || echo 0)
[ "$MEM_GB" -le "$BUDGET" ] || die "--mem-gb $MEM_GB is past the node's budget of $BUDGET GB"

# The GPUs asked for: a count, or explicit indexes.
if [ -n "$COUNT_ARG" ]; then
  [[ $COUNT_ARG =~ ^[1-9][0-9]*$ ]] || die "--gpus '$COUNT_ARG' is not a positive count"
  [ "$COUNT_ARG" -le "$NGPU" ] || die "$COUNT_ARG GPUs asked for; the node has $NGPU"
  WANT=() COUNT=$COUNT_ARG GPUS_ARG="--gpus $COUNT_ARG"
else
  [[ $IDS_ARG =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--gpu-ids '$IDS_ARG' is not a comma list of GPU indexes"
  IFS=, read -r -a WANT <<< "$IDS_ARG"
  COUNT=${#WANT[@]} GPUS_ARG="--gpu-ids $IDS_ARG"
  for g in "${WANT[@]}"; do [ "$g" -lt "$NGPU" ] || die "GPU $g: the node has GPUs 0..$((NGPU - 1))"; done
  [ "$(printf '%s\n' "${WANT[@]}" | sort -u | wc -l)" -eq "$COUNT" ] || die "--gpu-ids '$IDS_ARG' names a GPU twice"
fi

# From a login node: run this script inside the lease.
HERE_HOST=$(hostname -s)
if [ -z "$INSIDE" ] && [ "$HERE_HOST" != "$LHOST" ]; then
  # shellcheck disable=SC2086
  exec ${MI210_SRUN:-srun} --jobid="$JOB" --overlap -N1 -n1 bash "$(readlink -f "$0")" --lease "$D" $GPUS_ARG \
    --mem-gb "$MEM_GB" --label "$LABEL" --inside -- "$@"
fi
[ "$HERE_HOST" = "$LHOST" ] || [ -n "${MI210_ANY_HOST:-}" ] ||
  die "on $HERE_HOST, but the lease ($JOB) is on $LHOST"

now() { date -u +%FT%TZ; }
holders() {
  local g out=""
  for ((g = 0; g < NGPU; g++)); do out+=" gpu$g=[$(tail -n 1 "$D/gpu$g.who" 2> /dev/null)]"; done
  echo "$out; memory $(mem_live) of $BUDGET GB reserved"
}
# The live reservations of mem.budget ("<host> <pid> <GB> <label> <time>"): this host's, whose process lives.
mem_live() {
  local h p gb sum=0
  while read -r h p gb _; do
    [ "$h" = "$HERE_HOST" ] && kill -0 "$p" 2> /dev/null && sum=$((sum + gb))
  done < <(cat "$D/mem.budget" 2> /dev/null)
  echo "$sum"
}
mem_prune() { # under mem.lock: keep only live reservations
  local h p rest tmp="$D/mem.budget.$$"
  : > "$tmp"
  while read -r h p rest; do
    [ "$h" = "$HERE_HOST" ] && kill -0 "$p" 2> /dev/null && echo "$h $p $rest" >> "$tmp"
  done < <(cat "$D/mem.budget" 2> /dev/null)
  mv "$tmp" "$D/mem.budget"
}

# 0. A reservation: <dir>/reserve ("<label> <minutes>") gives the lease's first <minutes> after its start to the jobs
# labeled <label> (a dedicated measurement on an otherwise idle node); every other join waits until they pass or the
# reserved job succeeds, which removes the file (a failing reserved job keeps it, so it can retry in its window).
RES_LABEL="" RES_UNTIL=0
reserved() {
  local rl rm
  [ -r "$D/reserve" ] || return 1 # no file: no reservation (read quietly)
  read -r rl rm < "$D/reserve" || return 1
  [[ $rm =~ ^[0-9]+$ ]] || return 1
  RES_LABEL=$rl RES_UNTIL=$((LSTART_S + rm * 60))
  [ "$(date +%s)" -lt "$RES_UNTIL" ]
}
start=$(date +%s) last=$start
while reserved && [ "$LABEL" != "$RES_LABEL" ]; do
  t=$(date +%s)
  if [ $((t - last)) -ge "$STALL_S" ]; then
    echo "STALL reserved $((t - start)) s: the lease is $RES_LABEL's until $(date -u -d "@$RES_UNTIL" +%FT%TZ)" >&2
    last=$t
  fi
  sleep "${MI210_POLL_S:-20}"
done

# 1. The GPUs, all or none, under the picker lock.
# The GPUs another label's daily window holds now (see the usage above), one per line.
daily_held() {
  local l w ids s e m lead=${MI210_DAILY_LEAD_MIN:-60}
  [ -r "$D/daily" ] || return 0
  m=$(($(date -u +%s) % 86400 / 60))
  while read -r l w ids _; do
    [ -n "$l" ] && [ "${l:0:1}" != "#" ] && [ "$l" != "$LABEL" ] || continue
    if [[ $w =~ ^([0-9]{4}-[0-9]{2}-[0-9]{2})T([0-9]{2}:[0-9]{2})-([0-9]{2}:[0-9]{2})$ ]]; then
      # One dated window (UTC): held from the lead time before its start until its end (past midnight: the next day).
      local ds de now_s
      ds=$(date -u -d "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}" +%s 2> /dev/null) || continue
      de=$(date -u -d "${BASH_REMATCH[1]} ${BASH_REMATCH[3]}" +%s 2> /dev/null) || continue
      [ "$de" -gt "$ds" ] || de=$((de + 86400))
      now_s=$(date -u +%s)
      if [ "$now_s" -ge $((ds - lead * 60)) ] && [ "$now_s" -lt "$de" ]; then tr ',' '\n' <<< "$ids"; fi
      continue
    fi
    [[ $w =~ ^([0-9]{2}):([0-9]{2})-([0-9]{2}):([0-9]{2})$ ]] || continue
    s=$(((10#${BASH_REMATCH[1]} * 60 + 10#${BASH_REMATCH[2]} - lead + 1440) % 1440))
    e=$((10#${BASH_REMATCH[3]} * 60 + 10#${BASH_REMATCH[4]}))
    if { [ "$s" -le "$e" ] && [ "$m" -ge "$s" ] && [ "$m" -lt "$e" ]; } ||
      { [ "$s" -gt "$e" ] && { [ "$m" -ge "$s" ] || [ "$m" -lt "$e" ]; }; }; then
      tr ',' '\n' <<< "$ids"
    fi
  done < "$D/daily"
}
declare -A GFD
GOT=()
try_gpus() {
  local g fd cand=() held
  held=" $(daily_held | tr '\n' ' ') "
  if [ ${#WANT[@]} -gt 0 ]; then
    for g in "${WANT[@]}"; do
      [[ $held != *" $g "* ]] || { DAILY_WAIT=$g; return 1; }
    done
    cand=("${WANT[@]}")
  else
    for ((g = 0; g < NGPU; g++)); do [[ $held == *" $g "* ]] || cand+=("$g"); done
  fi
  DAILY_WAIT=""
  exec {PICK}> "$D/picker.lock"
  flock "$PICK"
  GOT=()
  for g in "${cand[@]}"; do
    [ ${#GOT[@]} -lt "$COUNT" ] || break
    exec {fd}> "$D/gpu$g.lock"
    if flock -n "$fd"; then GFD[$g]=$fd; GOT+=("$g"); else exec {fd}>&-; fi
  done
  if [ ${#GOT[@]} -lt "$COUNT" ]; then
    for g in "${GOT[@]}"; do eval "exec ${GFD[$g]}>&-"; unset "GFD[$g]"; done
    GOT=()
  fi
  exec {PICK}>&-
  [ ${#GOT[@]} -eq "$COUNT" ]
}
start=$(date +%s) last=$start
until try_gpus; do
  t=$(date +%s)
  [ $((t - start)) -lt "$WAIT_S" ] || { echo "mi210-join: gave up after $((t - start)) s waiting for $COUNT GPU(s):$(holders)" >&2; exit 75; }
  if [ $((t - last)) -ge "$STALL_S" ]; then
    if [ -n "${DAILY_WAIT:-}" ]; then echo "STALL daily $((t - start)) s: GPU $DAILY_WAIT is in another label's daily window ($D/daily)" >&2
    else echo "STALL gpus $((t - start)) s ($LABEL wants $GPUS_ARG) held by:$(holders)" >&2; fi
    last=$t
  fi
  sleep "${MI210_POLL_S:-20}"
done
for g in "${GOT[@]}"; do echo "$LABEL $HERE_HOST $$ $(now)" > "$D/gpu$g.who"; done

# 2. The host memory.
CPG="" # the command's process group (step 4): stopped whole before anything is released
stop_group() {
  local i grace=${MI210_KILL_GRACE_S:-30}
  [ -n "$CPG" ] && kill -0 -- "-$CPG" 2> /dev/null || return 0
  kill -TERM -- "-$CPG" 2> /dev/null
  for ((i = 0; i < grace * 5; i++)); do kill -0 -- "-$CPG" 2> /dev/null || return 0; sleep 0.2; done
  echo "mi210-join: $LABEL's process group $CPG outlived TERM by ${grace} s: KILL" >&2
  kill -KILL -- "-$CPG" 2> /dev/null
  for ((i = 0; i < 50; i++)); do kill -0 -- "-$CPG" 2> /dev/null || return 0; sleep 0.2; done
}
release() {
  local g
  stop_group
  exec {ML}> "$D/mem.lock"; flock "$ML"
  if [ -e "$D/mem.budget" ]; then grep -v "^$HERE_HOST $$ " "$D/mem.budget" > "$D/mem.budget.$$" || true; mv "$D/mem.budget.$$" "$D/mem.budget"; fi
  exec {ML}>&-
  for g in "${GOT[@]}"; do echo "released by $LABEL $(now)" > "$D/gpu$g.who"; eval "exec ${GFD[$g]}>&-"; done
  # The reserved job's success frees the lease for everyone; a failure keeps the reservation until its minutes pass,
  # so a job that died at once can retry inside its window.
  if [ -n "$RES_LABEL" ] && [ "$LABEL" = "$RES_LABEL" ] && [ "${CMD_RC:-1}" = 0 ]; then rm -f "$D/reserve"; fi
}
trap release EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
start=$(date +%s) last=$start
while :; do
  exec {ML}> "$D/mem.lock"; flock "$ML"
  mem_prune
  used=$(mem_live)
  if [ $((used + MEM_GB)) -le "$BUDGET" ]; then
    echo "$HERE_HOST $$ $MEM_GB $LABEL $(now)" >> "$D/mem.budget"
    exec {ML}>&-
    break
  fi
  exec {ML}>&-
  t=$(date +%s)
  [ $((t - start)) -lt "$WAIT_S" ] || { echo "mi210-join: gave up after $((t - start)) s waiting for $MEM_GB GB ($used of $BUDGET reserved)" >&2; exit 75; }
  if [ $((t - last)) -ge "$STALL_S" ]; then echo "STALL memory $((t - start)) s ($LABEL wants $MEM_GB GB) held by:$(holders)" >&2; last=$t; fi
  sleep "${MI210_POLL_S:-20}"
done

# 3. The GPUs' unique ids and buses (rocm-smi's index is the lock's index).
SMI=${MI210_SMI:-rocm-smi}
ids=() buses=()
for g in "${GOT[@]}"; do
  uid=$($SMI -d "$g" --showuniqueid 2> /dev/null | awk -v k="GPU[$g]" 'index($0, k) == 1 && /Unique ID/ {s = $NF; sub(/^0x/, "", s); while (length(s) < 16) s = "0" s; print "GPU-" s; exit}')
  bus=$($SMI -d "$g" --showbus 2> /dev/null | awk -v k="GPU[$g]" 'index($0, k) == 1 && /PCI Bus/ {print $NF; exit}')
  [ -n "$uid" ] || { echo "mi210-join: no unique id for GPU $g" >&2; exit 2; }
  ids+=("$uid") buses+=("${bus:-?}")
done
echo "mi210-join: $LABEL on $HERE_HOST lease $JOB: GPUs ${GOT[*]} (buses ${buses[*]}), $MEM_GB GB reserved" >&2

# 4. The command, with the lock descriptors closed, in its own process group (setsid): on any exit of this wrapper (the
# command's end, a timeout or signal sent to the wrapper alone) release() stops the whole group (TERM, then KILL after
# MI210_KILL_GRACE_S, default 30) before the GPUs and memory are freed, so nothing it started stays on a GPU unlocked.
closed=()
for g in "${GOT[@]}"; do closed+=("${GFD[$g]}>&-"); done
env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES="$(IFS=,; echo "${ids[*]}")" \
  MI210_GPUS="$(IFS=,; echo "${GOT[*]}")" MI210_GPU_BUSES="${buses[*]}" \
  setsid bash -c 'eval "exec $1"; shift; exec "$@"' _ "${closed[*]}" "$@" 0<&0 &
CPG=$!
wait "$CPG"
CMD_RC=$?
exit $CMD_RC
