# lib/run_sweep.sh, sourced by a deployment's script: plays every level of both servers and scores the run. README.md says the words that the
# script sets, what the environment has to name and what a run leaves. The caller's arguments are the GPUs, one word a server.
#
# Every level is played once by both servers, and then once more with their places changed. Two words: Coral on the first GPUs beside vLLM on the
# second, then vLLM on the first beside Coral. One word: Coral and then vLLM, later vLLM and then Coral.
# So each side has two starts at a level, in both orders or on both sets of GPUs, each on a fresh server with an empty prefix cache.
#
# Exit 0: every start is whole and the scores stand. 1: refused, or a start is not whole; the same command plays only what lacks.
set -uo pipefail
LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPRO=$(dirname "$LIB")
CORAL_ROOT=$(cd "$REPRO/../../../.." && pwd) # the folder coral/ of this checkout
KNOWN=$REPRO/deployments/$DEPLOYMENT.json
DRY_RUN=${DRY_RUN:-0}
say() { echo "$(date -u +%H:%M:%S) $*"; }
refuse() { say "REFUSED: $*"; exit 1; }
sums() { python3 -I "$LIB/sums.py" "$@"; }

# Folders that a server wants to find; a script may leave them out.
[ -v CORAL_FOLDERS ] || CORAL_FOLDERS=()
[ -v VLLM_FOLDERS ] || VLLM_FOLDERS=()

# The launcher (`coral`, at the root of the checkout) asks for Coral's line alone, {NAME} and all: a zero byte behind each word.
if [ "${CORAL_LINE:-0}" = 1 ]; then
  printf '%s\0' "$NOT_READY" "$GPUS_PER_SERVER" "${#CORAL_ENV[@]}" "${CORAL_ENV[@]}" "${CORAL_COMMAND[@]}"
  exit
fi

# ---- before the first start

# vLLM's start line is the best that was found, and stays: the sum of the script's words, {NAME} and all, is held.
sum_of() { printf '%s\0' "$@" | sha256sum | cut -c1-64; }
CORAL_SUM=$(sum_of "${CORAL_ENV[@]}" -- "${CORAL_COMMAND[@]}")
VLLM_SUM=$(sum_of "${VLLM_ENV[@]}" -- "${VLLM_COMMAND[@]}")
if [ "${SEAL:-0}" = 1 ]; then sums seal "$KNOWN" "$VLLM_SUM"; exit; fi
sums start "$KNOWN" "$VLLM_SUM" || refuse "vLLM's start line was changed"

# What this harness and Coral are is said by git, where there is one: no commit is written down anywhere.
CHECKOUT=$(git -C "$REPRO" rev-parse HEAD 2> /dev/null)
if [ -z "${HARNESS_COMMIT:-}" ]; then
  HARNESS_COMMIT=${CHECKOUT:-no git checkout}
  [ -z "$CHECKOUT" ] || [ -z "$(git -C "$REPRO" status --porcelain -- .)" ] || HARNESS_COMMIT="$HARNESS_COMMIT with changes"
fi

count_from() { seq -s, "$1" $(($1 + GPUS_PER_SERVER - 1)); }
if [ "$DRY_RUN" = 1 ]; then
  OUT=${OUT:-$(mktemp -d)}
  export DATA_DIR=$OUT/data
  [ -e "$DATA_DIR/pool/$POOL.jsonl" ] || python3 -I "$LIB/stand_in_server.py" --make-pool "$DATA_DIR/pool/$POOL.jsonl" || refuse "no stand-in pool"
  STAND_IN_POOL=$DATA_DIR/pool/$POOL.jsonl sums files "$REPRO/load/dry-run.json" files || refuse "the load is another one"
  if [ $# = 0 ]; then set -- "$(count_from 0)"; [ "$SIDE_BY_SIDE" = no ] || set -- "$1" "$(count_from "$GPUS_PER_SERVER")"; fi
  CLIENT_OPTIONS=(--apart-s 0 --limit-s 20) WARM=(true) CORAL_COMMIT=$HARNESS_COMMIT
else
  [ -z "$NOT_READY" ] || refuse "NOT READY: $NOT_READY"
  [ $# -gt 0 ] || refuse "MISSING: which GPUs? One word a server, such as 0,1 or 0,1 2,3"
  # All that is missing is told at once, before anything is fetched or summed.
  missing=""
  for name in OUT DATA_DIR $(sums names "$KNOWN") $(printf '%s\n' "${CORAL_ENV[@]}" "${CORAL_COMMAND[@]}" "${CORAL_FOLDERS[@]}" \
    "${VLLM_ENV[@]}" "${VLLM_COMMAND[@]}" "${VLLM_FOLDERS[@]}" | grep -oE '\{[A-Z][A-Z0-9_]*\}' | tr -d '{}'); do
    case " PORT GPUS RANKS LOGS HOME REPRO $missing " in *" $name "*) ;; *) [ -n "${!name:-}" ] || missing="$missing $name" ;; esac
  done
  [ -z "$missing" ] || refuse "MISSING: the environment does not name$missing (README.md says what each is)"
  export DATA_DIR
  # The GPU lease is Coral's alone. In a Slurm job it is the job's own number, unless one is set; outside a job nothing is made up.
  if [ -v SLURM_JOB_ID ] && [ ! -v CORAL_GPU_LEASE ]; then export CORAL_GPU_LEASE=$SLURM_JOB_ID; fi
  WHY=$(python3 -I "$LIB/lease.py") || refuse "GPU LEASE: ${WHY:-it could not be read}"
  # A served build has the record that its own build wrote, with the commit that it was built from.
  CORAL_COMMIT=$(sed -n 's/^commit //p' "$CORAL.served" 2> /dev/null)
  bash "$CORAL_ROOT/tools/served_build_guard.sh" binary "$CORAL" "$CORAL_COMMIT" || refuse "CORAL is no served build of this checkout: lib/build_coral.sh makes one"
  [ -z "$CHECKOUT" ] || [ "$CHECKOUT" = "$CORAL_COMMIT" ] ||
    refuse "ANOTHER BUILD: CORAL is of commit $CORAL_COMMIT and this checkout of $CHECKOUT: lib/build_coral.sh builds what is here"
  bash "$LIB/prepare_data.sh" "$POOL" || refuse "the load is another one"
  sums files "$KNOWN" files || refuse "a file is another one"
  sums containers "$KNOWN" || refuse "a container is another one"
  CLIENT_OPTIONS=() WARM=(python3 -I "$LIB/warm.py")
fi

[ $# -le 2 ] || refuse "at most two servers play beside each other"
[ $# = 1 ] || [ "$SIDE_BY_SIDE" = yes ] || refuse "one host does not hold both servers of $DEPLOYMENT at once: name the GPUs of one"
for gpus in "$@"; do
  [ "$(tr ',' '\n' <<< "$gpus" | sort -u | wc -l)" = "$GPUS_PER_SERVER" ] || refuse "a server of $DEPLOYMENT has $GPUS_PER_SERVER GPUs, not '$gpus'"
done

PLATFORM=$(sums get "$KNOWN" gpu.platform)
RUN=$OUT/$DEPLOYMENT
mkdir -p "$RUN" || refuse "no folder $RUN"
MEET=$(mktemp -d) || refuse "no temporary folder" # what the lanes tell each other
BOOKINGS=/tmp/coral-repro-$(id -u) # the host's, not this run's TMPDIR: runs with different ones have to see each other
mkdir -p "$BOOKINGS" || refuse "no folder $BOOKINGS"
say "$DEPLOYMENT: $TITLE; into $RUN$([ "$DRY_RUN" = 0 ] || echo "; DRY RUN, stand-in servers")"
[ "$DRY_RUN" = 1 ] || say "Coral of commit $CORAL_COMMIT; the harness of $HARNESS_COMMIT"

# ---- one start

# Puts this machine's values in the places {NAME} of its arguments, into the array FILLED. PLACE holds those of this start; the rest is the environment's.
fill() {
  local word name value
  FILLED=()
  for word in "$@"; do
    while [[ $word =~ \{([A-Z][A-Z0-9_]*)\} ]]; do
      name=${BASH_REMATCH[1]}
      value=${PLACE[$name]:-${!name:-}}
      if [ -z "$value" ] && [ "$DRY_RUN" = 1 ]; then value=/stand-in/$name; fi
      [ -n "$value" ] || { WHY="MISSING: the environment names no $name"; return 1; }
      word=${word//"{$name}"/$value}
    done
    FILLED+=("$word")
  done
}

# Host memory that a start can have, inside a container's own limit; files kept in memory give way.
free_gb() {
  local host cgroup=/sys/fs/cgroup limit
  host=$(awk '/^MemAvailable/ {print int($2 * 1024 / 1e9)}' /proc/meminfo)
  limit=$(cat $cgroup/memory.max 2> /dev/null)
  if [[ $limit =~ ^[0-9]+$ ]]; then
    limit=$(awk -v limit="$limit" -v used="$(cat $cgroup/memory.current)" '/^(in)?active_file / {files += $2} END {print int((limit - used + files) / 1e9)}' $cgroup/memory.stat)
    [ "$limit" -ge "$host" ] || host=$limit
  fi
  echo "$host"
}

# The most bytes that one of these GPUs holds.
used_bytes() {
  local card
  case $PLATFORM in
    cuda) nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1 | awk '{print $1 * 1048576}' ;;
    rocm) for card in "${DRM:-/sys/class/drm}"/card*/device; do
        if [ -e "$card/unique_id" ] && [[ ",$1," == *",GPU-$(sed 's/^0x//' "$card/unique_id"),"* ]]; then cat "$card/mem_info_vram_used"; fi
      done | sort -n | tail -n 1 ;;
  esac
}

# How a server is told its GPUs: CUDA's by number, ROCm's by unique id, for rocm-smi's numbers are not the runtime's. rocm-smi leaves out an id's leading zeros.
visible() {
  local g id ids=""
  if [ "$DRY_RUN" = 1 ] || [ "$PLATFORM" = cuda ]; then echo "$1"; return; fi
  for g in ${1//,/ }; do
    id=$(rocm-smi -d "$g" --showuniqueid 2> /dev/null |
      awk -v k="GPU[$g]" 'index($0, k) == 1 && /Unique ID/ {s = $NF; sub(/^0x/, "", s); while (length(s) < 16) s = "0" s; print "GPU-" s; exit}')
    [ -n "$id" ] || return 1
    ids=${ids:+$ids,}$id
  done
  echo "$ids"
}

# What this environment says of the GPU lease, for a server that starts with none of it: only what is set, since a name that is set to nothing is refused.
lease_words() {
  local name
  LEASE_WORDS=()
  for name in CORAL_GPU_LEASE SLURM_JOB_ID CORAL_REQUIRE_GPU_LEASE; do
    [ ! -v "$name" ] || LEASE_WORDS+=("$name=${!name}")
  done
}

running() { kill -0 -- "-$1" 2> /dev/null; }
stopped() { ! running "$1"; }

wait_until() { # SECONDS COMMAND ..
  local end=$((SECONDS + $1)) pause=0.5
  [ "$DRY_RUN" = 0 ] || pause=0.05
  shift
  until "$@"; do
    [ $SECONDS -lt $end ] || return 1
    sleep $pause
  done
}

# Its argument is the server's PID, which is its process group's too. A server that is killed while it closes can hold the driver's lock for the whole
# host, so one that closes is waited for; killed is only one that still answers after 60 s, for it did not hear.
stop_server() {
  running "$1" || return 0
  kill -TERM -- "-$1"
  wait_until "${DEAF_SECONDS:-60}" stopped "$1" && return
  if curl -s -m 5 -o /dev/null "http://$AT/v1/models"; then
    say "server $1 did not hear SIGTERM and is killed"
    kill -KILL -- "-$1"
  else
    say "server $1 closes, it is waited for"
    wait_until 900 stopped "$1" || say "server $1 still closes after 900 s"
  fi
}

# The memory of all servers that load at once has to fit, those of another script on this host too, so a start books what it needs until it answers.
# A booking is a file "GB [PID of the server]" named by the run's PID and the lane; one whose run is gone counts for nothing.
# What the loading server holds by now lacks in the free memory already, so its booking counts for the rest alone.
booked_gb() {
  local file gb server held booked=0
  for file in "$BOOKINGS"/*.lane*; do
    [ -d "/proc/$(basename "${file%.lane*}")" ] || continue
    gb="" server=""
    read -r gb server 2> /dev/null < "$file" # a server that has just answered takes its booking away: then it counts nothing
    held=$([ -z "$server" ] || held_gb "$server")
    held=$((${gb:-0} - ${held:-0}))
    booked=$((booked + (held > 0 ? held : 0)))
  done
  echo "$booked"
}
# What the processes of a server's session hold in memory that no file gives back, a shared page once.
held_gb() { # PID
  local p
  for p in $(ps -o pid= --sid "$1"); do cat "/proc/$p/smaps_rollup" 2> /dev/null; done | awk '/^Pss_(Anon|Shmem):/ {kb += $2} END {print int(kb * 1024 / 1e9)}'
}
book() { # GB
  local booked
  exec 9> "$BOOKINGS/lock"
  flock 9
  booked=$(booked_gb) # before the free memory is read: a server that grows between the two counts twice for that, never not at all
  if [ "$DRY_RUN" = 0 ] && [ $(($(free_gb) - booked)) -lt "$1" ]; then exec 9>&-; return 1; fi
  echo "$1" > "$BOOKINGS/$$.lane$LANE"
  exec 9>&-
}
# A server listens only once it has loaded, minutes after its port was chosen. So the port lies below those that the kernel gives to connections (32768
# and up as a rule), and no other start on this host, of any script, gets it until this one is over.
take_port() {
  local p
  exec 9> "$BOOKINGS/lock"
  flock 9
  for p in $(seq 20100 20999); do
    [ -d "/proc/$(cat "$BOOKINGS/port.$p" 2> /dev/null || echo none)" ] && continue
    python3 -I -c 'import socket, sys; socket.socket().bind(("127.0.0.1", int(sys.argv[1])))' "$p" 2> /dev/null || continue
    echo $$ > "$BOOKINGS/port.$p"
    HELD_PORT=$p
    exec 9>&-
    return 0
  done
  exec 9>&-
  return 1
}
drop_port() { [ -z "${HELD_PORT:-}" ] || rm -f -- "${BOOKINGS:?}/port.$HELD_PORT"; HELD_PORT=; }
unbook() { rm -f -- "${BOOKINGS:?}/$$.lane$LANE"; }

gpus_empty() {
  local used
  [ "$DRY_RUN" = 0 ] || return 0
  used=$(used_bytes "$1") && [ -n "$used" ] && [ "$used" -lt 1000000000 ]
}

# What a server that ended said of it: its last line that names an error or a refusal, else its last line.
last_words() { { grep -E '[A-Za-z]*Error:|refused|planted' "$1" || tail -n 1 "$1"; } | tail -n 1 | cut -c1-300; }

answers_or_dead() { ! running "$SERVER" || curl -sf -m 5 -o /dev/null "http://$AT/v1/models"; }

# Two servers of one turn begin their loads together, so that neither plays beside the other's start.
other_is_here() { [ -e "$MEET/turn.$TURN.$((3 - LANE))" ] || [ -e "$MEET/gone.$((3 - LANE))" ]; }

# start_and_play SIDE USERS K GPUS FOLDER HOME: a fresh server, a warm-up, one level. Returns 1 with the reason in WHY.
start_and_play() {
  local side=$1 users=$2 k=$3 gpus=$4 d=$5 home=$6 port gpu_names pattern bind line env_filled
  local -n env_words=${1^^}_ENV command=${1^^}_COMMAND says=${1^^}_SAYS host_gb=${1^^}_HOST_GB start_sum=${1^^}_SUM folders=${1^^}_FOLDERS
  take_port || { WHY="no free port"; return 1; }
  port=$HELD_PORT
  AT=127.0.0.1:$port
  gpu_names=$(visible "$gpus") || { WHY="NO SUCH GPUS: $gpus"; return 1; }
  local -A PLACE=([PORT]=$port [GPUS]=$gpu_names [RANKS]=$(count_from 0) [LOGS]=$d [HOME]=$home [REPRO]=$REPRO)
  fill "${env_words[@]}" || return 1
  env_filled=("${FILLED[@]}")
  if [ "$side" = coral ]; then lease_words; env_filled+=("${LEASE_WORDS[@]}"); fi
  fill "${command[@]}" || return 1
  line=("${FILLED[@]}")

  if [ ${#folders[@]} -gt 0 ]; then
    fill "${folders[@]}" || return 1
    [ "$DRY_RUN" = 1 ] || mkdir -p "${FILLED[@]}" || { WHY="no folder ${FILLED[*]}"; return 1; }
  fi

  wait_until 900 book "$host_gb" || { WHY="HOST MEMORY: $side needs $host_gb GB free, there are $(free_gb)"; return 1; }
  wait_until 120 gpus_empty "$gpu_names" || { WHY="GPUS NOT EMPTY: another program holds memory of $gpus"; return 1; }
  if [ "$DRY_RUN" = 1 ]; then
    line=(python3 -I "$LIB/stand_in_server.py" --serve "$side" "$port" "$users" "${STAND_IN_FAULT:-}" "$REPRO/server-lines/$DEPLOYMENT.$side.txt" -- "${line[@]}")
  fi
  bind=SERVER_BIND_$LANE
  # A bind is a command of several words, so it is split.
  # shellcheck disable=SC2086
  setsid ${!bind:-} env -i PATH="$PATH" LANG=C.UTF-8 USER="${USER:-user}" HOME="$home" TMPDIR="$home" \
    "${env_filled[@]}" "${line[@]}" > "$d/server.log" 2>&1 < /dev/null &
  SERVER=$!
  echo "$host_gb $SERVER" > "$BOOKINGS/.$$.$LANE" && mv "$BOOKINGS/.$$.$LANE" "$BOOKINGS/$$.lane$LANE"
  wait_until 5 running "$SERVER"
  wait_until "$READY_SECONDS" answers_or_dead || { WHY="NOT READY: $side did not answer within $READY_SECONDS s"; return 1; }
  running "$SERVER" || { WHY="SERVER ENDED AT ITS START: $(last_words "$d/server.log")"; return 1; }
  unbook
  for pattern in "${says[@]}"; do
    grep -qE -- "$pattern" "$d/server.log" || { WHY="ANOTHER SERVER: the log of $side does not say /$pattern/"; return 1; }
  done
  sums about "$KNOWN" "$d/start.json" "$DATA_DIR/pool/$POOL.jsonl" deployment="$DEPLOYMENT" title="$TITLE" side="$side" users="$users" start="$k" \
    gpus="$GPUS_PER_SERVER" dry_run="$DRY_RUN" harness_commit="$HARNESS_COMMIT" coral_commit="$CORAL_COMMIT" start_sha256="$start_sum" start_line="${env_filled[*]} ${line[*]}" ||
    { WHY="no start.json"; return 1; }

  "${WARM[@]}" "$AT" "$CONTEXT_TOKENS" "$END_TOKENS" "$DATA_DIR/pool/$POOL.jsonl" > "$d/warm.log" 2>&1 || { WHY="WARM-UP: $(tail -n 1 "$d/warm.log" | cut -c1-300)"; return 1; }
  if [ "$LANES" = 2 ]; then
    : > "$MEET/turn.$TURN.$LANE"
    wait_until $((2 * READY_SECONDS)) other_is_here || say "$side, $users users, start $k: the server of the other GPUs is not here, this one plays alone"
  fi
  bind=CLIENT_BIND_$LANE
  # shellcheck disable=SC2086
  ${!bind:-} python3 -I "$LIB/client.py" --at "$AT" --pool "$DATA_DIR/pool/$POOL.jsonl" --users "$users" --context "$CONTEXT_TOKENS" --ends "$END_TOKENS" \
    --gpus "$GPUS_PER_SERVER" --about "$d/start.json" --out "$d/level" --answers "$d/answers.jsonl" "${CLIENT_OPTIONS[@]}" > "$d/client.log" 2>&1 &
  CLIENT=$!
  if ! wait "$CLIENT"; then
    WHY="CLIENT: $(tail -n 1 "$d/client.log" | cut -c1-300)"
    running "$SERVER" || WHY="SERVER DIED in the level: $(last_words "$d/server.log")"
    return 1
  fi
  CLIENT=""
  # A server that could not have its port ends, and whoever holds that port answers the client.
  running "$SERVER" || { WHY="SERVER ENDED before its level was read: $(last_words "$d/server.log")"; return 1; }
  mv "$d/level/"* "$d/" && rmdir "$d/level"
}

# Puts a start that is not whole beside the whole ones, with its reason.
set_aside() { # FOLDER K WHY
  local n=1 to
  while to=$(dirname "$1")/fault$n-start$2; [ -e "$to" ]; do n=$((n + 1)); done
  mv "$1" "$to" && echo "$3" > "$to/fault.txt"
}

one() { # SIDE USERS K GPUS
  local at=$RUN/$1/c$2 d home code=0
  d=$at/start$3.now
  [ ! -e "$at/start$3" ] || { say "$1, $2 users, start $3: there already"; return 0; }
  [ ! -e "$d" ] || set_aside "$d" "$3" "CUT: the run was stopped"
  mkdir -p "$d" && home=$(mktemp -d) || { say "no folder for $1, $2 users"; return 1; }
  WHY="" SERVER="" CLIENT="" HELD_PORT=""
  start_and_play "$1" "$2" "$3" "$4" "$d" "$home" || code=1
  unbook
  if [ -n "$SERVER" ]; then
    stop_server "$SERVER"
    wait "$SERVER" 2> /dev/null
    echo $? > "$d/server.exit"
    SERVER=""
  fi
  drop_port
  rm -rf -- "${home:?}"
  if [ $code = 0 ]; then mv "$d" "$at/start$3"; say "$1, $2 users, start $3: whole"; return 0; fi
  set_aside "$d" "$3" "$WHY"
  say "$1, $2 users, start $3: FAULT: $WHY"
  return 1
}

stop_lane() {
  [ -z "${CLIENT:-}" ] || kill "$CLIENT" 2> /dev/null
  [ -z "${SERVER:-}" ] || stop_server "$SERVER"
  exit 1
}

lane() { # NUMBER GPUS USERS SIDE:K ..: one start behind the other
  local gpus=$2 users=$3 start code=0
  LANE=$1 TURN=0
  shift 3
  trap stop_lane TERM INT
  trap ': 2> /dev/null > "$MEET/gone.$LANE"' EXIT # whatever ends this lane, the other one does not wait for it
  for start in "$@"; do
    TURN=$((TURN + 1))
    one "${start%:*}" "$users" "${start#*:}" "$gpus" || code=1
    : > "$MEET/turn.$TURN.$LANE" # also of a start that failed or stood there already: the other lane does not wait for it
  done
  return $code
}

# ---- the levels

LANES=$# code=0 pids=()
stop_run() {
  trap '' TERM INT
  for p in "${pids[@]}"; do kill -TERM "$p" 2> /dev/null; done
  wait
  rm -rf -- "${MEET:?}"
  say "STOPPED"
  exit 1
}
trap stop_run TERM INT
numbers() {
  python3 -I "$LIB/score.py" "$RUN" --pool "$DATA_DIR/pool/$POOL.jsonl" || { WHY="the scores do not stand"; return 1; }
  python3 -I "$LIB/second_score.py" "$RUN" || { WHY="the second reader has other numbers"; return 1; }
  python3 -I "$LIB/accuracy.py" "$RUN" || refuse "answers that repeat themselves make no curve"
python3 -I "$LIB/plot_grid.py" "$OUT" || { WHY="no plot"; return 1; }
}
levels() { # SIDE:K SIDE:K: these two starts at every level, beside each other or one behind the other
  local users p
  for users in ${USERS:-1 3 8 12 24 32}; do
    rm -f -- "${MEET:?}"/turn.* "${MEET:?}"/gone.*
    if [ "$LANES" = 2 ]; then
      lane 1 "$GPUS_1" "$users" "$1" & pids=($!)
      lane 2 "$GPUS_2" "$users" "$2" & pids+=($!)
    else
      lane 1 "$GPUS_1" "$users" "$@" & pids=($!)
    fi
    for p in "${pids[@]}"; do wait "$p" || code=1; done
  done
}
GPUS_1=$1 GPUS_2=${2:-}
# The first starts of all levels come before any second one, so that a whole curve stands after half the time.
levels coral:1 vllm:1
if [ $code = 0 ] && numbers; then say "FIRST STARTS: the curve of one start a server stands in $RUN/scores.md; the second starts follow"; else say "the first starts are not scored by themselves"; fi
levels vllm:2 coral:2
trap - TERM INT
rm -rf -- "${MEET:?}"
[ $code = 0 ] || refuse "a start is not whole; the same command plays only what lacks"

# ---- the numbers

numbers || refuse "$WHY"
say "DONE: $RUN/scores.md; the plot of every deployment under OUT: $OUT/grid.svg and $OUT/grid.html"
