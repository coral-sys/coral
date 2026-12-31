#!/usr/bin/env bash
# main-on-card: one commit of main, as the served server, on one MI210, beside a signed binary. It reports and blocks nothing (README.md).
#   run.sh COMMIT|green [--base COMMIT] [--no-job]
# COMMIT: all 40 digits; green: the newest green main; --base: another signed binary; --no-job: all but the job, no line, the folder stays.
# Runs on the control host, about 35 minutes: builds and stages the commit, submits job.sh, waits, brings the logs home, judges them
# (judge.py), appends one line to the table and mails what needs a reader. A run that does not happen is a line with its reason.
# Every machine name, account and path comes from the settings file: MAIN_ON_CARD_ENV, else ~/.config/coral-lease/main-on-card.env.
# Exit: 0 the run ended and is clean, or was skipped with a line; else judge.py's code, or 1 when it stopped before a card.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
usage() { echo "usage: run.sh COMMIT|green [--base COMMIT] [--no-job]" >&2; exit 2; }
WANT=${1:-} BASE="" JOB=1
shift
while [ $# -gt 0 ]; do
  case $1 in --base) [ $# -ge 2 ] || usage; BASE=$2; shift 2 ;; --no-job) JOB=0; shift ;; *) usage ;; esac
done
[[ $WANT =~ ^([0-9a-f]{40}|green)$ ]] || usage

CFG=${MAIN_ON_CARD_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/coral-lease/main-on-card.env}
[ -f "$CFG" ] || { echo "run.sh: no settings file $CFG (README.md, Settings)" >&2; exit 2; }
# shellcheck source=/dev/null
. "$CFG"
for v in REPO GITHUB GH LOCAL REMOTE SITE OBJECTS BASES PARTITION SUBMIT_OPTIONS MAIL_RED MAIL_SLOW MAIL_OWNER; do
  [ -n "${!v:-}" ] || { echo "run.sh: $CFG does not set $v" >&2; exit 2; }
done
LEAST_IDLE=${LEAST_IDLE:-4} MINUTES=${MINUTES:-30} QUEUE_S=${QUEUE_S:-1200} POLL_S=${POLL_S:-20}
JOB_S=${JOB_S:-$((MINUTES * 60 + 600))}   # from the submit, beside QUEUE_S: then a job that Slurm still names, or a silent cluster, is given up
TABLE=$LOCAL/table.tsv
mkdir -p "$LOCAL/runs"
remote() { "${LOGIN:-$HERE/../lease-kit/login.sh}" -t 60 "$1" < /dev/null; }
say() { echo "$(date -u +%H:%M:%SZ) $*"; }
# note STATE WHY BOXES: the line of a run that did not reach a card, and a mail to BOXES if any.
note() {
  told=1
  say "$1: $2"
  python3 -I "$HERE/judge.py" note "$1" "$2" --table "$TABLE" --main "${C:-}" --base "$BASE"
  [ -z "$3" ] || mail_to "$3" "main on a card: $1" <<< "main ${C:-?}: $1: $2"
}
# tidy: takes away the build, here and on the cluster.
tidy() { [ -z "$R" ] || { remote "rm -rf $R"; rm -rf "$B"; }; }
# cancel: a job that waits is dropped; one that runs is told to end, and brings its logs home by itself.
cancel() { [ -z "$id" ] || remote "scancel -t PENDING $id; scancel --batch --signal=TERM $id"; }
skip() { note skipped "$1" ""; beat; tidy; exit 0; }
stop() { note "$1" "$2" "$MAIL_OWNER"; exit 1; }

# Every end has a line: also one by a signal, or by a fault of this script.
told=0 id="" R="" B="" C=""
ended() {
  local rc=$?
  trap '' TERM INT
  [ $told = 1 ] || { cancel; note lost "run.sh ended with $rc before its line was written${id:+, job $id}" "$MAIL_OWNER"; [ $rc != 0 ] || rc=1; }
  exit $rc
}
trap ended EXIT
trap 'exit 143' TERM INT

exec 9> "$LOCAL/lock"
flock -n 9 || skip "the run before still goes"
BASE=${BASE:-$(awk '!/^#/ {print $1; exit}' "$BASES")}

# The newest green main: the newest commit whose tests on main passed, while the newest ended Verus run on main is a success.
newest_run() { "$GH" api "repos/$GITHUB/actions/workflows/$1/runs?branch=main&status=$2&per_page=1" -q ".workflow_runs[0].$3"; }
if [ "$WANT" = green ]; then
  verus=$(newest_run coral-main-verus.yml completed conclusion) || skip "GitHub did not answer"
  [ "$verus" = success ] || skip "no green main: the newest Verus run on main ended with ${verus:-nothing}"
  WANT=$(newest_run coral-main-tests.yml success head_sha) || skip "GitHub did not answer"
  [[ $WANT =~ ^[0-9a-f]{40}$ ]] || skip "no green main: no tests on main passed"
fi
C=$WANT C12=${WANT:0:12}
git -C "$REPO" fetch -q origin main || stop "no build" "git fetch failed"
git -C "$REPO" merge-base --is-ancestor "$C" origin/main 2> /dev/null || stop "no build" "the commit is not on main"
# BASES, a line each: commit, coral/ of it on the cluster, binary, SHA-256, folder of its code objects. The first is the default.
read -r _ base_tree base_bin base_sha base_objects < <(awk -v c="$BASE" '$1 == c' "$BASES") || stop "no build" "no signed binary is listed for base $BASE"

enough() {
  local n
  n=$(remote "sinfo -h -p $PARTITION -t idle -o %D; echo ASKED") && [[ $n == *ASKED ]] || skip "the cluster did not answer"
  n=$(awk '$1 != "ASKED" {n += $1} END {print n + 0}' <<< "$n")
  [ "$n" -ge "$LEAST_IDLE" ] || skip "$n idle $PARTITION, a run needs $LEAST_IDLE"
}
enough

J=$(date -u +%m%d-%H%M%S)-$C12
D=$LOCAL/runs/$J B=$LOCAL/runs/$J/build N=coral-server-$C12 R=$REMOTE/$J
mkdir -p "$B/bin" "$D/job"
say "main $C, base $BASE, folder $D"

# The build and the list of code objects, side by side on the build machines. on_pool COMMIT LOG COMMAND...: the command's exit code.
script=$(cat "$HERE/on-pool.sh")
on_pool "$C" "$D/list.log" bash -c "$script" on-pool.sh list &
list=$!
on_pool "$C" "$D/build.log" bash -c "$script" on-pool.sh build
built=$?
wait "$list"
listed=$?
[ $built = 0 ] || stop "no build" "node-build.sh: $(grep -aE '^(error|STATUS FAIL)' "$D/build.log" | head -n 1 | cut -c1-300 | grep . || echo "exit $built")"
[ $listed = 0 ] || stop "no build" "the list of the code objects: exit $listed"
for f in "$N" "$N.served" "$N.Cargo.lock" "$N.toolchain.txt"; do
  sum=$(awk -v f="$f" '$1 == "FILE" && $2 == f {print $3; exit}' "$D/build.log")
  awk -v f="$f" '$1 == "FILE" {on = $2 == f; next} $1 == "END" {on = 0} on' "$D/build.log" | base64 -d | gunzip > "$B/bin/$f"
  [ -n "$sum" ] && [ "$(sha256sum < "$B/bin/$f" | cut -c1-64)" = "$sum" ] || stop "no build" "$f did not come back whole"
done
chmod +x "$B/bin/$N"
rm "$D/build.log"
awk '$1 == "SERVED" {print $2}' "$D/list.log" | sort -u > "$D/served.txt"
git -C "$REPO" archive "$C" coral/rust-toolchain.toml coral/tools coral/tests/hardware/live-server coral/tests/hardware/bench \
  coral/std/kernels/mi210 | tar x -C "$B" || stop "no build" "git archive"
bash "$B/coral/tools/served_build_guard.sh" binary "$B/bin/$N" "$C" || stop "no build" "the served build guard refuses the binary"
python3 -I "$B/coral/tools/hardware/lease-kit/lease_kit.py" stage-code "$B/coral" "$B/code" --target hip:gfx90a \
  --objects "$OBJECTS" --served "$D/served.txt" > "$D/stage.log" 2>&1 ||
  stop "no build" "code objects: $({ grep -v '^ABSENT' "$D/stage.log" | tail -n 1; grep -E '^NO(CODE|MANIFEST) ' "$D/stage.log"; } | head -n 4 | tr '\n' ' ' | cut -c1-600)"

cat > "$D/job/what.sh" <<X
MAIN=$C
MAIN_TREE=$R/build/coral
MAIN_BIN=$R/build/bin/$N
MAIN_SHA256=$(sha256sum < "$B/bin/$N" | cut -c1-64)
MAIN_OBJECTS=$R/build/code/gfx90a
BASE=$BASE
BASE_TREE=$base_tree
BASE_BIN=$base_bin
BASE_SHA256=$base_sha
BASE_OBJECTS=$base_objects
X
cp "$SITE" "$D/job/site.sh"
cp "$HERE"/{job.sh,words.py,trace_check.py,stops.py} "$D/job/"
# The commit's own list of tokens, when it has one: a change of the plans brings its list along.
git -C "$REPO" show "$C:coral/tools/hardware/main-on-card/reference-words.json" > "$D/job/words.json" 2> /dev/null ||
  cp "$HERE/reference-words.json" "$D/job/words.json"
to_cluster "$D/" "$R/" || stop "no build" "the upload failed"
[ $JOB = 1 ] || { say "no job asked for: all is at $R"; told=1; exit 0; }

enough
id=$(remote "sbatch --parsable -p $PARTITION -N 1 --exclusive -t $MINUTES $SUBMIT_OPTIONS -J main-on-card -o $R/job/job.log $R/job/job.sh $R/job $MINUTES" | tail -n 1)
[[ $id =~ ^[0-9]+$ ]] || stop lost "sbatch: ${id:-no answer}"
say "job $id"
from=$SECONDS
while :; do
  # The list of all my jobs, as Slurm calls the number of an ended job an error; only a list that came whole can say that it ended.
  jobs=$(remote "squeue -h --me -o '%i %T' && echo ASKED") && [[ $jobs == *ASKED ]] && state=$(awk -v id="$id" '$1 == id {print $2}' <<< "$jobs") || state="no answer"
  [ -n "$state" ] || break
  waited=$((SECONDS - from))
  if [ "$state" = PENDING ] && [ $waited -ge "$QUEUE_S" ]; then
    cancel
    skip "job $id waited $waited s for a node"
  fi
  [ $waited -lt $((QUEUE_S + JOB_S)) ] || { cancel; stop lost "job $id is not known to have ended after $waited s; the last word of it: $state"; }
  sleep "$POLL_S"
done
from_cluster "$R/job/" "$D/job/" || stop lost "job $id ended and its logs did not come home: $R"
text=$(python3 -I "$HERE/judge.py" run "$D/job" --job "$id" --table "$TABLE")
code=$?
case $code in 0 | 10 | 11 | 12 | 13) ;; *) stop lost "job $id: judge.py ended with $code, logs $D/job" ;; esac
told=1
text="$text"$'\n'"Job $id, table $TABLE, logs $D/job"
say "$text"
case $code in
  0) beat; tidy ;;   # a clean run's build is not kept
  10) mail_to "$MAIL_RED" "RED ON A CARD: main $C12" <<< "$text" ;;
  13) beat; tidy; mail_to "$MAIL_OWNER" "main on a card: four scattered runs in a row, nobody sees the speed" <<< "$text" ;;
  11) beat; mail_to "$MAIL_SLOW" "main is slower on a card than the signed build" <<< "$text" ;;
  *) mail_to "$MAIL_OWNER" "main on a card: the run says nothing" <<< "$text" ;;
esac
exit $code
