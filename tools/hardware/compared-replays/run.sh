#!/usr/bin/env bash
# run.sh [--now] [--no-request]: pays what the MI210s owe (release/replays/mi210/judged), by one round at the newest commit of main. README.md says what a round is.
#   --now         a round though nothing is owed
#   --no-request  leaves the new lists in the checkout and opens no request
# Runs on the control host, some 45 minutes, most of it waiting: builds, lays the runs, hands them to who keeps the cards, waits, judges the raw logs, writes the lists and opens one request with the numbers.
# A byte that differs goes by mail at once to MAIL_RED, and no list is written. One round at a time. Every path, machine and box is in the settings: COMPARED_REPLAYS_ENV, else ~/.config/coral-lease/compared-replays.env.
# Exit: 0 nothing owed or the request is open, 1 a refusal, 10 a run is not clean.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NOW="" REQUEST=1
for word in "$@"; do case $word in --now) NOW=1 ;; --no-request) REQUEST="" ;; *) echo "usage: run.sh [--now] [--no-request]" >&2; exit 2 ;; esac; done
CFG=${COMPARED_REPLAYS_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/coral-lease/compared-replays.env}
[ -f "$CFG" ] || { echo "run.sh: no settings file $CFG (README.md, Settings)" >&2; exit 2; }
set -a
# shellcheck source=/dev/null
. "$CFG"
set +a
for v in REPO LOCAL REMOTE LLAMA_CKPT DRAFTER_CKPT GEMMA_CKPT OBJECTS ROCM LT_ROOT RCCL TUNER SCRATCH MAIL_RED MAIL_OWNER; do [ -n "${!v:-}" ] || { echo "run.sh: $CFG does not set $v" >&2; exit 2; }; done
for f in on_pool to_cluster from_cluster remote hand_in mail_to open_request; do [ "$(type -t $f)" = function ] || { echo "run.sh: $CFG does not define $f" >&2; exit 2; }; done
say() { echo "$(date -u +%H:%M:%SZ) $*"; }
told=""
stop() { say "$2"; mail_to "$MAIL_OWNER" "the MI210's comparisons: no round" <<< "$2"; told=1; exit "$1"; }
trap '[ -n "$told" ] || mail_to "$MAIL_OWNER" "the comparisons of the MI210s: run.sh ended by itself" <<< "exit $?; folder ${D:-none}"' EXIT
mkdir -p "$LOCAL"
exec 9> "$LOCAL/lock"
flock -n 9 || { say "the round before still goes"; told=1; exit 0; }

git -C "$REPO" fetch -q origin main || stop 1 "git fetch failed"
C=$(git -C "$REPO" rev-parse origin/main)
D=$LOCAL/$(date -u +%m%d-%H%M)-${C:0:12} R=$REMOTE/$(date -u +%m%d-%H%M)-${C:0:12}
owed=$(git -C "$REPO" grep -h "^owed " "$C" -- coral/release/replays/mi210/judged | awk '{print $2}' | sort)
[ -n "$owed$NOW" ] || { say "nothing is owed at ${C:0:12}"; told=1; exit 0; }
mkdir -p "$D/logs"
say "a round at $C for: ${owed//$'\n'/ }"

# The tree of the round: this folder's programs come from it, so the lists are written by the commit's own.
git -C "$REPO" worktree add -q --detach "$D/tree" "$C" || stop 1 "no checkout of $C"
trap 'git -C "$REPO" worktree remove --force "$D/tree" 2> /dev/null; [ -n "$told" ] || mail_to "$MAIL_OWNER" "the comparisons of the MI210s: run.sh ended by itself" <<< "folder $D"' EXIT
ROUND=$D/tree/coral/tools/hardware/compared-replays/round.py
script=$(cat "$HERE/on-pool.sh")
on_pool "$C" "$D/logs/programs.log" bash -c "$script" on-pool.sh programs & a=$!
on_pool "$C" "$D/logs/lines.log" bash -c "$script" on-pool.sh lines & b=$!
remote "cd $OBJECTS && sha256sum * | cut -d' ' -f1" > "$D/logs/objects.txt" || stop 1 "the folder of the code objects does not answer"
wait $a || stop 1 "the test programs do not build: $D/logs/programs.log"
wait $b || stop 1 "the plan lines do not build: $D/logs/lines.log"
python3 "$ROUND" lay "$C" "$D/logs" "$D/runs" | tee "$D/lay.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop 1 "the runs were not laid: $D/lay.txt"
rm "$D/logs/programs.log"
to_cluster "$D/runs/" "$R/" || stop 1 "the upload failed"
# hand_in FILE: who keeps the cards gets the list, a line a run: name, GPUS, minutes, folder. It starts `bash node.sh .` in the folder on so many GPUs, behind what is timed.
python3 - "$HERE/runs.toml" "$R" > "$D/handed.tsv" <<'P'
import sys, tomllib
t = tomllib.load(open(sys.argv[1], "rb"))
for r in t["runs"]:
    print(r["name"], t["servers"][r["server"]]["gpus"], r["minutes"], f"{sys.argv[2]}/{r['name']}", sep="\t")
P
hand_in "$D/handed.tsv" || stop 1 "the runs were not taken: $D/handed.tsv"
want=$(grep -c '^\[\[runs\]\]' "$HERE/runs.toml")
say "$want runs handed in: $R"
from=$SECONDS bad=""
while :; do
  sleep "${POLL_S:-120}"
  ends=$(remote "cd $R && for d in */; do echo \"\${d%/} \$(tail -n 1 \$d/run.log 2> /dev/null)\"; done") || { say "the cluster does not answer"; continue; }
  # A finding is told while the other runs go on.
  now=$(grep " ROUND BAD" <<< "$ends")
  if [ -n "$now" ] && [ "$now" != "$bad" ]; then bad=$now; mail_to "$MAIL_RED" "URGENT: a comparison of an MI210 is not clean at main ${C:0:12}" <<< "$now"$'\n'"Owed: $owed"$'\n'"$R"; fi
  [ "$(grep -c ' ROUND ' <<< "$ends")" -lt "$want" ] || break
  [ $((SECONDS - from)) -lt "${ROUND_S:-14400}" ] || stop 1 "after $((SECONDS - from)) s $(grep -vc ' ROUND ' <<< "$ends") runs have no end: $R"
done
from_cluster "$R/" "$D/runs/" || stop 1 "the logs did not come home: $R"
python3 "$ROUND" judge "$D/runs" | tee "$D/verdict.txt"
[ "${PIPESTATUS[0]}" = 0 ] || { mail_to "$MAIL_RED" "URGENT: the MI210's round at main ${C:0:12} is not clean" < "$D/verdict.txt"; told=1; exit 10; }
python3 "$ROUND" write "$D/runs" "$C" || stop 1 "the lists were not written"
remote "rm -rf $R"
[ -n "$REQUEST" ] || { say "the lists stand in $D/tree"; trap - EXIT; told=1; exit 0; }
open_request "$D/tree" "$C" "$D/verdict.txt" "$owed" || stop 1 "no request was opened: $D/tree"
told=1
say "the request is open"
