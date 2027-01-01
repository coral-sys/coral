#!/usr/bin/env bash
# One verdict on a server's words. serve_words.sh [--plant] [--speed] BUILD MODEL OUT
#   BUILD  folder of the server: the program, programs/, DIGESTS, reference-llama31-8b.json     MODEL  the whole checkpoint     OUT  folder for logs
#   TARGET (tpu) and PROGRAMS (programs, below BUILD): another plan of the same build. The machine's TPU_ variables stay set: without them libtpu hangs.
#   The program is `coral`: a line UNVERIFIED in its log is a FAIL.
#   L55    libtpu.so, PY  python with jax for the judge and its judge
# It starts the server, asks (ask.py), takes the server's own words (own.py), stops it while a request runs, and then gives the words to the plain forward.
# ask.py alone stops at the first other word: with two layers' weights exchanged it called four of six texts right. So PASS needs both, and a run without the judge is no pass.
# --plant exchanges two layers' weights in a copy of the checkpoint, pinned anew: then the verdict has to be FAIL, with a judge that ran.
set -uo pipefail
plant= speed=
while [[ ${1:-} == --* ]]; do case $1 in --plant) plant=1 ;; --speed) speed=1 ;; *) echo "unknown $1"; exit 2 ;; esac; shift; done
[ $# = 3 ] || { sed -n 2,4p "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); build=$(cd "$1" && pwd); model=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd); U=http://127.0.0.1:${PORT:-8080}; T=${TARGET:-tpu}; P=${PROGRAMS:-programs}; R=$build/reference-llama31-8b.json; G=coral
: "${L55:?path of libtpu.so}" "${PY:?python with jax}"
rm -f "$out"/{ask,own,judge,serve,cut,speed}.*
cd "$build"; chmod +x "$G"; cat DIGESTS; sha256sum "$G" "$P/program-files" "$L55"
M=${MODEL_LINKS:-$out/model}
[ -e "$M/coral.pins" ] || { rm -rf "$M"; "$PY" "$here/model-folder.py" "$model" "$M" && ./"$G" pin "$T" "$M" > "$out/pin.txt" || { echo "VERDICT FAIL: the checkpoint was not pinned"; exit 2; }; }
if [ -n "$plant" ]; then
  B=$M-planted; rm -rf "$B"; trap 'rm -rf "$B"' EXIT
  "$PY" "$here/exchange.py" "$M" "$B" model.layers.3.mlp.up_proj.weight model.layers.4.mlp.up_proj.weight && ./"$G" pin "$T" "$B" > "$out/pin.txt" || { echo "VERDICT FAIL: the fault was not planted"; exit 2; }
  M=$B
fi
S=$out/serve.log
./"$G" serve "$T" "$M" "${U#http://}" --kernels "$P" --objects "$P/objects" --programs "$P" --libtpu "$(dirname "$L55")" > "$S" 2>&1 & s=$!
( while kill -0 $s 2>/dev/null; do echo "$(date +%T) $(grep -E 'VmRSS|VmHWM' /proc/$s/status | tr -s '\t ' ' ' | tr '\n' ' ')"; sleep 2; done > "$out/memory.log" ) &
for _ in $(seq 420); do grep -q "ready, listening" "$S" && break; kill -0 $s 2>/dev/null || break; sleep 1; done
grep -q "ready, listening" "$S" || { tail -5 "$S"; kill -TERM $s 2>/dev/null; echo "VERDICT FAIL: the server did not get ready"; exit 2; }
! grep -q UNVERIFIED "$S" || { kill -TERM $s; wait $s; echo "VERDICT FAIL: the served program calls itself unverified"; exit 2; }
"$PY" "$here/stayed.py" "$S" || { kill -TERM $s; wait $s; echo "VERDICT FAIL: the start's sum of the host's memory does not hold, a long copy stayed or nothing was said of it"; exit 2; }
timeout 900 "$PY" "$here/ask.py" "$U" "$R" | tee "$out/ask.txt"; ask=${PIPESTATUS[0]}
timeout 600 "$PY" "$here/own.py" "$U" "$R" > "$out/own.txt"; own=$?; tail -1 "$out/own.txt"
want=$("$PY" -c 'import json, sys; r = json.load(open(sys.argv[1])); print("%d:%d" % (len(r) + 1, sum(len(x["words"]) for x in r) + 16))' "$R")  # the reference's prompts and the long one
[ -z "$speed" ] || timeout 900 "$PY" "$here/speed.py" "$U" "$R" | tee "$out/speed.txt"
curl -s -m 180 "$U/v1/completions" -d '{"prompt":"Once upon a time","max_tokens":4000,"temperature":0,"ignore_eos":true}' > "$out/cut.json" & c=$!
sleep 3; kill -TERM $s; wait $s; stop=$?; wait $c
held=$(for f in /proc/[0-9]*/fd/*; do readlink "$f"; done 2>/dev/null | grep -c /dev/vfio/)
echo "stop while a request ran: rc $stop, chips held by $held open files, the request: $(grep -o '"finish_reason":"[a-z]*"' "$out/cut.json" || echo 'no answer')"
judge=2
[ $own = 0 ] && { timeout 600 "$PY" "$here/../llama_step.py" judge --chips 8 --expect "$want" --weights "$model" --reference "$R" --log "$out/own.txt" > "$out/judge.txt" 2>&1; judge=$?; grep -E "JUDGED|Error" "$out/judge.txt"; }
grep -q "^JUDGED" "$out/judge.txt" 2>/dev/null || { echo "VERDICT FAIL: the words were not judged to the end (ask.py $ask, own words $own, judge $judge)"; exit 2; }
if [ $ask = 0 ] && [ $judge = 0 ] && [ $stop = 0 ] && [ "$held" = 0 ]; then echo "VERDICT PASS"; exit 0; fi
echo "VERDICT FAIL: ask.py $ask, judge $judge, stop $stop, chips held $held"; exit 1
