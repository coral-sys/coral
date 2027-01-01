#!/usr/bin/env bash
# Is a server of Llama 3.1 8B right on 8 v5e chips? One table and one verdict. Nobody else may hold the chips.
#   llama.sh [--controls] [--only PARTS] [--env keep|drop] BUILD MODEL OUT
# BUILD  folder of the server: the program, the programs, DIGESTS, the reference      MODEL  the whole checkpoint      OUT  a NEW folder for logs and results
# PARTS  of: server together prefix leave put-off many; and by their names alone: refusals (a build that refuses foreign variables), bytes (READOUT is the folder of a program `readout`)
# --env  whether this build takes the machine's TPU_ variables (keep) or refuses them (drop); or a file `environment` with that word in BUILD
# L55  path of libtpu.so      PY  a python with jax      MODEL_LINKS  a folder of model-folder.py that is pinned for this target; without it one is made in OUT
# TARGET  the word for `serve` and `pin` (tpu)      PROGRAMS  the folder of the programs in BUILD (programs)
# MANY  how many words `many` asks for at least (25000)      BAR  how many per cent of the words may lie more than 0.5 behind; not set: the rule in verdict.py. Set both before the run.
# rc 0: PASS. A part that did not run is a FAIL. rc 2: a wrong call. rc 143: ended by a signal, no verdict.
set -uo pipefail
controls='' tpu='' only=server,together,prefix,leave,put-off,many
while [[ ${1:-} == --* ]]; do case $1 in --controls) controls=--controls ;; --only) only=$2; shift ;; --env) tpu=$2; shift ;; *) echo "unknown $1"; exit 2 ;; esac; shift; done
[ $# = 3 ] || { sed -n 2,8p "$0"; exit 2; }
: "${L55:?path of libtpu.so}" "${PY:?python with jax}"
[ ! -e "$3" ] || { echo "$3 is there already: old results would be read as new ones"; exit 2; }
ref=reference-llama31-8b.json judge=judge.py exchange='model.layers.3.mlp.up_proj.weight model.layers.4.mlp.up_proj.weight'
here=$(cd "$(dirname "$0")" && pwd) build=$(cd "$1" && pwd) model=$(cd "$2" && pwd); mkdir -p "$3"; out=$(cd "$3" && pwd)
program=coral
target=${TARGET:-tpu} set=${PROGRAMS:-programs} U=http://127.0.0.1:${PORT:-8080} R=$build/$ref T0=$SECONDS s='' B='' k=''
[ -e "$here/texts.json" ] || { echo "no texts.json: python3 texts.py REPOSITORY texts.json makes it"; exit 2; }
[ -d "$build/$set/manifests" ] || { echo "no programs in $build/$set: PROGRAMS names their folder"; exit 2; }
tpu=${tpu:-$(cat "$build/environment" 2>/dev/null)}
[[ $tpu == keep || $tpu == drop ]] || { echo "--env keep or --env drop, or a file \`environment\` with that word in BUILD: does this build take the machine's TPU_ variables, or refuse them?"; exit 2; }
has() { [[ ,$only, == *,$1,* ]]; }
at() { echo "== $((SECONDS - T0)) s: $*"; }
# k: the command that runs now. Bash hears a signal only while it waits, so none runs in front
run() { "$@" & k=$!; wait "$k"; local r=$?; k=''; return $r; }
# at the end, however it comes: the command that runs, the server, and the copy in /dev/shm
end() {
  trap '' TERM INT HUP; [ -z "$k" ] || kill -TERM "$k" 2>/dev/null
  [ -z "$s" ] || { kill -TERM "$s" 2>/dev/null; for _ in $(seq 180); do kill -0 "$s" 2>/dev/null || break; sleep 1; done; kill -KILL "$s" 2>/dev/null; echo "the server that ran was ended"; }
  [ -z "$B" ] || rm -r "${B:?}"
}
trap end EXIT; trap 'echo "stopped by a signal: nothing after this runs, and there is no verdict"; exit 143' TERM INT HUP
serve=; for x in server together prefix leave put-off many; do has $x && serve=1; done
# `leave` needs the later load that takes all pages; the real tokens come from `many`, if it runs
parts=; has server && parts+=short,; has together && parts+=together,; has many && parts+=many,; has prefix && parts+=prefix,; has leave && parts+=leave,; { has put-off || has leave; } && parts+=put-off,

cd "$build" || exit 2; chmod +x "$program"
echo "$(date -u +%FT%TZ) parts: $only; target $target, programs in $set"
{ grep "^built from" DIGESTS || echo "built from: DIGESTS does not say"; for x in "$program" "$set/program-files" "$L55"; do echo "${x##*/} $(sha256sum < "$x" | cut -c1-64)"; done
  echo "script $(cat "$here"/*.py "$here"/llama.sh "$here/../llama_step.py" | sha256sum | cut -c1-64)"; } 2>/dev/null | tee "$out/digests.txt"
clean=(env); drop='LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT XLA_FLAGS TF_XLA_FLAGS LIBTPU_INIT_ARGS'
[ "$tpu" = keep ] || drop+=" $(compgen -e | grep '^TPU_' | tr '\n' ' ')"
for v in $drop; do [ -z "${!v+x}" ] || { clean+=(-u "$v"); echo "not given to the server: $v"; }; done

M=${MODEL_LINKS:-$out/model}
[ -e "$M/coral.pins" ] || { M=$out/model; "$PY" "$here/../serve/model-folder.py" "$model" "$M" && run ./"$program" pin "$target" "$M" > "$out/pin.txt" || echo "the checkpoint was not pinned"; }
command=(./"$program" serve "$target") files=(--kernels "$set" --objects "$set/objects" --programs "$set" --libtpu "$(dirname "$L55")")
start() { # name, model folder
  local S=$out/serve-$1.log; "${clean[@]}" "${command[@]}" "$2" "${U#http://}" "${files[@]}" > "$S" 2>&1 & s=$!
  for _ in $(seq 300); do grep -q "ready, listening" "$out/serve-$1.log" 2>/dev/null && { at "the server ($1) is ready"; return 0; }; kill -0 "$s" 2>/dev/null || break; run sleep 1; done
  tail -5 "$out/serve-$1.log"; echo "the server ($1) did not get ready"; stop "$1"; return 1
}
stop() { # name; its rc goes to stop_rc
  kill -TERM "$s" 2>/dev/null; for _ in $(seq 180); do kill -0 "$s" 2>/dev/null || break; sleep 1; done
  kill -0 "$s" 2>/dev/null && { echo "the server ($1) did not end within 180 s: killed"; kill -KILL "$s"; }
  wait "$s"; stop_rc=$?; s=; held=$(for f in /proc/[0-9]*/fd/*; do readlink "$f"; done 2>/dev/null | grep -c /dev/vfio/); at "the server ($1) ended: rc $stop_rc, chips held by $held open files"
}

if [ -n "$serve" ] && start main "$M"; then
  echo "plan $(grep -oE 'step set of .*SHA-256 [0-9a-f]{64}' "$out/serve-main.log" | grep -oE '[0-9a-f]{64}$' || echo NOT KNOWN)" >> "$out/digests.txt"
  run timeout 900 "$PY" "$here/server.py" main "$U" "$R" "$here/texts.json" "$out" --log "$out/serve-main.log" --only "${parts%,}" > >(tee "$out/main.txt") 2>&1
  curl -s -m 180 "$U/v1/completions" -d '{"prompt":"Once upon a time","max_tokens":4000,"temperature":0,"ignore_eos":true}' > "$out/cut.json" & c=$!
  run sleep 3; ran=; kill -0 $c 2>/dev/null && ran=1; stop main; wait $c
  [ -n "$ran" ] || { echo "no request ran at the stop"; stop_rc=-1; }
  echo "{\"main\": $stop_rc, \"held\": $held}" > "$out/stops.json"
  if { has prefix || has leave || has put-off; } && start alone "$M"; then
    run timeout 600 "$PY" "$here/server.py" alone "$U" "$out" > >(tee "$out/alone.txt") 2>&1; stop alone
  fi
fi
if [ -n "$controls" ] && [ -e "$out/facts-main.json" ]; then   # without the honest server there is nothing to hold a fault against
  has put-off && "$PY" "$here/answers.py" plant "$out"
  if has many; then
    B=$(mktemp -d -p /dev/shm evidence-exchanged-XXXXXX)
    "$PY" "$here/../serve/exchange.py" "$M" "$B/m" $exchange && run ./"$program" pin "$target" "$B/m" > "$out/pin-exchanged.txt" && start exchanged "$B/m" \
      && { run timeout 300 "$PY" "$here/server.py" planted "$U" "$here/texts.json" "$out" > >(tee "$out/planted.txt") 2>&1; stop exchanged; }
  fi
fi
if has refusals; then
  at "the refusals"
  { echo "["; c=
    refuse() { # name, how it is set for the server
      n=$1; shift; "${clean[@]}" "$@" timeout 60 "${command[@]}" "$M" "${U#http://}" "${files[@]}" > "$out/refusal-$n.log" 2>&1; local x=$?
      said=$(grep -m1 -F "$n" "$out/refusal-$n.log" | tr -d '"\\' | cut -c1-160); ok=false; [ $x != 0 ] && [ $x != 124 ] && [ -n "$said" ] && ! grep -qE '\[libtpu\]|ready, listening' "$out/refusal-$n.log" && ok=true
      echo "$c{\"name\": \"$n\", \"rc\": $x, \"refused\": $ok, \"said\": \"$said\"}"; c=,; }
    for v in LD_PRELOAD=/lib/x86_64-linux-gnu/libdl.so.2 LD_LIBRARY_PATH=/nowhere XLA_FLAGS=--xla_made_up=1 LIBTPU_INIT_ARGS=--made_up=1 TPU_VISIBLE_CHIPS=0 PJRT_NPROC=1; do refuse "${v%%=*}" "$v"; done
    [ -z "${TPU_SKIP_MDS_QUERY+x}" ] || refuse TPU_SKIP_MDS_QUERY -u TPU_SKIP_MDS_QUERY
    echo "]"; } > "$out/refusals.json"
fi
if has bytes; then
  # readout MODEL LIBTPU_FOLDER FOLDER: the server's own loader and one step, each array read back from its chip into FOLDER/placed.jsonl (placed.py says the form)
  readout=${READOUT:-$build}; at "the bytes on the chips"
  if [ -x "$readout/readout" ]; then
    find "$readout" -maxdepth 1 -type f -exec sha256sum {} +
    mkdir "$out/readout"; run "${clean[@]}" timeout 900 "$readout/readout" "$M" "$(dirname "$L55")" "$out/readout" > "$out/readout.log" 2>&1; x=$?; echo "rc readout $x"; tail -n 2 "$out/readout.log"
    rope=(); [ ! -e "$M/rope.safetensors" ] || rope=(--rope "$M/rope.safetensors")
    if [ $x = 0 ]; then run "$PY" "$here/placed.py" "$model" "$out/readout" "${rope[@]}" --out "$out/placed.json" > "$out/placed.txt" 2>&1; echo "rc comparison $?"; tail -n 25 "$out/placed.txt"
    else echo "it did not end well: nothing is compared"; fi
  else echo "$readout has no readout: the part did not run"; fi
fi
if [ -n "$(ls "$out"/answers-*.jsonl 2>/dev/null)" ]; then
  at "the judge"; "$PY" "$here/verdict.py" --say-bar
  "$PY" "$here/answers.py" join "$out"
  run timeout 1200 "$PY" "$here/$judge" "$model" "$out/all.jsonl" "$out/all-judged.jsonl" > "$out/judge.log" 2>&1; j=$?; echo "rc $j"; grep -E "^ *[0-9.]+ s |Error" "$out/judge.log"
  [ $j = 0 ] && "$PY" "$here/answers.py" split "$out"
fi
at "all has run"
"$PY" "$here/verdict.py" "$out" --only "$only" $controls | tee "$out/table.txt"; exit "${PIPESTATUS[0]}"
