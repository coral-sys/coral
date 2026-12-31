#!/usr/bin/env bash
# Run one scenario config at each of its concurrencies against one server, then print the comparison table over
# every run in the output directory (so a Coral pass and a vLLM pass into the same directory make one table).
# The workload is generated once per output directory and reused, so every server gets the same requests.
#
#   run_scenario.sh SCENARIO CONFIG LABEL BASE_URL [OUTDIR]
#   e.g. run_scenario.sh s6-tracelab-coding-agent qwen36-fp8-h100-k0 vllm  http://127.0.0.1:8001 out/s6
#        run_scenario.sh s6-tracelab-coding-agent qwen36-fp8-h100-k0 coral http://127.0.0.1:8000 out/s6
#
# Environment (all optional):
#   TRACE         trace used instead of the synthetic workload: our JSONL, request-factory CSV / plan.json, or
#                 TraceLab round JSONL
#   RF_CMD        command whose stdout is such a trace (e.g. a request-factory export); run once, saved in OUTDIR
#   TRACELAB_ARRIVALS=1  use TraceLab sessions' recorded start times as arrivals
#   PROMPT_MODE   auto | text | token_ids (default: the scenario's prompt_mode, else auto)
#   TOKENIZE_URL  vLLM server whose /tokenize turns text prompts into token ids (PROMPT_MODE=token_ids)
#   MAX_CONTEXT   end each session before its first turn with prompt + max_tokens above this many tokens
#   ARRIVAL_RATE  Poisson session arrivals per second (open loop; c caps active sessions)
#   TIME_SCALE    multiply arrival times and think/tool waits (e.g. 0.1 replays a trace 10x faster)
#   SATURATE=1    ignore arrival times: closed loop at c
#   MODEL         served model name (default: the config's model)
#   REF           reference run file for exact token parity; default: the first label's run at the same c, if any
#   EXTRA_JSON    JSON object merged into every request body (e.g. scenario 5's structured_outputs constraint)
#   LIMIT         first N requests only (smoke runs)
#   CS            concurrencies to run instead of the config's, e.g. "8". Every level sends the same requests, so on one
#                 server with a prefix cache the later levels hit it: for a comparison, restart the server per level and
#                 pass one level here (the table's cached column shows the reuse)
#   STRICT=1      exit 1 on any error or parity mismatch
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,30p' "$0"; exit 2; }
scen=$1 cfg=$2 label=$3 url=$4 out=${5:-out/$1}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
py=(python3 "$here/bench_openai.py")
python3 "$here/bench_openai.py" preflight >/dev/null || exit 2  # siblings staged, before any server boots
mkdir -p "$out"

read -r model concs < <(python3 - "$here/scenarios.json" "$scen" "$cfg" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s = next(x for x in d["scenarios"] if x["id"] == sys.argv[2])
c = next(x for x in s["configs"] if x["name"] == sys.argv[3])
print(c["model"], ",".join(map(str, c["concurrency"])))
PY
)
model=${MODEL:-$model} concs=${CS:-$concs}

src=(--scenario "$scen")
if [ -n "${RF_CMD:-}" ] && [ -z "${TRACE:-}" ]; then
  TRACE="$out/trace.jsonl"
  [ -s "$TRACE" ] || bash -c "$RF_CMD" > "$TRACE"
fi
[ -n "${TRACE:-}" ] && src=(--trace "$TRACE")
gen=()
[ -n "${PROMPT_MODE:-}" ] && gen+=(--prompt-mode "$PROMPT_MODE")
[ -n "${TOKENIZE_URL:-}" ] && gen+=(--tokenize-url "$TOKENIZE_URL")
[ -n "${MAX_CONTEXT:-}" ] && gen+=(--max-context-tokens "$MAX_CONTEXT")
[ -n "${LIMIT:-}" ] && gen+=(--limit "$LIMIT")
[ "${TRACELAB_ARRIVALS:-0}" = 1 ] && gen+=(--tracelab-arrivals)
workload="$out/workload${LIMIT:+-limit$LIMIT}.jsonl"
if [ ! -s "$workload" ]; then
  "${py[@]}" gen "${src[@]}" ${gen[@]+"${gen[@]}"} --model "$model" --out "$workload.tmp"
  mv "$workload.tmp" "$workload"
fi

opt=()
[ -n "${ARRIVAL_RATE:-}" ] && opt+=(--arrival-rate "$ARRIVAL_RATE")
[ -n "${TIME_SCALE:-}" ] && opt+=(--time-scale "$TIME_SCALE")
[ "${SATURATE:-0}" = 1 ] && opt+=(--saturate)
[ -n "${EXTRA_JSON:-}" ] && opt+=(--extra-json "$EXTRA_JSON")
[ "${STRICT:-0}" = 1 ] && opt+=(--strict)

rc=0
for c in ${concs//,/ }; do
  f="$out/$cfg-$label-c$c.json"
  ref=${REF:-}
  if [ -z "$ref" ]; then  # the first other label's run at this c is the reference
    for g in "$out/$cfg"-*-c"$c".json; do
      [ -e "$g" ] && [ "$g" != "$f" ] && { ref=$g; break; }
    done
  fi
  echo "== $scen / $cfg / $label / c=$c${ref:+ (parity vs $(basename "$ref"))}"
  "${py[@]}" run --scenario "$scen" --trace "$workload" ${opt[@]+"${opt[@]}"} --base-url "$url" --label "$label" --model "$model" \
    -c "$c" ${ref:+--ref "$ref"} --out "$f" || rc=1
done
"${py[@]}" compare "$out/$cfg"-*-c*.json --md "$out/$cfg.md" --json "$out/$cfg.table.json"
exit $rc
