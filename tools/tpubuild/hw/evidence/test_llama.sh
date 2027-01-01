#!/usr/bin/env bash
# test_llama.sh: llama.sh from its start to its verdict, with a made-up server in the place of coral and a made-up judge. No chip, no jax; PY0 is a python with numpy.
set -uo pipefail
PY0=${PY0:-python3} here=$(cd "$(dirname "$0")" && pwd) T=$(mktemp -d) bad=0
mkdir -p "$T"/{b/programs/manifests,links,model}; touch "$T"/{links/coral.pins,b/programs/program-files,lib}; echo "built from abc, programs def" > "$T/b/DIGESTS"
"$PY0" - "$T" "$here" <<'P'
import json, sys, numpy as np
r = np.random.default_rng(3)
json.dump([dict(ids=[128000] + r.integers(0, 1000, 9).tolist(), words=r.integers(0, 1000, 64).tolist()) for _ in range(6)], open(sys.argv[1] + "/b/reference-llama31-8b.json", "w"))
P
cat > "$T/b/coral" <<P
#!$(command -v "$PY0")
import os, signal, sys, time
sys.path.insert(0, "$here")
from test_evidence import START, Made
if sys.argv[1] == "pin":
    open(sys.argv[3] + "/coral.pins", "w").write(sys.argv[2]), sys.exit(0)
if os.path.dirname(os.path.realpath(__file__)).endswith("/k"):  # a build of the ranks: another target, its programs in a folder of their own
    want = ["serve", "tpu", sys.argv[3], sys.argv[4], "--kernels", "programs/ranks", "--objects", "programs/ranks/objects", "--programs", "programs/ranks", "--libtpu", sys.argv[12]]
    if sys.argv[1:] != want or open(sys.argv[3] + "/coral.pins").read() != "tpu" or not os.path.isdir("programs/ranks/manifests"):
        sys.exit(f"refused: {sys.argv[1:]}, not {want}")
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
for k in ("LD_LIBRARY_PATH", "XLA_FLAGS", "LIBTPU_INIT_ARGS", "TPU_VISIBLE_CHIPS", "PJRT_NPROC", "LD_PRELOAD"):
    if os.environ.get("REFUSES") and k in os.environ:
        sys.exit(f"refused: {k} is set")
if os.environ.get("REFUSES") and "TPU_SKIP_MDS_QUERY" not in os.environ:
    sys.exit("refused: TPU_SKIP_MDS_QUERY is not set")
print("TPU names given:", [k for k in os.environ if k.startswith("TPU_")])
Made(port=int(sys.argv[4].split(":")[1])); print(START.format(pages=1984) + "ready, listening", flush=True)
time.sleep(float(os.environ.get("MADE_FOR") or 600))
P
cat > "$T/py" <<P
#!/usr/bin/env bash
case "\$1" in *judge.py) exec "$PY0" -c "import sys; sys.path.insert(0, '$here'); import test_evidence as t; t.judge('\$(dirname "\$3")')" ;; esac
exec "$PY0" -W ignore "\$@"
P
chmod +x "$T/py" "$T/b/coral"
[ -e "$here/texts.json" ] || "$PY0" -c 'import json; json.dump([dict(text=f"text {i} " + "a word and one more. " * 12, words=128) for i in range(210)], open("'"$here"'/texts.json", "w"))'
export L55=$T/lib PY=$T/py MODEL_LINKS=$T/links TPU_MADE_UP=1 MANY=1000
ok() { if eval "$2"; then echo "ok    $1"; else echo "WRONG $1"; bad=$((bad + 1)); fi; }
PORT=18531 "$here/llama.sh" --only server,together,prefix,leave,put-off,many --env keep "$T/b" "$T/model" "$T/a" > "$T/a.log" 2>&1 & a=$!
MADE_STEP=0.2 PORT=18532 "$here/llama.sh" --only server,many --env drop "$T/b" "$T/model" "$T/t" > "$T/t.log" 2>&1 & t=$!
"$here/llama.sh" --only server "$T/b" "$T/model" "$T/n" > "$T/n.log" 2>&1; n=$?
"$here/llama.sh" --only bytes --env keep "$T/b" "$T/model" "$T/y" > "$T/y.log" 2>&1; y=$?
ok "the bytes without a readout: NOT RUN, red" "[ $y = 1 ] && grep -q 'weights on the chips   NOT RUN' $T/y.log"
mkdir "$T/z" && printf '#!/bin/bash\necho {} > "$3/placed.jsonl"; exit 1\n' > "$T/z/readout" && chmod +x "$T/z/readout"
READOUT=$T/z "$here/llama.sh" --only bytes --env keep "$T/b" "$T/model" "$T/w" > "$T/w.log" 2>&1; y=$?
ok "a readout that ends with 1: nothing compared, red" "[ $y = 1 ] && grep -q 'rc readout 1' $T/w.log && grep -q 'weights on the chips   NOT RUN' $T/w.log && [ ! -e $T/w/placed.json ]"
mkdir "$T/k" "$T/raw" && cp -r "$T"/b/* "$T/k" && mkdir -p "$T/k/programs/ranks" && mv "$T"/k/programs/{manifests,program-files} "$T/k/programs/ranks" && echo '{}' > "$T/raw/config.json"
"$here/llama.sh" --only server --env keep "$T/k" "$T/raw" "$T/k0" > "$T/k0.log" 2>&1; y=$?
ok "programs in another folder and nobody said so: refused, rc 2" "[ $y = 2 ] && grep -q 'PROGRAMS names their folder' $T/k0.log"
MODEL_LINKS=$T/none TARGET=tpu PROGRAMS=programs/ranks PORT=18536 "$here/llama.sh" --only server --env keep "$T/k" "$T/raw" "$T/k1" > "$T/k1.log" 2>&1; y=$?
ok "another target and folder: pinned and served by just these arguments, right" "[ $y = 0 ] && grep -qE '^the server +right' $T/k1/table.txt"
ok "its digest is told" "grep -q '^coral [0-9a-f]' $T/k1/digests.txt"
ok "a build that does not say what it takes: refused before a server starts" "[ $n = 2 ] && [ ! -e $T/n/serve-main.log ]"
for _ in $(seq 60); do [ "$(grep -c short "$T/t.log")" -ge 1 ] && break; sleep 0.5; done; sleep 2
srv=$(pgrep -f "$T/b/coral serve.*18532|coral serve.*18532"); kill -TERM $t; t0=$SECONDS; wait $t; r=$?
ok "a signal in the middle: rc 143 after $((SECONDS - t0)) s, no verdict, no second server" "[ $r = 143 ] && [ $((SECONDS - t0)) -lt 15 ] && ! grep -q VERDICT $T/t.log && [ ! -e $T/t/serve-alone.log ]"
ok "its server ran and is gone" "[ -n \"$srv\" ] && ! kill -0 $srv 2>/dev/null"
ok "dropped names are named and not given" "grep -q 'not given to the server: TPU_MADE_UP' $T/t.log && grep -q 'given: \[\]' $T/t/serve-main.log"
TPU_SKIP_MDS_QUERY=true REFUSES=1 PORT=18533 "$here/llama.sh" --only refusals --env keep "$T/b" "$T/model" "$T/r" > "$T/r.log" 2>&1; r=$?
ok "the refusals: 7 of 7 of a server that refuses" "[ $r = 0 ] && grep -qE 'refusals +right +7 of 7' $T/r.log"
sed 's/PJRT_NPROC", //; s/, "LD_PRELOAD")/)/' "$T/b/coral" > "$T/x" && sed -i 's/"PJRT_NPROC"/"NOBODY"/' "$T/x" && mkdir "$T/c" && cp -r "$T"/b/* "$T/c" && cp "$T/x" "$T/c/coral"
TPU_SKIP_MDS_QUERY=true MADE_FOR=2 REFUSES=1 PORT=18534 "$here/llama.sh" --only refusals --env keep "$T/c" "$T/model" "$T/q" > "$T/q.log" 2>&1; r=$?
ok "one that takes PJRT_NPROC: red by its name" "[ $r = 1 ] && grep -q 'WRONG.*; PJRT_NPROC: ' $T/q.log"
mkdir "$T/d" && cp -r "$T"/b/* "$T/d" && printf '#!/bin/bash\necho no start; exit 2\n' > "$T/d/coral"
PORT=18535 "$here/llama.sh" --controls --only server,put-off,many --env keep "$T/d" "$T/model" "$T/e" > "$T/e.log" 2>&1; r=$?
ok "a server that does not start: red, no second server, no crash" "[ $r = 1 ] && [ $(ls "$T/e" | grep -c '^serve-') = 1 ] && ! grep -q Traceback $T/e.log && [ \$(grep -c 'NOT RUN' $T/e/table.txt) = 3 ]"
wait $a; r=$?
ok "the whole server's part: PASS, six lines" "[ $r = 0 ] && grep -q '^VERDICT PASS;' $T/a.log && [ \$(grep -c ' right ' $T/a/table.txt) = 6 ]"
ok "kept names are given" "grep -q TPU_MADE_UP $T/a/serve-main.log"
[ $bad = 0 ] || { tail -n 30 "$T/a.log" | cut -c1-300; echo ----; tail -n 12 "$T/t.log" | cut -c1-300; echo ----; tail -n 4 "$T/n.log"; echo ----; tail -n 5 "$T/k1.log" "$T/k0.log" "$T/r.log" "$T/q.log" | cut -c1-400; }
echo "LLAMA.SH $((14 - bad)) of 14"; exit $((bad > 0))
