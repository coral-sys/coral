#!/usr/bin/env bash
# prepare_data.sh LOAD: builds $DATA_DIR/pool/LOAD.jsonl, the sessions that lib/client.py plays, out of public files alone.
# LOAD: the recorded sessions in the form of one model, llama31, gemma3, dsv2_chat, v4 or qwen36; or pictures, for Gemma 3. What is there and right
# is not made again.
#
# load/data.json names each public file, its address at a fixed revision and its SHA-256; load/runs.tsv the agent runs in the
# 2 GB file; load/pool.json which of them stand in which session. A file with another sum is refused, and so is another pool.
# Needs curl and python3 with venv (or PYTHON: one with pyarrow, tokenizers and jinja2); 5 GB in $DATA_DIR.
set -euo pipefail
LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOAD=$(dirname "$LIB")/load
refuse() { echo "REFUSED: $*" >&2; exit 1; }
[ -n "${DATA_DIR:-}" ] || refuse "MISSING: the environment names no DATA_DIR"
export DATA_DIR
model=${1:-}
sums() { python3 -I "$LIB/sums.py" "$1" "$LOAD/data.json" "${@:2}"; }
[ -n "$model" ] && sums get "pool_$model" > /dev/null 2>&1 || refuse "which load? llama31, gemma3, dsv2_chat, v4, qwen36 or pictures"
mkdir -p "$DATA_DIR"
if sums files "pool_$model" 2> /dev/null; then echo "$model: the pinned pool is there"; exit 0; fi

# Every file of a group in load/data.json: fetched where it is missing or another, then held against its sum.
fetch() {
  local path address
  sums files "$1" > /dev/null 2>&1 && return 0
  while IFS=$'\t' read -r path address; do
    path=$DATA_DIR/${path#"{DATA_DIR}/"}
    mkdir -p "$(dirname "$path")"
    echo "$model: fetching $address"
    curl --fail --location --silent --show-error --retry 3 -o "$path.part" "$address" || refuse "$address could not be fetched"
    mv "$path.part" "$path"
  done < <(python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1])); [print(p, d["addresses"][p], sep="\t") for p in d[sys.argv[2]]]' "$LOAD/data.json" "$1")
  sums files "$1" || refuse "a fetched file is not the pinned one"
}

fetch "tokenizer_$model"
if [ -z "${PYTHON:-}" ]; then
  PYTHON=$DATA_DIR/python/bin/python
  if ! "$PYTHON" -c 'import jinja2, pyarrow, tokenizers' 2> /dev/null; then
    python3 -m venv "$DATA_DIR/python"
    "$PYTHON" -m pip install --quiet --disable-pip-version-check $(sums get python_packages) || refuse "the Python packages of load/data.json could not be installed"
  fi
fi
mkdir -p "$DATA_DIR/pool"
cp "$LOAD/pool-text.json" "$DATA_DIR/pool/TEXT.json"  # source and licence, beside the text
if [ "$model" = pictures ]; then
  fetch squad
  "$PYTHON" "$LIB/pictures.py" "$DATA_DIR/fetched/squad-train-v1.1.json" "$DATA_DIR/tokenizers/gemma3/tokenizer.json" "$(sums get pictures_seed)" "$DATA_DIR/pool/pictures.jsonl.part"
  mv "$DATA_DIR/pool/pictures.jsonl.part" "$DATA_DIR/pool/pictures.jsonl"
  sums files pool_pictures || refuse "the pool that was built is not the pinned one"
  echo "pictures: built, the pinned pool"
  exit 0
fi
# runs.py holds every run against its sum in load/runs.tsv; the file is named by that list, so another list makes another file.
runs=$DATA_DIR/runs-$(sha256sum < "$LOAD/runs.tsv" | cut -c1-12).json.gz
if [ ! -e "$runs" ]; then
  fetch trajectories
  "$PYTHON" "$LIB/runs.py" fetch "$DATA_DIR/fetched/trajectories.parquet" "$LOAD" "$runs.part"
  mv "$runs.part" "$runs"
fi

# The chat forms read the models' own templates.
t=$DATA_DIR/tokenizers
export LLAMA=$t/llama31 DSV2=$t/dsv2_chat V4_ENCODING=$t/v4 QWEN_TEMPLATE=$t/qwen36/chat_template.jinja
"$PYTHON" "$LIB/pool.py" cut "$runs" "$LOAD/pool.json" "$model" "$t/$model/tokenizer.json" "$DATA_DIR/pool/$model.jsonl.part"
mv "$DATA_DIR/pool/$model.jsonl.part" "$DATA_DIR/pool/$model.jsonl"
sums files "pool_$model" || refuse "the pool that was built is not the pinned one"
echo "$model: built, the pinned pool"
