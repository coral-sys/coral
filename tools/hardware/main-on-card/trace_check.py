#!/usr/bin/env python3
"""trace_check.py OUT CLIENT TRACE_DIR TOKENIZER SETTLE_S: runs the trace's client against the server at LIVE_AT, 32 users and 303 requests, and
writes OUT.rounds.jsonl. Each request names its answer's length. Exit 21 unless each one came whole.

The model's name is asked of the server: a client that names another one gets only 404s and still ends with 0."""
import json
import os
import subprocess
import sys
import time
import urllib.request

REQUESTS = 303
LONGEST_S = 420


def faults(rows):
    """What is wrong with the client's log of one pass, in words; None when nothing is."""
    bad = [r for r in rows if r["outcome"]["status"] != "SUCCESS"
           or r["outcome"]["output_len_actual"] != r["source"]["data"]["output_len_target"]]
    if len(rows) != REQUESTS or bad:
        return f"{len(rows)} requests of {REQUESTS}, {len(bad)} failed or of another length"
    return None


def run(out, client, traces, tokenizer, settle):
    """What is wrong with the pass, in words; None when nothing is."""
    at = f"http://{os.environ['LIVE_AT']}/v1"
    with urllib.request.urlopen(f"{at}/models", timeout=10) as a:
        model = json.load(a)["data"][0]["id"]
    time.sleep(float(settle))   # the server's start is over, not only answered
    options = {"--base-url": at, "--model": model, "--temperature": "0", "--tokenizer": tokenizer, "--timeline": "false",
               "--summary-path": f"{out}.summary.json", "--log-path": f"{out}.rounds.jsonl", "--trace": f"{traces}/trace.csv",
               "--input-file-format": "text-generation-session-execution-v2", "--text-file": f"{traces}/corpus_s1.txt",
               "--token-pool-limit": "1000000", "--arrival-mode": "saturated", "--max-model-len": "131072", "--max-concurrency": "32"}
    with open(f"{out}.client.txt", "w") as log:
        try:
            code = subprocess.run([client, *(x for o in options.items() for x in o)], stdout=log, stderr=log, timeout=LONGEST_S).returncode
        except subprocess.TimeoutExpired:
            return f"the client did not end in {LONGEST_S} s"
    if code:
        return f"the client ended with {code}"
    with open(f"{out}.rounds.jsonl") as f:
        return faults([json.loads(line) for line in f])


if __name__ == "__main__":
    why = run(*sys.argv[1:6])
    print(f"TRACE {why or 'whole'}")
    sys.exit(21 if why else 0)
