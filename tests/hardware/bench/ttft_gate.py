#!/usr/bin/env python3
"""TTFT gate: a candidate coral-serve must not make time to first token worse than a recorded baseline.

A change to the server must not slow multi-turn and shared-prefix prompts. This tool
compares two result directories of `bench_openai.py run` files, a baseline (recorded on main before the change) and a
candidate (the change's own head), and exits non-zero when the candidate is worse.

A result directory holds one run file per (model, workload, concurrency, server), written by `bench_openai.py run`
with `--label coral` or `--label vllm`, in any layout below the directory (it is searched recursively for `*.json`
run files). A cell is (model, workload, concurrency); the workload is the run's `scenario`, or its workload digest
when it has none.

For every coral cell of the baseline, the candidate fails when:
- it has no coral run for that cell, or its run has errors;
- its coral TTFT p50 or p99 is more than `--tol` (default 5 percent) above the baseline's;
- its coral/vLLM TTFT ratio (p50 or p99) is more than `--tol` above the baseline's ratio. vLLM's run is the
  candidate directory's for that cell when it has one, else the baseline's (vLLM does not change between them);
- its prefix reuse is gone or lower: the baseline served some requests from the prefix cache (`prefix_hit_requests`
  > 0) and the candidate's hit share (hit requests over good requests) is below the baseline's by more than `--tol`
  of it. A candidate with reuse off fails this check whatever its timings.

Usage:
  ttft_gate.py BASELINE_DIR CANDIDATE_DIR [--tol 0.05] [--json OUT]
Prints one line per cell and per failed check, then `ttft_gate: PASS` (exit 0) or `ttft_gate: FAIL n check(s)`
(exit 1). A malformed or empty input exits 2. Python 3 standard library only; no GPU.
"""

import argparse
import json
import os
import sys


def load_runs(root):
    """Every `bench_openai.py run` file below `root`, keyed by (model, workload, concurrency, label)."""
    runs = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            if not name.endswith(".json"):
                continue
            path = os.path.join(dirpath, name)
            try:
                with open(path) as f:
                    d = json.load(f)
            except (OSError, ValueError) as e:
                raise SystemExit("ttft_gate: %s: not JSON (%s)" % (path, e)) from None
            if not isinstance(d, dict) or "summary" not in d or "label" not in d or "concurrency" not in d:
                continue  # not a run file (a workload, a parity map, notes)
            workload = d.get("scenario") or ("digest:" + str(d.get("workload_digest") or "")[:16])
            key = (d.get("model") or "?", workload, int(d["concurrency"]), d["label"])
            if key in runs:
                raise SystemExit("ttft_gate: %s: a second run for %s (first: %s)" % (path, key, runs[key][0]))
            runs[key] = (path, d)
    return runs


def ttft(d, p):
    v = ((d["summary"].get("ttft_ms") or {}).get("p%d" % p))
    return float(v) if v is not None else None


def hit_share(d):
    s = d["summary"]
    hits, ok = s.get("prefix_hit_requests"), s.get("ok") or 0
    return (hits / ok) if (hits is not None and ok) else None


def gate(base, cand, tol):
    """The checks of every baseline coral cell: (cell lines, failure lines)."""
    lines, fails = [], []
    cells = sorted(k[:3] for k in base if k[3] == "coral")
    if not cells:
        raise SystemExit("ttft_gate: the baseline has no coral run")
    for cell in cells:
        name = "%s %s c=%d" % cell
        b = base[cell + ("coral",)][1]
        if cell + ("coral",) not in cand:
            fails.append("%s: the candidate has no coral run" % name)
            continue
        c = cand[cell + ("coral",)][1]
        if c["summary"].get("errors"):
            fails.append("%s: the candidate's coral run has %d error(s)" % (name, c["summary"]["errors"]))
        vb = (cand.get(cell + ("vllm",)) or base.get(cell + ("vllm",)) or (None, None))[1]
        vbase = (base.get(cell + ("vllm",)) or (None, None))[1]
        parts = []
        for p in (50, 99):
            tb, tc = ttft(b, p), ttft(c, p)
            if tb is None or tc is None:
                fails.append("%s: TTFT p%d missing (baseline %s, candidate %s)" % (name, p, tb, tc))
                continue
            parts.append("p%d %.0f -> %.0f ms" % (p, tb, tc))
            if tc > tb * (1 + tol):
                fails.append("%s: coral TTFT p%d %.1f ms is %.1f%% above the baseline's %.1f ms (limit %.0f%%)"
                             % (name, p, tc, 100 * (tc / tb - 1), tb, 100 * tol))
            if vbase is not None and vb is not None:
                vpb, vpc = ttft(vbase, p), ttft(vb, p)
                if vpb and vpc:
                    rb, rc = tb / vpb, tc / vpc
                    parts.append("ratio %.3f -> %.3f" % (rb, rc))
                    if rc > rb * (1 + tol):
                        fails.append("%s: coral/vLLM TTFT p%d ratio %.3f is %.1f%% above the baseline's %.3f "
                                     "(limit %.0f%%)" % (name, p, rc, 100 * (rc / rb - 1), rb, 100 * tol))
        hb, hc = hit_share(b), hit_share(c)
        parts.append("prefix hits %s -> %s" % ("-" if hb is None else "%.0f%%" % (100 * hb),
                                               "-" if hc is None else "%.0f%%" % (100 * hc)))
        if hb:
            if not hc:
                fails.append("%s: prefix reuse is off in the candidate (baseline served %.0f%% of requests from "
                             "the prefix cache, candidate none)" % (name, 100 * hb))
            elif hc < hb * (1 - tol):
                fails.append("%s: prefix hit share %.0f%% is below the baseline's %.0f%%" % (name, 100 * hc, 100 * hb))
        lines.append("%s: %s" % (name, ", ".join(parts)))
    return lines, fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--tol", type=float, default=0.05, help="allowed relative regression (default 0.05)")
    ap.add_argument("--json", help="write the verdict, cells and failures here")
    a = ap.parse_args(argv)
    for d in (a.baseline, a.candidate):
        if not os.path.isdir(d):
            print("ttft_gate: %s: not a directory" % d, file=sys.stderr)
            return 2
    try:
        base, cand = load_runs(a.baseline), load_runs(a.candidate)
        lines, fails = gate(base, cand, a.tol)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    for f in fails:
        print("FAIL " + f)
    verdict = "PASS" if not fails else "FAIL %d check(s)" % len(fails)
    print("ttft_gate: " + verdict)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"verdict": "pass" if not fails else "fail", "tol": a.tol, "cells": lines, "failures": fails},
                      f, indent=1)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
