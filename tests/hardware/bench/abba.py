#!/usr/bin/env python3
"""Cold ABBA parity runs of Coral against vLLM on one GPU, and their verdict (Python 3 standard library only).

    python3 abba.py run --coral CMD --vllm CMD --runs 1:8,32:128 --out DIR [--blocks 4] [--extra NAME=CMD]
                        [--health /health] [--boot-timeout S] [--stop-timeout S] -- BENCH_RUN_ARGS...
    python3 abba.py judge DIR

`run` boots one cold server per arm and concurrency: a fresh process group started from the arm's command, with
`{port}` replaced by a free port. The levels share one workload, so on one server each would find the prompts of the
level before it in the prefix cache. The order is A B B A (Coral, vLLM, vLLM, Coral) `--blocks` times, so every block gives two
pairs and arm order cancels drift. Once a server answers `GET --health` with 200, `bench_openai.py run` runs one
`c:limit` of `--runs` (`-c c --limit limit`; its warm-up shares no prompt with the measured requests) with BENCH_RUN_ARGS (the workload, `--model`, `--saturate`, ...), each
into `DIR/slot<k>-<arm>.c<c>.json`; then the server's process group gets SIGINT, and SIGKILL after `--stop-timeout`.
An arm whose command starts a container must make the container exit with its client (`docker run --rm` in the
foreground). Each `--extra NAME=CMD` arm runs once after the blocks and is reported against vLLM, never judged.
`DIR/plan.json` records the slots; `run` ends by judging DIR.

`judge` reads DIR and decides, per c, on the bar in docs/development.md#the-performance-bar:
- the four metrics: output tok/s (Coral over vLLM), TTFT p50, TPOT p50 and TPOT p90 (vLLM over Coral). Each pair
  gives one ratio per metric, and a metric passes when the median over the pairs is at least 1.00;
- at c=1, each engine's own arms are identical in tokens, request by request (a difference fails the run whatever
  the speed: one request at a time leaves no batch to change a kernel's rounding, so a difference is a race or an
  uninitialized read). At c>1 each engine's self-divergence (how many requests' tokens differ from its first arm) is
  reported, never judged: kernel picks follow the step's token count, so either engine's greedy tokens may change
  with batch composition (Coral claims no bit exactness, docs/guarantee/10-requirements.md), and vLLM's arms diverge as Coral's do;
- no run has an error or a short output.

Beside the verdict it prints, per c and engine, the median output tok/s and the cached over the prompt tokens of its arms, by
the server's own count (README.md, "Prefix hits", says how to start both servers for it). They are reported, never judged.

Exit 0 when every c passes, 1 when any fails, 2 on a usage or setup error. `DIR/verdict.json` holds the ratios.
"""

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "bench_openai.py")
CORAL, VLLM = "coral", "vllm"

# (name, reader, higher is better)
METRICS = [
    ("output_tok_s", lambda s: s["output_tok_s"], True),
    ("ttft_p50", lambda s: s["ttft_ms"]["p50"], False),
    ("tpot_p50", lambda s: s["tpot_ms"]["p50"], False),
    ("tpot_p90", lambda s: s["tpot_ms"]["p90"], False),
]


class SetupError(Exception):
    pass


def order(blocks):
    """The arm of each slot: A B B A per block (Coral first), and the pairs (Coral slot, vLLM slot)."""
    arms, pairs = [], []
    for b in range(blocks):
        k = 4 * b
        arms += [CORAL, VLLM, VLLM, CORAL]
        pairs += [(k, k + 1), (k + 3, k + 2)]
    return arms, pairs


def parse_runs(text):
    runs = []
    for part in text.split(","):
        c, _, limit = part.partition(":")
        if not c.strip().isdigit() or not limit.strip().isdigit():
            raise SetupError("--runs: %r is not c:limit" % part)
        runs.append((int(c), int(limit)))
    return runs


def run_file(out, slot, arm, c):
    return os.path.join(out, "slot%d-%s.c%d.json" % (slot, arm, c))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_healthy(url, proc, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise SetupError("server exited with %s before it was healthy" % proc.returncode)
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise SetupError("server not healthy within %d s (%s)" % (timeout, url))


def stop(proc, timeout):
    """SIGINT to the server's process group, then SIGKILL; wait for it."""
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, timeout), (signal.SIGKILL, 30)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


def boot_and_run(cmd, arm, slot, c, limit, bench_args, out, a):
    """One level on its own server: boot, `bench_openai.py run`, stop."""
    port = free_port()
    log = open(os.path.join(out, "slot%d-%s.c%d.server.log" % (slot, arm, c)), "w")
    proc = subprocess.Popen(cmd.replace("{port}", str(port)), shell=True, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, CORAL_REQUIRE_GPU_LEASE="1"),  # Coral opens no GPU of a shared machine without a lease
                            start_new_session=True)
    try:
        wait_healthy("http://127.0.0.1:%d%s" % (port, a.health), proc, a.boot_timeout)
        f = run_file(out, slot, arm, c)
        argv = [sys.executable, BENCH, "run", "--base-url", "http://127.0.0.1:%d" % port, "--label", arm,
                "-c", str(c), "--limit", str(limit), "--out", f] + bench_args
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0 or not os.path.exists(f):
            raise SetupError("slot %d (%s) c=%d: bench_openai.py run exited %d:\n%s" % (
                slot, arm, c, r.returncode, r.stdout[-2000:]))
        with open(f) as fh:
            cached = json.load(fh)["summary"].get("cached_prompt_tokens")
        print("abba: slot %d %s c=%d done, cached_prompt_tokens=%s" % (
            slot, arm, c, "-" if cached is None else cached), flush=True)
    finally:
        stop(proc, a.stop_timeout)
        log.close()


def summary(path):
    with open(path) as f:
        d = json.load(f)
    return d["summary"], {r["id"]: r.get("token_ids") for r in d["records"]}


def judge(out):
    """The verdict of DIR (`plan.json` plus its run files): `(ok, report)`."""
    with open(os.path.join(out, "plan.json")) as f:
        plan = json.load(f)
    arms, pairs = order(plan["blocks"])
    report = {"blocks": plan["blocks"], "pairs": len(pairs), "c": {}, "extra": {}}
    ok = True
    for c, _ in plan["runs"]:
        runs = {k: summary(run_file(out, k, arms[k], c)) for k in range(len(arms))}
        problems = []
        for k, (s, _) in runs.items():
            if s.get("errors") or s.get("short_outputs"):
                problems.append("slot %d (%s): %s errors, %s short outputs" % (
                    k, arms[k], s.get("errors"), s.get("short_outputs")))
        # Each engine's own arms: identical tokens at c=1 (judged), self-divergence at c>1 (reported).
        divergence = {}
        for engine in (CORAL, VLLM):
            slots = [k for k in range(len(arms)) if arms[k] == engine]
            ref = runs[slots[0]][1]
            differ, first = 0, None
            for k in slots[1:]:
                toks = runs[k][1]
                if set(toks) != set(ref):
                    problems.append("slot %d: %s ran other requests than slot %d" % (k, engine, slots[0]))
                    continue
                diff = sorted(i for i in ref if toks[i] != ref[i])
                differ += len(diff)
                if diff and c == 1:
                    problems.append("slot %d: %s's tokens differ from slot %d's on %d request(s) at c=1, first %s" % (
                        k, engine, slots[0], len(diff), diff[0]))
                if diff and first is None:
                    first = diff[0]
            divergence[engine] = {"differ": differ, "compared": len(ref) * (len(slots) - 1), "first": first}
        metrics = {}
        for name, read, higher in METRICS:
            ratios = []
            for ck, vk in pairs:
                cv, vv = read(runs[ck][0]), read(runs[vk][0])
                if not cv or not vv:
                    problems.append("pair (%d, %d): %s missing" % (ck, vk, name))
                    continue
                ratios.append(cv / vv if higher else vv / cv)
            med = statistics.median(ratios) if ratios else None
            metrics[name] = {"median": med, "min": min(ratios, default=None), "max": max(ratios, default=None),
                             "ratios": ratios, "pass": med is not None and med >= 1.0}
            if not metrics[name]["pass"]:
                problems.append("%s: median %s < 1.00" % (name, "%.3f" % med if med is not None else "-"))
        speed = {}
        for engine in (CORAL, VLLM):
            own = [runs[k][0] for k in range(len(arms)) if arms[k] == engine]
            hits = [s.get("cached_prompt_tokens") for s in own]
            speed[engine] = {"output_tok_s": statistics.median(s["output_tok_s"] or 0 for s in own),
                             "cached_prompt_tokens": None if None in hits else sum(hits),
                             "prompt_tokens": sum(s.get("prompt_tokens") or 0 for s in own)}
        report["c"][str(c)] = {"speed": speed, "metrics": metrics, "self_divergence": divergence, "problems": problems,
                               "pass": not problems}
        ok = ok and not problems
        for name, slot in plan.get("extra", {}).items():
            s, _ = summary(run_file(out, slot, name, c))
            vl = [runs[vk][0] for _, vk in pairs]
            report["extra"].setdefault(name, {})[str(c)] = {
                m: (read(s) / statistics.median(read(v) for v in vl)) if higher
                else (statistics.median(read(v) for v in vl) / read(s)) for m, read, higher in METRICS
                if read(s)}
    report["pass"] = ok
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(report, f, indent=1)
    return ok, report


def cached_str(cached, prompt):
    """`cached/prompt (share)`; `-` when an arm's server did not report the count."""
    if cached is None:
        return "-"
    return "%d/%d%s" % (cached, prompt, " (%.1f %%)" % (100 * cached / prompt) if prompt else "")


def print_report(report):
    print("| c | metric | median | min | max | pass |\n|---|---|---:|---:|---:|---|")
    for c, r in report["c"].items():
        for name, m in r["metrics"].items():
            fmt = lambda v: "%.3f" % v if v is not None else "-"  # noqa: E731
            print("| %s | %s | %s | %s | %s | %s |" % (c, name, fmt(m["median"]), fmt(m["min"]), fmt(m["max"]),
                                                       "yes" if m["pass"] else "no"))
        for engine, v in r["speed"].items():
            print("c=%s: %s output tok/s median %.1f, cached prompt tokens %s (reported only)" % (
                c, engine, v["output_tok_s"], cached_str(v["cached_prompt_tokens"], v["prompt_tokens"])))
        for engine, dv in r.get("self_divergence", {}).items():
            print("c=%s: %s self-divergence %d of %d request comparisons%s" % (
                c, engine, dv["differ"], dv["compared"], "" if c == "1" else " (reported only)"))
        for p in r["problems"]:
            print("c=%s: %s" % (c, p))
    for name, by_c in report["extra"].items():
        for c, ratios in by_c.items():
            print("extra %s c=%s (vs vLLM's median, reported only): %s" % (
                name, c, ", ".join("%s %.3f" % kv for kv in ratios.items())))
    print("abba: %s (%d pairs)" % ("PASS" if report["pass"] else "FAIL", report["pairs"]))


def cmd_run(a, bench_args):
    runs = parse_runs(a.runs)
    os.makedirs(a.out, exist_ok=True)
    arms, _ = order(a.blocks)
    extra = {}
    for spec in a.extra:
        name, _, cmd = spec.partition("=")
        if not name or not cmd or name in (CORAL, VLLM):
            raise SetupError("--extra: %r is not NAME=CMD" % spec)
        extra[name] = cmd
    plan = {"blocks": a.blocks, "runs": runs, "arms": arms, "bench_args": bench_args,
            "extra": {n: len(arms) + i for i, n in enumerate(extra)}}
    with open(os.path.join(a.out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    cmds = {CORAL: a.coral, VLLM: a.vllm}
    for k, arm in enumerate(arms):
        for c, limit in runs:
            boot_and_run(cmds[arm], arm, k, c, limit, bench_args, a.out, a)
    for name, slot in plan["extra"].items():
        for c, limit in runs:
            boot_and_run(extra[name], name, slot, c, limit, bench_args, a.out, a)
    ok, report = judge(a.out)
    print_report(report)
    return 0 if ok else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    bench_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, bench_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--coral", required=True, help="Coral's server command; {port} is replaced")
    r.add_argument("--vllm", required=True, help="vLLM's server command; {port} is replaced")
    r.add_argument("--runs", required=True, help="c:limit,... e.g. 1:8,32:128")
    r.add_argument("--out", required=True)
    r.add_argument("--blocks", type=int, default=4, help="A B B A blocks (two pairs each)")
    r.add_argument("--extra", action="append", default=[], help="NAME=CMD: one more arm, reported against vLLM")
    r.add_argument("--health", default="/health")
    r.add_argument("--boot-timeout", type=float, default=1800.0)
    r.add_argument("--stop-timeout", type=float, default=90.0)
    j = sub.add_parser("judge")
    j.add_argument("out")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            if a.blocks < 1:
                raise SetupError("--blocks must be at least 1")
            return cmd_run(a, bench_args)
        ok, report = judge(a.out)
        print_report(report)
        return 0 if ok else 1
    except (SetupError, OSError, KeyError, ValueError) as e:
        print("abba: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
