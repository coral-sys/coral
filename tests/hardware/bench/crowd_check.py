#!/usr/bin/env python3
"""A request's tokens must not depend on what runs beside it: each prompt alone first, then in a seeded crowd that
stresses batching and memory, then alone again, with token ids compared. One server; Python 3 standard library only;
requests as decode_speed.py sends them (token-id prompts, greedy, exactly n tokens with `ignore_eos`, streamed with
`return_token_ids`).

    crowd_check.py URL MODEL IDS OUT.json [--long-ids=FILE] [--seed=1] [--requests=200] [--max-tokens=32]
                   [--conc=96] [--seats=32] [--cancel-pct=10] [--spread-ms=40] [--stall=30] [--timeout=600]
                   [--edges=1,15,16,17,63,64,65,4000] [--shared-prefix=2048] [--ref=REF.json --token-compare=BIN]
                   [--id-mod=N] [--max-len=L] [--label=..] [--server-args=".."]
                   [--alone-from=OLD_OUT.json] [--too-large=N]
    crowd_check.py --selftest       (stand-in servers on 127.0.0.1; no GPU, no network)

Prompts: every line of IDS (`prompt ids|...`, the 21 short prompts of reference/llama31_hf21_fp32.ids), plus, from
the first line of --long-ids (reference/llama31_long_fp32.ids), its first L ids for each L of --edges (one token, both
sides of the 16-row page and the 64-row record, a long one; they share prefixes with each other), and a pair made of
its first --shared-prefix ids then two different short prompts. --id-mod and --max-len fit a tiny model (ids taken
modulo N; a prompt whose length plus --max-tokens passes L is skipped, and said so).

1. Alone: each prompt by itself, --max-tokens tokens.
2. Crowd: --requests requests from a schedule made by --seed (printed): a prompt, a length from 1 to --max-tokens (a
   short one frees its place early), a start up to --spread-ms after the previous one while others decode, up to
   --conc at once (more than the server's seats and pages), and --cancel-pct of them closed mid-stream after a
   random count (a cancel). Placed among them: the shared pair started together, and later the first of it again
   (a prefix whose request is gone).
3. After: the alone set again, then --seats copies at once: all must finish (the places and pages came back).
The check: every stream ends as it should: a request runs to all its ids and `[DONE]`, a cancelled one to exactly
the count the client closes it at (a `[DONE]` or a close by the server before that fails); OUT.json records each
stream's end. A finished reply equals its prompt's alone run over its length; a cancelled one equals it over what it
received. At a first difference, with --ref, both runs (in token-compare's RUN form, the other prompts' alone runs
beside them) go to `token-compare free REF crowd alone` (pfx's rule): a tie passes, a fail fails. A difference it
cannot judge (both runs left the reference's path first, or the reference lacks the prompt), or any difference
without --ref, is UNJUDGED: the shared prefix (prompt and common output) and both picks go to OUT's .runs/pending.json
(`{"cases": [{"id", "prefix", "picks"}]}`, which pfx's fp32 prefix job reads). With --ref the alone runs are also
judged against the reference (`token-compare free REF alone`), the same way. Every request must finish: no token for
--stall seconds, or more than --timeout seconds in all, fails it.
For a small pool (pages shared, given up and used again): --alone-from takes the alone runs from an earlier run's
OUT.json (another server start), so the server sees every prompt, the shared prefix included, first in the crowd;
--too-large=N sends one request whose prompt is the long
reference's first N ids: it must be refused (an HTTP 4xx, or a stream with no token), never answered or left hanging.
Prints one line per request and a last line `CROWD-CHECK PASS|FAIL|UNJUDGED seed=..`; exit 0 on PASS, 1 on
any failure, 3 when only unjudged cases are left (not judged yet, never a pass). OUT.json holds the settings and every request's record.
"""
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "reference"))
import decode_speed  # noqa: E402
from long_prompts import Rng  # noqa: E402
from text_compare import verdicts, write_pending  # noqa: E402

DEFAULTS = {"--seed": "1", "--requests": "200", "--max-tokens": "32", "--conc": "96", "--seats": "32",
            "--cancel-pct": "10", "--spread-ms": "40", "--stall": "30", "--timeout": "600",
            "--edges": "1,15,16,17,63,64,65,4000", "--shared-prefix": "2048", "--label": "", "--server-args": ""}


def parse(argv):
    pos = [a for a in argv if not a.startswith("--")]
    o = dict(DEFAULTS)
    o.update({a.split("=", 1)[0]: a.split("=", 1)[1] if "=" in a else "" for a in argv if a.startswith("--")})
    unknown = set(o) - set(DEFAULTS) - {"--long-ids", "--ref", "--token-compare", "--id-mod", "--max-len", "--alone-from",
                                        "--too-large"}
    if len(pos) != 4 or unknown:
        raise SystemExit(f"usage: see crowd_check.py's doc (unknown: {sorted(unknown)})")
    return pos, o


def prompts(ids_file, o):
    """{name: ids}, in order, and the names skipped for --max-len."""
    out = {f"p{k:02d}": ids for k, ids in enumerate(decode_speed.read_prompts(ids_file))}
    if "--long-ids" in o:
        long_ids = decode_speed.read_prompts(o["--long-ids"])[0]
        for n in (int(x) for x in o["--edges"].split(",") if x):
            out[f"edge{n}"] = long_ids[:n]
        p = int(o["--shared-prefix"])
        short = list(out.values())
        out["shared-a"], out["shared-b"] = long_ids[:p] + short[1][1:], long_ids[:p] + short[2][1:]
    if "--id-mod" in o:
        out = {k: [x % int(o["--id-mod"]) for x in v] for k, v in out.items()}
    m, skipped = int(o["--max-tokens"]), []
    if "--max-len" in o:
        for k in [k for k, v in out.items() if len(v) + m > int(o["--max-len"])]:
            skipped.append(k)
            del out[k]
    return out, skipped


def schedule(names, o):
    """The crowd's requests: (name, n, cancel_after or None, delay_ms), from --seed."""
    r, m = Rng(int(o["--seed"])), int(o["--max-tokens"])
    plain = [k for k in names if not k.startswith("shared-")]
    items = []
    for _ in range(int(o["--requests"])):
        n = 1 + r.below(m)
        cancel = 1 + r.below(n - 1) if n > 1 and r.below(100) < int(o["--cancel-pct"]) else None
        items.append((r.pick(plain), n, cancel, r.below(int(o["--spread-ms"]) + 1)))
    if "shared-a" in names:
        k = len(items) // 3
        items[k:k] = [("shared-a", m, None, 0), ("shared-b", m, None, 0)]  # one prefix, running together
        items.append(("shared-a", m, None, 0))  # the prefix again, its first request gone
    return items


class Client:
    def __init__(self, url, model, o):
        self.url, self.model = url, model
        self.stall, self.limit = float(o["--stall"]), float(o["--timeout"])

    def run(self, ids, n, cancel=None):
        """(the ids a request returned, how its stream ended: "done", "closed" or "cancelled"), or an error string."""
        t0 = time.perf_counter()
        try:
            _, got, _, end = decode_speed.stream_one(self.url, self.model, ids, n, t0, self.stall, cancel)
        except Exception as e:  # noqa: BLE001 (a failed request is a finding, reported with its line)
            return f"{type(e).__name__}: {e}"
        if time.perf_counter() - t0 > self.limit:
            return f"took {time.perf_counter() - t0:.1f} s, over --timeout"
        return got, end


def crowd(client, pool, items, conc):
    """Runs `items` with up to `conc` at once, each started its delay after the previous start; the results in order."""
    res, sem, threads = [None] * len(items), threading.Semaphore(conc), []

    def work(i, name, n, cancel):
        try:
            res[i] = client.run(pool[name], n, cancel)
        finally:
            sem.release()

    for i, (name, n, cancel, delay) in enumerate(items):
        time.sleep(delay / 1000)
        sem.acquire()
        t = threading.Thread(target=work, args=(i, name, n, cancel), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    return res


def judge(o, outdir, tag, pool, alone, name, got, ref_prompts):
    """token-compare's verdict on a difference: ("tie" | "fail" | "unjudged", why). Both RUN files hold every prompt's
    alone run, the differing prompt's replaced by the crowd's reply (and its alone run cut to the same length). No
    --ref, or a prompt the reference lacks, is unjudged."""
    if "--ref" not in o:
        return "unjudged", "no --ref"
    if pool[name] not in ref_prompts:
        return "unjudged", "the reference lacks this prompt"
    runs = []
    for side in ("crowd", "alone"):
        cases = [{"prompt": pool[k], "tokens": (got if side == "crowd" else alone[k][:len(got)]) if k == name
                  else alone[k]} for k in alone if isinstance(alone[k], list)]
        runs.append(os.path.join(outdir, f"{tag}.{side}.run.json"))
        with open(runs[-1], "w") as f:
            json.dump({"cases": cases}, f)
    p = subprocess.run([o["--token-compare"], "free", o["--ref"], runs[0], runs[1]], capture_output=True, text=True)
    return verdicts(p.stdout, p.returncode, ref_prompts).get(tuple(pool[name]), ("tie", "matched"))


def main(argv):
    (url, model, ids_file, out), o = parse(argv)
    pool, skipped = prompts(ids_file, o)
    outdir = os.path.splitext(out)[0] + ".runs"
    os.makedirs(outdir, exist_ok=True)
    client, m, t_start = Client(url, model, o), int(o["--max-tokens"]), time.perf_counter()
    print(f"CROWD seed={o['--seed']} prompts={len(pool)} skipped={','.join(skipped) or '-'} requests={o['--requests']} "
          f"conc={o['--conc']} max_tokens={m}")
    fails, records, tokens, pending = [], [], 0, []
    refs = json.load(open(o["--ref"]))["cases"] if "--ref" in o else []
    ref_prompts = [c["prompt"] for c in refs]

    def fail(line):
        fails.append(line)
        print(line)

    # 1. alone (or taken from an earlier run's OUT.json, so that this server has seen no prompt before the crowd)
    alone = {}
    if "--alone-from" in o:
        old = json.load(open(o["--alone-from"]))
        if old["settings"]["prompts"] != {k: len(v) for k, v in pool.items()} or old["settings"]["request"]["max_tokens"] != m:
            print(f"CROWD-CHECK bad input: {o['--alone-from']} holds other prompts or another --max-tokens")
            return 2
        print(f"ALONE taken from {o['--alone-from']} (another server start): this server sees each prompt first in the crowd")
    for name, ids in pool.items():
        if "--alone-from" in o:
            alone[name] = old["alone"][name]
            continue
        got = client.run(ids, m)
        if not isinstance(got, str):
            got, end = got
            if len(got) != m or end != "done":
                got = f"{len(got)} ids, then the stream {end}; {m} ids and [DONE] were due"
        alone[name] = got
        if isinstance(got, str):
            fail(f"ALONE {name} FAIL: {got}")
        else:
            tokens += m
            print(f"ALONE {name} prompt {len(ids)} ids, {m} ids")
    if "--ref" in o and not fails:
        runs = os.path.join(outdir, "alone.run.json")
        with open(runs, "w") as f:
            json.dump({"cases": [{"prompt": pool[k], "tokens": v} for k, v in alone.items()]}, f)
        p = subprocess.run([o["--token-compare"], "free", o["--ref"], runs], capture_output=True, text=True)
        print(f"ALONE vs reference rc={p.returncode}: {p.stdout.strip().splitlines()[0] if p.stdout.strip() else ''}")
        judged = verdicts(p.stdout, p.returncode, ref_prompts)
        for c in refs:
            name = next((k for k, v in pool.items() if v == c["prompt"]), None)
            v, why = judged.get(tuple(c["prompt"]), ("match", ""))
            if name is None or v in ("match", "tie"):
                continue
            k = next((j for j, (x, y) in enumerate(zip(alone[name], c["tokens"])) if x != y), None)
            if v == "fail":
                fail(f"ALONE {name} FAIL against the reference: {why}")
            elif k is not None:
                pending.append({"id": f"alone {name}", "prefix": pool[name] + alone[name][:k],
                                "picks": [c["tokens"][k], alone[name][k]]})
                print(f"ALONE {name} UNJUDGED against the reference at {k}: {why}")
    if fails:
        print(f"CROWD-CHECK FAIL seed={o['--seed']}: the alone runs failed; no crowd sent")
        return 1

    def check(phase, i, name, n, cancel, got):
        nonlocal tokens
        got, end = (got, None) if isinstance(got, str) else got
        rec = {"phase": phase, "i": i, "prompt": name, "n": n, "cancel_after": cancel, "end": end,
               "ids": got if isinstance(got, list) else None, "error": got if isinstance(got, str) else None}
        records.append(rec)
        head = f"{phase} {i} {name} n={n}" + (f" cancel@{cancel}" if cancel else "")
        if isinstance(got, str):
            return fail(f"{head} FAIL: {got}")
        tokens += len(got)
        want = alone[name][: len(got)]
        if cancel is not None and (end != "cancelled" or len(got) != cancel):
            return fail(f"{head} FAIL: {len(got)} ids, then the stream {end}; the client was to cancel at {cancel}")
        if cancel is None and (len(got) != n or end != "done"):
            return fail(f"{head} FAIL: {len(got)} ids, then the stream {end}; {n} ids and [DONE] were due")
        if got == want:
            print(f"{head} {'CANCELLED' if cancel else 'MATCH'} ({len(got)} ids)")
            return None
        k = next(j for j, (x, y) in enumerate(zip(got, want)) if x != y)
        v, why = judge(o, outdir, f"{phase.lower()}-{i}", pool, alone, name, got, ref_prompts)
        line = f"{head} DIFF at {k}: alone {want[k]}, here {got[k]} -> {v.upper()} ({why})"
        rec["verdict"] = v
        if v == "unjudged":
            pending.append({"id": f"{phase.lower()} {i} {name}", "prefix": pool[name] + want[:k],
                            "picks": [want[k], got[k]]})
        return fail(line) if v == "fail" else print(line)

    # 2. crowd
    items = schedule(list(pool), o)
    for i, ((name, n, cancel, _), got) in enumerate(zip(items, crowd(client, pool, items, int(o["--conc"])))):
        check("CROWD", i, name, n, cancel, got)
    # 3. after: alone again, then a full burst of request slots
    for i, name in enumerate(pool):
        check("AFTER", i, name, m, None, client.run(pool[name], m))
    names, seats = list(pool), int(o["--seats"])
    burst = [(names[i % len(names)], m, None, 0) for i in range(seats)]
    for i, ((name, n, _, _), got) in enumerate(zip(burst, crowd(client, pool, burst, seats))):
        check("BURST", i, name, n, None, got)

    # 4. one request too large for the pool: refused (an HTTP error, or a stream with no token), never a hang
    if "--too-large" in o:
        big = decode_speed.read_prompts(o["--long-ids"])[0][: int(o["--too-large"])]
        if "--id-mod" in o:
            big = [x % int(o["--id-mod"]) for x in big]
        got = client.run(big, m)
        outcome = got if isinstance(got, str) else f"{len(got[0])} ids, then the stream {got[1]}"
        refused = outcome.startswith("RuntimeError: HTTP 4") or outcome.startswith("0 ids, then the stream")
        line = f"TOO-LARGE prompt of {len(big)} ids: {outcome}"
        print(f"{line} -> refused cleanly") if refused else fail(f"{line} -> FAIL (expected a refusal, not tokens or a hang)")
    settings = {"url": url, "model": model, "ids_file": os.path.basename(ids_file),
                "ids_sha256": decode_speed.sha256(ids_file), "options": o, "prompts": {k: len(v) for k, v in pool.items()},
                "skipped": skipped, "request": decode_speed.request_body(model, "<prompt ids>", m),
                "client": "crowd_check.py", "client_sha256": decode_speed.sha256(os.path.abspath(__file__)),
                "python": platform.python_version(), "started_utc": datetime.now(timezone.utc).isoformat()}
    with open(out, "w") as f:
        json.dump({"settings": settings, "alone": alone, "records": records}, f)
    count = lambda p: sum(1 for r in records if p(r))  # noqa: E731
    n_pending = write_pending(os.path.join(outdir, "pending.json"), pending)
    verdict = "FAIL" if fails else "UNJUDGED" if n_pending else "PASS"
    print(f"CROWD-CHECK {verdict} seed={o['--seed']}: requests={len(records)} "
          f"cancelled={count(lambda r: r['cancel_after'] and r['ids'] is not None)} "
          f"diffs={count(lambda r: 'verdict' in r)} ties={count(lambda r: r.get('verdict') == 'tie')} "
          f"unjudged={n_pending} failures={len(fails)} decode_tokens={tokens} "
          f"wall={time.perf_counter() - t_start:.1f}s (records in {out}, unjudged in {outdir}/pending.json)")
    return {"PASS": 0, "FAIL": 1, "UNJUDGED": 3}[verdict]


def selftest():
    """Stand-in servers with `seats` places (others wait for one): token k of a prompt is (sum(prompt) + 7k) % 1000.
    Planted: a prompt starting with 900 whose token 3 is 999 when another request is running beside it (a batch-size
    dependence); a prompt starting with 800 gets one token short when it asks for fewer than 8 (a crowd-only short
    reply), one starting with 700 an immediate [DONE] (an empty answer, which a cancelled request must not pass); `leak`: a cancelled request never gives its place back (so a later burst stalls)."""
    import http.server
    import tempfile

    def server(seats, leak=False):
        free = threading.Semaphore(seats)

        class H(http.server.BaseHTTPRequestHandler):
            active = [0]

            def log_message(self, *a):
                pass

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                p, n = q["prompt"], q["max_tokens"]
                n -= 1 if p[0] == 800 and n < 8 else 0
                n = 0 if p[0] == 700 and n < 8 else n  # 700: [DONE] at once in the crowd (an empty answer)
                free.acquire()
                H.active[0] += 1
                give_back = True
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for k in range(n):
                        time.sleep(0.002)
                        t = (sum(p) + 7 * k) % 1000
                        if p[0] == 900 and k == 3 and H.active[0] > 1:
                            t = 999
                        ch = {"index": 0, "text": "x", "token_ids": [t], "finish_reason": None}
                        self.wfile.write(b"data: " + json.dumps({"choices": [ch]}).encode() + b"\n\n")
                        self.wfile.flush()
                    if not (p[0] == 600 and n < 8):  # 600: all ids, then a close without [DONE], in the crowd
                        self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    give_back = not leak
                finally:
                    H.active[0] -= 1
                    if give_back:
                        free.release()

        class S(http.server.ThreadingHTTPServer):
            daemon_threads = True

        s = S(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s, f"http://127.0.0.1:{s.server_address[1]}"

    def quiet(argv):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(argv)
        return rc, buf.getvalue()

    with tempfile.TemporaryDirectory() as d:
        ids, long_ids = os.path.join(d, "p.ids"), os.path.join(d, "long.ids")
        with open(ids, "w") as f:
            f.write("1,2,3|\n4,5|\n6,7,8,9|\n")
        with open(long_ids, "w") as f:
            f.write(",".join(str(10 + k) for k in range(80)) + "|\n")
        base = ["m", ids, os.path.join(d, "o.json"), f"--long-ids={long_ids}", "--edges=1,15,16,17,40",
                "--shared-prefix=20", "--requests=40", "--max-tokens=8", "--conc=6", "--seats=2", "--cancel-pct=25",
                "--spread-ms=3", "--stall=5", "--seed=7", "--max-len=40"]
        s, url = server(2)
        rc, out = quiet([url] + base)
        assert rc == 0 and "CROWD-CHECK PASS seed=7" in out and "skipped=edge40" in out, out
        assert out.count(" CANCELLED ") >= 3 and "CROWD 13 shared-a" in out and "CROWD 14 shared-b" in out, out
        assert out.count("BURST ") == 2 and " MATCH " in out, out
        rec = json.load(open(os.path.join(d, "o.json")))
        assert rec["settings"]["prompts"]["edge17"] == 17 and rec["alone"]["p00"] == [6 + 7 * k for k in range(8)]
        assert int(out.split("decode_tokens=")[1].split()[0]) > 200, out
        # The same seed gives the same schedule.
        rc2, out2 = quiet([url] + base)
        strip = lambda t: [ln.split(" (")[0] for ln in t.splitlines() if ln.startswith("CROWD ")]  # noqa: E731
        assert strip(out) == strip(out2), "the schedule is not the seed's alone"
        # Planted: a batch-size dependence fails without --ref and passes as a tie when token-compare says so.
        with open(ids, "w") as f:
            f.write("900,1|\n4,5|\n")
        argv = [url, "m", ids, os.path.join(d, "o.json"), "--requests=30", "--max-tokens=8", "--conc=4", "--seats=2",
                "--cancel-pct=0", "--spread-ms=1", "--stall=5"]
        rc, out = quiet(argv)
        assert rc == 3 and "DIFF at 3: alone 922, here 999 -> UNJUDGED (no --ref)" in out, out
        assert "CROWD-CHECK UNJUDGED" in out, out
        pend = json.load(open(os.path.join(d, "o.runs", "pending.json")))["cases"]
        assert pend and pend[0]["prefix"] == [900, 1, 901, 908, 915] and pend[0]["picks"] == [922, 999], pend[:1]
        # With a reference, token-compare's report decides, case by case: a stand-in judge printing its form, the
        # verdict for prompt 0 ([900, 1]) taken from the reference file (`_alone` for the alone call, `_say` else).
        judge_py = os.path.join(d, "judge.py")
        with open(judge_py, "w") as f:
            f.write("import json, sys\nref = json.load(open(sys.argv[2]))\n"
                    "say = ref['_alone'] if len(sys.argv) == 4 else ref['_say']\n"
                    "line = {'match': '', 'tie': '  tie prompt 0 position 3 gap 0.100',\n"
                    "        'fail': '  prompt 0: Fail { pos: 3, why: \"a pick is 0.700 below\" }',\n"
                    "        'unjudged': '  prompt 0: Unjudged { pos: 3, why: \"the prefix left the path\" }'}[say]\n"
                    "print('COMPARE stand-in', 'PASS' if say in ('match', 'tie') else 'FAIL', 'match=1')\n"
                    "print(line)\nsys.exit(0 if say in ('match', 'tie') else 1)\n")
        with open(judge_py + ".sh", "w") as f:
            f.write(f"#!/bin/sh\nexec {sys.executable} -I {judge_py} \"$@\"\n")
        os.chmod(judge_py + ".sh", 0o755)
        tc = f"--token-compare={judge_py}.sh"
        alone = {(900, 1): [(901 + 7 * k) % 1000 for k in range(8)], (4, 5): [(9 + 7 * k) % 1000 for k in range(8)]}

        def ref(say, alone_says="match", lacks=False):
            path = os.path.join(d, f"ref-{say}-{alone_says}-{lacks}.json")
            cases = [{"prompt": list(p), "tokens": t[:2] + [0] + t[3:] if alone_says == "unjudged" and p[0] == 900
                      else t, "top": []} for p, t in alone.items() if not (lacks and p[0] == 900)]
            json.dump({"_say": say, "_alone": alone_says, "cases": cases}, open(path, "w"))
            return f"--ref={path}"
        rc, out = quiet(argv + [ref("tie"), tc])
        assert rc == 0 and "-> TIE (tie prompt 0" in out and "CROWD-CHECK PASS" in out, out
        rc, out = quiet(argv + [ref("fail"), tc])
        assert rc == 1 and "-> FAIL (prompt 0: Fail" in out, out
        rc, out = quiet(argv + [ref("unjudged"), tc])
        assert rc == 3 and "-> UNJUDGED (prompt 0: Unjudged" in out and "CROWD-CHECK UNJUDGED" in out, out
        rc, out = quiet(argv + [ref("tie", lacks=True), tc])
        assert rc == 3 and "-> UNJUDGED (the reference lacks this prompt)" in out, out
        rc, out = quiet(argv + [ref("tie", alone_says="fail"), tc])
        assert rc == 1 and "ALONE p00 FAIL against the reference" in out and "CROWD 0" not in out, out
        rc, out = quiet(argv + [ref("tie", alone_says="unjudged"), tc])
        assert rc == 3 and "ALONE p00 UNJUDGED against the reference at 2" in out, out
        pend = json.load(open(os.path.join(d, "o.runs", "pending.json")))["cases"]
        assert pend[0] == {"id": "alone p00", "prefix": [900, 1, 901, 908], "picks": [0, 915]}, pend[:1]
        with open(ids, "w") as f:
            f.write("800,1|\n")
        rc, out = quiet(argv[:1] + ["m", ids, os.path.join(d, "o.json"), "--requests=6", "--max-tokens=8",
                                    "--cancel-pct=0", "--stall=5", "--seed=2"])
        assert rc == 1 and "ids, then the stream done; " in out.split("ALONE p00")[1], out
        with open(ids, "w") as f:
            f.write("700,1|\n")
        rc, out = quiet(argv[:1] + ["m", ids, os.path.join(d, "o.json"), "--requests=8", "--max-tokens=8",
                                    "--cancel-pct=100", "--stall=5", "--seed=2"])
        assert rc == 1 and "FAIL: 0 ids, then the stream done; the client was to cancel at" in out, out
        with open(ids, "w") as f:
            f.write("600,1|\n")
        rc, out = quiet(argv[:1] + ["m", ids, os.path.join(d, "o.json"), "--requests=8", "--max-tokens=8",
                                    "--cancel-pct=0", "--stall=5", "--seed=2"])
        assert rc == 1 and "ids, then the stream closed; " in out, out
        s.shutdown()
        # Planted: places that a cancel never gives back stall the burst, and that fails.
        with open(ids, "w") as f:
            f.write("1,2,3|\n4,5|\n")
        s, url = server(2, leak=True)
        rc, out = quiet([url, "m", ids, os.path.join(d, "o.json"), "--requests=12", "--max-tokens=8", "--conc=2",
                         "--seats=2", "--cancel-pct=50", "--spread-ms=1", "--stall=1", "--seed=3"])
        assert rc == 1 and "BURST 1 " in out and "timed out" in out.split("BURST 0 ")[1], out
        s.shutdown()
    print("SELFTEST PASS")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        sys.exit(main(sys.argv[1:]))
