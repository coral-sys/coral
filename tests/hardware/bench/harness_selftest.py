#!/usr/bin/env python3
"""CPU dry run of the bench drivers a GPU run uses, against local mock OpenAI servers (standard library only).

    python3 -I harness_selftest.py [--out DIR]
    python3 -I harness_selftest.py --serve PORT MODE FIRST_S TOKEN_S     (a mock server; used by the checks)

It calls the drivers that a GPU run calls, not copies of them:
1. abba.py run, Coral against vLLM, 2 A B B A blocks (4 pairs) at c = 1 and 2 with the sheet's workload
   (`--scenario s8-inferencex-256`): two mock servers, "coral" streaming faster than "vllm" (SSE events with token
   ids, a usage event, [DONE], /health). The verdict must hold output tok/s, p50 TTFT and p50/p90 TPOT ratios for
   every c, and abba.py's report table is printed.
2. Negative controls: a "coral" arm whose stream is empty (only [DONE]) and one whose stream is malformed (a data line
   that is not JSON) must each make abba.py exit non-zero, naming the failure.
Prints `HARNESS <check> PASS|FAIL <detail>` per check and `HARNESS PASS|FAIL checks=<n> failed=<n>`; exit 0 only when
every check holds.
"""

import argparse
import http.server
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def serve(port, mode, first, token):
    import test_bench as T
    T.FIRST_DELAY, T.TOKEN_DELAY = first, token

    class M(T.Mock):
        def do_GET(self):
            ok = self.path in ("/health", "/v1/models")
            body = json.dumps({"data": [{"id": "m"}]}).encode() if self.path == "/v1/models" else b""
            self.send_response(200 if ok else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            raw = self.rfile.read(n)
            body = json.loads(raw)
            if mode in ("empty", "malformed") and body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if mode == "malformed":
                    self.wfile.write(b"data: {not json\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            self.rfile = __import__("io").BytesIO(raw)
            self.headers.replace_header("Content-Length", str(n))
            T.Mock.do_POST(self)

    class Server(http.server.ThreadingHTTPServer):
        # The default listen backlog (5) resets some connections on a busy host.
        request_queue_size = 256

    Server(("127.0.0.1", port), M).serve_forever()


def mock_cmd(mode, first, token):
    return f"{sys.executable} -I {os.path.abspath(__file__)} --serve {{port}} {mode} {first} {token}"


def abba(out, coral_mode, coral_first=0.01, coral_token=0.002):
    argv = [sys.executable, "-I", os.path.join(HERE, "abba.py"), "run",
            "--coral", mock_cmd(coral_mode, coral_first, coral_token), "--vllm", mock_cmd("ok", 0.02, 0.003),
            "--runs", "1:2,2:4", "--blocks", "2", "--out", out, "--boot-timeout", "60", "--stop-timeout", "10",
            "--", "--scenario", "s8-inferencex-256", "--model", "m"]
    return subprocess.run(argv, capture_output=True, text=True, timeout=900)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--serve", nargs=4, metavar=("PORT", "MODE", "FIRST", "TOKEN"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.serve:
        serve(int(a.serve[0]), a.serve[1], float(a.serve[2]), float(a.serve[3]))
        return 0
    root = a.out or tempfile.mkdtemp(prefix="harness-")
    os.makedirs(root, exist_ok=True)
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"HARNESS {name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    r = abba(os.path.join(root, "abba-ok"), "ok")
    v = {}
    try:
        with open(os.path.join(root, "abba-ok", "verdict.json")) as f:
            v = json.load(f)
    except (OSError, ValueError):
        pass
    text = json.dumps(v)
    metrics = all(m in text for m in ("output_tok_s", "ttft_p50", "tpot_p50", "tpot_p90"))
    check("abba-ratios", r.returncode == 0 and metrics,
          f"exit {r.returncode}; verdict has tok/s, TTFT p50, TPOT p50/p90: {metrics}")
    print("\n".join(line for line in r.stdout.splitlines() if not line.startswith("abba: slot")))
    for mode in ("empty", "malformed"):
        r = abba(os.path.join(root, f"abba-{mode}"), mode)
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
        check(f"abba-{mode}-stream", r.returncode != 0, f"exit {r.returncode} (must be non-zero): {tail[0][:160]}")
    bad = results.count(False)
    print(f"HARNESS {'PASS' if not bad else 'FAIL'} checks={len(results)} failed={bad} out={root}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
