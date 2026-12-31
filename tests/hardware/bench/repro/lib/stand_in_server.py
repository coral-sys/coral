#!/usr/bin/env python3
"""The dry run's server and its load. It shows that the harness starts, plays, stops and scores; it shows nothing of a model, a GPU or a speed.

  stand_in_server.py --serve SIDE PORT USERS FAULT LINES -- COMMAND..   answers as SIDE (coral or vllm) would; COMMAND is the line that a real run starts
  stand_in_server.py --make-pool POOL.jsonl                              a pool of made-up tokens in the client's form

LINES: a file of lines out of a real server's log, server-lines/<deployment>.<side>.txt; they are printed. So a script that waits for a line that
no server says is refused in a dry run too.
FAULT: SIDE:USERS:NAME, for that side and that level alone (USERS may be `any`):
  ends-at-start   the process ends before it answers         dies          it ends in the middle of the level
  another-build   it says none of those lines first-three   its first packet holds three tokens
  deaf            it does not hear SIGTERM      asked-twice   another client's request is counted too
  ends-behind     it ends behind the level's last answer
"""
import http.server
import json
import os
import random
import signal
import sys
import threading
import time

# Twice as many sessions as users at the most: on a busy host a user that begins late still finds one.
SESSIONS, REQUESTS, ANSWER, STEP_S = 64, 2, 5, 0.003  # a step is longer than the 2 ms within which packets count as one


def make_pool(pool):
    draw = random.Random("dry run")
    sessions = []
    for k in range(SESSIONS):
        ids, turns = [draw.randrange(1000, 30000) for _ in range(40)], []
        for _ in range(REQUESTS):
            turns.append([len(ids), ANSWER])
            ids += [draw.randrange(1000, 30000) for _ in range(ANSWER + 16)]
        sessions.append(dict(name="made-up-%02d" % k, ids=ids[:turns[-1][0]], turns=turns))
    os.makedirs(os.path.dirname(pool), exist_ok=True)
    with open(pool, "w") as f:
        f.writelines(json.dumps(s, separators=(",", ":")) + "\n" for s in sessions)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        s = self.server
        if self.path == "/metrics":
            names = (("coral:prompt_tokens %d", "coral:prompt_tokens_cached %d") if s.side == "coral" else
                     ('vllm:prompt_tokens_total{engine="0"} %d', 'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} %d'))
            body = "\n".join(names) % (s.asked, s.asked // 2) + "\n"
        else:
            body = json.dumps(dict(data=[dict(id="model")]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with s.lock:
            s.asked += len(body["prompt"] if self.path == "/v1/completions" else body["messages"][0]["content"])
            s.requests += 1
            if s.fault == "asked-twice" and s.requests == SESSIONS:
                s.asked += 40
            last = s.fault == "ends-behind" and s.requests == SESSIONS * REQUESTS
            if s.fault == "dies" and s.requests == SESSIONS:
                print("planted: this server dies in the level", flush=True)
                os._exit(9)
        self.send_response(200)
        self.end_headers()
        said = 0
        try:
            while said < body["max_tokens"]:
                time.sleep(STEP_S)
                n = 3 if s.fault == "first-three" and not said else 1
                tokens = [40000 + said + i for i in range(n)]
                said += n
                self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(token_ids=tokens, finish_reason=None)])).encode() + b"\n\n")
                self.wfile.flush()
        except OSError:
            pass  # the client hung up, as it does at the recorded length
        if last:
            print("planted: this server ends behind the level", flush=True)
            os._exit(1)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 256


def serve(side, port, users, fault, lines, _, *command):
    where = fault.split(":")
    fault = where[2] if len(where) == 3 and where[0] == side and where[1] in (users, "any") else ""
    print("stand-in for: " + " ".join(command), flush=True)
    if fault == "ends-at-start":
        sys.exit("planted: this server ends at its start")
    if fault != "another-build":
        with open(lines) as f:
            print(f.read(), flush=True)
    server = Server(("127.0.0.1", int(port)), Handler)
    server.side, server.fault, server.lock, server.asked, server.requests = side, fault, threading.Lock(), 0, 0
    signal.signal(signal.SIGTERM, lambda *_: None if fault == "deaf" else os._exit(0))
    server.serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"] and "--" in sys.argv:
        serve(*sys.argv[2:])
    elif sys.argv[1:2] == ["--make-pool"] and len(sys.argv) == 3:
        make_pool(*sys.argv[2:])
    else:
        sys.exit(__doc__)
