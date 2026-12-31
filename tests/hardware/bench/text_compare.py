#!/usr/bin/env python3
"""Text through two OpenAI-compatible servers (vLLM's and Coral's `coral serve`), compared request by request: the
prompt's token ids (each server's tokenizer and chat template), the output ids and the output text. Python 3 standard
library only.

    text_compare.py record URL MODEL PROMPTS OUT.json [--max-tokens=64] [--server-args=".."] [--label=..]
    text_compare.py compare A.json B.json OUTDIR [--ref=REF.json --token-compare=BIN]
    text_compare.py ids REPLIES.json OUT.ids      the prompt ids in `prompt|` form, for an fp32 reference job
    text_compare.py --selftest                    stand-in servers on 127.0.0.1; no GPU, no network

`record` sends every case of PROMPTS (prompts/text_compare.json) to one server, one request at a time, not streamed:
temperature 0, exactly --max-tokens new tokens with EOS ignored (`ignore_eos`), and `return_token_ids`, so the reply
carries the prompt's ids and the output's (vLLM's places: a completion's choice; a chat body's top level and its
choice). A case is a plain completion (`prompt`, sent with the server's default special tokens), a chat (`messages`,
the server's chat template with the generation prompt), or a long completion (`logbook`: reference/long_prompts.py's
station logbook built to exactly `chars` characters from `seed`, then `suffix` if given: two cases with one logbook and
two suffixes share a long prefix, and are sent one after the other). A case's `tokens`, when given, is its prompt's
exact length in ids (an edge such as a multiple of the 64-row record and the 16-row page). It exits 1 when a reply
lacks the ids, has other than --max-tokens output ids, or a prompt of other than `tokens` ids. The replies file starts with a `settings` block (URL, model, the prompt file's sha256, the
request fields, --server-args, --label, this script's sha256, the start time).

`compare` reads two replies files of the same prompt file and --max-tokens (else exit 2). Per case:
- prompt ids differ: FAIL (a tokenizer or chat template difference), with the first differing position;
- output ids equal but text differs: FAIL (a detokenizer difference);
- output ids differ: the first differing position, both picks and both texts. It is judged only by token-compare
  (tools/offline/token-compare: a tie when both picks are listed within its margin of the fp32 reference's top
  logit at that position; nothing after the first difference is judged) on the two runs written in its RUN form
  (OUTDIR/a.run.json, b.run.json). A difference token-compare cannot judge (the runs left the reference's path first,
  or the reference lacks the prompt), or any difference without --ref, is UNJUDGED: its shared prefix (the prompt and
  the common output) and both picks go to OUTDIR/pending.json, `{"cases": [{"id", "prefix", "picks"}]}`, the form
  pfx's fp32 prefix job (prefix_gap.py) reads and judges by the same rule.
It prints one TEXT line per case, token-compare's report when it ran, and a last line
`TEXT-COMPARE PASS|FAIL|UNJUDGED ...`; exit 0 on PASS, 1 on any failure, 3 when only unjudged cases are left (not
judged yet, never a pass). The reference must hold the servers' prompt ids (`ids` writes them).
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "reference"))
import long_prompts  # noqa: E402


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def opts(argv):
    """(positional arguments, {--key: value})."""
    return ([a for a in argv if not a.startswith("--")],
            {a.split("=", 1)[0]: a.split("=", 1)[1] if "=" in a else "" for a in argv if a.startswith("--")})


def logbook(spec):
    """reference/long_prompts.py's station logbook as text, exactly `chars` characters (built one character a token),
    then `suffix`."""
    ids, _ = long_prompts.build(list, [], spec["chars"], spec["seed"])
    return "".join(ids) + spec.get("suffix", "")


def request_body(case, model, n):
    body = {"model": model, "max_tokens": n, "temperature": 0, "ignore_eos": True, "return_token_ids": True}
    if "messages" in case:
        body["messages"] = case["messages"]
    else:
        body["prompt"] = logbook(case["logbook"]) if "logbook" in case else case["prompt"]
    return body


def post(url, path, body, timeout):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None


def ask(url, case, model, n, timeout):
    """{kind, prompt_ids, token_ids, text} of one case's reply."""
    chat = "messages" in case
    r = post(url, "/v1/chat/completions" if chat else "/v1/completions", request_body(case, model, n), timeout)
    ch = (r.get("choices") or [{}])[0]
    prompt = r.get("prompt_token_ids") if chat else ch.get("prompt_token_ids")
    text = (ch.get("message") or {}).get("content") if chat else ch.get("text")
    out = ch.get("token_ids")
    if prompt is None or out is None or text is None:
        raise RuntimeError("the reply lacks prompt_token_ids, token_ids or its text (the server ignored "
                           "return_token_ids?): " + json.dumps(r)[:300])
    if len(out) != n:
        raise RuntimeError(f"{len(out)} output ids, not {n}")
    if case.get("tokens", len(prompt)) != len(prompt):
        raise RuntimeError(f"the prompt is {len(prompt)} ids, not the case's {case['tokens']}")
    return {"kind": "chat" if chat else "completion", "prompt_ids": prompt, "token_ids": out, "text": text}


def record(argv):
    (url, model, prompts, out), o = opts(argv)
    n, timeout = int(o.get("--max-tokens", 64)), float(o.get("--timeout", 600))
    cases = json.load(open(prompts))["cases"]
    settings = {"url": url, "model": model, "prompts_file": os.path.basename(prompts), "prompts_sha256": sha256(prompts),
                "max_tokens": n, "request": request_body({"prompt": "<case>"}, model, n),
                "server_args": o.get("--server-args", ""), "label": o.get("--label", ""), "client": "text_compare.py",
                "client_sha256": sha256(os.path.abspath(__file__)), "python": platform.python_version(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    replies = []
    for c in cases:
        try:
            replies.append(dict(id=c["id"], **ask(url, c, model, n, timeout)))
        except Exception as e:  # noqa: BLE001 (named with its case)
            raise RuntimeError(f"case {c['id']}: {e}") from None
    with open(out, "w") as f:
        json.dump({"settings": settings, "replies": replies}, f, indent=1)
    for r in replies:
        print(f"RECORD {r['id']} {r['kind']}: prompt {len(r['prompt_ids'])} ids, output {len(r['token_ids'])} ids")
    print(f"RECORD wrote {out} ({len(replies)} cases)")
    return 0


def verdicts(report, rc, ref_prompts):
    """{prompt ids as a tuple: (verdict, detail)} from token-compare's report, verdict "tie", "fail" or "unjudged",
    for the reference's cases (`ref_prompts`, in its order; the report numbers them). A matched case is absent.
    Raises when the report has no COMPARE line (token-compare did not run or refused its input)."""
    lines = report.splitlines()
    if not any(ln.startswith("COMPARE ") for ln in lines):
        raise RuntimeError(f"token-compare rc {rc} without a report: {report.strip()[:300]}")
    out = {}
    for ln in lines:
        w = ln.split()
        if len(w) >= 6 and w[:2] == ["tie", "prompt"]:
            out[tuple(ref_prompts[int(w[2])])] = ("tie", ln.strip())
        elif len(w) >= 3 and w[0] == "prompt" and w[1].endswith(":") and w[2] in ("Fail", "Unjudged"):
            out[tuple(ref_prompts[int(w[1][:-1])])] = (w[2].lower(), ln.strip())
    return out


def write_pending(path, cases):
    """Writes the unjudged differences for an fp32 prefix job, `{"cases": [{"id", "prefix", "picks"}]}`; returns how many."""
    with open(path, "w") as f:
        json.dump({"cases": cases}, f)
    return len(cases)


def first_diff(a, b):
    """The first position where lists `a` and `b` differ (the shorter's length when one is a prefix), or None."""
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return None if len(a) == len(b) and k == len(a) else k


def compare(argv):
    (fa, fb, outdir), o = opts(argv)
    A, B = json.load(open(fa)), json.load(open(fb))
    for key in ("prompts_sha256", "max_tokens"):
        if A["settings"][key] != B["settings"][key]:
            print(f"TEXT-COMPARE bad input: {key} differs ({A['settings'][key]} vs {B['settings'][key]})")
            return 2
    ra, rb = A["replies"], B["replies"]
    if [r["id"] for r in ra] != [r["id"] for r in rb]:
        print("TEXT-COMPARE bad input: the two files hold other cases")
        return 2
    la, lb = A["settings"]["label"] or fa, B["settings"]["label"] or fb
    count = {"match": 0, "prompt_diff": 0, "text_diff": 0, "output_diff": 0}
    diffs = []
    for x, y in zip(ra, rb):
        k = first_diff(x["prompt_ids"], y["prompt_ids"])
        if k is not None:
            count["prompt_diff"] += 1
            pick = lambda r: r["prompt_ids"][k] if k < len(r["prompt_ids"]) else "end"  # noqa: E731
            print(f"TEXT {x['id']} FAIL prompt ids differ at {k} of {len(x['prompt_ids'])}/{len(y['prompt_ids'])}: "
                  f"{la} {pick(x)}, {lb} {pick(y)} (tokenizer or chat template)")
            continue
        k = first_diff(x["token_ids"], y["token_ids"])
        if k is None and x["text"] != y["text"]:
            count["text_diff"] += 1
            print(f"TEXT {x['id']} FAIL output ids equal, text differs (detokenizer): {la} {json.dumps(x['text'])}, "
                  f"{lb} {json.dumps(y['text'])}")
        elif k is None:
            count["match"] += 1
            print(f"TEXT {x['id']} MATCH prompt {len(x['prompt_ids'])} ids, output {len(x['token_ids'])} ids")
        else:
            count["output_diff"] += 1
            diffs.append((x, y, k))
            print(f"TEXT {x['id']} DIFF output at {k}: {la} picks {x['token_ids'][k]}, {lb} picks {y['token_ids'][k]}; "
                  f"texts {json.dumps(x['text'])} / {json.dumps(y['text'])}")
    os.makedirs(outdir, exist_ok=True)
    runs = []
    for name, rs in (("a", ra), ("b", rb)):
        runs.append(os.path.join(outdir, f"{name}.run.json"))
        with open(runs[-1], "w") as f:
            json.dump({"cases": [{"prompt": r["prompt_ids"], "tokens": r["token_ids"]} for r in rs]}, f)
    judged, by_prompt, fails = None, {}, 0
    if "--ref" in o:
        p = subprocess.run([o["--token-compare"], "free", o["--ref"], runs[0], runs[1]], capture_output=True,
                           text=True)
        print(p.stdout.rstrip())
        judged = p.returncode
        by_prompt = verdicts(p.stdout, p.returncode, [c["prompt"] for c in json.load(open(o["--ref"]))["cases"]])
    pending = []
    for x, y, k in diffs:
        v, why = by_prompt.get(tuple(x["prompt_ids"]), ("unjudged", "the reference lacks this prompt"
                                                       if "--ref" in o else "no --ref"))
        if v == "fail":
            fails += 1
        elif v == "unjudged":
            pending.append({"id": x["id"], "prefix": x["prompt_ids"] + x["token_ids"][:k],
                            "picks": [x["token_ids"][k], y["token_ids"][k]]})
        print(f"TEXT {x['id']} {v.upper()} at {k}: {why}")
    n_pending = write_pending(os.path.join(outdir, "pending.json"), pending)
    counts = " ".join(f"{k}={v}" for k, v in count.items())
    if count["prompt_diff"] or count["text_diff"] or fails:
        verdict = "FAIL"
    elif n_pending:
        verdict = "UNJUDGED"
    else:
        verdict = "PASS"
    print(f"TEXT-COMPARE {verdict} {la} vs {lb}: cases={len(ra)} {counts} unjudged={n_pending} token-compare "
          f"rc={judged} (runs and pending.json in {outdir})")
    return {"PASS": 0, "FAIL": 1, "UNJUDGED": 3}[verdict]


def ids(argv):
    (replies, out), _ = opts(argv)
    with open(out, "w") as f:
        for r in json.load(open(replies))["replies"]:
            f.write(",".join(map(str, r["prompt_ids"])) + "|\n")
    print(f"IDS wrote {out}")
    return 0


def selftest():
    """Two stand-in servers. Each tokenizes a text as [1] + its bytes (a chat: the contents joined, then [2]) and
    replies with ids 10..10+n-1 whose text is "w<id>". Server B can plant one difference per case id: `tmpl` (its chat
    template adds [3]), `detok` (the same ids, other text), `pick` (output 2 is 99), `noids` (no token_ids), `short`
    (one output id fewer than asked)."""
    import http.server
    import tempfile
    import threading

    def handler(planted):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                chat = self.path == "/v1/chat/completions"
                text = "".join(m["content"] for m in q["messages"]) if chat else q["prompt"]
                p = [1] + list(text.encode()) + ([2] if chat else [])
                plant = planted.get(text, "")
                if plant == "tmpl":
                    p.append(3)
                out = [10 + k for k in range(q["max_tokens"] - (plant == "short"))]
                if plant == "pick":
                    out[2] = 99
                words = "".join(f"w{t}" for t in out) + ("!" if plant == "detok" else "")
                ch = {"index": 0, "finish_reason": "length", "token_ids": out}
                if plant == "noids":
                    del ch["token_ids"]
                ch.update({"message": {"role": "assistant", "content": words}} if chat else
                          {"text": words, "prompt_token_ids": p})
                body = {"choices": [ch], "usage": {"prompt_tokens": len(p), "completion_tokens": len(out)}}
                if chat:
                    body["prompt_token_ids"] = p
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        return H

    class S(http.server.ThreadingHTTPServer):
        daemon_threads = True

    def serve(planted):
        s = S(("127.0.0.1", 0), handler(planted))
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s, f"http://127.0.0.1:{s.server_address[1]}"

    def run(fn, argv):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fn(argv)
        return rc, buf.getvalue()

    cases = [{"id": "plain", "prompt": "the cat"}, {"id": "chat", "messages": [
        {"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"}, {"role": "user", "content": "more"}]},
        {"id": "long", "logbook": {"chars": 5000, "seed": 3, "suffix": "?"}, "tokens": 5002}]
    (sa, ua), (sb, ub) = serve({}), serve({})
    with tempfile.TemporaryDirectory() as d:
        pf = os.path.join(d, "p.json")
        json.dump({"cases": cases}, open(pf, "w"))
        A, B = os.path.join(d, "a.json"), os.path.join(d, "b.json")
        assert run(record, [ua, "m", pf, A, "--max-tokens=4", "--label=a"])[0] == 0
        assert run(record, [ub, "m", pf, B, "--max-tokens=4", "--label=b", "--server-args=x y"])[0] == 0
        rep = json.load(open(A))
        assert rep["settings"]["prompts_sha256"] == sha256(pf) and rep["settings"]["request"]["return_token_ids"]
        long_ids = rep["replies"][2]["prompt_ids"]
        assert bytes(long_ids[1:]).decode().endswith(long_prompts.TAIL + "?"), long_ids[-9:]
        rc, out = run(compare, [A, B, os.path.join(d, "o")])
        assert rc == 0 and out.count(" MATCH ") == 3 and "TEXT-COMPARE PASS" in out, out
        run_a = json.load(open(os.path.join(d, "o", "a.run.json")))
        assert run_a["cases"][1] == {"prompt": rep["replies"][1]["prompt_ids"], "tokens": [10, 11, 12, 13]}, run_a
        rc, out = run(ids, [A, os.path.join(d, "a.ids")])
        assert open(os.path.join(d, "a.ids")).read().splitlines()[0] == "1,116,104,101,32,99,97,116|"
        # Planted differences, one per case, each with its verdict.
        sb.shutdown()
        sb, ub = serve({"the cat": "detok", "be briefhihellomore": "tmpl"})
        assert run(record, [ub, "m", pf, B, "--max-tokens=4", "--label=b"])[0] == 0
        rc, out = run(compare, [A, B, os.path.join(d, "o")])
        assert rc == 1 and "TEXT plain FAIL output ids equal, text differs" in out, out
        assert "TEXT chat FAIL prompt ids differ at 21 of 21/22: a end, b 3" in out and "TEXT-COMPARE FAIL" in out, out
        sb.shutdown()
        sb, ub = serve({"the cat": "pick"})
        assert run(record, [ub, "m", pf, B, "--max-tokens=4", "--label=b"])[0] == 0
        rc, out = run(compare, [A, B, os.path.join(d, "o")])
        assert rc == 3 and "TEXT plain DIFF output at 2: a picks 12, b picks 99" in out, out
        assert "TEXT plain UNJUDGED at 2: no --ref" in out and "TEXT-COMPARE UNJUDGED" in out, out
        pend = json.load(open(os.path.join(d, "o", "pending.json")))["cases"]
        assert pend == [{"id": "plain", "prefix": rep["replies"][0]["prompt_ids"] + [10, 11], "picks": [12, 99]}], pend
        # With a reference, token-compare's report decides, case by case (a stand-in judge printing its form; the
        # reference file's "_say" picks the verdict it reports for prompt 0, the plain case).
        judge = os.path.join(d, "judge.py")
        with open(judge, "w") as f:
            f.write("import json, sys\nm, ref, a, b = sys.argv[1:]\nassert m == 'free'\n"
                    "say = json.load(open(ref))['_say']\n"
                    "if say == 'bad':\n    sys.exit(2)\n"
                    "line = {'tie': '  tie prompt 0 position 2 gap 0.100',\n"
                    "        'fail': '  prompt 0: Fail { pos: 2, why: \"a pick is 0.700 below\" }',\n"
                    "        'unjudged': '  prompt 0: Unjudged { pos: 2, why: \"the prefix left the path\" }'}[say]\n"
                    "print('COMPARE stand-in', 'PASS' if say == 'tie' else 'FAIL', 'match=2')\nprint(line)\n"
                    "sys.exit(0 if say == 'tie' else 1)\n")
        with open(judge + ".sh", "w") as f:
            f.write(f"#!/bin/sh\nexec {sys.executable} -I {judge} \"$@\"\n")
        os.chmod(judge + ".sh", 0o755)
        tc = f"--token-compare={judge}.sh"

        def ref(say, cases_from=0):
            path = os.path.join(d, f"ref-{say}-{cases_from}.json")
            json.dump({"_say": say, "cases": [{"prompt": r["prompt_ids"], "tokens": r["token_ids"], "top": []}
                                              for r in rep["replies"][cases_from:]]}, open(path, "w"))
            return f"--ref={path}"
        rc, out = run(compare, [A, B, os.path.join(d, "o"), ref("tie"), tc])
        assert rc == 0 and "TEXT plain TIE at 2" in out and "TEXT-COMPARE PASS" in out, out
        assert json.load(open(os.path.join(d, "o", "pending.json"))) == {"cases": []}
        rc, out = run(compare, [A, B, os.path.join(d, "o"), ref("fail"), tc])
        assert rc == 1 and "TEXT plain FAIL at 2" in out and "TEXT-COMPARE FAIL" in out, out
        rc, out = run(compare, [A, B, os.path.join(d, "o"), ref("unjudged"), tc])
        assert rc == 3 and "TEXT plain UNJUDGED at 2: prompt 0: Unjudged" in out, out
        rc, out = run(compare, [A, B, os.path.join(d, "o"), ref("tie", cases_from=1), tc])  # lacks the plain prompt
        assert rc == 3 and "TEXT plain UNJUDGED at 2: the reference lacks this prompt" in out, out
        try:
            run(compare, [A, B, os.path.join(d, "o"), ref("bad"), tc])
            raise AssertionError("a token-compare without a report was taken as a verdict")
        except RuntimeError as e:
            assert "token-compare rc 2 without a report" in str(e), e
        # Refusals: a reply without the ids; replies of another prompt file.
        sb.shutdown()
        sb, ub = serve({"the cat": "noids"})
        try:
            run(record, [ub, "m", pf, B, "--max-tokens=4"])
            raise AssertionError("a reply without token_ids was recorded")
        except RuntimeError as e:
            assert "case plain: the reply lacks" in str(e), e
        sb.shutdown()
        sb, ub = serve({"the cat": "short"})
        try:
            run(record, [ub, "m", pf, B, "--max-tokens=4"])
            raise AssertionError("a short reply was recorded")
        except RuntimeError as e:
            assert "case plain: 3 output ids, not 4" in str(e), e
        json.dump({"cases": [dict(cases[2], tokens=5001)]}, open(pf, "w"))
        try:
            run(record, [ua, "m", pf, B, "--max-tokens=4"])
            raise AssertionError("a prompt off its edge was recorded")
        except RuntimeError as e:
            assert "case long: the prompt is 5002 ids, not the case's 5001" in str(e), e
        json.dump({"cases": cases[:1]}, open(pf, "w"))
        assert run(record, [ua, "m", pf, B, "--max-tokens=4"])[0] == 0
        rc, out = run(compare, [A, B, os.path.join(d, "o")])
        assert rc == 2 and "prompts_sha256 differs" in out, out
    sa.shutdown()
    sb.shutdown()
    print("SELFTEST PASS")


def main(argv):
    cmds = {"record": record, "compare": compare, "ids": ids}
    if not argv or argv[0] not in cmds:
        print(__doc__)
        return 2
    return cmds[argv[0]](argv[1:])


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        try:
            sys.exit(main(sys.argv[1:]))
        except RuntimeError as e:
            print(f"TEXT-COMPARE FAIL: {e}")
            sys.exit(1)
