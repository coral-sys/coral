"""CPU test of main-on-card: the judge on the logs of two real clean runs and on planted faults, the running mean on made-up tables,
and the whole of run.sh and job.sh on stand-ins for the cluster, the build machines, the server and the trace client.

Run: python3 -m unittest coral/tools/hardware/main-on-card/test_main_on_card.py
"""
# bar-reads: coral/tools/hardware/main-on-card/run.sh coral/tools/hardware/main-on-card/job.sh coral/tools/hardware/main-on-card/judge.py
# bar-reads: coral/tools/hardware/main-on-card/words.py coral/tools/hardware/main-on-card/trace_check.py coral/tools/hardware/main-on-card/stops.py
# bar-reads: coral/tools/hardware/lease-kit/job-devices.sh coral/tests/hardware/live-server/with-server.sh coral/tools/served_build_guard.sh
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CORAL = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import judge  # noqa: E402
import stops  # noqa: E402
import words  # noqa: E402

WORDS = 968


def fixture(name):
    with open(os.path.join(HERE, "fixtures", name)) as f:
        return f.read()


class PlainStart(unittest.TestCase):
    """judge.plain_start on the logs of two clean runs on a card, and on the same logs with one fault each."""

    def setUp(self):
        self.job, self.server = fixture("628360.job.log"), fixture("628360.server.log")

    def one(self, bad, says):
        self.assertEqual(len(bad), 1, bad)
        self.assertIn(says, bad[0])

    def planted(self, text, old, new):
        self.assertRegex(text, re.compile(old, re.M))
        return re.sub(old, new, text, flags=re.M)

    def test_two_real_clean_runs_pass(self):
        for run in ("628340", "628360"):
            self.assertEqual(judge.plain_start(fixture(f"{run}.job.log"), fixture(f"{run}.server.log"), WORDS), [])

    def test_a_wrong_word(self):
        job = self.planted(self.job, r"^REFWORDS(.*), 0 requests", r"WRONG: request 3 of 9 tokens: token 2 is 5, the list has 6\nREFWORDS\1, 1 requests")
        self.one(judge.plain_start(job, self.server, WORDS), "1 requests with other tokens; WRONG: request 3 of 9 tokens: token 2 is 5")

    def test_too_few_words(self):
        self.one(judge.plain_start(self.job, self.server, WORDS + 1), "968 reference tokens were asked, not 969")

    def test_a_refused_start(self):
        server = self.server.split("coral-server: ready")[0] + "coral serve mi210: refused: the MI210 did not open: another list\n"
        self.one(judge.plain_start("with-server: no answer after 2 s; the server ended with 2; its log's end:\n", server, WORDS),
                 "the start was refused: refused: the MI210 did not open: another list")

    def test_a_start_that_ends_without_a_word(self):
        self.one(judge.plain_start("", self.server.split("coral-server: ready")[0], WORDS), "the server never said that it is ready")

    def test_an_exit_code(self):
        job = self.planted(self.job, r"the server with 0", "the server with 134")
        self.one(judge.plain_start(job, self.server, WORDS), "the server ended with 134, not 0")

    def test_an_unclean_stop(self):
        server = self.planted(self.server, r"^.*received SIGTERM, closing\n", "")
        self.one(judge.plain_start(self.job, server, WORDS), "does not say that it closed on SIGTERM")

    def test_a_test_build(self):
        self.one(judge.plain_start(self.job, "UNVERIFIED TEST BUILD\n" + self.server, WORDS), "unverified test build")

    def test_an_empty_log(self):
        self.one(judge.plain_start(self.job, "", WORDS), "the server's log is empty")


class Mean(unittest.TestCase):
    def rows(self, *speeds, base="b"):
        return [{"state": judge.CLEAN, "base": base, "kind": "k", "main": f"m{i}", "stops_s": "0.01", "words_s": s, "word_p50": "1.000", "word_p90": "1.000"} for i, s in enumerate(speeds)]

    def test_low_and_not_low(self):
        self.assertEqual(list(judge.low_means(self.rows("0.985", "0.990", "0.985", "0.990"))), ["words_s"])
        self.assertEqual(judge.low_means(self.rows("0.970", "1.000", "0.995", "0.995")), {})   # exactly 0.990

    def test_one_low_run_or_three_say_nothing(self):
        self.assertEqual(judge.low_means(self.rows("1.000", "1.000", "1.000", "0.970")), {})
        self.assertEqual(judge.low_means(self.rows("0.900", "0.900", "0.900")), {})

    def test_two_kinds_of_node_share_no_mean(self):
        rows = self.rows("0.900", "0.900", "0.900", "0.900")
        self.assertEqual(judge.low_means(rows[:3] + [rows[3] | {"kind": "other"}]), {})
        self.assertEqual(judge.low_means([rows[0] | {"kind": "other"}] + rows[1:]), {})
        self.assertEqual(list(judge.low_means(rows + [rows[0] | {"kind": "other"}] + rows[:1])), ["words_s"])

    def test_only_the_last_four_of_the_same_base(self):
        self.assertEqual(judge.low_means(self.rows("0.900", "1.000", "1.000", "1.000", "1.000")), {})
        self.assertEqual(judge.low_means(self.rows("0.900", "0.900", base="a") + self.rows("0.900", "0.900")), {})

    def test_runs_that_did_not_run_do_not_count(self):
        skipped = {"state": "skipped", "base": "b", "kind": "-", "words_s": "-"}
        rows = self.rows("0.980", "0.980", "0.980", "0.980")
        self.assertEqual(list(judge.low_means(rows[:2] + [skipped] + rows[2:])), ["words_s"])
        self.assertEqual(judge.low_means(rows + [skipped]), {})

    def test_a_scattered_run_does_not_count(self):
        rows = self.rows("0.980", "0.980", "0.980", "0.980")
        for stops in ("1.02", "not read"):
            self.assertEqual(judge.low_means([rows[0] | {"stops_s": stops}] + rows[1:]), {})
        self.assertEqual(judge.low_means(rows + [rows[0] | {"stops_s": "1.02", "words_s": "0.100"}]), {})
        self.assertEqual(list(judge.low_means([rows[0] | {"stops_s": "0.50"}] + rows[1:])), ["words_s"])

    def test_four_scattered_runs_in_a_row_are_said(self):
        good = self.rows("1.000")[0] | {k: "1.000" for k in judge.COLUMNS if k not in ("state", "why", "stops_s", "base")} | {"why": ""}
        beat = good | {"stops_s": "0.98"}
        void = beat | {"state": judge.VOID}
        self.assertEqual(judge.report(beat, [beat, beat, beat])[1], 13)
        self.assertIn("NOBODY SEES THE SPEED", judge.report(beat, [beat, void, beat, beat])[0][-1])
        for before, row in (([beat, beat], beat), ([beat, beat, good], beat), ([beat, beat, beat], good)):
            self.assertEqual(judge.report(row, before)[1], 0)

    def test_a_table_of_older_columns_is_read_by_its_own_header(self):
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/t", "w") as f:
                f.write("# old\ntime\tmain\tstate\nT1\tm0\tclean\n")
            for main in ("m1", "m2"):
                judge.append(f"{d}/t", {"main": main, "state": judge.RED, "why": "a\tb\nc"})
            rows = judge.lines(f"{d}/t")
            self.assertEqual(judge.read(f"{d}/t").count("time\t"), 2)
        self.assertEqual([(r["main"], r["state"], r["why"]) for r in rows], [("m0", "clean", "-"), ("m1", "RED", "a b c"), ("m2", "RED", "a b c")])
        self.assertEqual(judge.last_clean(rows), "m0")

    def test_the_count_of_stops(self):
        self.assertEqual(judge.stops("STOP 0.5 20.1\nSTOP 1.5 19.9\nLOOKED 2.0\n"), 1.0)
        self.assertEqual(judge.stops("STOP 0.5 20.1\nSTOP 1.5 6.0\nLOOKED 2.0\n", 15), 0.5)
        self.assertIsNone(judge.stops("STOP 0.5 20.1\n"))

    def test_a_slower_word_is_a_ratio_under_one(self):
        fast, slow = ({k: v for k, v in zip(judge.RATIOS, n)} for n in ((100, 200, 50, 60, 120), (90, 220, 55, 66, 108)))
        self.assertTrue(all(q < 1 for q in judge.ratios([slow, slow], [fast, fast]).values()))

    def test_the_judged_numbers_are_ratios_of_the_table(self):
        self.assertLessEqual(set(judge.JUDGED), set(judge.RATIOS) & set(judge.COLUMNS))


# The server's stand-in, a program with a record as node-build.sh leaves one: it says what the real one says and answers by the list.
SERVER = r'''#!/usr/bin/env python3
import http.server, json, os, signal, sys, threading
told = json.load(open(sys.argv[3] + "/told.json")); plant, main = told["plant"], "coral-server-" in sys.argv[0]
others = set(os.environ) - {"PATH", "LANG", "USER", "HOME", "TMPDIR", "SLURM_JOB_ID", "CORAL_GPU_LEASE", "CORAL_REQUIRE_GPU_LEASE", "ROCR_VISIBLE_DEVICES", "PWD", "SHLVL", "_", "LC_CTYPE"}
if others:
    sys.exit(f"coral serve mi210: refused: the environment has {sorted(others)}")
if plant == "hang":
    signal.signal(signal.SIGTERM, signal.SIG_IGN); open(sys.argv[3] + "/hangs", "w"); signal.pause(); signal.pause(); threading.Event().wait()
if os.environ["HOME"] == told["home"] or os.listdir(os.environ["HOME"]):
    sys.exit("coral serve mi210: refused: the home is not an empty one of its own")
# Only the older server takes the option of the receipts' folder, and only its text names it (OLD_OPTION).
given = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--" + "receipts"]
if given != [] if main else not (len(given) == 1 and os.path.isfile(given[0] + "/README.md") and given[0].endswith("/std/kernels/receipts")):
    sys.exit(f"coral serve mi210: refused: the folder of the receipts: {given}")
if plant == "refused" and main:
    sys.exit("coral serve mi210: refused: the MI210 did not open: planted")
if plant == "base" and not main:
    sys.exit("coral serve mi210: refused: planted in the base")
print("mi210: 49 plans for 1 GPUs, 21056 pages of 16 rows", flush=True)
words = {json.dumps(r["prompt"]): r["words"] for r in json.load(open(told["words"]))["requests"]}
class A(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.say({"data": [{"id": "stand-in"}]})
    def do_POST(self):
        if plant == "deaf":
            open(sys.argv[3] + "/hangs", "w"); threading.Event().wait()
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        w = words[json.dumps(q["prompt"])]
        if plant == "word" and len(q["prompt"]) == 9: w = w[:2] + [w[2] + 1] + w[3:]
        self.say({"choices": [{"token_ids": w}]})
    def say(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
class S(http.server.ThreadingHTTPServer): allow_reuse_address = True
host, port = sys.argv[4].split(":")
s = S((host, int(port)), A)
def stop(*_):
    print("coral-server: received SIGTERM, closing", flush=True); os._exit(134 if plant == "exit" and main else 0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if plant == "deaf" else stop)
print("coral-server: ready, listening on " + sys.argv[4], flush=True)
s.serve_forever()
'''
# What the text of a server that takes --receipts holds, and that of one without the option does not.
OLD_OPTION = "# it takes --receipts\n"
# The trace client's: 303 requests by the clock of a made-up trace; main's passes take MOC_SLOWER times as long.
CLIENT = r'''#!/usr/bin/env python3
import json, os, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2])); log = a["--log-path"]; main = "MAIN" in log
assert a["--model"] == "stand-in", a
told = json.load(open(a["--tokenizer"] + "/told.json"))
k = told["slower"] if main else 1.0
short = main and told["plant"] == "short"
with open(log, "w") as f:
    for i in range(303):
        n = 40 + i % 7; begin = (i // 32) * 2.0 * k; first = 200 * k; last = first + (n - 1) * 40 * k
        f.write(json.dumps({"source": {"data": {"output_len_target": n}}, "outcome": {"status": "SUCCESS", "output_len_actual": n - (short and i == 9),
            "post_timestamp": begin, "complete_timestamp": begin + last / 1e3, "first_token_id_ms": first, "last_token_id_ms": last}}) + "\n")
'''
SETTINGS = r'''
REPO=$X/repo GITHUB=owner/name GH=$X/bin/gh LOCAL=$Y/local REMOTE=$Y/cluster SITE=$Y/site.sh OBJECTS=$X/objects BASES=$X/bases.tsv
PARTITION=kind SUBMIT_OPTIONS="--none" MAIL_RED=red MAIL_SLOW=slow MAIL_OWNER=owner POLL_S=0.2 LOGIN=$X/bin/login
on_pool() { # COMMIT LOG bash -c SCRIPT on-pool.sh WHAT
  if [ "${*: -1}" = list ]; then { cat $X/served.log; [ "${MOC_PLANT:-}" != object ] || cat $X/second.log; } > "$2"; return; fi
  [ "${MOC_PLANT:-}" != build ] || { echo "error: planted" > "$2"; return 1; }
  local n=coral-server-${1:0:12} f; mkdir -p $Y/made; cp $X/server $Y/made/$n
  bash $X/repo/coral/tools/served_build_guard.sh record $Y/made/$n "$1"; echo lock > $Y/made/$n.Cargo.lock; echo rust > $Y/made/$n.toolchain.txt
  for f in $n $n.served $n.Cargo.lock $n.toolchain.txt; do echo "FILE $f $(sha256sum < $Y/made/$f | cut -c1-64)"; gzip -c $Y/made/$f | base64 -w 76; echo END; done > "$2"
}
to_cluster() { mkdir -p "$2" && cp -r "$1/." "$2"; }
from_cluster() {
  [ "${MOC_PLANT:-}" != away ] && cp -r "$1/." "$2" || return 1
  [ "${MOC_PLANT:-}" != rounds ] || echo "cut {" > "$2/out/2-MAIN.rounds.jsonl"
}
mail_to() { { echo "TO $1: $2"; cat; } >> $Y/mails; }
beat() { echo beat >> $Y/beats; }
'''
BIN = {
    "login": '#!/bin/bash\nshift 2; exec bash -c "$1"\n',
    "sinfo": '#!/bin/bash\necho "${MOC_IDLE:-5}"\n',
    "squeue": '#!/bin/bash\n[ "${MOC_PLANT:-}" != silent ] || exit 1\necho "17 RUNNING"; [ ! -e $Y/state ] || echo "4242 $(cat $Y/state)"\n',
    "scancel": '#!/bin/bash\necho "$*" >> $Y/cancelled\n',
    # The job runs here and now; its options are read as Slurm reads them.
    "sbatch": '#!/bin/bash\nwhile [ "${1:0:1}" = - ]; do case $1 in -o) out=$2; shift 2;; -p|-N|-t|-J) shift 2;; *) shift;; esac; done\n'
              'case "${MOC_PLANT:-}" in stuck) echo RUNNING > $Y/state;; pending) echo PENDING > $Y/state;; esac\n'
              '[ "${MOC_PLANT:-}" != beat ] || sed -i "s/ late = .*/ late = 0.02/" "$2/stops.py"\n'
              '[ -e $Y/state ] || [ "${MOC_PLANT:-}" = silent ] || SLURM_JOB_ID=$MOC_JOB SLURM_JOB_PARTITION=kind bash "$@" > "$out" 2>&1\necho 4242\n',
    "rocm-smi": '#!/bin/bash\necho "GPU[$2]\t\t: Unique ID: 0xa0a0"\n',
    "gh": '#!/bin/bash\ncase "$2" in *verus*) echo "${MOC_VERUS:-success}";; *) cat "$X/green";; esac\n',
}


def below(pid):
    """The processes that `pid` started, itself first and each before its own: (its number, what it is). By their parents, for a job's server has a group of its own."""
    seen = {}
    for d in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{d}/stat") as f:
                state, parent = f.read().rpartition(")")[2].split()[:2]
            with open(f"/proc/{d}/cmdline", "rb") as f:
                seen[int(d)] = int(parent), f"{d} of {parent}, {state}: {f.read().replace(bytes(1), b' ').decode(errors='replace')[:200]}"
        except (OSError, ValueError):   # it ended meanwhile
            continue
    those = [pid] if pid in seen else []
    for one in those:
        those += [d for d, (parent, _) in seen.items() if parent == one]
    return [(d, seen[d][1]) for d in those]


def all_said(p, what, folder, limit=180):
    """What `p` wrote until its end. One without an end in `limit` seconds is ended with all that it started, and the failure says which one it was, where it stood, what it had said and what its
    logs in `folder` end with."""
    begin = time.monotonic()
    try:
        return p.communicate(timeout=limit)[0]
    except subprocess.TimeoutExpired:
        stood, took = below(p.pid), time.monotonic() - begin
        while alive := below(p.pid)[p.poll() is not None:]:
            for d, _ in alive:
                try:
                    os.kill(d, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            p.poll()
            time.sleep(0.05)
        said = p.communicate()[0]
    logs = [os.path.join(d, f) for d, _, files in os.walk(folder) for f in files if f.endswith(".log") or f in ("state", "cancelled")]
    raise AssertionError("\n".join([f"{what} had no end after {took:.0f} s and was ended. Its processes stood so:", *(x for _, x in stood), "It had said:", said,
                                    *(f"== {os.path.relpath(f, folder)}\n{judge.read(f)[-1500:]}" for f in sorted(logs))]))


class Hang(unittest.TestCase):
    def test_a_run_without_an_end_is_ended_with_all_it_started_and_named(self):
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/job.log", "w") as f:
                f.write("the last line of its log\n")
            command = f"echo it said this; setsid sleep 987 & echo $! > {d}/other; echo ready > {d}/ready; wait"
            p = subprocess.Popen(["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            Whole.until(p, f"{d}/ready")
            with self.assertRaises(AssertionError) as c:
                all_said(p, "the case planted", d, 0.2)
            said = str(c.exception)
            for part in ("the case planted had no end after", "it said this", "sleep 987", "== job.log\nthe last line of its log"):
                self.assertIn(part, said)
            self.assertFalse(os.path.exists(f"/proc/{judge.read(f'{d}/other').strip()}/cwd"), "what it started still runs")

    def test_a_run_that_ends_gives_what_it_wrote(self):
        p = subprocess.Popen(["bash", "-c", "echo one; echo two >&2"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(all_said(p, "a case", "/nowhere"), "one\ntwo\n")


class Whole(unittest.TestCase):
    """run.sh from the commit to the table and the mail, without a cluster and without a GPU."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        x = cls.x = cls.tmp.name
        for d in ("bin", "objects", "trace", "home"):
            os.mkdir(f"{x}/{d}")
        cls.write("server", SERVER, True)
        cls.write("client", CLIENT, True)
        cls.write("settings.env", SETTINGS)
        for name, text in BIN.items():
            cls.write(f"bin/{name}", text, True)
        # A repository with the parts of coral/ that a job takes, a trace of its own and one kernel.
        repo = f"{x}/repo/coral"
        for part in ("tools/hardware/lease-kit", "tests/hardware/live-server", "tests/hardware/bench"):
            shutil.copytree(f"{CORAL}/{part}", f"{repo}/{part}", ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("tools/served_build_guard.sh", "tools/served_rustc.sh", "rust-toolchain.toml"):
            shutil.copy(f"{CORAL}/{f}", f"{repo}/{f}")
        code = b"a code object"
        cls.write("objects/any.hsaco", code.decode())
        digest = hashlib.sha256(code).hexdigest()
        cls.write("served.log", f"SERVED {digest} k.hsaco one on 1 GPUs\n")
        # A kernel of a second served target, whose object the folder does not have.
        second = hashlib.sha256(b"another code object").hexdigest()
        cls.write("second.log", f"SERVED {second} second.hsaco two on 2 GPUs\n")
        kernels = f"{repo}/std/kernels/mi210/kernels/gfx90a/manifests"
        os.makedirs(kernels)
        os.makedirs(f"{repo}/std/kernels/receipts")
        cls.write(f"{repo}/std/kernels/receipts/README.md", "none\n")
        cls.write(f"{kernels}/k.manifest", f"coral-code-object 1\nentry k\ntarget hip:gfx90a:64\ncode-sha256 {digest}\n")
        cls.write(f"{kernels}/second.manifest", f"coral-code-object 1\nentry second\ntarget hip:gfx90a:64\ncode-sha256 {second}\n")
        with open(f"{repo}/tests/hardware/bench/traces/tracelab.pin.json") as f:
            pin = json.load(f)
        for key, name in (("trace", "trace.csv"), ("corpus", "corpus_s1.txt")):
            cls.write(f"trace/{name}", name)
            pin[key] |= {"bytes": len(name), "sha256": hashlib.sha256(name.encode()).hexdigest()}
        pin["trace"] |= dict.fromkeys(("sessions", "rounds", "output_tokens", "prefix_tokens", "prompt_tokens"), 0)
        cls.write(f"{repo}/tests/hardware/bench/traces/tracelab.pin.json", json.dumps(pin))
        git = ["git", "-C", f"{x}/repo", "-c", "user.name=t", "-c", "user.email=t@example.com"]
        for c in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "one"], ["remote", "add", "origin", f"{x}/repo"]):
            subprocess.run(git + c, check=True)
        cls.commit = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        cls.write("green", cls.commit + "\n")
        cls.base = "b" * 40
        # The base is an older commit, whose server reads receipts, at the older place.
        shutil.copytree(repo, f"{x}/base")
        cls.write("base-server", SERVER + OLD_OPTION, True)
        subprocess.run(["bash", f"{repo}/tools/served_build_guard.sh", "record", f"{x}/base-server", cls.base], check=True)
        with open(f"{x}/base-server", "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        cls.write("bases.tsv", f"# commit ...\n{cls.base} {x}/base {x}/base-server {sha} {x}/objects\n")
        with open(f"{x}/client", "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        with open(f"{HERE}/reference-words.json") as f:
            other = json.load(f)
        other["requests"][4]["words"][7] += 1
        cls.write("other-words.json", json.dumps(other))
        cls.site = f"ROCM={x}/rocm LT_ROOT={x}/rocm/lib TRACE_DIR={x}/trace TRACE_CLIENT={x}/client TRACE_CLIENT_SHA256={sha} SETTLE_S=0\n"
        # Every run once, some side by side, each with a folder of its own; the tests below read what came of them.
        with ThreadPoolExecutor(6) as pool:
            cut = [pool.submit(cls.cut_off, name, plant, 40 + 10 * i) for i, (name, plant) in enumerate((("hung", "hang"), ("deaf", "deaf"), ("copy", "hang")))]
            cls.runs = dict(zip(cls.CASES, pool.map(cls.run_one, cls.CASES)))
            cls.hung, cls.deaf, cls.copy = (c.result() for c in cut)

    @classmethod
    def write(cls, name, text, run=False):
        path = os.path.join(cls.x, name)
        with open(path, "w") as f:
            f.write(text)
        os.chmod(path, 0o755 if run else 0o644)


    # name: (run.sh's first argument, by default the commit; the environment).
    CASES = {
        "clean": (None, {}), "green": ("green", {}), "slower": (None, {"slower": 1.25}),
        "word": (None, {"MOC_PLANT": "word"}), "list": (None, {"words": "other-words.json"}), "refused": (None, {"MOC_PLANT": "refused"}),
        "plan": (None, {"MOC_PLANT": "plan"}), "exit": (None, {"MOC_PLANT": "exit"}), "short": (None, {"MOC_PLANT": "short"}),
        "base": (None, {"MOC_PLANT": "base"}), "switch": (None, {"DEBUG_HIP_ANY": "1"}), "idle": (None, {"MOC_IDLE": "3"}),
        "verus": ("green", {"MOC_VERUS": "failure"}), "build": (None, {"MOC_PLANT": "build"}), "object": (None, {"MOC_PLANT": "object"}), "off-main": ("a" * 40, {}),
        "judge": (None, {"MOC_PLANT": "rounds"}), "away": (None, {"MOC_PLANT": "away"}), "beat": (None, {"MOC_PLANT": "beat"}), "beat-late": (None, {"MOC_PLANT": "beat", "more": 9999}),
        "again": (None, {}), "no-job": (None, {}),
        "silent": (None, {"MOC_PLANT": "silent", "JOB_S": "1", "QUEUE_S": "0"}), "stuck": (None, {"MOC_PLANT": "stuck", "JOB_S": "1", "QUEUE_S": "0"}),
        "pending": (None, {"MOC_PLANT": "pending", "QUEUE_S": "1"}), "stopped": (None, {"MOC_PLANT": "stuck"}),
    }

    @classmethod
    def environment(cls, y, planted, job):
        """A run's own folder `y` and the environment of run.sh for it. What the stand-ins of server and client are told lies in a file, as
        nothing of the environment reaches them."""
        x = cls.x
        for d in ("shm", "cluster", "local", "ckpt"):
            os.makedirs(f"{y}/{d}")
        words_file = f"{x}/{planted['words']}" if "words" in planted else f"{HERE}/reference-words.json"
        with open(f"{y}/ckpt/told.json", "w") as f:
            json.dump({"plant": planted.get("MOC_PLANT", ""), "slower": planted.get("slower", 1.0), "words": words_file, "home": f"{x}/home"}, f)
        with open(f"{y}/site.sh", "w") as f:
            f.write(f"CHECKPOINT={y}/ckpt TOKENIZER={y}/ckpt MORE_S={planted.get('more', 60)} {cls.site}")
        # An address of its own, by chance: a run looks for a free port and takes it a moment later, and between the two another run, or another of these suites on the machine, took the same one.
        own = ".".join(["127", *(str(secrets.randbelow(254) + 1) for _ in range(3))])
        return {"PATH": f"{x}/bin:{os.environ['PATH']}", "HOME": f"{x}/home", "X": x, "Y": y, "MAIN_ON_CARD_ENV": f"{x}/settings.env",
                "MOC_SHM": f"{y}/shm", "MOC_JOB": str(job), "MOC_AT": own, "HIP_VISIBLE_DEVICES": ""} | {k: v for k, v in planted.items() if k.isupper()}

    @classmethod
    def run_one(cls, name):
        x, y, (what, planted) = cls.x, f"{cls.x}/run-{name}", cls.CASES[name]
        env = cls.environment(y, planted, 1 + list(cls.CASES).index(name))
        command = ["bash", f"{HERE}/run.sh", what or cls.commit] + ["--no-job"] * (name == "no-job")
        p = subprocess.Popen((["flock", f"{y}/local/lock"] if name == "again" else []) + command, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        if name == "stopped":
            cls.until(p, f"{y}/state")
            p.terminate()
        out = all_said(p, f"the case {name}", y)
        return p.returncode, out, judge.lines(f"{y}/local/table.tsv"), judge.read(f"{y}/mails"), judge.read(f"{y}/beats")

    @staticmethod
    def until(p, path, log=None):
        """Waits for the file that `p` writes, however slow the machine is; a `p` that ends without it is the failure, told with its `log`."""
        while not os.path.exists(path):
            if p.poll() is not None and not os.path.exists(path):
                raise AssertionError(f"{path} did not come: its program ended with {p.returncode}\n{judge.read(log) if log else ''}")
            time.sleep(0.05)

    def came(self, name, code, state, why=None, to=None, beat=False):
        """The run's line, once its exit code, state, reason, reader and beat are the expected ones and nothing is left behind."""
        rc, out, rows, mails, beats = self.runs[name]
        self.assertEqual((rc, [r["state"] for r in rows]), (code, [state]), out)
        self.assertEqual(os.listdir(f"{self.x}/run-{name}/shm"), [], "something is left in the node's memory")
        self.assertEqual((re.findall("^TO (.*?):", mails, re.M), beats), ([to] if to else [], "beat\n" if beat else ""))
        if why:
            self.assertIn(why, rows[0]["why"])
        return rows[0]

    def red(self, name, why):
        row = self.came(name, 10, judge.RED, why, to="red")
        self.assertIn(f"none yet. The range: ?..{self.commit}", self.runs[name][3])
        return row

    def test_a_clean_run(self):
        row = self.came("clean", 0, judge.CLEAN, beat=True)
        self.assertEqual((row["main"], row["base"], row["words_wrong"], row["plans"], row["exit"], row["job"]), (self.commit, self.base, "0", "49", "0", "4242"))
        self.assertEqual({row[k] for k in judge.RATIOS}, {"1.000"})
        self.assertEqual(row["kind"], "kind")
        self.assertEqual(row["replays_used"], "not read")
        self.assertGreaterEqual(float(row["stops_s"]), 0)
        self.assertEqual(os.listdir(f"{self.x}/run-clean/cluster"), [])

    def test_a_machine_that_stands_still_often_gets_one_more_pass_of_each(self):
        row = self.came("beat", 0, judge.CLEAN, beat=True)
        self.assertEqual((row["times"], row["passes"], row["words_s"]), ("scattered", "6", "1.000"))
        self.assertIn("above 1 is better, 6 passes, SCATTERED: ", self.runs["beat"][1])
        self.assertIn("=== 6-BASE", judge.read(self.job_log("beat")))

    def test_no_more_passes_when_the_limit_has_no_room(self):
        row = self.came("beat-late", 0, judge.CLEAN, beat=True)
        self.assertEqual((row["times"], row["passes"]), ("scattered", "4"))
        self.assertIn("s are too few for more passes", judge.read(self.job_log("beat-late")))

    def test_the_newest_green_main(self):
        self.assertEqual(self.came("green", 0, judge.CLEAN, beat=True)["main"], self.commit)

    def test_a_slower_main_is_a_ratio_and_no_mail_after_one_run(self):
        self.assertEqual({self.came("slower", 0, judge.CLEAN, beat=True)[k] for k in judge.RATIOS}, {"0.800"})

    def test_a_wrong_word_is_red_and_ends_the_job(self):
        self.assertEqual(self.red("word", "requests with other tokens; WRONG: request")["words_s"], "-")
        self.assertNotIn("1-BASE", judge.read(self.job_log("word")))
        self.assertIn("1-BASE", judge.read(self.job_log("short")))

    def job_log(self, name):
        runs = f"{self.x}/run-{name}/local/runs"
        return f"{runs}/{os.listdir(runs)[0]}/job/job.log"

    def test_one_word_that_the_list_has_otherwise_is_red(self):
        self.assertEqual(self.red("list", "WRONG: request 4 of 20 tokens: token 7 is")["words_wrong"], "1")

    def test_a_refused_start_is_red(self):
        self.red("refused", "the start was refused: refused: the MI210 did not open: planted")

    def test_an_exit_code_is_red(self):
        self.red("exit", "the server ended with 134, not 0")

    def test_a_short_answer_in_mains_trace_is_red(self):
        self.red("short", "2-MAIN: with-server ended with 21")

    def test_a_fault_of_the_base_is_void(self):
        self.came("base", 12, judge.VOID, "1-BASE: with-server ended with 69", to="owner")

    def test_a_variable_of_the_job_does_not_reach_the_server(self):
        self.came("switch", 0, judge.CLEAN, beat=True)

    def cancelled(self, name):
        return judge.read(f"{self.x}/run-{name}/cancelled")

    def test_a_silent_cluster_is_given_up(self):
        self.came("silent", 1, "lost", "job 4242 is not known to have ended after", to="owner")
        self.assertIn("the last word of it: no answer", self.runs["silent"][2][0]["why"])
        self.assertIn("4242", self.cancelled("silent"))

    def test_a_job_that_does_not_end_is_given_up_and_told_to_end(self):
        self.came("stuck", 1, "lost", "the last word of it: RUNNING", to="owner")
        self.assertIn("--batch --signal=TERM 4242", self.cancelled("stuck"))

    def test_a_job_that_waits_too_long_is_dropped_and_leaves_nothing(self):
        self.came("pending", 0, "skipped", "s for a node", beat=True)
        self.assertIn("-t PENDING 4242", self.cancelled("pending"))
        self.assertEqual(os.listdir(f"{self.x}/run-pending/cluster"), [])
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.job_log("pending")), "..", "build")))

    def test_a_run_that_is_stopped_from_outside_writes_its_line(self):
        self.came("stopped", 143, "lost", "run.sh ended with 143 before its line was written, job 4242", to="owner")
        self.assertIn("4242", self.cancelled("stopped"))

    @classmethod
    def cut_off(cls, name, plant, job):
        """A job whose server hangs (at its start, or at its first request) and does not heed SIGTERM, told to end from outside: the job's exit code, its folder,
        what is left in the node's memory and which processes. `job` is its number."""
        y = f"{cls.x}/cut-{name}"
        env = cls.environment(y, {"MOC_PLANT": plant}, 0)
        subprocess.run(["bash", f"{HERE}/run.sh", cls.commit, "--no-job"], env=env, capture_output=True, check=True, timeout=60)
        d = f"{y}/cluster/{os.listdir(f'{y}/cluster')[0]}/job"
        if name == "copy":
            with open(f"{d}/out", "w"):   # a file where the folder of the logs has to be
                pass
        with open(f"{d}/job.log", "w") as log:
            p = subprocess.Popen(["bash", f"{d}/job.sh", d, "5"], env=env | {"SLURM_JOB_ID": str(job)}, stdout=log, stderr=log)
            cls.until(p, f"{y}/ckpt/hangs", f"{d}/job.log")
            p.terminate()
            code = p.wait(60)
        return code, d, os.listdir(f"{y}/shm"), subprocess.run(["pgrep", "-af", y], capture_output=True, text=True).stdout

    def test_a_job_cut_off_with_a_hung_server_leaves_nothing_and_brings_its_logs(self):
        for what, (code, d, memory, processes) in {"at its start": self.hung, "at a request": self.deaf}.items():
            with self.subTest(what):
                self.assertEqual((memory, processes), ([], ""))
                self.assertEqual((code, judge.read(f"{d}/job.rc").strip()), (3, "3"))
                self.assertIn("words.server.log", os.listdir(f"{d}/out"))
                self.assertIn("was killed", judge.read(f"{d}/job.log"))
                row = judge.judge(d)
                self.assertEqual((row["state"], row["why"]), (judge.VOID, "stopped from outside or out of time"))

    def test_logs_that_stay_on_the_node_are_void_and_leave_nothing(self):
        code, d, memory, processes = self.copy
        self.assertEqual((code, memory, processes), (3, [], ""))
        self.assertEqual((judge.judge(d)["state"], judge.judge(d)["why"]), (judge.VOID, "the logs did not come out of the node's memory"))

    def test_too_few_idle_nodes_is_a_line(self):
        self.came("idle", 0, "skipped", "3 idle kind, a run needs 4", beat=True)

    def test_no_job_leaves_the_folder_and_no_line(self):
        code, out, rows, mails, beats = self.runs["no-job"]
        self.assertEqual((code, rows, mails, beats), (0, [], "", ""), out)
        self.assertEqual(len(os.listdir(f"{self.x}/run-no-job/cluster")), 1)

    def test_a_run_beside_another_is_a_line(self):
        self.came("again", 0, "skipped", "the run before still goes", beat=True)

    def test_a_red_verus_run_is_a_line(self):
        self.came("verus", 0, "skipped", "no green main: the newest Verus run on main ended with failure", beat=True)

    def test_a_failed_build_is_a_line_and_a_mail(self):
        self.came("build", 1, "no build", "node-build.sh: error: planted", to="owner")

    def test_an_object_that_only_another_served_target_launches_is_missed_by_name(self):
        row = self.came("object", 1, "no build", "1 served manifest(s) have no object", to="owner")
        self.assertRegex(row["why"], "NOCODE [^ ]*/second.manifest code-sha256 [0-9a-f]{64}")

    def test_a_commit_off_main_is_a_line(self):
        self.came("off-main", 1, "no build", "the commit is not on main", to="owner")

    def test_a_judge_that_fails_is_a_line(self):
        self.came("judge", 1, "lost", "judge.py ended with 1", to="owner")

    def test_logs_that_do_not_come_home_are_a_line(self):
        self.came("away", 1, "lost", "its logs did not come home", to="owner")


class Port(unittest.TestCase):
    def test_a_port_in_use_is_passed_over(self):
        with open(f"{HERE}/job.sh") as f:
            text = f.read()
        function = text[text.index("free_port() {"):text.index("\n}\n", text.index("free_port() {")) + 3]
        with socket.socket() as held:
            held.bind(("127.0.0.1", 0))
            held.listen()
            port = held.getsockname()[1]
            r = subprocess.run(["bash", "-c", f"at=127.0.0.1; {function.replace('20000 + SLURM_JOB_ID % 10000', str(port)).replace('32768', '65536')}free_port"],
                               capture_output=True, text=True, check=True)
        self.assertGreater(int(r.stdout), port)


class Clock(unittest.TestCase):
    """stops.py on made-up readings, as a busy host makes real ones say other things; then one long real stop."""

    def readings(self, *steps):
        """The readings after each step of (seconds, seconds of it waited for a processor)."""
        now = waited = 0.0
        out = [(now, waited)]
        for step, wait in steps:
            now, waited = now + step, waited + wait
            out.append((now, waited))
        return out

    def test_five_stops_are_five_lines_with_their_length(self):
        honest, stop = (0.0011, 0.0), (0.021, 0.0)
        lines = list(stops.stops(self.readings(*([honest] * 10 + [stop]) * 5)))
        self.assertEqual([line.split()[0] for line in lines], ["STOP"] * 5 + ["LOOKED"])
        self.assertEqual([line.split()[2] for line in lines[:5]], ["20.0"] * 5)
        self.assertEqual(lines[0].split()[1], "0.011")

    def test_honest_steps_and_a_busy_processor_are_no_stops(self):
        steps = [(0.0011, 0.0)] * 50 + [(0.0059, 0.0), (0.021, 0.018), (0.301, 0.3)]
        self.assertEqual([line.split()[0] for line in stops.stops(self.readings(*steps))], ["LOOKED"])

    # stops.py as it is, with a dot on its output after each look.
    DOTS = f"""
import os, sys
sys.path.insert(0, {HERE!r})
import stops
real = stops.read_until_told
def told():
    for reading in real():
        yield reading
        os.write(1, b".")
stops.read_until_told = told
stops.main(sys.argv[1])
"""

    def test_a_real_stop_is_seen(self):
        """Stopped only once it looks, for 0.3 s from when Linux says that it stands (a SIGCONT takes back a SIGSTOP that a busy machine did
        not let it act on yet), and ended only once it looked again."""
        with tempfile.TemporaryDirectory() as d, \
                subprocess.Popen([sys.executable, "-I", "-c", self.DOTS, f"{d}/s"], stdout=subprocess.PIPE, bufsize=0) as p:
            self.assertEqual(p.stdout.read(1), b".")
            p.send_signal(signal.SIGSTOP)
            self.assertTrue(os.WIFSTOPPED(os.waitpid(p.pid, os.WUNTRACED)[1]))
            time.sleep(0.3)
            os.set_blocking(p.stdout.fileno(), False)
            while p.stdout.read(65536):  # the looks before the stop
                pass
            os.set_blocking(p.stdout.fileno(), True)
            p.send_signal(signal.SIGCONT)
            for _ in range(3):
                p.stdout.read(1)
            p.terminate()
            p.stdout.read()
            self.assertEqual(p.wait(), 0)
            text = judge.read(f"{d}/s")
        self.assertRegex(text, r"(?m)^STOP ")
        self.assertIsNotNone(judge.stops(text))


class Folder(unittest.TestCase):
    def test_nothing_else_lies_here(self):
        """A scratch file beside the tool would go into the repository with the next commit. A new file of the tool is added here."""
        files = {os.path.relpath(os.path.join(d, f), HERE) for d, _, names in os.walk(HERE) if not d.endswith("__pycache__") for f in names}
        logs = {f"fixtures/{run}.{which}.log" for run in ("628340", "628360") for which in ("job", "server")}
        self.assertEqual(files, logs | {"README.md", "run.sh", "on-pool.sh", "job.sh", "words.py", "trace_check.py", "stops.py", "judge.py",
                                        "reference-words.json", "test_main_on_card.py"})


class Words(unittest.TestCase):
    def test_the_list(self):
        with open(f"{HERE}/reference-words.json") as f:
            r = json.load(f)["requests"]
        self.assertEqual((len(r), sum(len(x["words"]) for x in r)), (32, WORDS))

    def test_what_differs_is_named(self):
        self.assertIsNone(words.differ([1, 2], [1, 2]))
        self.assertEqual(words.differ([1, 3], [1, 2]), "token 1 is 3, the list has 2")
        self.assertEqual(words.differ([1], [1, 2]), "1 tokens came, not 2")
        self.assertEqual(words.differ("503 full", [1]), "no answer: 503 full")

    def test_a_request_that_varies_is_held_to_its_tokens_before(self):
        self.assertIsNone(words.differ([1, 2, 9], [1, 2, 3], 2))
        self.assertEqual(words.differ([1, 9, 3], [1, 2, 3], 2), "token 1 is 9, the list has 2")
        self.assertEqual(words.differ([1, 2], [1, 2, 3], 2), "2 tokens came, not 3")
        self.assertEqual(words.differ("500 b''", [1, 2, 3], 0), "no answer: 500 b''")


if __name__ == "__main__":
    unittest.main()
