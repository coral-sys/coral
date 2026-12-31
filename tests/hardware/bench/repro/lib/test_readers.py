#!/usr/bin/env python3
"""CPU tests of what reads a run: score.py, second_score.py, accuracy.py and plot_grid.py, on made-up runs.

Every condition that score.py refuses has a planted fault here, and has to be refused by its own name alone.
Run: python3 coral/tests/hardware/bench/repro/lib/test_readers.py
"""

# bar-reads: coral/tests/hardware/bench/repro
import contextlib
import copy
import io
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER_LINES = os.path.join(os.path.dirname(HERE), "server-lines", "mi210-gemma3-27b-images.coral.txt")
sys.path.insert(0, HERE)
import accuracy  # noqa: E402
import client  # noqa: E402
import harm  # noqa: E402
import pictures  # noqa: E402
import plot_grid  # noqa: E402
import score  # noqa: E402
import second_score  # noqa: E402

LEVELS = (1, 3, 8)
SESSIONS = {"s%02d" % i: [(1000 * i + 100 * t, 5 + (i * 7 + t) % 40) for t in range(1 + i % 4)] for i in range(24)}

POOL = {(name, i): turn for name, turns in SESSIONS.items() for i, turn in enumerate(turns)}


def play(users, first_token, token, hold=1, own_end=()):
    """The requests of one level on a made-up server: `first_token` ms to the first token, `token` ms a token, the
    first `hold` tokens sent in one packet with the last of them; `own_end` answers stop 3 tokens early."""
    free = [(1000 + 0.2 * u, u) for u in range(users)]
    out = []
    for name, turns in SESSIONS.items():
        now, user = min(free)
        free.remove((now, user))
        for turn, (prompt, recorded) in enumerate(turns):
            n = recorded - 3 if (name, turn) in own_end else recorded
            times = [round(first_token + token * i, 2) for i in range(n)]
            h = min(hold, n)
            sent = round(now, 4)
            out.append({"session": name, "turn": turn, "user": user, "prompt_tokens": prompt,
                        "recorded_tokens": recorded, "prompt_sha256": "%s-%d" % (name, turn), "sent": sent,
                        "answer_tokens": n, "how": "ended" if n < recorded else "hung up", "repeated_tokens": n // 9,
                        "packets": [[times[h - 1], h]] + [[t, 1] for t in times[h:]],
                        "first_token_s": round(times[h - 1] / 1e3, 5), "end": round(sent + times[-1] / 1e3, 4)})
            now = sent + times[-1] / 1e3 + 0.002
        free.append((now, user))
    return out


def pages(server, asked=5000, found=3000):
    """The server's counters before and after a level."""
    if server == "coral":
        page = "coral:prompt_tokens %d\ncoral:prompt_tokens_cached %d\n"
        return page % (100, 10), page % (100 + asked, 10 + found)
    page = ('# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total{engine="0"} %.1f\n'
            'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} %.1f\n'
            'vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 7.0\n')
    return page % (100, 90), page % (100 + asked, 90 + asked - found)


def summarize(requests, at):
    """What an honest client writes."""
    out = {"whole": True, "context": 40960, "pool_sha256": "p", "users": at[1], "gpus": 2}
    numbers = score.measure(requests, 2, pages(at[0]))
    for name, (*folders, field) in score.SUMMARY.items():
        d = out
        for x in folders:
            d = d.setdefault(x, {})
        d[field] = numbers[name]
    return out


def runs():
    """{(server, users, start): requests}: Coral 10 ms a token, vLLM 12 ms and three tokens in its first packet."""
    out = {}
    for users in LEVELS:
        for start in (1, 2):
            slow = 1 + 0.01 * start + 0.1 * users
            out["coral", users, start] = play(users, 300 * slow, 10 * slow, own_end={("s05", 0)})
            out["vllm", users, start] = play(users, 200 * slow, 12 * slow, hold=3)
    return out


class Made(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def lay(self, played, summaries=None, name="run", **start_json):
        base = os.path.join(self.dir, name)
        for at, requests in played.items():
            server, users, start = at
            folder = os.path.join(base, server, "c%d" % users, "start%d" % start)
            os.makedirs(folder, exist_ok=True)
            about = {"deployment": "mi210-gemma3-27b-text", "side": server, "users": users, "start": start,
                     "version": "0.34.0", "start_sha256": server, "build": "served", "model": "Gemma 3 27B Instruct", "gpu_kind": "MI210", "gpus": 2, "pool_sha256": "p"}
            if at == ("vllm", 3, 2):
                about.update(start_json)
            files = {"start.json": json.dumps(about),
                     "summary.json": json.dumps((summaries or {}).get(at) or summarize(requests, at)),
                     "requests.jsonl": "".join(json.dumps(r) + "\n" for r in requests)}
            files.update(zip(("metrics.0", "metrics.1"), pages(server)))
            for file, text in files.items():
                with open(os.path.join(folder, file), "w") as f:
                    f.write(text)
        return base


class Readers(Made):
    def refused(self, played, condition, summaries=None, pool=None, **start_json):
        """The runs are refused, and by this condition alone."""
        with tempfile.TemporaryDirectory(dir=self.dir) as d:
            with self.assertRaises(score.Refused) as e:
                score.read(self.lay(played, summaries, os.path.basename(d), **start_json), pool)
        self.assertEqual({c for c, _ in e.exception.faults}, {condition}, e.exception)
        return str(e.exception)

    def test_honest_runs_are_read_and_the_numbers_are_the_made_ones(self):
        r = score.read(self.lay(runs()), POOL)
        self.assertEqual((r["model"], [x["users"] for x in r["levels"]]), ("Gemma 3 27B Instruct", list(LEVELS)))
        for level in r["levels"]:
            for k in (0, 1):
                slow = 1 + 0.01 * (k + 1) + 0.1 * level["users"]
                coral, vllm = (level[s]["starts"][k] for s in score.SERVERS)
                near = lambda a, b: self.assertLess(abs(a / b - 1), 2e-3)  # packets are written with 0.01 ms
                near(coral["user_tokens_per_s"], 100 / slow)
                near(coral["first_token_s_mean"], 0.3 * slow)
                # Three tokens in the first packet do not make vLLM look faster than its 12 ms a token.
                near(vllm["user_tokens_per_s"], 1 / (0.012 * slow))
                near(vllm["token_s_mean"], 0.012 * slow)
                self.assertEqual((coral["first_packet_tokens_mean"], vllm["first_packet_tokens_mean"]), (1, 3))
                b = level["vllm_over_coral"][k]
                near(b["token"]["by_seconds"], 1.2)
                near(b["token"]["by_request"], 1.2)
                near(b["first_token"]["by_request"], (0.2 + 0.024) / (0.3 + 0.02))
                self.assertEqual((coral["ended_sooner"], vllm["ended_sooner"]), (1, 0))
                self.assertEqual((coral["cached_tokens"], vllm["cached_tokens"]), (3000, 3000))
                computed = sum(p for turns in SESSIONS.values() for p, _ in turns) - 3000
                near(coral["level_gpu_computed_prompt_tokens_per_s"], computed / coral["level_s"] / 2)
                near(vllm["computed_prompt_tokens_an_answer_token"], computed / vllm["answer_tokens"])
        one, eight = (r["levels"][i]["coral"]["starts"][0] for i in (0, 2))
        self.assertEqual((one["busy_share"], eight["busy_share"] < 1), (1.0, True))

    def level(self, first, tokens, gap, of=20):
        """One user's level: each of `of` answers has its first token after `first` ms and four more, `tokens`[i] ms apart; `gap` ms lie between two answers."""
        out, now = [], 1000.0
        for i in range(of):
            step = tokens[i * len(tokens) // of]
            packets = [[first + step * k, 1] for k in range(5)]
            out.append({"session": "s%02d" % i, "turn": 0, "user": 0, "prompt_tokens": 10, "recorded_tokens": 5, "prompt_sha256": str(i), "sent": round(now, 4),
                        "answer_tokens": 5, "how": "hung up", "repeated_tokens": 0, "packets": packets, "first_token_s": first / 1e3,
                        "end": round(now + packets[-1][0] / 1e3, 4)})
            now += (packets[-1][0] + gap) / 1e3
        return out

    def test_the_bar_misses_one_metric_at_a_time(self):
        """vLLM: first token after 100 ms, six answers in ten at 10 ms a token and four at 30, 50 ms between two answers. Coral passes; then one thing is slow."""
        vllm = self.level(100.0, [10.0] * 6 + [30.0] * 4, 50.0)
        for name, coral in (
            (None, self.level(90.0, [9.0], 50.0)),
            (None, copy.deepcopy(vllm)),  # level is enough: 1.00 passes
            (None, self.level(90.0, [9.0] * 19 + [100.0], 50.0)),  # one answer in twenty is very late: the 90th of 100 does not see it
            ("tokens_per_s", self.level(90.0, [9.0], 500.0)),
            ("first_token_s_p50", self.level(101.0, [9.0], 50.0)),
            ("token_s_p50", self.level(90.0, [10.5], 50.0)),
            ("token_s_p90", self.level(90.0, [5.0] * 8 + [31.0] * 2, 50.0)),
        ):
            with self.subTest(name):
                b = score.bar([coral], [vllm])
                self.assertEqual((b["coral"][0]["missed"], b["coral"][0]["passes"]), ([name] if name else [], name is None), b)
                self.assertEqual("**0 of 1 levels pass.**" in score.bar_table([(1, b)]), name is not None)
        self.assertEqual({n: round(v, 6) for n, v in b["vllm"].items() if n in dict(score.BAR)},
                         {"tokens_per_s": round(100 / (20 * 0.15 - 0.05 + 12 * 0.04 + 8 * 0.12), 6), "first_token_s_p50": 0.1, "token_s_p50": 0.01, "token_s_p90": 0.03})

    def test_the_bar_takes_all_of_vllms_starts_together(self):
        """Two starts at 10 and 30 ms a token, the first laid down twice. Beside the quicker alone Coral's 19 ms would miss, beside the slower alone pass."""
        quick, slow = self.level(100.0, [10.0], 50.0), self.level(100.0, [30.0], 50.0)
        coral = self.level(90.0, [19.0], 10.0)
        b = score.bar([coral, coral], [quick, copy.deepcopy(quick), slow])
        self.assertEqual((b["vllm_starts"], len(b["coral"])), (2, 2))
        self.assertAlmostEqual(b["vllm"]["token_s_p50"], 0.02)
        self.assertEqual([round(v, 6) for v in b["vllm_least_and_most"]["token_s_p90"]], [0.01, 0.03])
        self.assertTrue(b["coral"][0]["passes"], b)
        table = score.bar_table([(1, b)])
        self.assertIn("**1 of 1 levels pass in every start.** No metric is missed.", table)
        self.assertRegex(table, r"\n\| 1 \| passes \| .* \| 1\.053, 1\.053 \| 1\.579, 1\.579 \| 2; .*; 10\.0 to 30\.0; 10\.0 to 30\.0 \|\n$")
        one_late = score.bar([coral, self.level(90.0, [19.0], 500.0)], [quick, slow])
        self.assertRegex(score.bar_table([(1, one_late)]), r"^\*\*0 of 1 levels pass in every start\.\*\* Missed, by the number of users: tokens a second 0\.[0-9]+ at 1\.\n")
        self.assertIn("| **misses in 1 of 2 starts** |", score.bar_table([(1, one_late)]))
        for alone, passes in ((quick, False), (slow, True)):
            self.assertEqual(score.bar([coral], [alone])["coral"][0]["passes"], passes)

    def test_the_time_a_token_is_the_one_of_vllms_benchmark(self):
        """Three tokens in the first packet and two behind it, 20 ms apart: 40 ms over four, not over two; and percentiles by the line between two ranks."""
        def server(steps, first):
            return [{**r, "packets": [[100.0, first]] + [[100.0 + 20.0 * step * (k + 1), 1] for k in range(5 - first)]} for r, step in zip(self.level(100.0, [10.0], 50.0, len(steps)), steps)]
        three, one = server([1, 1], 3), server([1, 1], 1)
        both = score.four([three])
        self.assertEqual([round(both[n], 9) for n in ("token_s_p50", "behind_s_p50")], [0.01, 0.02])
        b = score.bar([three], [one])
        self.assertEqual([round(b["coral"][0]["over_vllm"][n], 6) for n in ("token_s_p50", "behind_s_p50")], [2, 1])
        self.assertIn("by over 1 %: p50 at 8: 1.000; p90 at 8: 1.000.", score.bar_table([(8, b)]))
        self.assertNotIn("by over 1 %", score.bar_table([(8, score.bar([one], [one]))]))
        four = score.four([server([1, 2, 3, 4], 1)])  # 20, 40, 60 and 80 ms: half way is 50, nine tenths of the way 74
        self.assertEqual([round(four[n], 9) for n in ("token_s_p50", "token_s_p90")], [0.05, 0.074])
        self.assertEqual([score.percentile(v, 9) for v in ([], [7], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])], [None, 7, 10])

    def test_a_miss_never_reads_as_one(self):
        self.assertEqual([score.ratio(v) for v in (1.0, 1.0004, 0.9994, 0.9996, 0.99996, None)], ["1.000", "1.000", "0.999", "0.9996", "0.99996", "-"])
        vllm = self.level(100.0, [10.0], 50.0)
        self.assertIn("first token p50 0.9996 at 1.", score.bar_table([(1, score.bar([self.level(100.04, [9.0], 50.0)], [vllm]))]))

    def test_the_second_reader_finds_the_bar_again(self):
        """And says so of one number of it that was changed."""
        run = self.lay(runs())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual((score.main([run]), second_score.main(run)), (0, 0))
        with open(run + "/scores.json") as f:
            r = json.load(f)
        r["levels"][1]["bar"]["coral"][1]["over_vllm"]["token_s_p90"] *= 1.001
        r["levels"][2]["bar"]["vllm"]["long_first_token_s_max"] *= 1.001
        with open(run + "/scores.json", "w") as f:
            json.dump(r, f)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(second_score.main(run), 1)
        self.assertRegex(said.getvalue(), "READERS DIFFER in 2 of [0-9]+ numbers\n  c3, the bar: coral.1.token_s_p90 .*\n  c8, the bar: vllm.long_first_token_s_max ")

    def test_the_waits_that_the_bar_does_not_see(self):
        """Long is what a request adds to its session: 9,000 tokens, then 8,192 more and 8,193 more; the first and the last are."""
        def server(*waits):
            return [{**r, "session": "s", "turn": i, "prompt_tokens": n, "packets": [[ms, 1], [ms + 10.0, 4]]}
                    for i, (r, n, ms) in enumerate(zip(self.level(100.0, [10.0], 9000.0, 3), (9000, 17192, 25385), waits))]
        b = score.bar([server(100.0, 200.0, 600.0)], [server(200.0, 200.0, 200.0), server(400.0, 200.0, 200.0)])
        self.assertEqual(b["long_requests"], 2)
        self.assertEqual([round(b["coral"][0]["measured"][n], 6) for n, _ in score.WAITS[:3]], [0.3, 0.35, 0.6])
        self.assertEqual([round(b["vllm"][n], 6) for n, _ in score.WAITS[:3]], [round(1.4 / 6, 6), 0.25, 0.3])  # its longest: the mean of 0.2 and 0.4
        self.assertIn("| 1 | 2 | 0.23 s; **0.778** | 0.25 s; **0.714** | 0.30 s; **0.500** |", score.waits_table([(1, b)]))
        self.assertNotIn("first_token_s_mean", b["coral"][0]["missed"])  # they judge nothing

    def order(self, starts, name):
        """A run of 40 sessions of one request, 12 of them long; `starts`: the ms to the first token of a short one and of a long one, start by start."""
        played = {}
        for server, each in (("coral", starts), ("vllm", ((100.0, 1000.0),) * len(starts))):
            for k, (short, long_) in enumerate(each, 1):
                now, rows = 1000.0, []
                for i in range(40):
                    wait = long_ if i % 10 < 3 else short
                    rows.append({"session": "s%02d" % i, "turn": 0, "user": 0, "prompt_tokens": 20000 if i % 10 < 3 else 500, "recorded_tokens": 5,
                                 "prompt_sha256": "%d" % i, "sent": round(now, 4), "answer_tokens": 5, "how": "hung up", "repeated_tokens": 0,
                                 "packets": [[wait + 10.0 * j, 1] for j in range(5)], "first_token_s": wait / 1e3, "end": round(now + (wait + 40.0) / 1e3, 4)})
                    now += (wait + 50.0) / 1e3
                played[server, 1, k] = rows
        run = self.lay(played, name=name)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual((score.main([run]), second_score.main(run)), (0, 0))
        return run

    def test_an_order_that_lets_the_long_ones_stand_is_harm(self):
        """Its short requests are answered sooner, so the bar's first token and time a token pass; its long ones wait 1.5 times as long as main's and vLLM's."""
        main = self.order([(100.0, 1000.0)] * 2, "main")

        def said(new, code):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(harm.main([new, main]), code, out.getvalue())
            return out.getvalue()

        late = self.order([(50.0, 1500.0)] * 2, "late")
        with open(late + "/scores.json") as f:
            self.assertEqual(json.load(f)["levels"][0]["bar"]["coral"][0]["missed"], ["tokens_per_s"])
        self.assertTrue(said(late, 1).startswith("**HARM:** first token, mean at 1; the same, long requests at 1; longest wait, long requests at 1; the level's seconds at 1.\n"))
        self.assertTrue(said(self.order([(100.0, 1000.0)] * 2, "same"), 0).startswith("**No harm** at 1 users."))
        self.assertIn("| 1 | the same, long requests | fine | 1.03 | 1.00 | 1.00 | 6 % |", said(self.order([(100.0, 1030.0)] * 2, "near"), 0))
        self.assertTrue(said(self.order([(100.0, 1070.0)] * 2, "far"), 1).startswith("**HARM:** first token, mean at 1; the same, long requests at 1; longest wait, long requests at 1; the level's seconds at 1.\n"))
        main = self.order([(100.0, 700.0)] * 2, "main")  # over main's 0.70 s and not over vLLM's 1.00 is told
        self.assertIn("| 1 | the same, long requests | over main | 0.90 | 0.70 | 1.00 | 6 % |", said(self.order([(100.0, 900.0)] * 2, "between"), 0))
        main = self.order([(100.0, 1000.0), (100.0, 1600.0)], "main")  # main's own starts lie 60 % apart: 1.5 s says nothing
        self.assertIn("| 1 | the same, long requests | fine | 1.50 | 1.26 | 1.00 | 60 % |", said(self.order([(100.0, 1500.0)] * 2, "apart"), 0))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(harm.main([late]), 2)
        main = self.order([(100.0, 1000.0)] * 2, "main")  # nine long ones are too few to judge, and the first line says so
        with open(late + "/scores.json") as f:
            r = json.load(f)
        r["levels"][0]["bar"]["long_requests"] = 9
        with open(late + "/scores.json", "w") as f:
            json.dump(r, f)
        self.assertIn("; the level's seconds at 1; long requests **not judged** at 1, under 10 of them.\n", said(late, 1))
        self.assertNotIn("the same, long requests at 1", said(late, 1))
        same = self.order([(100.0, 1000.0)] * 2, "same")
        with open(same + "/scores.json") as f:
            r = json.load(f)
        r["levels"][0]["bar"]["long_requests"] = 9
        with open(same + "/scores.json", "w") as f:
            json.dump(r, f)
        self.assertTrue(said(same, 0).startswith("**No harm** at 1 users; long requests **not judged** at 1, under 10 of them."))

    def test_where_nothing_is_compared_it_is_no_verdict(self):
        """Exit 1 is harm alone. A run that is not there, one of an older form, both of an older form, no level in common: 2."""
        def changed(name, change):
            run = self.lay(runs(), name=name)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(score.main([run]), 0)
            with open(run + "/scores.json") as f:
                r = json.load(f)
            change(r)
            with open(run + "/scores.json", "w") as f:
                json.dump(r, f)
            return run

        def older(r):
            r["schema"] = "coral-repro-scores/2"
            for level in r["levels"]:
                for start in level["bar"]["coral"]:
                    del start["measured"]

        whole, old, older_too = changed("whole", lambda r: None), changed("old", older), changed("older", older)
        other = changed("other", lambda r: [level.update(users=level["users"] + 100) for level in r["levels"]])
        cut = changed("cut", lambda r: None)
        with open(cut + "/scores.json", "w") as f:
            f.write('{"schema": ')
        for new, main, why in ((whole, self.dir + "/nowhere", "has no scores that can be read"), (whole, old, "of the form coral-repro-scores/2"),
                               (old, older_too, "of the form coral-repro-scores/2"), (cut, whole, "has no scores that can be read"),
                               (whole, other, "no level was played by both")):
            with self.subTest(why), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(harm.main([new, main]), 2)
                self.assertRegex(out.getvalue(), "^NOT COMPARED: .*" + why)

    def test_a_load_without_long_requests_says_so(self):
        run = self.order([(100.0, 1000.0)] * 2, "short")
        for start in ("coral", "vllm"):
            for k in (1, 2):
                path = "%s/%s/c1/start%d/requests.jsonl" % (run, start, k)
                with open(path) as f:
                    rows = [dict(json.loads(line), prompt_tokens=500) for line in f]
                with open(path, "w") as f:
                    f.write("".join(json.dumps(r) + "\n" for r in rows))
                with open(os.path.dirname(path) + "/summary.json", "w") as f:
                    json.dump(summarize(rows, (start, 1, k)), f)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual((score.main([run]), second_score.main(run), harm.main([run, run])), (0, 0, 0))
        self.assertIn("**No harm** at 1 users; long requests **not judged** at 1, under 10 of them.\n", out.getvalue())
        self.assertIn("| 1 | the same, long requests | none | - | - | - | - |", out.getvalue())

    def test_the_window_counts_by_hand(self):
        def ask(user, sent, packets, prompt=100):
            n = sum(k for _, k in packets)
            return {"session": "s%d" % user, "turn": 0, "user": user, "prompt_tokens": prompt, "recorded_tokens": 9,
                    "sent": sent, "answer_tokens": n, "how": "ended", "repeated_tokens": 0, "packets": packets}
        # Both are busy from 1 s to 5 s. In it: 2 of user 0's tokens (at 2 and 5 s) and 3 of user 1's, and one prompt.
        q = [ask(0, 0.0, [[500, 1], [2000, 1], [5000, 1]]), ask(1, 1.0, [[2000, 3], [7000, 2]], 40)]
        m = score.measure(q, 2, ("", ""))
        self.assertEqual((m["window_s"], m["window_answer_tokens"], m["window_prompt_tokens"]), (4.0, 5, 40))
        self.assertEqual((m["window_gpu_answer_tokens_per_s"], m["window_gpu_tokens_per_s"]), (5 / 8, 45 / 8))
        self.assertEqual((m["level_s"], m["level_gpu_answer_tokens_per_s"], m["busy_share"]), (8.0, 0.5, 0.5))
        self.assertEqual((m["user_tokens_per_s"], m["token_s_mean"]), (4 / 9.5, (2.25 + 2.5) / 2))
        self.assertIsNone(m["cached_tokens"])
        for name, value in second_score.recount(self.folder(q), 2).items():
            self.assertEqual(value if value is None else float(value), m[name], name)

    def folder(self, requests):
        for file, text in (("requests.jsonl", "".join(json.dumps(r) + "\n" for r in requests)), ("metrics.0", ""),
                           ("metrics.1", "")):
            with open(os.path.join(self.dir, file), "w") as f:
                f.write(text)
        return self.dir

    def test_two_users_packets_on_one_instant_at_the_windows_end(self):
        """32 users get the tokens of one step at once. By doubles of this size half of them would fall out."""
        def ask(user, sent, *ms):
            return {"session": "s%d" % user, "turn": 0, "user": user, "prompt_tokens": 10, "recorded_tokens": 3,
                    "prompt_sha256": "", "sent": sent, "answer_tokens": 3, "how": "hung up", "repeated_tokens": 0,
                    "first_token_s": ms[0] / 1e3, "end": round(sent + ms[-1] / 1e3, 4), "packets": [[t, 1] for t in ms]}
        parted = 0
        for i in range(50):
            t = 1798585221 + i / 1e4
            # User 0 is through 400.01 ms behind t; one packet of each other user comes at the same instant.
            q = [ask(0, t, 100.0, 200.0, 400.01)]
            q += [ask(u, round(t + u / 1e4, 4), 150.0, round(400.01 - u / 10, 2), 900.0) for u in range(1, 32)]
            m = score.measure(q, 1, ("", ""))
            self.assertEqual((m["window_answer_tokens"], m["window_prompt_tokens"]), (3 + 2 * 31, 320))
            again = second_score.recount(self.folder(q), 1)
            self.assertEqual({k: v if v is None else float(v) for k, v in again.items()}, {
                k: v if v is None else float(v) for k, v in m.items()})
            s = {"whole": True, **client.summary(q, 32, 1)}
            parted += s["all_users_busy"]["answer_tokens"] != 65
            self.assertEqual(score.summary_faults("here", s, q, m), [])  # the client's doubles are borne
            s["all_users_busy"]["answer_tokens"] = 65 - 33  # but no more than what stands on the edge
            self.assertEqual([c for c, _ in score.summary_faults("here", s, q, m)], ["summary-differs"])
        self.assertGreater(parted, 0)  # the case is a real one

    def test_a_packet_exactly_two_ms_behind_the_first(self):
        """It belongs to the first packet. A client that reckons in doubles may leave it out: 5.13 - 3.13 is over 2."""
        q = play(1, 100, 10)
        for i, r in enumerate(q):
            a = round(3 + i / 100, 2)
            r["packets"] = [[a, 1], [round(a + 2, 2), 1], *([t, n] for t, n in r["packets"][2:])]
        m = score.measure(q, 1, ("", ""))
        self.assertEqual(m["first_packet_tokens_mean"], 2)
        self.assertEqual(second_score.recount(self.folder(q), 1)["first_packet_tokens_mean"], 2)
        s = summarize(q, ("coral", 1, 1))
        in_doubles = [2 if r["packets"][1][0] - r["packets"][0][0] <= 2 else 1 for r in q]
        self.assertTrue(1 in in_doubles and 2 in in_doubles)  # the case is a real one
        behind = [r["answer_tokens"] - n for r, n in zip(q, in_doubles)]
        seconds = [(r["packets"][-1][0] - r["packets"][0][0]) / 1e3 for r in q]
        s["one_user"].update(tokens_in_the_first_packet=sum(in_doubles) / len(q), tokens_per_s=sum(behind) / sum(seconds))
        s["one_user"]["seconds_a_token_by_request"].update(mean=sum(t / n for t, n in zip(seconds, behind)) / len(q))
        numbers = score.measure(q, 2, pages("coral"))
        self.assertEqual(score.summary_faults("here", s, q, numbers), [])
        s["one_user"]["tokens_in_the_first_packet"] = 0.9
        self.assertEqual([c for c, _ in score.summary_faults("here", s, q, numbers)], ["summary-differs"])

    def test_the_clients_own_summary_says_the_same(self):
        for at, requests in runs().items():
            want = {"whole": True, **client.summary(requests, at[1], 2)}
            want["prompt_tokens_by_the_server"] = dict(zip(("asked", "found_in_the_cache"), (
                b - a for a, b in zip(*map(client.cached, pages(at[0]))))))
            self.assertEqual(score.summary_faults("here", want, requests, score.measure(requests, 2, pages(at[0]))), [])

    def test_a_packet_that_comes_within_two_ms_belongs_to_the_first(self):
        q = play(1, 100, 10)
        for r in q:
            r["packets"] = [[100.0, 1], [101.5, 1], *([t, n] for t, n in r["packets"][2:])]
        m = score.measure(q, 1, ("", ""))
        self.assertEqual(m["first_packet_tokens_mean"], 2)
        self.assertEqual(second_score.recount(self.folder(q), 1)["first_packet_tokens_mean"], 2)

    def test_missing_files_and_levels(self):
        played = runs()
        del played["vllm", 8, 2]
        self.assertIn("vllm/c8/start2", self.refused(played, "run-incomplete"))
        base = self.lay(runs())
        os.remove(os.path.join(base, "coral", "c3", "start1", "metrics.1"))
        with self.assertRaises(score.Refused) as e:
            score.read(base)
        self.assertEqual(e.exception.faults[0][0], "run-incomplete")
        with self.assertRaises(score.Refused):
            score.read(os.path.join(self.dir, "nothing"))

    def test_a_server_that_dies_in_a_level(self):
        played = runs()
        summaries = {at: summarize(q, at) for at, q in played.items()}
        for r in played["vllm", 3, 1][20:]:
            r.update(error="connection refused", packets=[], answer_tokens=0)
        self.assertIn("connection refused", self.refused(played, "request-failed", summaries))

    def test_a_level_that_lacks_a_session(self):
        played = runs()
        played["coral", 3, 2] = [r for r in played["coral", 3, 2] if r["session"] != "s07"]
        self.assertIn("c3/start2: 4 requests, first s07 turn 0", self.refused(played, "session-missing"))
        self.refused(runs(), "session-missing", pool={**POOL, ("s99", 0): (10, 10)})  # a request that nobody played
        played = runs()
        for at in played:  # the last turn of one session, missing everywhere, is seen by the pool alone
            played[at] = [r for r in played[at] if r["session"] != "s00"]
        self.refused(played, "session-missing", pool=POOL)
        self.refused(runs(), "prompt-differs", pool={**POOL, ("s02", 1): (2100, 99)})

    def test_a_prompt_that_differs_between_the_servers(self):
        for field, value in (("prompt_sha256", "another"), ("prompt_tokens", 1001), ("recorded_tokens", 13)):
            played = runs()
            r = next(r for r in played["vllm", 8, 1] if (r["session"], r["turn"]) == ("s01", 0))
            self.assertEqual((r["prompt_tokens"], r["recorded_tokens"]), (1000, 12))
            r[field] = value
            if field == "recorded_tokens":
                r["how"] = "ended"
            self.assertIn("s01 turn 0", self.refused(played, "prompt-differs"))

    def test_a_broken_order(self):
        played = runs()
        q = played["coral", 3, 1]
        r = next(r for r in q if r["session"] == "s03" and r["turn"] == 1)
        r["sent"] -= 0.1  # asked before the answer before it was whole
        self.refused(played, "order-broken")
        played = runs()
        q = played["coral", 3, 1]
        a, b = (next(r for r in q if r["session"] == "s03" and r["turn"] == t) for t in (0, 1))
        b["sent"] = a["sent"]  # the later request first, and the earlier one behind its answer
        a["sent"] = score.last(b) / score.TICKS_S + 0.002
        self.refused(played, "order-broken")

    def test_tokens_and_lengths(self):
        played = runs()
        played["vllm", 1, 1][4]["answer_tokens"] = 2048  # a client that books the ceiling
        self.refused_with(played, "tokens-differ")
        played = runs()
        p = played["vllm", 1, 1][4]["packets"]
        p[1], p[2] = p[2], p[1]
        self.refused(played, "tokens-differ")
        played = runs()
        r = played["vllm", 1, 1][4]
        r["packets"].pop()
        r["answer_tokens"] -= 1  # hung up on one token early
        self.refused(played, "length-wrong")

    def test_times_that_another_client_wrote(self):
        played = runs()
        played["vllm", 1, 1][4]["packets"][1][0] += 0.004
        self.refused(played, "times-too-fine")
        played = runs()
        played["vllm", 1, 1][4]["sent"] += 0.000004
        self.refused(played, "times-too-fine")

    def refused_with(self, played, condition):
        """Refused, this condition among the names."""
        with self.assertRaises(score.Refused) as e:
            score.read(self.lay(played, name="with"))
        self.assertIn(condition, {c for c, _ in e.exception.faults})

    def test_a_summary_that_times_the_first_packet(self):
        played = runs()
        at = ("vllm", 3, 1)
        s = summarize(played[at], at)
        p = [(r["answer_tokens"] - 1, (r["packets"][-1][0] - r["packets"][0][0]) / 1e3) for r in played[at]]
        s["one_user"]["tokens_per_s"] = sum(n for n, _ in p) / sum(t for _, t in p)
        self.refused(played, "first-packet-timed", {at: s})
        s = summarize(played[at], at)
        s["one_user"]["seconds_a_token_by_request"]["mean"] = sum(t / n for n, t in p) / len(p)
        self.refused(played, "first-packet-timed", {at: s})

    def test_a_summary_that_does_not_follow_from_its_requests(self):
        played = runs()
        at = ("coral", 8, 2)
        for path, value in ((("answer_tokens",), 1), (("users",), 12), (("gpus",), 1), (("one_user", "tokens_per_s"), 9.0),
                            (("all_users_busy", "answer_tokens_per_s_per_gpu"), None), (("pool_sha256",), "q"),
                            (("prompt_tokens_by_the_server",), None)):
            s = summarize(played[at], at)
            d = s
            for name in path[:-1]:
                d = d[name]
            d[path[-1]] = value
            self.refused(played, "summary-differs", {at: s})
        self.refused(played, "run-incomplete", {at: {"whole": False, "failed": ["x"], "context": 40960}})

    def test_starts_of_two_kinds(self):
        for field, value in (("start_sha256", "changed"), ("version", "0.33.0"), ("gpu_kind", "H100"), ("users", 8), ("model", "M"),
                             ("deployment", "another"), ("version", None)):
            self.assertIn("vllm/c3/start2", self.refused(runs(), "start-differs", **{field: value}))
        two = self.lay(runs())
        with open(two + "/coral/c3/start1/start.json") as f:
            changed = {**json.load(f), "build": "unverified test build"}
        with open(two + "/coral/c3/start1/start.json", "w") as f:
            json.dump(changed, f)
        with self.assertRaisesRegex(score.Refused, "start-differs: build: .*coral/c3/start1 has unverified"):
            score.read(two)
        played = runs()
        at = ("vllm", 1, 1)
        self.refused(played, "start-differs", {at: {**summarize(played[at], at), "context": 32768}})

    def second(self, base):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = second_score.main(base)
        return code, said.getvalue()

    def test_the_second_reader_finds_every_number_again_and_catches_a_wrong_one(self):
        base = self.lay(runs())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(score.main([base]), 0)
        code, said = self.second(base)
        self.assertEqual((code, "numbers of 12 starts found again" in said), (0, True), said)
        path = os.path.join(base, "scores.json")
        with open(path) as f:
            honest = json.load(f)
        level = honest["levels"][1]
        self.assertLess(set(score.SUMMARY), set(level["coral"]["mean"]))
        numbers = [(level["coral"]["starts"][1], n) for n in ("user_tokens_per_s", "token_s_p99", "cached_tokens",
                                                             "window_gpu_answer_tokens_per_s")]
        numbers += [(level["vllm"]["mean"], "first_token_s_median"), (level["vllm_over_coral"][0]["token"], "by_request")]
        for place, name in numbers:  # any one number, off by a thousandth
            was = place[name]
            place[name] = was * 1.001 + (was == 0)
            with open(path, "w") as f:
                json.dump(honest, f)
            place[name] = was
            code, said = self.second(base)
            self.assertEqual((code, "READERS DIFFER in 1 of" in said, name in said), (1, True, True), (name, said))
        del honest["levels"][2]
        with open(path, "w") as f:
            json.dump(honest, f)
        self.assertIn("scores.json has 8 starts, the folder 12", self.second(base)[1])

    def test_the_second_reader_shares_no_code(self):
        with open(second_score.__file__) as f:
            names = {line.split()[1] for line in f if line.startswith(("import ", "from "))}
        self.assertEqual(names, {"glob", "json", "os", "sys", "concurrent.futures", "fractions", "statistics"})

    def test_every_condition_has_its_planted_fault(self):
        with open(os.path.abspath(__file__)) as f:
            text = f.read()
        for condition in score.CONDITIONS:
            self.assertRegex(text, r'refused(_with)?\([^\n]*"%s"|faults\[0\]\[0\], "%s"' % (condition, condition))

    def test_the_command_writes_both_files_or_none(self):
        base = self.lay(runs())
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(score.main([base]), 0)
            with open(os.path.join(base, "scores.md")) as f:
                rows = [line for line in f if line.startswith("|")]
            played = runs()
            played["vllm", 1, 1].pop()
            self.assertEqual(score.main([self.lay(played)]), 1)  # over the scores of the run before
        self.assertIn("scored 12 starts at 3 levels\nREFUSED session-missing", said.getvalue())
        self.assertFalse(os.path.exists(os.path.join(base, "scores.json")))
        self.assertFalse(os.path.exists(os.path.join(base, "scores.md")))
        self.assertEqual(len(rows), 2 + 6 + 2 + 3 + 2 + 3 + 2 + 6)
        for table in (rows[:8], rows[8:13], rows[13:18], rows[18:]):
            self.assertEqual(len({line.count("|") for line in table}), 1)


class Plot(Made):
    def draw(self, *scores, cols=3):
        with tempfile.TemporaryDirectory(dir=self.dir) as out:
            for i, r in enumerate(scores):
                os.mkdir(os.path.join(out, "d%d" % i))
                with open(os.path.join(out, "d%d" % i, "scores.json"), "w") as f:
                    json.dump(r, f)
            with contextlib.redirect_stdout(io.StringIO()):
                plot_grid.main([out, "--cols", str(cols)])
            with open(os.path.join(out, "grid.svg")) as f, open(os.path.join(out, "grid.html")) as g:
                return f.read(), g.read()

    def test_a_grid_holds_every_level_of_both_servers(self):
        a = score.read(self.lay(runs()))
        b = {**copy.deepcopy(a), "model": "N"}
        svg, page = self.draw(a, b)
        tree = ET.fromstring(svg)
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(len(tree.findall(".//%sg" % ns)), 2)
        self.assertEqual(len(tree.findall(".//%scircle" % ns)), 2 * 2 * 2 * len(LEVELS))  # two plots a panel
        lines = [x for x in tree.iter(ns + "polyline")]
        self.assertEqual([len(x.get("points").split()) for x in lines], [len(LEVELS)] * 8)  # no level is left out
        self.assertNotIn('fill="white" stroke', svg)  # and none is hollow
        self.assertIn("Speed for one user (tokens/s, log scale)", svg)
        self.assertEqual(page.count("<td>Coral, verified</td>"), 2 * len(LEVELS))
        self.assertNotIn("dasharray", svg)

    def test_an_unverified_build_is_named_and_drawn_otherwise(self):
        r = score.read(self.lay(runs()))
        self.assertIn("Coral here is a verified build", score.tables(r))
        r["build"]["coral"] = "unverified test build"
        self.assertIn("**Coral here is an unverified test build**", score.tables(r))
        svg, page = self.draw(r)
        self.assertEqual(svg.count("dasharray"), 3)  # its two lines and its key in the legend, not vLLM's
        self.assertEqual(svg.count('fill="white" stroke'), 2 * len(LEVELS))
        self.assertEqual(svg.count(">Coral, unverified test build<"), 1)
        self.assertEqual(page.count("<td>Coral, unverified test build</td>"), len(LEVELS))
        svg, _ = self.draw({**r, "dry_run": True})
        self.assertIn("DRY RUN, stand-in servers", svg)

    def test_what_cannot_be_drawn_is_refused(self):
        r = score.read(self.lay(runs()))
        with self.assertRaisesRegex(SystemExit, "two deployments have one title"):
            self.draw(r, r)
        with self.assertRaisesRegex(SystemExit, "no scores.json"):
            self.draw()
        bad = copy.deepcopy(r)
        bad["levels"][1]["vllm"]["starts"][0]["window_gpu_answer_tokens_per_s"] = None
        with self.assertRaisesRegex(ValueError, "at 3 users"):
            self.draw(bad)
        with self.assertRaisesRegex(ValueError, "schema"):
            self.draw({**r, "schema": "other"})

    def test_the_words_under_a_panel(self):
        r = {**score.read(self.lay(runs())), "note": "Words of the pin file."}
        self.assertEqual(" ".join(plot_grid.under(r)), "Mean of 2 starts a side. The servers compute 516 to 518 prompt tokens for one answer token. "
                         "Words of the pin file.")
        for level in r["levels"]:
            for server in score.SERVERS:
                del level[server]["starts"][1]
        svg, page = self.draw(r)
        self.assertIn(">One start a side. The servers", svg)
        self.assertIn("One start a side. The servers", page)
        with self.assertRaisesRegex(ValueError, "five lines"):
            self.draw({**r, "note": "word " * 90})
        for level in r["levels"]:
            level["vllm"]["mean"]["computed_prompt_tokens_an_answer_token"] = None
        self.assertEqual(plot_grid.under(r), ["One start a side. Words of the pin file."])
        self.assertEqual(self.draw(r)[0].count("<polyline"), 2)  # no small plot of what a server does not count

    def test_what_is_known_of_the_answers(self):
        r = score.read(self.lay(runs()))
        self.assertIn("Nobody has scored these answers", self.draw(r)[1])
        found = {"word": "GREEN", "red": [], "furthest": {"coral": 0.157, "vllm": 0.386}, "limits": [
            {"limit": 1.0, "coral": {"over": 0, "tokens": 22092}, "vllm": {"over": 3, "tokens": 15599}}]}
        self.assertEqual(plot_grid.accuracy({"accuracy": found}), "Answers scored against the reference model, 22,092 tokens "
                         "of Coral and 15,599 of vLLM: no difference between the servers was found. Tokens over 1 nat under "
                         "its best: 0 and 3; the furthest 0.16 and 0.39.")
        found.update(word="RED", red=["tokens-under-1"])
        self.assertIn("RED: tokens-under-1.", plot_grid.accuracy({"accuracy": found}))

    def test_the_legend_lies_above_every_point(self):
        r = score.read(self.lay(runs()))
        for level in r["levels"]:  # points in every corner, at the top right too
            for server in score.SERVERS:
                for s in [level[server]["mean"], *level[server]["starts"]]:
                    s["window_gpu_answer_tokens_per_s"] = 100.0
        r["build"]["coral"] = "unverified test build"
        tree = ET.fromstring(self.draw(r)[0])
        ns = "{http://www.w3.org/2000/svg}"
        legend = [t for t in tree.iter(ns + "text") if t.get("class") == "legend"]
        self.assertEqual([t.text for t in legend], ["Coral, unverified test build", "vLLM"])
        top = min(float(c.get("cy")) - 4 for c in tree.iter(ns + "circle"))
        self.assertLess(max(float(t.get("y")) for t in legend), top)
        first, second = (float(t.get("x")) for t in legend)
        self.assertGreater(second - 24 - first, 6 * len(legend[0].text))  # and the two do not meet

    def test_labels_that_would_meet_are_moved_apart(self):
        self.assertEqual(plot_grid.apart([10, 50, 90]), {10: 10, 50: 50, 90: 90})
        self.assertEqual(plot_grid.apart([54, 50]), {50: 45, 54: 59})
        places = sorted(plot_grid.apart([50, 52, 54, 60]).values())
        self.assertTrue(all(b - a > 13.9 for a, b in zip(places, places[1:])), places)

    def test_the_page_says_where_coral_is_behind(self):
        r = score.read(self.lay(runs()))
        for level in r["levels"]:
            level["vllm"]["mean"].update({k: level["coral"]["mean"][k] for k in (
                "first_token_s_mean", "first_token_s_median", "first_token_s_p99", "window_gpu_answer_tokens_per_s",
                "token_s_p99", "request_s_mean", "request_s_p99")})
        self.assertEqual(plot_grid.behind(r), "Coral is behind in no number of this table.")
        r["levels"][1]["vllm"]["mean"]["first_token_s_mean"] = r["levels"][1]["coral"]["mean"]["first_token_s_mean"] / 1.02
        r["levels"][0]["vllm"]["mean"]["user_tokens_per_s"] = 2 * r["levels"][0]["coral"]["mean"]["user_tokens_per_s"]
        self.assertRegex(plot_grid.behind(r), r"^Coral is behind in: speed for one user at 1 user \(.* for .*\); mean first "
                         r"token at 3 users \(.* s for .* s\)\.$")
        self.assertIn("Coral is behind in: speed for one user", self.draw(r)[1])
        r["levels"][2]["coral"]["mean"]["token_s_p99"] = 0.189
        r["levels"][2]["vllm"]["mean"]["token_s_p99"] = 0.137
        self.assertIn("; 99th of 100 times a token at 8 users (189 ms for 137 ms).", plot_grid.behind(r))

    def test_the_page_as_markdown_has_the_same_cells(self):
        r = score.read(self.lay(runs()))
        lines = plot_grid.markdown([r]).splitlines()
        table = [line for line in lines if line.startswith("|")][:2 + 2 * len(LEVELS)]
        self.assertIn(score.bar_table([(x["users"], x["bar"]) for x in r["levels"]]), "\n".join(lines) + "\n")
        self.assertEqual({line.count("|") for line in table}, {len(plot_grid.HEAD) + 1})
        cells = [tuple(c.strip() for c in line.strip("|").split("|")) for line in table[2:]]
        self.assertEqual(cells, list(plot_grid.rows(r)))
        self.assertEqual(len(cells), 2 * len(LEVELS))
        for cell in {c for row in cells for c in row}:
            self.assertIn("<td>%s</td>" % cell, plot_grid.table(r))
        self.assertEqual(lines[0], "## Gemma 3 27B Instruct, 2 MI210s")
        self.assertNotIn("![", "".join(lines))

    def test_ticks_are_round_and_hold_the_largest_value(self):
        self.assertEqual(plot_grid.ticks(87), [0, 20, 40, 60, 80, 100])
        self.assertEqual(plot_grid.ticks(0.9), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(plot_grid.ticks(1200), [0, 250, 500, 750, 1000, 1250])
        self.assertEqual(plot_grid.log_ticks(3.1, 290), [5, 10, 20, 50, 100, 200])
        self.assertEqual(plot_grid.log_ticks(0.9, 5), [1, 1.5, 2, 3, 4, 5])
        self.assertEqual(plot_grid.log_ticks(11, 57), [15, 20, 30, 40, 50])


class Accuracy(Made):
    def made(self, sessions=30, tokens=400):
        """Two servers, one level, one start: answers of random tokens, a few of them 0.05 nats under the best."""
        rng = random.Random(7)
        answers = {}
        for server in accuracy.SERVERS:
            for i in range(sessions):
                answers[server, "s%02d" % i] = {
                    "server": server, "users": 8, "start": 1, "session": "s%02d" % i, "turn": 0,
                    "tokens": [rng.randrange(50000) for _ in range(tokens)], "best_logprob": [-0.1] * tokens,
                    "logprob": [-0.15 if rng.random() < 0.02 else -0.1 for _ in range(tokens)]}
        return answers

    def judge(self, answers, scores=None, limits=(1.0, 0.25), most_harmed=1):
        for server in accuracy.SERVERS:
            folder = os.path.join(self.dir, server, "c8", "start1")
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "answers.jsonl"), "w") as f:
                f.writelines(json.dumps([a["session"], a["turn"], a["tokens"]]) + "\n"
                             for (s, _), a in answers.items() if s == server)
        path = os.path.join(self.dir, "scores.jsonl")
        with open(path, "w") as f:
            f.writelines(json.dumps(a) + "\n" for a in (scores or answers).values())
        return accuracy.judge(self.dir, path, limits, most_harmed)

    def test_equal_servers_and_one_far_token_are_green(self):
        answers = self.made()
        self.assertEqual((self.judge(answers)["word"], self.judge(answers)["red"]), ("GREEN", []))
        answers["coral", "s03"]["logprob"][9] = -20.0
        self.assertEqual(self.judge(answers)["word"], "GREEN")

    def test_tokens_far_under_the_best(self):
        for nats, names in ((1.5, ["tokens-under-1", "tokens-under-0.25"]), (0.4, ["tokens-under-0.25"])):
            answers = self.made()
            for i in range(30):
                answers["coral", "s%02d" % i]["logprob"][200] -= nats
            r = self.judge(answers)
            self.assertEqual((r["word"], r["red"]), ("RED", names))
        self.assertEqual(self.judge(answers, limits=(1.0,))["word"], "GREEN")  # 0.25 is told, not judged

    def test_the_same_tokens_of_vllm_are_no_fault(self):
        answers = self.made()
        for i in range(30):
            answers["vllm", "s%02d" % i]["logprob"][200] -= 1.5
        self.assertEqual(self.judge(answers)["word"], "GREEN")

    def test_a_harmed_answer(self):
        answers = self.made()
        for i in range(100, 136, 6):
            answers["coral", "s04"]["logprob"][i] -= 4
        r = self.judge(answers)
        self.assertEqual((r["word"], r["red"]), ("RED", ["answers-harmed"]))
        self.assertEqual(self.judge(answers, most_harmed=2)["word"], "GREEN")
        for i in range(100, 136, 6):  # vLLM's answer to the same request is harmed too
            answers["vllm", "s04"]["logprob"][i] -= 4
        self.assertEqual(self.judge(answers)["word"], "GREEN")

    def test_too_few_sessions_are_not_asked(self):
        self.assertEqual(self.judge(self.made(sessions=19))["word"], "NOT ASKED")
        self.assertEqual(self.judge(self.made(sessions=20))["word"], "GREEN")

    def test_scores_that_are_not_the_answers(self):
        answers = self.made()
        for change, name in ((lambda a: a["tokens"].__setitem__(5, 1), "scores-of-another-answer"),
                             (lambda a: a["logprob"].pop(), "scores-broken"),
                             (lambda a: a["logprob"].__setitem__(5, float("nan")), "scores-broken")):
            scores = copy.deepcopy(answers)
            change(scores["coral", "s02"])
            with self.assertRaisesRegex(accuracy.Refused, "^%s: .*coral/c8/start1 s02" % name):
                self.judge(answers, scores)
        with self.assertRaisesRegex(accuracy.Refused, "no answer of vllm"):
            self.judge(answers, {k: a for k, a in answers.items() if k[0] == "coral"})

    def test_which_answers_repeat_themselves(self):
        rng = random.Random(2)
        fresh = [rng.randrange(50000) for _ in range(1500)]
        ring = [rng.randrange(50000) for _ in range(40)]
        for circles, tokens in ((False, fresh), (True, ring * 5), (False, ring[:15] * 2), (False, fresh[:1000] + ring * 4),
                                (True, fresh[:1000] + ring * 8),  # it circles late, in under a quarter of its tokens
                                (True, fresh[:1000] + ring * 8 + fresh[1000:])):
            self.assertEqual(accuracy.repeats(tokens), circles, len(tokens))

    def test_answers_that_repeat_themselves(self):
        answers = self.made()
        for i in range(3):  # 3 of 30: a tenth, still read
            answers["vllm", "s%02d" % i]["tokens"] = list(range(20)) * 20
        self.assertAlmostEqual(self.judge(answers)["repeated_share"]["vllm/c8"], 0.1)
        answers["vllm", "s03"]["tokens"] = list(range(20)) * 20
        with self.assertRaisesRegex(accuracy.Refused, "^answers-repeat: .*vllm at 8 users: 13 %"):
            self.judge(answers)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(accuracy.main([self.dir]), 2)
        self.assertIn("REFUSED answers-repeat", said.getvalue())
        self.judge(self.made())
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(accuracy.main([self.dir]), 0)
        self.assertIn("8 users, vllm: 0.0 % of the tokens", said.getvalue())


class Pictures(Made):
    def pixels(self, file):
        """(width, height, rows of palette places, palette) of one of our PNGs, by the format's own rules."""
        at, parts = 8, {}
        while at < len(file):
            n, name = struct.unpack(">I4s", file[at:at + 8])
            body = file[at + 8:at + 8 + n]
            self.assertEqual(struct.unpack(">I", file[at + 8 + n:at + 12 + n])[0], zlib.crc32(name + body))
            parts[name], at = body, at + 12 + n
        w, h, *form = struct.unpack(">IIBBBBB", parts[b"IHDR"])
        self.assertEqual(form, [8, 3, 0, 0, 0])
        data = zlib.decompress(parts[b"IDAT"])
        self.assertEqual(len(data), h * (w + 1))
        self.assertEqual(set(data[::w + 1]), {0})
        return w, h, [data[y * (w + 1) + 1:(y + 1) * (w + 1)] for y in range(h)], parts[b"PLTE"]

    def test_a_picture_is_a_whole_png_and_its_sign_says_the_number(self):
        rng = random.Random(3)
        for size in pictures.SIZES * 3:
            file, number = pictures.draw(rng, size)
            w, h, rows, palette = self.pixels(file)
            self.assertEqual((w, h), size)
            self.assertLess(max(map(max, rows)), len(palette) // 3)
            dot = h // 60
            top = next(y for y in range(h) if bytes([pictures.WHITE]) * 5 in rows[y])
            left = rows[top].index(bytes([pictures.WHITE]) * 5)
            said = ""
            for place in range(3):  # read back, dot by dot, from the white field inside the border
                x = left - 2 + (2 + 6 * place) * dot
                seen = " ".join("".join("1" if rows[top - 2 + (2 + j) * dot][x + i * dot] == pictures.BLACK else "0"
                                        for i in range(5)) for j in range(7))
                said += str(pictures.DIGITS.index(seen))
            self.assertEqual(int(said), number)

    def test_the_bytes_are_the_same_on_every_machine(self):
        rng, total = random.Random("pictures"), hashlib.sha256()
        for size in pictures.SIZES:
            total.update(pictures.draw(rng, size)[0])
        self.assertEqual(total.hexdigest(), "3ad4c6f60f8519f130d811445f41eb813c0dfec041a20003e2082605f163bb42")

    def test_passages_answer_their_questions_and_come_once(self):
        def paragraph(a, p):
            sentences = ["In town %d of land %d there are %d wells and nobody has counted them again." % (i, a, 90 * p + i)
                         for i in range(30)]
            text = " ".join(sentences)
            return {"context": text, "qas": [{"question": "How many wells are in town %d of land %d by note %d?" % (i, a, p),
                                              "answers": [{"text": str(90 * p + i), "answer_start": text.index(
                                                  "%d wells" % (90 * p + i))}]} for i in range(30)]}
        squad = {"data": [{"paragraphs": [paragraph(a, p) for p in range(4)]} for a in range(5)]}
        made = list(pictures.passages(squad, random.Random(1)))
        self.assertEqual(len(made), 20)
        self.assertEqual(len({t for t, _ in made}), 20)
        for text, question in made:
            town, _, note = (int(x.strip("?")) for x in question.split() if x.strip("?").isdigit())
            self.assertIn("In town %d of land" % town, text)
            self.assertIn(" %d wells" % (90 * note + town), text)
            self.assertTrue(text.endswith("again."))
            self.assertTrue(40 <= len(text.split()) <= 300)

    def test_the_client_and_the_warm_up_send_pictures(self):
        """A pool with messages is played whole against the stand-in server, and both readers read it."""
        drawn = pictures.made_up("a test")
        pool = [{"name": "p%d" % s, "turns": [[300 + s, 8], [310 + s, 8]], "messages": [[next(drawn)], [next(drawn)]]}
                for s in range(6)]
        path = os.path.join(self.dir, "pool.jsonl")
        with open(path, "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in pool)
        out = subprocess.PIPE
        port = client.socket.socket()
        port.bind(("127.0.0.1", 0))
        at = "127.0.0.1:%d" % port.getsockname()[1]
        port.close()
        lib = lambda name, *words: [sys.executable, "-I", os.path.join(HERE, name), *words]
        server = subprocess.Popen(lib("stand_in_server.py", "--serve", "coral", at.split(":")[1], "3", "", SERVER_LINES, "--", "x"), stdout=out)
        self.addCleanup(server.stdout.close)
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        for _ in range(100):
            if client.counters(at).startswith("coral:"):
                break
            client.time.sleep(0.05)
        r = subprocess.run(lib("warm.py", at, "8192", "1,106", path), stdout=out, stderr=subprocess.STDOUT, text=True)
        self.assertEqual((r.returncode, r.stdout), (0, "warm\n"))
        level = os.path.join(self.dir, "level")
        r = subprocess.run(lib("client.py", "--at", at, "--pool", path, "--users", "3", "--context", "8192", "--ends", "1,106",
                               "--gpus", "2", "--out", level, "--apart-s", "0"), stdout=out, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)
        with open(level + "/requests.jsonl") as f:
            requests = [json.loads(line) for line in f]
        self.assertEqual({score.key(q): (q["prompt_tokens"], q["recorded_tokens"]) for q in requests}, score.read_pool(path))
        self.assertEqual(len({q["prompt_sha256"] for q in requests}), 12)
        self.assertEqual(score.request_faults("here", requests, 3), [])


if __name__ == "__main__":
    unittest.main()
