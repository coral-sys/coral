#!/usr/bin/env python3
"""The verdict, the table and the running mean of main-on-card (README.md).

  judge.py run JOB_DIR --table FILE [--job ID]   judges one job's folder, appends its line, prints the mail's text
  judge.py note STATE WHY --table FILE [--main SHA] [--base SHA]
                                                 appends the line of a run that did not reach a card
Exit: 0 the line needs no mail; 10 main is red on a card; 11 the running mean is low; 12 the run says nothing (void, lost);
13 clean, but the times of the last four runs do not count."""
import argparse
import datetime
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "tests", "hardware", "bench")]   # -I leaves the script's own folder out
from bench_openai import percentile  # noqa: E402
from stops import OFTEN  # noqa: E402
from trace_check import faults  # noqa: E402

COLUMNS = ("time main base state words_wrong plans replays_used words_s first_word word_p50 word_p90 words_s_full passes times stops_s long_stops_s ready_s memory_gb "
           "kind node driver firmware exit minutes job why").split()
HEAD = ("# main on one MI210; kind: the kind of node (its partition). One kind has 16 cores, another 128: ratios of two kinds are not compared.\n"
        "# Ratios: main over the base (the signed build), above 1 is better, from two passes each or more, which see a loss of about 1 %.\n"
        "# words_s_full: tokens a second while 28 or more requests run; shown, never judged.\n"
        "# stops_s: how often a second the machine stood still for 5 ms or more; over 0.5 the times do not count in the mean.\n"
        "# times: counted, or scattered: then the ratios stand here for the record and do not count.\n"
        "# long_stops_s: the same for 15 ms or more; shown, never judged.\n")
RATIOS = ("words_s", "first_word", "word_p50", "word_p90", "words_s_full")
JUDGED = ("words_s", "word_p50", "word_p90")   # the first token differs by up to 10 % between two passes of one build
MEAN_OF, LOW = 4, 0.990
CLEAN, RED, VOID = "clean", "RED", "void"


def find(pattern, text):
    m = re.search(pattern, text, re.M)
    return m.group(1) if m else None


def plain_start(job, server, words):
    """What is wrong with main's plain start, each in its own words: a list, empty when it is clean. `job` is what the job printed
    (with-server.sh's and words.py's lines), `server` the server's own log, `words` how many reference tokens there are."""
    if not server.strip():
        return ["the server's log is empty"]
    bad = []
    if "UNVERIFIED TEST BUILD" in server:
        bad.append("the server calls itself an unverified test build")
    refused = find(r"(refused: .*)$", server)
    if refused:
        return bad + [f"the start was refused: {refused[:300]}"]
    if "ready, listening on" not in server:
        return bad + [f"the server never said that it is ready; its last line: {server.strip().splitlines()[-1][:300]}"]
    m = re.search(r"REFWORDS: \d+ requests, (\d+) words, (\d+) requests with other words", job)
    if not m:
        bad.append("the reference tokens were not asked to the end")
    elif m[2] != "0":
        bad.append(f"{m[2]} requests with other tokens; {find(r'(WRONG: .*)$', job) or 'none named'}")
    elif int(m[1]) != words:
        bad.append(f"{m[1]} reference tokens were asked, not {words}")
    m = re.search(r"with-server: the command ended with (\d+), the server with (\d+)", job)
    if not m:
        bad.append("no line on how the server ended")
    elif m[2] != "0":
        bad.append(f"the server ended with {m[2]}, not 0")
    elif m[1] != "0" and not bad:
        bad.append(f"the client of the reference tokens ended with {m[1]}, not 0")
    if "received SIGTERM, closing" not in server:
        bad.append("the server does not say that it closed on SIGTERM")
    return bad


def pass_numbers(rows):
    """Tokens a second, first token (median), time a token (median and 90 %), tokens a second under full load, of one pass."""
    o = [r["outcome"] for r in rows]
    span = max(x["complete_timestamp"] for x in o) - min(x["post_timestamp"] for x in o)
    each = [(x["last_token_id_ms"] - x["first_token_id_ms"]) / (x["output_len_actual"] - 1) for x in o if x["output_len_actual"] > 1]
    return {"words_s": sum(x["output_len_actual"] for x in o) / span, "first_word": percentile([x["first_token_id_ms"] for x in o], 50),
            "word_p50": percentile(each, 50), "word_p90": percentile(each, 90), "words_s_full": full_load(o)}


def full_load(outcomes, least=28):
    """Tokens a second over the moments in which `least` or more requests make tokens; None when there is none."""
    events = []
    for x in outcomes:
        a, b = (x["post_timestamp"] + x[k] / 1e3 for k in ("first_token_id_ms", "last_token_id_ms"))
        if b > a:
            rate = (x["output_len_actual"] - 1) / (b - a)
            events += [(a, 1, rate), (b, -1, -rate)]
    running = words = rate = span = 0
    last = None
    for at, step, change in sorted(events):
        if running >= least:
            words, span = words + rate * (at - last), span + at - last
        running, rate, last = running + step, rate + change, at
    return words / span if span else None


def ratios(main, base):
    """Main over base for each number, above 1 = better; the mean of a build's passes first."""
    out = {}
    for k in RATIOS:
        m, b = ([p[k] for p in side] for side in (main, base))
        if None in m or None in b:
            continue
        q = (sum(m) / len(m)) / (sum(b) / len(b))
        out[k] = q if k.startswith("words_s") else 1 / q
    return out


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except (FileNotFoundError, NotADirectoryError):
        return ""


def stops(text, least=0):
    """How often a second the machine stood still for `least` ms or more (stops.py notes 5 and more); None when it did not look to the end."""
    looked = find(r"^LOOKED ([\d.]+)$", text)
    long = [ms for ms in re.findall(r"^STOP \S+ (\S+)$", text, re.M) if float(ms) >= least]
    return len(long) / float(looked) if looked and float(looked) > 0 else None


def scattered(row):
    """Whether a run's times do not count: the machine stood still too often, or nobody looked."""
    try:
        return float(row["stops_s"]) > OFTEN
    except ValueError:
        return True


def judge(d):
    """The table's line of one job, as a dict."""
    job, rc = read(f"{d}/job.log"), read(f"{d}/job.rc").strip()
    row = dict.fromkeys(COLUMNS, "")
    row["replays_used"] = "not read"
    for k in ("main", "base"):
        row[k] = find(rf"^{k.upper()}=([0-9a-f]{{40}})$", read(f"{d}/what.sh")) or ""
    server = read(f"{d}/out/words.server.log")
    row["exit"] = rc or "none"
    row["node"] = find(r", node (\S+),", job) or "not read"
    row["kind"] = find(r" cores, kind (.+)$", job) or "not read"
    row["driver"] = find(r" driver (.+)$", job) or "not read"
    row["firmware"] = find(r" firmware (.+)$", job) or "not read"
    memory = find(r" memory (\d+)$", job)
    row["memory_gb"] = f"{int(memory) / 1e9:.2f}" if memory else "not read"
    row["ready_s"] = find(r"^with-server: PID \d+ answers at \S+ after (\d+) s", job) or "not read"
    row["plans"] = find(r"^\S+: (\d+) plans for \d+ GPUs", server) or "not read"
    row["words_wrong"] = find(r"REFWORDS: .* words, (\d+) requests with other words", job) or "not read"
    seconds = find(r" ALL DONE after (\d+) s$", job)
    row["minutes"] = f"{int(seconds) / 60:.0f}" if seconds else "not read"
    if not job.strip():
        return row | {"state": VOID, "why": "the job's log is empty"}
    void = find(r" VOID: (.*)$", job)
    if " NO LOGS: " in job:
        return row | {"state": VOID, "why": "the logs did not come out of the node's memory"}
    if "=== words" in job and (not void or "=== 1-BASE" in job):
        words = sum(len(r["words"]) for r in json.loads(read(f"{d}/words.json"))["requests"])
        bad = plain_start(job.split("=== 1-BASE")[0], server, words)
        if bad:
            return row | {"state": RED, "why": "; ".join(bad)}
    if void:
        return row | {"state": VOID, "why": void}
    failed = find(r" FAILED: (.*)$", job)
    if failed:
        return row | {"state": RED, "why": failed}
    if rc != "0" or not seconds:
        return row | {"state": VOID, "why": f"the job did not end well: exit {rc or 'none'}"}
    passes = {"MAIN": [], "BASE": []}
    order = re.findall(r" === (\d+)-(MAIN|BASE)$", job, re.M)
    if [w for _, w in order] not in (["BASE", "MAIN", "MAIN", "BASE"], ["BASE", "MAIN", "MAIN", "BASE", "MAIN", "BASE"]):
        return row | {"state": VOID, "why": f"the passes are not base, main, main, base: {order}"}
    for i, w in order:
        rows = [json.loads(line) for line in read(f"{d}/out/{i}-{w}.rounds.jsonl").splitlines()]
        why = faults(rows)
        if why:
            return row | {"state": RED if w == "MAIN" else VOID, "why": f"pass {i}-{w}: {why}"}
        passes[w].append(pass_numbers(rows))
    row |= {k: f"{q:.3f}" for k, q in ratios(passes["MAIN"], passes["BASE"]).items()}
    often = {k: stops(read(f"{d}/out/stops.txt"), least) for k, least in (("stops_s", 5), ("long_stops_s", 15))}
    row |= {"state": CLEAN, "passes": str(len(order))} | {k: "not read" if q is None else f"{q:.2f}" for k, q in often.items()}
    return row | {"times": "scattered" if scattered(row) else "counted"}


def lines(table):
    """The table's lines, oldest first, each by the header above it; a column that it lacks is `-`."""
    rows, names = [], []
    for line in read(table).splitlines():
        if line.startswith("time\t"):
            names = line.split("\t")
        elif line and not line.startswith("#"):
            rows.append(dict.fromkeys(COLUMNS, "-") | dict(zip(names, line.split("\t"))))
    return rows


def append(table, row):
    row = {"time": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")} | {k: v for k, v in row.items() if v != ""}
    headers = [line for line in read(table).splitlines() if line.startswith("time\t")]
    new = headers[-1:] != ["\t".join(COLUMNS)]   # an empty table, or one of other columns so far
    with open(table, "a") as f:
        if new:
            f.write(HEAD + "\t".join(COLUMNS) + "\n")
        f.write("\t".join(" ".join(str(row.get(c, "-")).split()) for c in COLUMNS) + "\n")


def alike(rows):
    """The clean runs of the newest run's kind of node and base."""
    return [r for r in rows if r["state"] == CLEAN and all(r[k] == rows[-1][k] for k in ("kind", "base"))]


def low_means(rows):
    """The judged numbers whose mean over the last MEAN_OF runs that are like the newest one and not scattered is under LOW, with that mean."""
    clean = [r for r in alike(rows) if not scattered(r)][-MEAN_OF:]
    if len(clean) < MEAN_OF or clean[-1] is not rows[-1]:
        return {}
    means = {k: sum(float(r[k]) for r in clean) / MEAN_OF for k in JUDGED}
    return {k: m for k, m in means.items() if m < LOW}


def silent(rows):
    """Whether the last MEAN_OF clean runs were all scattered: then a loss of speed would not be seen."""
    clean = alike(rows)[-MEAN_OF:]
    return len(clean) == MEAN_OF and all(scattered(r) for r in clean)


def last_clean(rows):
    return next((r["main"] for r in reversed(rows) if r["state"] == CLEAN), None)


def report(row, before):
    """The text for people, and the exit code."""
    say = [f"main {row['main']} on {row['node']} ({row['kind']}): {row['state']}" + (f": {row['why']}" if row["why"] else "")]
    if row["state"] == RED:
        say.append(f"The last clean run on a card: {last_clean(before) or 'none yet'}. The range: {last_clean(before) or '?'}..{row['main']}")
        return say, 10
    if row["state"] != CLEAN:
        return say, 12
    say.append(f"main over the base, above 1 is better, {row['passes']} passes{', SCATTERED' if scattered(row) else ''}: " + ", ".join(f"{k} {row[k]}" for k in RATIOS if row[k]))
    say.append(f"{row['words_wrong']} requests with wrong tokens, {row['plans']} plans, replays used: {row['replays_used']}; "
               f"ready after {row['ready_s']} s, {row['memory_gb']} GB, {row['minutes']} minutes")
    say.append(f"the machine's stops of 5 ms and more: {row['stops_s']} a second, of 15 ms and more: {row['long_stops_s']}" + ("; the times do not count in the mean" if scattered(row) else ""))
    low = low_means(before + [row])
    if low:
        say.append(f"SLOWER: the mean of the last {MEAN_OF} clean runs is under {LOW:.3f} in " + ", ".join(f"{k} ({m:.3f})" for k, m in low.items()))
        return say, 11
    if silent(before + [row]):
        say.append(f"NOBODY SEES THE SPEED: the last {MEAN_OF} clean runs were all scattered, so a loss would not show in the mean")
        return say, 13
    return say, 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="what", required=True)
    r, n = sub.add_parser("run"), sub.add_parser("note")
    r.add_argument("dir")
    r.add_argument("--job", default="")
    n.add_argument("state")
    n.add_argument("why")
    n.add_argument("--main", default="")
    n.add_argument("--base", default="")
    for q in (r, n):
        q.add_argument("--table", required=True)
    a = p.parse_args()
    if a.what == "note":
        append(a.table, {"main": a.main, "base": a.base, "state": a.state, "why": a.why})
        return 0
    before, row = lines(a.table), judge(a.dir) | {"job": a.job}
    say, code = report(row, before)
    append(a.table, row)
    print("\n".join(say))
    return code


if __name__ == "__main__":
    sys.exit(main())
