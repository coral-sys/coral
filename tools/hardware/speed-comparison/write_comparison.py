#!/usr/bin/env python3
"""write_comparison.py RUNS --pool POOL.jsonl --ends ID,ID --readings FILE --offered TABLE --line FILE --out DIR [--levels 1,3,8,12,24,32] [--pairs 1,2] [--form alternate|beside]: the comparisons of a sweep on one TPU machine, by turns or on two halves at once, written for fair.py and judged by it.
RUNS holds <coral|vllm>/c<users>/start<pair>, as client_level.py reads them, each with its server.log. Their start.json (sums.py about) has to say server_pid=<the process number that the start began>, start_line and coral_commit. READINGS is the one file of readings.py over all starts. TABLE is what fair.py calls offered; its pages are named from its own folder.
DIR/c<users>/COMPARISON.json: one comparison a level. A level's number stands alone, so its own two pairs have to have both orders, and fair.py counts the pairs of a comparison: in one for all levels each level could have vLLM first in both of its pairs, and the whole would still pass.
Form beside: <coral|vllm>/c<users>/alone<pair> is the side's start<pair> once more with the other half empty. A level that has none names the levels that do ("neighbour"), and fair.py takes them for a level with no more users than they have.
What one level's file cannot show is held here, by name: BETWEEN a start of any level stands between the two of a pair; LINE vLLM was started with other words than those of FILE, the variables set for it ("env A=1 /bin/vllm serve ..") among them; BUILD two builds of ours, or two harnesses; WARM a start without the requests of warm.py before it (warm.log); CARDS as many chips as start.json says; MISSING a start that was asked. And client_level.py's own names.
Beside it stand fair.py's own words, FAIR.txt. Played by an unverified build of ours, each file says so: "UNVERIFIED BUILD".
Exit 0: every level is written and fair.py calls it FAIR. 1: one is refused, or could not be written. DIR holds the answers' tokens, so it goes into no repository."""
import argparse, contextlib, io, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import client_level
import fair

WHAT = "recorded coding sessions of agents: the words of SWE-rebench OpenHands trajectories (CC BY 4.0), the lengths of TraceLab's sessions (CC BY 4.0)"


def text(pool, what):
    """What the questions are made of: the tokens that the sessions send new, each once."""
    seen, n = set(), 0
    for s in map(json.loads, open(pool)):
        ids = s["ids"][: s["turns"][-1][0]]
        n += len(ids)
        seen.update(ids)
    return dict(what=what, real=True, tokens=n, different=len(seen))


def pages(table, folder, trial):
    """The table of what vLLM was offered, its pages (sixth field) named from this folder and no longer from the table's own."""
    rows = [l.rstrip("\n").split("\t") for l in open(table)]
    for r in rows:
        if len(r) > 5 and r[5].strip() and not r[0].startswith("#"):
            r[5] = os.path.relpath(os.path.join(os.path.dirname(os.path.abspath(table)), os.path.expanduser(r[5].strip())), folder)
    with open(folder + "/offered.tsv", "w") as f:
        f.write(f"# offered in a comparison FOR AN {fair.UNVERIFIED}\n" * trial)
        f.writelines("\t".join(r) + "\n" for r in rows)
    return "offered.tsv"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs")
    for x in ("pool", "ends", "readings", "offered", "line", "out"):
        p.add_argument("--" + x, required=True)
    p.add_argument("--levels", default="1,3,8,12,24,32"), p.add_argument("--pairs", default="1,2"), p.add_argument("--form", choices=("alternate", "beside"), default="alternate"), p.add_argument("--gap-s", type=float, default=15), p.add_argument("--what", default=WHAT), p.add_argument("--by-token", action="store_true", help="the model has experts, or somebody guesses tokens")
    a = p.parse_args()
    ends, levels, pairs = ({int(x) for x in a.ends.split(",")}, *([int(x) for x in y.split(",")] for y in (a.levels, a.pairs)))
    said = text(a.pool, a.what)
    lacks, spans, S, unknown = [], [], {u: [] for u in levels}, {u: [] for u in levels}
    _, _, readings = fair.cards(a.readings)
    if not readings:
        lacks.append("READINGS: the file has none of a TPU machine")
    line = open(a.line).read().split()
    builds, harness, contexts, trials = set(), set(), set(), set()
    for u in levels:
        os.makedirs(f"{a.out}/c{u}", exist_ok=True)
        near = lambda f: os.path.relpath(f, f"{a.out}/c{u}")
        for k, kind in [(k, kind) for kind in ("start", "alone")[: 1 + (a.form == "beside")] for k in pairs]:
            for side, folder in (("vllm", "vllm"), ("ours", "coral")):
                load, name = f"{folder}/c{u}/{kind}{k}", f"{u} users, pair {k}, {side}" + ", alone" * (kind == "alone")
                d = f"{a.runs}/{load}"
                if kind == "alone" and not os.path.isdir(d):
                    continue  # fair.py says which are asked
                if not os.path.isdir(d):
                    lacks.append(f"MISSING: {name}: {d}")
                    continue
                try:
                    rows, about, more = client_level.level(d, a.pool, ends)
                except client_level.Refused as e:
                    lacks.append(f"{name}: {e}")
                    continue
                if side == "ours" and "unverified" in str(about.get("build")):
                    trials.add(u)
                    rows = [dict(r, build=fair.UNVERIFIED) for r in rows]
                client_level.write(rows, f"{a.out}/c{u}/{side}-{kind}{k}.jsonl")
                O = [r["outcome"] for r in rows]
                begin, end = min(o["post_timestamp"] for o in O), max(o["complete_timestamp"] for o in O)
                if kind == "start":
                    spans.append((begin, end, u, k, side))
                server = int(about.get("server_pid") or 0) or None
                first = max((x["t"] for x in readings if x["t"] <= begin), default=begin)
                chips = sorted({c for x in readings if first <= x["t"] <= end for y in x["held"] if server in y[1:3] for c in y[0]}, key=int)  # those that its own process held
                contexts.add(about["context"])
                harness.add(about.get("harness_commit"))
                if side == "ours":
                    builds.add(about["version"])
                elif not line or about.get("start_line", "").split() != line:
                    lacks.append(f"LINE: {name}: vLLM was started with other words than the ones of the line's file")
                if len(chips) != about.get("gpus"):
                    lacks.append(f"CARDS: {name}: start.json says {about.get('gpus')} chips, and its server held {len(chips)}")
                try:
                    warm = open(d + "/warm.log").read().split()[-1:] == ["warm"]
                except OSError:
                    warm = False
                if not warm:
                    lacks.append(f"WARM: {name}: no warm.log that says so")
                S[u].append(dict(side=side, pair=k, version=about["version"] + (f", its proofs counted since: {about['counted']}" if about.get("counted") else ""), **(dict(build=about.get("build", "not said")) if side == "ours" else {}), node="A", driver=f"vfio of Linux {readings[0]['linux'] if readings else '?'}", cards=chips, server=server, client=load, requests=[f"{side}-{kind}{k}.jsonl"], cards_log=near(a.readings), server_log=near(d + "/server.log"), **(dict(alone=True) if kind == "alone" else {})))
                unknown[u] += [x for x in more if x not in unknown[u]]
    spans.sort()
    for x, y in zip(spans[::2], spans[1::2]):
        if (x[2], x[3]) != (y[2], y[3]):
            lacks.append(f"BETWEEN: behind {x[4]} of pair {x[3]} with {x[2]} users came {y[4]} of pair {y[3]} with {y[2]} users")
            break
    if len(builds) > 1 or len(harness) > 1 or len(contexts) > 1:
        lacks.append(f"BUILD: more than one of ours, of the harness, or of the rooms asked: {sorted(map(str, builds))}, {sorted(map(str, harness))}, {sorted(contexts)}")
    refused, busy = 0, [u for u in levels if any(s.get("alone") for s in S[u])]
    for u in levels:
        path = f"{a.out}/c{u}/COMPARISON.json"
        near = lambda f: os.path.relpath(f, f"{a.out}/c{u}")
        with open(path, "w") as f:
            beside = dict(neighbour=[f"../c{x}/COMPARISON.json" for x in busy]) if a.form == "beside" and u not in busy else {}
            json.dump(dict(beside, **{"played": f"FOR AN {fair.UNVERIFIED}"} if u in trials else {}, form=a.form, context=min(contexts, default=0), natural_end=True, gap_s=a.gap_s, by_token=a.by_token, text=said, offered=pages(a.offered, f"{a.out}/c{u}", u in trials), line=near(a.line), unknown=unknown[u], starts=S[u]), f, indent=1)
            f.write("\n")
    for u in levels:  # judged once all are there: one may name another
        path = f"{a.out}/c{u}/COMPARISON.json"
        print(f"== {u} users: {path}")
        with contextlib.redirect_stdout(io.StringIO()) as words:
            refused += bool(fair.main(path))
        with open(f"{a.out}/c{u}/FAIR.txt", "w") as f:
            f.write(words.getvalue())
        print(words.getvalue(), end="")
    for x in lacks:
        print("LACKS", x)
    print(f"SWEEP: {len(levels) - refused} of {len(levels)} levels FAIR{f', FOR AN {fair.UNVERIFIED},' * bool(trials)} by their own files, {len(lacks)} lacks of the sweep" + (": NOT TO BE TOLD AS FAIR" if refused or lacks else ""))
    return int(bool(refused or lacks))


if __name__ == "__main__":
    sys.exit(main())
