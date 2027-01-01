#!/usr/bin/env python3
"""client_level.py LEVEL --pool POOL.jsonl --ends ID,ID --out FILE [--apart-s 0.2]: one level that tests/hardware/bench/repro/lib/client.py played, written as the requests.jsonl that fair.py reads.
LEVEL is .../<coral|vllm>/c<users>/start<k>, or alone<k> where the server had no neighbour: requests.jsonl, answers.jsonl, summary.json (with start.json in it as "about", the words that the client was given), metrics.0 and metrics.1. A start.json beside them may differ from those words in one way alone: the build that it names now, "build_when_played", the word of then, and "counted", who counted its proofs since; only the served build can be counted later, never a trial's. POOL is the file that was played, unpacked. FILE holds the answers' tokens, so it goes into no repository.
Every line comes out of the records, and what two of them say is held against each other. Refused by name (exit 1, nothing is written): FILES, POOL another file than the one played; LEVEL not whole, another number of users than said, or a start.json changed in any other way; REQUESTS one missing, one too many or not the pool's; PROMPT another one was sent; ANSWERS the kept tokens are not the counted ones,
or do not end as said; ORDER a session out of the pool's order, or shared by two users; SERVER it counted other prompts than this client sent; LENGTH its count of the lengths asked is another one. What two sides do differently, and an answer that is too short, are for fair.py.
What the records do not say is printed as NOT KNOWN and handed to fair.py, which tells it:
  the bodies      client.py keeps none. "asked" is what it builds out of the pool, the context and the model in summary.json; the test plays it against a server that keeps what it hears
  the first hours client.py lets its users begin --apart-s apart and does not write it down; 0.2 is its default. fair.py's PACE refuses a level that began otherwise
  the text        only token numbers are kept, so nobody looked for blank answers"""
import argparse, array, hashlib, json, os, re, sys

UNKNOWN = ["the requests' bodies: the client keeps none, so they are what client.py builds out of the pool, its context and the model's name", "how far apart the users began: client.py does not write it down, {} s are its default", "the answers' text: only its token numbers are kept"]

NEAR = 0.15  # seconds


class Refused(Exception):
    pass


def hold(yes, name):
    if not yes:
        raise Refused(name)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def total(text, name, label=""):
    """A counter's value, as client.py adds it up; None if the server has none of that name."""
    found = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*{label}[^}}]*\}})? ([0-9.e+]+)$", text, re.M)
    return sum(map(float, found)) if found else None


def level(folder, pool, ends, apart=0.2):
    """(the lines for fair.py, what its start.json said, what the records do not say)."""
    try:
        return converted(folder, pool, ends, apart)
    except (KeyError, TypeError, IndexError) as e:
        raise Refused(f"FILES: not client.py's form: {type(e).__name__}: {e}")


def converted(folder, pool, ends, apart):
    try:
        read = lambda f: open(os.path.join(folder, f)).read()
        R, A = ([json.loads(l) for l in read(f).splitlines()] for f in ("requests.jsonl", "answers.jsonl"))
        summary, before, after = json.loads(read("summary.json")), read("metrics.0"), read("metrics.1")
        about = summary["about"]
        now = json.loads(read("start.json")) if os.path.exists(os.path.join(folder, "start.json")) else about
        P = [json.loads(l) for l in open(pool)]
    except (OSError, ValueError) as e:
        raise Refused(f"FILES: {type(e).__name__}: {e}")
    unknown = [x.format(apart) for x in UNKNOWN]
    hold(sha256(pool) == summary["pool_sha256"] == about["pool_sha256"], "POOL: the file given is not the one that was played")
    hold(all("ids" in s for s in P), "POOL: it has pictures, and those lengths only the server knows")
    hold(summary["whole"] is True and not any("error" in r for r in R), f"LEVEL: not whole: {summary.get('failed', 'a rehearsal, or a request failed')}")
    if changed := sorted(k for k in {*now, *about} if now.get(k) != about.get(k)):
        hold(set(changed) <= {"build", "build_when_played", "counted"} and now.get("build_when_played") == about.get("build") and len(str(now.get("counted", "")).strip()) >= 10, f"LEVEL: start.json is not what the client was given, and no count of the proofs says why: {', '.join(changed)}")
        hold(str(about["build"]).startswith("unverified: the served build"), f"LEVEL: start.json calls it {now['build']!r} since, and it was played by another build than the served one: {about['build']!r}; a trial's proofs cannot be counted later")
        about = now
    users = {r["user"] for r in R}
    named = re.search(r"/c(\d+)/(?:start|alone)\d+$", os.path.abspath(folder))
    hold(named and len(users) == about["users"] == summary["users"] == int(named[1]), f"LEVEL: {len(users)} users played, the start's words say {about['users']}, summary.json {summary['users']}, the folder {named and named[1]}")
    # the requests are the pool's, each once
    want = {(s["name"], i): (k, end, n) for k, s in enumerate(P) for i, (end, n) in enumerate(s["turns"])}
    said = [(r["session"], r["turn"]) for r in R]
    hold(len(set(said)) == len(said) and set(said) == set(want), f"REQUESTS: {len(set(want) - set(said))} of the pool's {len(want)} are missing, {len(said) - len(set(said) & set(want))} are too many")
    for r in R:
        k, end, n = want[r["session"], r["turn"]]
        hold((r["prompt_tokens"], r["recorded_tokens"]) == (end, n), f"REQUESTS: {r['session']}, request {r['turn']}: other lengths than the pool's")
        hold(r["prompt_sha256"] == hashlib.sha256(array.array("I", P[k]["ids"][:end]).tobytes()).hexdigest(), f"PROMPT: {r['session']}, request {r['turn']}: another prompt was sent than the pool's")
    # the answers are those that were counted
    kept = {(s, i): ids for s, i, ids in A}
    hold(len(kept) == len(A) and set(kept) == set(want), f"ANSWERS: {len(A)} kept, {len(R)} asked")
    for r in R:
        ids, where = kept[r["session"], r["turn"]], f"ANSWERS: {r['session']}, request {r['turn']}: "
        hold(len(ids) == r["answer_tokens"] == sum(n for _, n in r["packets"]) > 0, where + f"{len(ids)} tokens kept, {r['answer_tokens']} counted, {sum(n for _, n in r['packets'])} timed")
        hold(not ends & set(ids[:-1]) and r["how"] == ("ended" if ids[-1] in ends else "hung up"), where + f"it is said that it {r['how']}, and its tokens or the end marks given say otherwise")
    # each session by one user, one request behind the other, taken in the pool's order; two users that end at the same moment may stand either way, and the first ones begin further apart than NEAR
    begun = {}
    for s in P:
        mine = sorted((r for r in R if r["session"] == s["name"]), key=lambda r: r["sent"])
        hold([r["turn"] for r in mine] == list(range(len(s["turns"]))) and len({r["user"] for r in mine}) == 1, f"ORDER: {s['name']}: not one user's requests one behind the other")
        begun[s["name"]] = mine[0]["sent"]
    hours = [begun[s["name"]] for s in P]
    for k, hour in enumerate(hours):
        hold(hour <= min(hours[k:]) + NEAR, f"ORDER: {P[k]['name']} is number {k + 1} of the pool, and one behind it went out before")
    # the server's own counters
    sent = sum(r["prompt_tokens"] for r in R)
    counted = [total(before, x) is not None and total(after, x) - total(before, x) for x in ("coral:prompt_tokens", "vllm:prompt_tokens_total") if total(after, x) is not None]
    if counted:
        hold(counted[0] == sent, f"SERVER: it read {counted[0]:.0f} tokens of prompts, and this client sent {sent}")
    else:
        unknown.append("how many tokens of prompts the server read: it has no such counter")
    # vLLM writes down the length asked, but only of a request that it ended itself
    times, lengths = ((total(after, f"vllm:request_params_max_tokens_{x}") or 0) - (total(before, f"vllm:request_params_max_tokens_{x}") or 0) for x in ("count", "sum"))
    ended = [summary["context"] - r["prompt_tokens"] for r in R if r["how"] == "ended"]
    if times and times == len(ended):
        hold(lengths == sum(ended), f"LENGTH: the server was asked for {lengths:.0f} tokens in the {len(ended)} requests that it ended, and the room left in them is {sum(ended)}")
    else:
        unknown.append("which max_tokens a server heard: " + (f"it counted {times:.0f} of {len(R)} requests" if times else "it has no such counter, or counted no request"))
    rows = []
    for r in sorted(R, key=lambda r: (want[r["session"], r["turn"]][0], r["turn"])):
        k, end, n = want[r["session"], r["turn"]]
        ids = kept[r["session"], r["turn"]]
        rows.append(dict(
            # no pause is played, and a session is due as soon as those before it are: the users begin one behind the other, and each takes the next one
            source=dict(data=dict(session_id=r["session"], round_idx=r["turn"], order=k, prompt_len=end, output_len_target=n, tool_wait_after_ms=0, arrival_time_ms=round(1000 * apart * min(k, len(users) - 1)))),
            outcome=dict(request_id=f"{r['session']}_round_{r['turn']}", status="SUCCESS", finish_reason="stop" if r["how"] == "ended" else "hung_up", output_len_actual=len(ids), post_timestamp=r["sent"], complete_timestamp=r["end"], output_token_ids=ids, first_ms=r["packets"][0][0], last_ms=r["packets"][-1][0], first_end_token=len(ids) if ids[-1] in ends else None,
                         asked=dict(prompt=end, body=dict(model=summary["model"], max_tokens=summary["context"] - end, temperature=0, stream=True, return_token_ids=True)))))
    return rows, dict(about, context=summary["context"]), unknown


def write(rows, path):
    with open(path, "w") as f:
        f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("level"), p.add_argument("--pool", required=True), p.add_argument("--ends", required=True), p.add_argument("--out", required=True), p.add_argument("--apart-s", type=float, default=0.2)
    a = p.parse_args()
    try:
        rows, about, unknown = level(a.level, a.pool, {int(x) for x in a.ends.split(",")}, a.apart_s)
    except Refused as e:
        print(f"LEVEL: REFUSED: {e}")
        return 1
    write(rows, a.out)
    for x in unknown:
        print("NOT KNOWN", x)
    print(f"LEVEL: {about['side']}, {about['users']} users, {len(rows)} requests, {sum(r['outcome']['output_len_actual'] for r in rows)} answer tokens written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
