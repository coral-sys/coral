#!/usr/bin/env python3
"""accuracy.py RUN [SCORED.jsonl] [--limits 1,0.25] [--harmed 1]: Coral's answers beside vLLM's, by the reference model.

RUN is OUT/<deployment>; the result goes to RUN/accuracy.json. RUN/<server>/c<users>/start<k>/answers.jsonl, from the client: a line a request [session, turn, [token ids]].
Without SCORED.jsonl it looks at the answers alone: how many tokens stand in answers that repeat themselves.
SCORED.jsonl, from a scorer that ran the reference model over those answers (a GPU's work, not done here): a line an
answer {server, users, start, session, turn, tokens, logprob, best_logprob}, three lists of one length: the token, its
log-probability by the reference model, and that of the reference model's own best token at this place.

How far a token lies under the best is best_logprob - logprob, in nats. RED, each by its name:
  tokens-under-<limit>  Coral has more tokens further under the best than a limit than vLLM has, by over two standard
                        errors (one session after another left out, both servers' errors together)
  answers-harmed        in an answer of Coral 5 of 40 tokens in a row lie over 3 nats under the best, and in vLLM's
                        answer to the same request not; RED from --harmed such answers on
NOT ASKED: under 20 sessions on a side. One far token is no RED; it is told. The defaults are Llama's and Gemma's;
Qwen3.6 FP8 and the DeepSeek models are asked with --limits 1 --harmed 2.
REFUSED: scores of other tokens than the answer's (scores-of-another-answer), a score that is missing or not finite
(scores-broken), and a load of which over a tenth of a server's tokens stand in answers that repeat themselves
(answers-repeat): drafts are easy there, and its speed says nothing.
Exit 0 GREEN, 1 RED, 2 REFUSED, 3 NOT ASKED. No token and no text is printed. Python 3 standard library only.
"""

import argparse
import json
import math
import os
import re
import sys

SERVERS = ("coral", "vllm")
FEWEST_SESSIONS = 20
MOST_REPEATED = 0.1
FAR, OF, IN_A_ROW = 3.0, 5, 40


class Refused(Exception):
    pass


def repeats(tokens):
    """Whether an answer runs in a circle: at least half of its tokens, or 205 of some 256 in a row, are those that
    followed the same eight tokens the last time these stood in it. The second finds a long answer that circles only
    towards its end. Answers under 32 tokens never do."""
    last, again = {}, []
    for i in range(8, len(tokens)):
        before = tuple(tokens[i - 8:i])
        again.append(last.get(before) == tokens[i])
        last[before] = tokens[i]
    most = most_here = sum(again[:256])
    for i in range(256, len(again)):
        most_here += again[i] - again[i - 256]
        most = max(most, most_here)
    return len(tokens) >= 32 and 2 * sum(again) >= len(tokens) or most >= 205


def read_answers(runs):
    """{(server, users, start, session, turn): tokens}"""
    out = {}
    for server in SERVERS:
        base = os.path.join(runs, server)
        for level in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            for start in sorted(os.listdir(os.path.join(base, level))) if re.fullmatch(r"c\d+", level) else []:
                if not re.fullmatch(r"start\d+", start):
                    continue
                with open(os.path.join(base, level, start, "answers.jsonl")) as f:
                    for session, turn, tokens in map(json.loads, f):
                        out[server, int(level[1:]), int(start[5:]), session, turn] = tokens
    return out


def repeated_share(answers):
    """{(server, users): the share of its tokens that stand in answers which repeat themselves}"""
    count = {}
    for (server, users, *_), tokens in answers.items():
        c = count.setdefault((server, users), [0, 0])
        c[0] += len(tokens) * repeats(tokens)
        c[1] += len(tokens)
    return {at: a / b if b else 0.0 for at, (a, b) in count.items()}


def read_scores(path, answers):
    """{server: {(users, start, session, turn): [nats under the best, a token]}}"""
    out = {s: {} for s in SERVERS}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            row = json.loads(line)
            at = (row["server"], row["users"], row["start"], row["session"], row["turn"])
            where = "line %d, %s/c%d/start%d %s turn %s" % (n, *at)
            if answers.get(at) != row["tokens"]:
                raise Refused("scores-of-another-answer: %s: the scored tokens are not the answer's" % where)
            if not len(row["tokens"]) == len(row["logprob"]) == len(row["best_logprob"]) > 0:
                raise Refused("scores-broken: %s: %d tokens, %d and %d scores" % (
                    where, len(row["tokens"]), len(row["logprob"]), len(row["best_logprob"])))
            under = [max(b - a, 0.0) for a, b in zip(row["logprob"], row["best_logprob"])]
            if not all(map(math.isfinite, under)):
                raise Refused("scores-broken: %s: a score is not finite" % where)
            if at[1:] in out[at[0]]:
                raise Refused("scores-broken: %s: scored twice" % where)
            out[at[0]][at[1:]] = under
    for server in SERVERS:
        if not out[server]:
            raise Refused("scores-broken: no answer of %s is scored" % server)
    return out


def rate(answers, limit):
    """(tokens over the limit, tokens, share, its standard error, sessions). A session is one unit, in every load."""
    by_session = {}
    for (_, _, session, _), under in answers.items():
        c = by_session.setdefault(session, [0, 0])
        c[0] += sum(u > limit for u in under)
        c[1] += len(under)
    over, tokens = (sum(c[i] for c in by_session.values()) for i in (0, 1))
    n = len(by_session)
    if n < 2:
        return over, tokens, over / tokens, math.inf, n
    without = [(over - a) / (tokens - b) for a, b in by_session.values()]
    middle = sum(without) / n
    return over, tokens, over / tokens, math.sqrt((n - 1) / n * sum((w - middle) ** 2 for w in without)), n


def harmed(under):
    return any(sum(u > FAR for u in under[i:i + IN_A_ROW]) >= OF for i in range(max(1, len(under) - IN_A_ROW + 1)))


def look(runs):
    """The answers, and the share of each load that repeats itself; Refused where that is too much."""
    answers = read_answers(runs)
    if not answers:
        raise Refused("no-answers: %s holds no answers.jsonl" % runs)
    repeated = repeated_share(answers)
    circling = ["%s at %d users: %.0f %%" % (s, u, 100 * x) for (s, u), x in sorted(repeated.items())
                if x > MOST_REPEATED]
    if circling:
        raise Refused("answers-repeat: tokens in answers that repeat themselves: %s" % ", ".join(circling))
    return answers, repeated


def judge(runs, scores_path, limits, most_harmed):
    answers, repeated = look(runs)
    scores = read_scores(scores_path, answers)
    red, told = [], []
    for limit in sorted({*limits, 1.0, 0.5, 0.25, 0.1}, reverse=True):
        a, b = (rate(scores[s], limit) for s in SERVERS)
        error = math.hypot(a[3], b[3])
        is_red = limit in limits and a[2] - b[2] > 2 * error
        told.append({"limit": limit, "judged": limit in limits, "red": is_red, "standard_error": error if math.isfinite(
            error) else None, **{s: {"over": x[0], "tokens": x[1]} for s, x in zip(SERVERS, (a, b))}})
        if is_red:
            red.append("tokens-under-%g" % limit)
    bad_requests = {(session, turn) for (_, _, session, turn), under in scores["vllm"].items() if harmed(under)}
    ours = [at for at, under in scores["coral"].items() if harmed(under) and at[2:] not in bad_requests]
    if len(ours) >= most_harmed:
        red.append("answers-harmed")
    sessions = {s: len({at[2] for at in scores[s]}) for s in SERVERS}
    few = min(sessions.values()) < FEWEST_SESSIONS
    return {"schema": "coral-repro-accuracy/1", "word": "RED" if red else "NOT ASKED" if few else "GREEN", "red": red,
            "sessions": sessions, "answers": {s: len(scores[s]) for s in SERVERS}, "limits": told,
            "harmed": {"coral_alone": len(ours), "red_from": most_harmed},
            "furthest": {s: max(max(u) for u in scores[s].values()) for s in SERVERS},
            "repeated_share": {"%s/c%d" % at: x for at, x in sorted(repeated.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("scored", nargs="?")
    ap.add_argument("--limits", default="1,0.25", type=lambda s: [float(x) for x in s.split(",")])
    ap.add_argument("--harmed", default=1, type=int)
    args = ap.parse_args(argv)
    try:
        if args.scored is None:
            for (server, users), share in sorted(look(args.run)[1].items(), key=lambda x: x[0][::-1]):
                print("%d users, %s: %.1f %% of the tokens stand in answers that repeat themselves" % (
                    users, server, 100 * share))
            return 0
        r = judge(args.run, args.scored, args.limits, args.harmed)
    except (Refused, OSError) as e:
        print("REFUSED %s" % e)
        return 2
    with open(os.path.join(args.run, "accuracy.json"), "w") as f:
        json.dump(r, f, indent=1)
        f.write("\n")
    for x in r["limits"]:
        print("over %g nats under the best: Coral %d of %d tokens, vLLM %d of %d%s" % (
            x["limit"], x["coral"]["over"], x["coral"]["tokens"], x["vllm"]["over"], x["vllm"]["tokens"],
            "" if x["judged"] else " (told, not judged)"))
    print("answers harmed, Coral's alone: %d; furthest token: Coral %.2f, vLLM %.2f" % (
        r["harmed"]["coral_alone"], r["furthest"]["coral"], r["furthest"]["vllm"]))
    print("%s%s: %d and %d sessions" % (r["word"], ": " + ", ".join(r["red"]) if r["red"] else "",
                                        r["sessions"]["coral"], r["sessions"]["vllm"]))
    return {"GREEN": 0, "RED": 1, "NOT ASKED": 3}[r["word"]]


if __name__ == "__main__":
    sys.exit(main())
