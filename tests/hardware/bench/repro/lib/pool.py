#!/usr/bin/env python3
"""The sweep's one pool of sessions: laid once, as names of public runs, then cut for each model.

    pool.py lay RUNS.json.gz LENGTHS.json FRONT.csv POOL.json FORM=TOKENIZER.json ..   the first form counts the lengths
    pool.py cut RUNS.json.gz POOL.json FORM TOKENIZER.json OUT.jsonl                   what client.py plays

RUNS are agent runs of nebius/SWE-rebench-openhands-trajectories, [{"run", "instance", "messages"}, ..]. LENGTHS are the
prompt lengths of recorded coding sessions (TraceLab), {session: [tokens, ..]}; FRONT says how much of its first prompt a
session shares with the same person's others. Both sets are CC BY 4.0. POOL.json holds names and counts alone, no text.

A request's prompt ends where the agent speaks next, at the place nearest to the recorded length. The recorded answer is
what the agent said there, its end token counted; the next request carries it. The text is the same for every model; how
many tokens it has is not. A session is played to its MOST-th request, and in no model is it longer than LONGEST tokens:
where it would be, other runs take the place of its own. The sessions stand by falling length, so that the short ones
fill the end of a level and all users are busy for most of it. No server's time is in the choice."""
import csv
import gzip
import importlib.util
import json
import os
import random
import sys

SESSIONS, MOST, LIMIT, LONGEST, SEED = 100, 7, 30000, 40900, "pareto-sweep 29 December 2026"
END = dict(llama31="<|eot_id|>", gemma3="<end_of_turn>", dsv2_chat="<｜end▁of▁sentence｜>", v4="<｜end▁of▁sentence｜>", qwen36="<|im_end|>")


class Model:
    """A chat form (forms/form_NAME.py: head, render, MARK) and the tokenizer that counts it."""

    def __init__(self, name, tokenizer):
        from tokenizers import Tokenizer

        spec = importlib.util.spec_from_file_location("form_" + name, os.path.join(os.path.dirname(os.path.abspath(__file__)), "forms", f"form_{name}.py"))
        self.form = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.form)
        self.end, self.tokenizer = END[name], Tokenizer.from_file(tokenizer)

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def cut(self, text):
        """The text's token ids, and where each answer in it begins and how many tokens it has."""
        ids, answers = [], []
        parts = text.split(self.form.MARK)
        for i, part in enumerate(parts):
            if i:
                answer, end, part = part.partition(self.end)
                assert end, "an answer without its end"
                answer = self.ids(answer + end)
                answers.append((len(ids), len(answer)))
                ids += answer
            ids += self.ids(part + (self.form.MARK if i < len(parts) - 1 else ""))
        return ids, answers

    def session(self, s, runs):
        """A session's token ids, and (prompt's end, recorded answer's tokens) for each of its requests."""
        text, n = self.form.head(runs[s["pieces"][0][0]]["messages"], s["begins"]), 0
        for run, answers in s["pieces"]:
            m = body(runs[run])
            last = [i for i, x in enumerate(m) if x["role"] == "assistant"][answers - 1]
            text += self.form.render(m[: last + 1])
            n += answers
        ids, at = self.cut(text)
        assert len(at) == n, f"{s['name']}: {len(at)} answers for {n}"
        return ids, [at[k - 1] for k in s["asks"]]


def body(run):
    """A run without its system text, up to its last answer."""
    m = run["messages"][run["messages"][0]["role"] == "system" :]
    return m[: max(i for i, x in enumerate(m) if x["role"] == "assistant") + 1]


def read_runs(path):
    with gzip.open(path, "rt") as f:
        return {r["run"]: r for r in json.load(f)}


def busy(cost, order, users):
    """The share of a level in which all users have a session, by a clock that knows the sessions' lengths alone."""
    ends = [0] * users
    for s in order:
        i = ends.index(min(ends))
        ends[i] += cost[s["name"]]
    return min(ends) / max(ends)


def lay(runs, lengths, front, out, *models):
    runs = read_runs(runs)
    with open(lengths) as f:
        lengths = json.load(f)
    with open(front) as f:
        front = {int(r["id"]): r for r in csv.DictReader(f)}
    models = [Model(*m.split("=", 1)) for m in models]
    measure = models[0]
    rng, answers_of = random.Random(SEED), {}
    names, order = sorted(lengths), sorted(runs)
    rng.shuffle(names)
    rng.shuffle(order)

    def answers(run):
        """Where each answer of a run begins and ends, in tokens behind the run's begin."""
        if run not in answers_of:
            _, at = measure.cut(measure.form.render(body(runs[run])))
            answers_of[run] = [(b, b + n) for b, n in at]
        return answers_of[run]

    base, streams, sessions, again = len(measure.ids(measure.form.head(runs[order[0]]["messages"], "x"))), {}, [], 0

    def one(name):
        agent, number, _ = name.rsplit("-", 2)
        f = front[int(number)]
        assert f["agent"] == agent
        want = [min(x, LIMIT) for x in lengths[name][:MOST]]
        found, first = int(f["found"]), int(f["first"])
        # A long session that found nearly all of its first prompt was taken up again: it shares nothing.
        shared = 0 if found > 0.95 * first and first > 40000 else min(found, want[0] - 1)
        begins = f"{agent}-u{int(f['user']):02}" if shared else name
        pieces, n, done, k = [], base, 0, 0
        while n < shared:  # the runs with which all sessions of this person begin
            stream = streams.setdefault(begins, [])
            if k == len(stream):
                stream.append(order.pop())
            at = answers(stream[k])
            whole = sum(n + end <= shared for _, end in at)
            if whole:
                pieces.append([stream[k], whole])
                n, done = n + at[whole - 1][1], done + whole
            if whole < len(at):
                break
            k += 1
        at = []
        while not at or at[-1][0] < want[-1] + 4096:
            run = order.pop()
            its = answers(run)
            at += [(n + b, done + j + 1) for j, (b, _) in enumerate(its)]
            pieces.append([run, len(its)])
            n, done = n + its[-1][1], done + len(its)
        asks = []
        for w in want:
            left = [(p, j) for p, j in at if p <= LIMIT and j > (asks or [0])[-1]]
            if left:
                asks.append(min(left, key=lambda x: abs(x[0] - w))[1])
        while done - pieces[-1][1] >= asks[-1]:
            done -= pieces.pop()[1]
        pieces[-1][1] -= done - asks[-1]
        return dict(name=name, begins=begins, pieces=pieces, asks=asks)

    cost = {}
    for name in names[:SESSIONS]:
        while True:
            s = one(name)
            turns = [m.session(s, runs)[1] for m in models]
            if max(end + n for t in turns for end, n in t) <= LONGEST:
                break
            again += 1
        # In the measure's tokens: the answers, 20 a request for its way, one for 100 of the prompt.
        cost[name] = sum(n for _, n in turns[0]) + 20 * len(turns[0]) + turns[0][-1][0] / 100
        sessions.append(s)
    sessions.sort(key=lambda s: -cost[s["name"]])
    with open(out, "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(s, separators=(",", ":")) for s in sessions) + "\n]\n")
    print(f"{len(sessions)} sessions, {sum(len(s['asks']) for s in sessions)} requests, {sum(s['begins'] != s['name'] for s in sessions)} with a shared beginning; {len({r for s in sessions for r, _ in s['pieces']})} runs; laid again for their length: {again}")
    print("all users busy, by lengths alone: " + ", ".join(f"{n}: {busy(cost, sessions, n):.2f}" for n in (1, 3, 8, 12, 24, 32)))


def cut(runs, pool, form, tokenizer, out):
    runs, model = read_runs(runs), Model(form, tokenizer)
    with open(pool) as f:
        sessions = json.load(f)
    prompts = answers = longest = requests = 0
    with open(out, "w") as f:
        for s in sessions:
            ids, turns = model.session(s, runs)
            f.write(json.dumps(dict(name=s["name"], ids=ids[: turns[-1][0]], turns=turns), separators=(",", ":")) + "\n")
            requests += len(turns)
            prompts, answers = prompts + sum(p for p, _ in turns), answers + sum(n for _, n in turns)
            longest = max([longest] + [p + n for p, n in turns])
    print(f"{form}: {len(sessions)} sessions, {requests} requests, {prompts} prompt tokens sent, {answers} answer tokens, longest text {longest}")


if __name__ == "__main__":
    if len(sys.argv) < 7 or sys.argv[1] not in ("lay", "cut"):
        sys.exit(__doc__)
    dict(lay=lay, cut=cut)[sys.argv[1]](*sys.argv[2:])
