"""Greedy tokens of Gemma 3 by the steps of a folder, on eight chips.

    run.py STEPS WEIGHTS OUT TEXTS.. [--built DIR] [--twice NAME] [--first N] [--want N] [--stop ID] [--plant early|first|low|listed] [--swap NAME:A:B] [--limit WHOLE:WINDOW] [--piece ROWS]

STEPS: a step folder (`runner.py`). WEIGHTS: the folder of the safetensors files. TEXTS: files `{"texts": [{"id", "prompt": [ids], "want": n}]}`, played one after the other with the weights loaded once.
For a file `short.json` OUT gets `answers-short.json`, `{"texts": [{"id", "prompt", "tokens"}]}`, and a log of its steps, a line `STEP` a step: its size, the live rows, the requests, the pieces of prompts, the pages given back, the host's milliseconds before it, and those until its tokens were here.
--built: the folder of `tpubuild build` with the compiled programs; without it they are compiled here. --twice: this file is played twice, and every token has to be the same. --first, --want: the first N texts alone, and at most so many tokens each.
--stop: the token that ends a text, its last one then; -1 for none, as the judge of the answers wants it.
Exit code 0: every text has its tokens. 1: two plays gave other tokens; the answers are there. 3: something did not run."""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

if os.environ.get("JAX_PLATFORMS") == "cpu":
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8 " + os.environ.get("XLA_FLAGS", "")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host as h  # noqa: E402
import runner  # noqa: E402

STOP = 106


def play(model, texts, stop=STOP, plant=None, limit=None, piece=None, say=print, steps=True):
    """The host over `texts` until all have their tokens."""
    host, times = h.Host(model.steps, texts, stop, plant, limit, piece), {}
    while True:
        begin = time.perf_counter()
        step = host.next()
        if step is None:
            break
        ready = time.perf_counter()
        tokens = model.run(step.rows, step.tables)
        end = time.perf_counter()
        host.told(step, tokens)
        took = (ready - begin) * 1e3, (end - ready) * 1e3
        times.setdefault(step.rows, []).append(took)
        if steps:
            c = host.counts
            say(f"STEP {c['steps']} rows {step.rows} live {step.live} requests {sum(1 for r in step.tables['starts'][1:] - step.tables['starts'][:-1] if r)} pieces {step.pieces} back {c['window pages given back']} host {took[0]:.2f} ms chips {took[1]:.2f} ms", flush=True)
    for rows, t in sorted(times.items()):
        a, b = zip(*t)
        say(f"TIME steps of {rows} rows: {len(t)}, host {statistics.median(a):.2f} ms, chips {statistics.median(b):.2f} ms in the median, {min(b):.2f} the least, {max(b):.2f} the most", flush=True)
    return host


def main():
    q = argparse.ArgumentParser()
    for name in ("steps", "weights", "out"):
        q.add_argument(name, type=Path)
    q.add_argument("texts", type=Path, nargs="+")
    q.add_argument("--built", type=Path)
    q.add_argument("--twice", default="")
    q.add_argument("--first", type=int)
    q.add_argument("--want", type=int)
    q.add_argument("--stop", type=int, default=STOP)
    q.add_argument("--plant", choices=h.PLANTS)
    q.add_argument("--swap", help="a piece of a weight's name and two chips, NAME:2:3")
    q.add_argument("--limit", help="how many pages of each store are used at all, WHOLE:WINDOW")
    q.add_argument("--piece", type=int, help="the most rows of a prompt in one step")
    a = q.parse_args()
    files = {p.stem: json.loads(p.read_text())["texts"][: a.first] for p in a.texts}
    if len(files) != len(a.texts) or not all(files.values()):
        raise runner.Bad("two files of one name, or one without a text")
    say = lambda s, **more: print(s, flush=True)  # noqa: E731
    swap = a.swap and (a.swap.split(":")[0], *map(int, a.swap.split(":")[1:]))
    a.out.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    model = runner.Model(a.steps, a.weights, a.built, swap, say=say)
    say(f"READY after {time.monotonic() - begin:.0f} s")
    rc, limit = 0, a.limit and [int(n) for n in a.limit.split(":")]
    for name, texts in files.items():
        texts = [t | {"want": min(a.want or t["want"], t["want"])} for t in texts]
        plays = []
        for turn in range(1 + (name == a.twice)):
            start = time.monotonic()
            with open(a.out / f"steps-{name}{turn or ''}.log", "w") as log:
                host = play(model, texts, a.stop, a.plant, limit, a.piece, say=lambda s, **more: print(s, file=log, **more) if s.startswith("STEP") else say(s))
            got = {r.id: r for r in host.ended}
            out = [{"id": t["id"], "prompt": t["prompt"], "tokens": got[t["id"]].tokens} for t in texts]
            plays.append(out)
            (a.out / f"answers-{name}{turn or ''}.json").write_text(json.dumps({"texts": out}))
            say(f"SEEN {name}: {host.report()}")
            say(f"ANSWERS {name}: {len(out)} of {len(texts)} texts, {sum(len(t['tokens']) for t in out)} of {sum(t['want'] for t in texts)} tokens, {time.monotonic() - start:.1f} s; text {out[0]['id']} begins {out[0]['tokens'][:12]}")
        if len(plays) == 2:
            same = sum(x["tokens"] == y["tokens"] for x, y in zip(*plays))
            say(f"TWICE {name}: {same} of {len(texts)} texts have the same tokens both times")
            rc = rc or same != len(texts)
    return int(rc)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"DID NOT RUN {type(e).__name__}: {str(e)[:900]}", flush=True)
        sys.exit(3)
