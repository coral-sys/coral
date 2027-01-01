#!/usr/bin/env python3
"""Every word of a file of answers against the plain forward of llama_step.py: judge.py MODEL ANSWERS.jsonl OUT.jsonl [--chips 8]
A line of ANSWERS: {"name", "ids", "words"}; of OUT the same with, for each word, `behind`: by how much its score lies behind the best one's, 0 if it is the best;
and `lead`: by how much the best one leads there."""
import argparse, functools, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
import llama_step as ls


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model"), a.add_argument("answers"), a.add_argument("out")
    a.add_argument("--chips", type=int, default=8)
    a = a.parse_args()
    began, own = time.time(), [json.loads(l) for l in open(a.answers)]
    mesh = Mesh(np.array(jax.devices()[: a.chips]), ("d",))
    p = ls.load(a.model, mesh, False)
    say = lambda x: print(f"{time.time() - began:6.1f} s {x}", flush=True)
    say("weights there")
    whole = functools.lru_cache(None)(lambda given: jax.jit(jax.shard_map(lambda p, ids, *ask: ls.make_whole(p, ids, a.chips, *ask), mesh=mesh, in_specs=(ls.specs(p), *[P()] * given), out_specs=P(), check_vma=False)))
    size = lambda o: next(k for k in (128, 256, 384, 512, 1024, 2048, 4096, 8192) if len(o["ids"]) + len(o["words"]) <= k)
    out, sizes = open(a.out, "w"), {}
    for o in own:
        sizes.setdefault(size(o), []).append(o)
    for K, those in sorted(sizes.items()):
        rows = {128: 32, 256: 32, 384: 16, 512: 16, 1024: 8, 2048: 4, 4096: 1, 8192: 1}[K]
        for lo in range(0, len(those), rows):
            part = those[lo : lo + rows]
            b, ask = np.zeros((rows, K), np.int32), np.zeros((rows, K, 3), np.int32)
            for r, o in enumerate(part):
                t = o["ids"] + o["words"]
                b[r, : len(t)], ask[r, : len(t) - 1, 0] = t, t[1:]
            best, _, two = map(np.asarray, whole(1)(p, b))
            ask[..., 1], ask[..., 2] = best, np.where(two[..., 0] == best, two[..., 1], two[..., 0])
            mine, top, next_ = np.moveaxis(np.asarray(whole(2)(p, b, ask)), 2, 0)  # all three from one program
            for r, o in enumerate(part):
                at = np.arange(len(o["ids"]) - 1, len(o["ids"]) + len(o["words"]) - 1)
                same = best[r, at] == o["words"]
                o["behind"] = [0.0 if s else round(float(g), 4) for s, g in zip(same, top[r, at] - mine[r, at])]
                o["lead"] = [round(float(g), 4) for g in top[r, at] - next_[r, at]]
                if not np.isfinite(top[r, at]).all():
                    raise SystemExit(f"{o['name']}: the plain forward gives numbers that are not finite")
                out.write(json.dumps(o) + "\n")
        say(f"{len(those)} texts of up to {K} words")
    out.close()


if __name__ == "__main__":
    main()
