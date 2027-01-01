"""The rehearsal without chips: a small Gemma 3 on eight simulated devices, its tokens against a plain forward pass, then planted faults.

    small.py STEPS [PART]      all parts side by side, or one of them

STEPS: the step folder of the small model (7 layers, a window of 16, pages of 4, 8 requests, steps of 4 and 16 rows); its weights are drawn here.
**The rule, fixed before the first run.** The plain pass runs over each text with the tokens that the steps gave it. A token is right if its logit is behind the best by at most `limit`: twice the most that rounding to 16 bits behind every operator moves any logit of the same plain pass.
Exit code 0: every token of the right run is right, pages were taken again, and each planted fault gave a token that is not right. 1: not so. 3: something did not run."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
import run  # noqa: E402  (sets the eight devices)
import plain  # noqa: E402
import runner  # noqa: E402
import numpy as np  # noqa: E402

#: More texts than places; most prompts are longer than the window and some shorter.
LONG = [1, 30, 45, 7, 60, 23, 12, 3, 52, 9, 38, 17, 28, 64, 5, 41, 20, 2, 57, 34, 49, 15, 26, 62]


def texts(vocab):
    rng = np.random.default_rng(11)
    return [{"id": i, "prompt": [int(t) for t in rng.integers(0, vocab, n)], "want": 18 + 5 * i % 23} for i, n in enumerate(LONG)]


class Judge:
    def __init__(self, c, w):
        self.c, self.w = c, w

    def __call__(self, ended):
        """How many tokens there are, how many are the plain pass's best, how many are not right, the largest distance, and the limit."""
        best = off = count = 0
        far, limit, all_ = 0.0, 0.0, []
        for r in ended:
            y = plain.forward(self.c, self.w, r.text[:-1])
            limit = max(limit, 2 * float(np.abs(y - plain.forward(self.c, self.w, r.text[:-1], True)).max()))
            all_.append((r, y[len(r.prompt) - 1 :]))
        for r, y in all_:
            behind = y.max(1) - y[np.arange(len(y)), r.tokens]
            count, best, far = count + len(y), best + int((behind == 0).sum()), max(far, float(behind.max()))
            off += int((behind > limit).sum())
        return count, best, off, far, limit


def exchange(model, name="layers.3.self_attn.q_proj"):
    """The slices of ranks 2 and 3 of a product, each on the other's chip."""
    import jax

    a, b = (next(k for k in model.single if k[0] == "weight" and name in k[1] and k[-1] == chip) for chip in (2, 3))
    on = lambda k: model.programs.devices[k[-1]]  # noqa: E731
    model.single[a], model.single[b] = jax.device_put(model.single[b], on(a)), jax.device_put(model.single[a], on(b))


#: The parts, each a process of its own: `right` compares two runs, before and behind a fault.
PARTS = ("right", *run.h.PLANTS, "ranks", "tight")


def part(folder, name):
    c = plain.config_of(folder)
    with tempfile.TemporaryDirectory() as at:
        plain.make_checkpoint(at, c)
        w, asked = plain.read(at), texts(c["vocab_size"])
        judge, model, wrong = Judge(c, w), runner.Model(folder, at), 0

        def round_(what, right, **more):
            nonlocal wrong
            host = run.play(model, asked, stop=-9, steps=False, **more)
            count, best, off, far, limit = judge(host.ended)
            seen = host.report()
            good = count == sum(t["want"] for t in asked) and (off == 0) == right
            if right:
                good &= seen["harmed"] == 0 and seen["window pages taken again"] > 80 and seen["whole-text pages taken again"] > 40 and seen["steps that leave a running request out"] > 20 and seen["prompt pieces beside single rows"] > 10 and seen["steps with absent requests"] > 0
            wrong += not good
            print(f"{'ok  ' if good else 'FAIL'} {what}: {count} tokens of {len(host.ended)} texts, {best} the plain pass's best, {off} beyond the limit, the furthest {far:.3f} of {limit:.3f}; {json.dumps(seen)}", flush=True)
            return [r.tokens for r in sorted(host.ended, key=lambda r: r.id)]

        if name == "right":
            first = round_("right", True)
            round_("planted: early, to leave other numbers in the pools", False, plant="early")
            same = first == round_("right once more, over those pools", True)
            wrong += not same
            print(f"{'ok  ' if same else 'FAIL'} the two right runs have the same tokens")
        elif name == "tight":
            round_("right, with 48 pages of the window's store and pieces of 3 rows", True, limit=[192, 48], piece=3)
        elif name == "ranks":
            exchange(model)
            round_("planted: the slices of ranks 2 and 3 of a product exchanged", False)
        else:
            round_(f"planted: {name}", False, plant=name)
    return 1 if wrong else 0


def main():
    if len(sys.argv) > 2:
        return part(Path(sys.argv[1]), sys.argv[2])
    import subprocess

    all_ = [(p, subprocess.Popen([sys.executable, __file__, sys.argv[1], p], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for p in PARTS]
    right = 0
    for name, p in all_:
        said, _ = p.communicate()
        right += p.returncode == 0
        print(f"--- {name}: exit code {p.returncode}\n{said[-4000:]}", flush=True)
    print(f"SMALL {right} of {len(PARTS)} parts right")
    return 0 if right == len(PARTS) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"DID NOT RUN {type(e).__name__}: {str(e)[:900]}")
        sys.exit(3)
