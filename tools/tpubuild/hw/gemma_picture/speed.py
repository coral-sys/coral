"""Where a picture's time goes on one v6e chip, and what other forms of its attention would take.

    speed.py --compile    each form compiled for v6e without a chip: the compiler's own count of cycles, and the memory besides
    speed.py              on one chip: the time of each form, the median of 20 calls, and how far its result is from the 32-bit one

The forms are of one attention of 4,096 patches, 16 heads of 72 numbers, in 16 bits, and of the other parts of a layer. Made-up numbers: only time and the order of the distances are read from here, no verdict."""
import argparse
import re
import time

import jax
import jax.numpy as jnp
import numpy as np

N, HEADS, DIM, WIDTH, INNER = 4096, 16, 72, 1152, 4304
F32, BF16 = jnp.float32, jnp.bfloat16


def some(q, k, v, scores=F32, soft=F32, held=BF16, out=F32):
    """The queries `[n, heads, dim]` over all keys and values: the element of the scores, of the softmax, of the shares and of the sum."""
    s = jnp.einsum("nhd,mhd->hnm", q, k, preferred_element_type=scores)
    s = s.astype(soft) * jnp.asarray(DIM**-0.5, soft)
    e = jnp.exp(s - s.max(-1, keepdims=True))
    w = (e / e.sum(-1, keepdims=True)).astype(held)
    return jnp.einsum("hnm,mhd->nhd", w, v.astype(held), preferred_element_type=out).astype(BF16)


def shared_behind(q, k, v):
    """The sum of the shares is divided out behind the product, once a number of the result and not once a score."""
    s = jnp.einsum("nhd,mhd->hnm", q, k, preferred_element_type=F32)
    e = jnp.exp((s - s.max(-1, keepdims=True)) * DIM**-0.5)
    out = jnp.einsum("hnm,mhd->nhd", e.astype(BF16), v, preferred_element_type=F32)
    return (out / e.sum(-1).T[..., None]).astype(BF16)


def behind(step, n=N):
    return lambda q, k, v: jnp.concatenate([shared_behind(q[i : min(i + step, n)], k, v) for i in range(0, n, step)])


def runs(step, **kinds):
    return lambda q, k, v: jnp.concatenate([some(q[i : i + step], k, v, **kinds) for i in range(0, N, step)])


def loop(step, **kinds):
    return lambda q, k, v: jax.lax.map(lambda x: some(x, k, v, **kinds), q.reshape(N // step, step, HEADS, DIM)).reshape(N, HEADS, DIM)


def by_head(q, k, v):
    one = lambda x: some(*(a[:, None] for a in x))[:, 0]
    return jax.lax.map(one, tuple(a.transpose(1, 0, 2) for a in (q, k, v))).transpose(1, 0, 2)


ATTENTIONS = {
    "now: runs of 512, 32 bits": runs(512),
    "runs of 1024": runs(1024),
    "runs of 256": runs(256),
    "runs of 384": runs(384),
    "runs of 320": runs(320),
    "runs of 128": runs(128),
    "divided behind, runs of 512": behind(512),
    "divided behind, runs of 384": behind(384),
    "divided behind, runs of 256": behind(256),
    "divided behind, runs of 128": behind(128),
    "one chip of eight: 512 queries in runs of 256": lambda q, k, v: jnp.concatenate([some(q[i : i + 256], k, v) for i in (0, 256)]),
    "one chip of eight, divided behind, runs of 256": behind(256, 512),
    "runs of 64": runs(64),
    "whole": runs(4096),
    "loop of 512": loop(512),
    "loop of 256": loop(256),
    "loop of 128": loop(128),
    "a head at a time": by_head,
    "scores in 16 bits, runs of 512": runs(512, scores=BF16),
    "scores in 16 bits, runs of 256": runs(256, scores=BF16),
    "scores in 16 bits, whole": runs(4096, scores=BF16),
    "scores and sum in 16 bits, whole": runs(4096, scores=BF16, out=BF16),
    "all in 16 bits, runs of 512": runs(512, scores=BF16, soft=BF16, out=BF16),
    "all in 16 bits, whole": runs(4096, scores=BF16, soft=BF16, out=BF16),
    "jax.nn, whole": lambda q, k, v: jax.nn.dot_product_attention(q[None], k[None], v[None])[0],
    "one chip of eight: 512 queries": lambda q, k, v: some(q[:512], k, v),
    "one chip of eight, scores in 16 bits": lambda q, k, v: some(q[:512], k, v, scores=BF16),
}


def product(x, w):
    return jnp.einsum("nk,mk->nm", x, w, preferred_element_type=F32).astype(BF16)


def norm(x):
    full = x.astype(F32)
    off = full - full.mean(-1, keepdims=True)
    return (off * jax.lax.rsqrt(jnp.square(off).mean(-1, keepdims=True) + 1e-6)).astype(BF16)


OTHERS = {
    "the four products of width 1,152": lambda x, w, up, down: product(product(x, w) + product(x, w + 1) + product(x, w + 2), w),
    "the feed-forward part": lambda x, w, up, down: product(jax.nn.gelu(product(x, up).astype(F32), approximate=True).astype(BF16), down),
    "the two norms": lambda x, w, up, down: norm(norm(x) + x),
}


def given():
    rng = np.random.default_rng(3)
    draw = lambda *shape: jnp.asarray(rng.standard_normal(shape, np.float32), BF16)
    # Queries and keys as a layer has them: some patches take much of a few, most a little of all.
    q, k, v = draw(N, HEADS, DIM), draw(N, HEADS, DIM), draw(N, HEADS, DIM)
    return (q * 1.5, k * 1.5, v), (draw(N, WIDTH), draw(WIDTH, WIDTH) / 34, draw(INNER, WIDTH) / 34, draw(WIDTH, INNER) / 66)


def cycles(text):
    """The compiler's estimate, of the entry and of all that it calls in loops, each once."""
    parts, name = {}, None
    for line in text.splitlines():
        if line.endswith("{") and ") -> " in line and not line.startswith(" "):
            name = "entry" if line.startswith("ENTRY ") else line.split(" ", 1)[0]
        found = re.search(r'"estimated_cycles":"(\d+)"', line)
        if found and name:
            parts[name] = parts.get(name, 0) + int(found[1])
    return parts.get("entry", 0), sum(n for p, n in parts.items() if p != "entry")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    if a.compile:
        from tpubuild import targets

        chip = targets.TARGETS["v6e-1"].devices()[0]
        place = jax.sharding.SingleDeviceSharding(chip)
    small, large = given()
    bad = 0
    forms = [(n, f, small) for n, f in ATTENTIONS.items()] + [(n, f, large) for n, f in OTHERS.items()]
    exact = None if a.compile else np.asarray(jax.jit(runs(512, held=F32))(*small).astype(F32), np.float64)
    for name, form, args in forms:
        try:
            if a.compile:
                shapes = [jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=place) for x in args]
                made = jax.jit(form).lower(*shapes).compile()
                text = made.as_text()
                own, called = cycles(text)
                own_kernel = "online-softmax" in text or "online_softmax" in text
                print(f"FORM {name}: {own} cycles, in loops {called} a turn, besides {made.memory_analysis().temp_size_in_bytes} bytes, kernel of the compiler's own {own_kernel}", flush=True)
                continue
            made = jax.jit(form)
            out = jax.block_until_ready(made(*args))
            took = []
            for _ in range(21):
                t = time.perf_counter()
                jax.block_until_ready(made(*args))
                took.append(1000 * (time.perf_counter() - t))
            took = sorted(took[1:])
            far = f", {np.abs(np.asarray(out.astype(F32), np.float64) - exact[: len(out)]).mean():.3g} from 32 bits" if args is small else ""
            print(f"FORM {name}: {took[10]:.3f} ms, {took[0]:.3f} to {took[-1]:.3f}{far}", flush=True)
        except Exception as e:  # each form stands alone: one that the compiler refuses is a result
            bad += 1
            print(f"FORM {name}: REFUSED: {str(e).splitlines()[0][:300]}", flush=True)
    print(f"{len(forms) - bad} of {len(forms)} forms, {bad} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
