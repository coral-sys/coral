#!/usr/bin/env python3
"""RWKV-7 at tiny sizes in 64-bit floats: the tokens of six prompts and of twelve longer ones, with their first and last logits, as `tiny_rwkv7.json`.

Written from the formulas of the RWKV-7 paper (arXiv 2503.14456) and checked line by line against the authors' published
step: BlinkDL/RWKV-LM, RWKV-v7/rwkv_v7_numpy.py at commit cf96d5dd9f433a92a9e1cb7150039051c62680ee and
RWKV-v7/rwkv_v7_demo_rnn.py at 7b358d764eaa87e4108ff29e680f0c22d48490a6. No formula differs. Their time_mixing and
channel_mixing of the first file, run by hand on the weights here in 64 bits, give the first and last logits of all six
prompts to 1.2e-14. It reads nothing of Coral's: no graph, no kernel.
The weights are made up. Each number is a hash of its tensor's name and its place, and the test makes the same ones.

    python3 tiny_rwkv7.py > tiny_rwkv7.json
"""
import hashlib
import json
import struct

import numpy as np

C = dict(n_layer=2, n_embd=8, head_size=4, dim_ffn=12, vocab_size=32, decay_rank=3, a_rank=2, v_rank=5, gate_rank=6, ctx_len=512)
PROMPTS = [[3, 17, 5], [9], [1, 2, 3, 4, 5, 6, 7, 8, 9], [30, 30, 11, 0, 25, 13, 7, 7, 19, 2, 28, 14], [21, 4], list(range(31, 2, -2))]
WORDS = [8, 12, 6, 7, 16, 9]
# Prompts for the tests that take them in pieces: around 8, 16 and 64 tokens, which are the pieces there, and one of 300. Each gives four tokens.
LONG = [1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 300]
LONG_WORDS = 4
MASK = (1 << 64) - 1


def shapes():
    c, f, h, s = C["n_embd"], C["dim_ffn"], C["n_embd"] // C["head_size"], C["head_size"]
    out = {"emb.weight": [C["vocab_size"], c], "blocks.0.ln0.weight": [c], "blocks.0.ln0.bias": [c]}
    for i in range(C["n_layer"]):
        b = f"blocks.{i}."
        for ln in ("ln1", "ln2"):
            out[b + ln + ".weight"] = [c]
            out[b + ln + ".bias"] = [c]
        for x in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "w0", "a0", "k_k", "k_a"):
            out[b + "att." + x] = [1, 1, c]
        lora = [("w", C["decay_rank"]), ("a", C["a_rank"]), ("g", C["gate_rank"])]
        if i > 0:  # the first layer gives its value and mixes none in
            out[b + "att.v0"] = [1, 1, c]
            lora.append(("v", C["v_rank"]))
        for x, r in lora:
            out[b + f"att.{x}1"] = [c, r]
            out[b + f"att.{x}2"] = [r, c]
        out[b + "att.r_k"] = [h, s]
        for x in ("receptance", "key", "value", "output"):
            out[b + f"att.{x}.weight"] = [c, c]
        out[b + "att.ln_x.weight"] = [c]
        out[b + "att.ln_x.bias"] = [c]
        out[b + "ffn.x_k"] = [1, 1, c]
        out[b + "ffn.key.weight"] = [f, c]
        out[b + "ffn.value.weight"] = [c, f]
    out["ln_out.weight"] = [c]
    out["ln_out.bias"] = [c]
    out["head.weight"] = [C["vocab_size"], c]
    return out


def numbers(name, n):
    """`n` numbers in [-0.5, 0.5) by a hash; a norm's scale lies about 1 and its offset keeps that range, a mix lies in [0, 1), and every other tensor has three times the size."""
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = ((seed ^ b) * 0x100000001B3) & MASK
    out = []
    for i in range(n):
        x = seed ^ ((i * 0x9E3779B97F4A7C15) & MASK)
        x ^= x >> 33
        x = (x * 0xFF51AFD7ED558CCD) & MASK
        x ^= x >> 33
        y = (x % 1000000) / 1000000.0 - 0.5
        leaf = name.split(".")[-1]
        if ".ln" in name or name.startswith("ln_"):
            y = 1.0 + y if leaf == "weight" else y
        elif leaf.startswith("x_"):
            y += 0.5
        else:
            y *= 3.0
        out.append(struct.unpack("<f", struct.pack("<f", y))[0])
    return out


W = {k: np.array(numbers(k, int(np.prod(s))), dtype=np.float64).reshape(s) for k, s in shapes().items()}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def norm(x, w, b, eps):
    """Each row to mean 0 and variance 1; all rows then scaled and moved."""
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return ((x - m) / np.sqrt(v + eps)).reshape(-1) * w + b


def step(token, state):
    c, s = C["n_embd"], C["head_size"]
    h = c // s
    ln = lambda x, n: norm(x[None, :], W[n + ".weight"], W[n + ".bias"], 1e-5)
    x = ln(W["emb.weight"][token], "blocks.0.ln0")
    first = None
    for i in range(C["n_layer"]):
        t = lambda n: W[f"blocks.{i}.att.{n}"].squeeze() if W[f"blocks.{i}.att.{n}"].ndim == 3 else W[f"blocks.{i}.att.{n}"]
        now = ln(x, f"blocks.{i}.ln1")
        old, state[i][0] = state[i][0], now
        mix = {k: now + t("x_" + k) * (old - now) for k in "rwkvag"}
        r = t("receptance.weight") @ mix["r"]
        w = np.exp(-np.exp(-0.5) * sigmoid(np.tanh(mix["w"] @ t("w1")) @ t("w2") + t("w0")))
        k = t("key.weight") @ mix["k"]
        v = t("value.weight") @ mix["v"]
        if first is None:
            first = v
        else:
            v = v + (first - v) * sigmoid(mix["v"] @ t("v1") @ t("v2") + t("v0"))
        a = sigmoid(mix["a"] @ t("a1") @ t("a2") + t("a0"))
        g = sigmoid(mix["g"] @ t("g1")) @ t("g2")
        unit = (k * t("k_k")).reshape(h, s)
        unit = unit / np.maximum(np.sqrt((unit**2).sum(axis=1, keepdims=True)), 1e-12)
        k = (k + k * (a - 1.0) * t("k_a")).reshape(h, s)
        r, w, v, a = (z.reshape(h, s) for z in (r, w, v, a))
        new = np.zeros_like(state[i][1])
        for head in range(h):
            m = state[i][1][head]
            new[head] = m * w[head][None, :] - np.outer(m @ unit[head], unit[head] * a[head]) + np.outer(v[head], k[head])
        state[i][1] = new
        y = np.einsum("hij,hj->hi", new, r)
        y = norm(y, t("ln_x.weight"), t("ln_x.bias"), 64e-5).reshape(h, s)
        y = y + (r * k * t("r_k")).sum(axis=1, keepdims=True) * v
        x = x + t("output.weight") @ (y.reshape(-1) * g)
        now = ln(x, f"blocks.{i}.ln2")
        old, state[i][2] = state[i][2], now
        f = lambda n: W[f"blocks.{i}.ffn.{n}"]
        x = x + f("value.weight") @ np.maximum(f("key.weight") @ (now + f("x_k").squeeze() * (old - now)), 0.0) ** 2
    return W["head.weight"] @ ln(x, "ln_out")


def run(prompt, words):
    c, s = C["n_embd"], C["head_size"]
    state = [[np.zeros(c), np.zeros((c // s, s, s)), np.zeros(c)] for _ in range(C["n_layer"])]
    for token in prompt:
        logits = step(token, state)
    out, leads, rows = [], [], []
    for n in range(words):
        best = np.argsort(-logits)
        out.append(int(best[0]))
        leads.append(float(logits[best[0]] - logits[best[1]]))
        rows.append([float(z) for z in logits])
        if n + 1 < words:
            logits = step(out[-1], state)
    return dict(prompt=prompt, tokens=out, leads=leads, first_logits=rows[0], last_logits=rows[-1])


def long_prompt(n):
    """`n` tokens, each a hash of `n` and its place. The hash gives numbers in [-1.5, 1.5) for this name."""
    return [min(int((v + 1.5) / 3.0 * C["vocab_size"]), C["vocab_size"] - 1) for v in numbers(f"prompt.{n}", n)]


def main():
    stored = b"".join(
        n.encode() + b"\0" + struct.pack(f"<{W[n].size}f", *W[n].reshape(-1)) for n in sorted(W)
    )
    cases = [run(p, n) for p, n in zip(PROMPTS, WORDS)]
    long = [run(long_prompt(n), LONG_WORDS) for n in LONG]
    print(json.dumps(dict(config=C, weights_sha256=hashlib.sha256(stored).hexdigest(), cases=cases, long=long), indent=1))


if __name__ == "__main__":
    main()
