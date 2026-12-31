#!/usr/bin/env python3
"""Mamba-2 at tiny sizes in 64-bit floats: the tokens and some logits of six prompts and of twelve longer ones, as `tiny_mamba2.json`.

A plain forward over the whole text, once for every token, so that no state is kept anywhere: the convolution reads the
inputs before it, and the state after a token is the sum over all tokens up to it, each decayed by the tokens behind it.
Written from the Mamba-2 paper (arXiv 2405.21060) and the authors' published block: state-spaces/mamba,
mamba_ssm/modules/mamba2.py at commit 6b72c122713bb769cc82c6b8e6d019c53d27d6a1 and mamba_ssm/ops/triton/layernorm_gated.py
at 60dadf2e0ee730ac337035d5533de10bc26e4847. No formula differs. Their Mamba2.step, run by hand on the weights here in 64
bits, gives the logits of every token of all six prompts to 2.0e-14; the gated norm there was written after their
rms_norm_ref, since the file needs a GPU, and their one 32-bit exponential was taken in 64. The tensors have the names of
transformers' Mamba2ForCausalLM. It reads nothing of Coral's: no graph, no kernel.
The weights are made up. Each number is a hash of its tensor's name and its place, and the test makes the same ones.

    python3 tiny_mamba2.py > tiny_mamba2.json
"""
import hashlib
import json
import struct

import numpy as np

C = dict(num_hidden_layers=2, hidden_size=8, expand=2, head_dim=4, num_heads=4, state_size=3, conv_kernel=4, vocab_size=32)
CONTEXT = 512
EPS = 1e-5
PROMPTS = [[3, 17, 5], [9], [1, 2, 3, 4, 5, 6, 7, 8, 9], [30, 30, 11, 0, 25, 13, 7, 7, 19, 2, 28, 14], [21, 4], list(range(31, 2, -2))]
WORDS = [8, 12, 6, 7, 16, 9]
# Prompts for the tests that take them in pieces: around 8, 16 and 64 tokens, which are the pieces there, and one of 300. Each gives four tokens.
LONG = [1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 300]
LONG_WORDS = 4
MASK = (1 << 64) - 1


def shapes():
    d, inner, n, h = C["hidden_size"], C["expand"] * C["hidden_size"], C["state_size"], C["num_heads"]
    out = {"backbone.embeddings.weight": [C["vocab_size"], d], "backbone.norm_f.weight": [d]}
    for i in range(C["num_hidden_layers"]):
        b = f"backbone.layers.{i}."
        out[b + "norm.weight"] = [d]
        b += "mixer."
        out[b + "in_proj.weight"] = [2 * inner + 2 * n + h, d]
        out[b + "conv1d.weight"] = [inner + 2 * n, 1, C["conv_kernel"]]
        out[b + "conv1d.bias"] = [inner + 2 * n]
        for x in ("A_log", "D", "dt_bias"):
            out[b + x] = [h]
        out[b + "norm.weight"] = [inner]
        out[b + "out_proj.weight"] = [d, inner]
    return out


def numbers(name, n):
    """`n` numbers in [-0.5, 0.5) by a hash. A norm's scale and `D` lie about 1; `A_log` has twice the size and `dt_bias` too, about -1; every other tensor has three times it."""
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
        if "norm" in name or leaf == "D":
            y = 1.0 + y
        elif leaf == "A_log":
            y *= 2.0
        elif leaf == "dt_bias":
            y = y * 2.0 - 1.0
        else:
            y *= 3.0
        out.append(struct.unpack("<f", struct.pack("<f", y))[0])
    return out


W = {k: np.array(numbers(k, int(np.prod(s))), dtype=np.float64).reshape(s) for k, s in shapes().items()}


def silu(x):
    return x / (1.0 + np.exp(-x))


def norm(x, w):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS) * w


def mixer(u, w):
    """The block over the whole text: `u` has a row a token."""
    inner, n, h, p, k = C["expand"] * C["hidden_size"], C["state_size"], C["num_heads"], C["head_dim"], C["conv_kernel"]
    z, xbc, dt = np.split(u @ w("in_proj.weight").T, [inner, 2 * inner + 2 * n], axis=1)
    taps = w("conv1d.weight")[:, 0, :]
    out = np.zeros_like(xbc)
    for t in range(len(u)):
        for j in range(k):  # the newest input has the last weight; before the text there is nothing
            if t - j >= 0:
                out[t] += xbc[t - j] * taps[:, k - 1 - j]
    x, b, c = np.split(silu(out + w("conv1d.bias")), [inner, inner + n], axis=1)
    x = x.reshape(-1, h, p)
    dt = np.log1p(np.exp(dt + w("dt_bias")))
    rate = np.exp(w("A_log"))
    y = np.zeros_like(x)
    for t in range(len(u)):
        for s in range(t + 1):
            left = np.exp(-rate * dt[s + 1 : t + 1].sum(axis=0))  # what is left at token t of what token s wrote
            y[t] += (left * dt[s])[:, None] * x[s] * (b[s] @ c[t])
        y[t] += w("D")[:, None] * x[t]
    return norm(y.reshape(-1, inner) * silu(z), w("norm.weight")) @ w("out_proj.weight").T


def logits(text):
    x = W["backbone.embeddings.weight"][text]
    for i in range(C["num_hidden_layers"]):
        b = f"backbone.layers.{i}."
        x = x + mixer(norm(x, W[b + "norm.weight"]), lambda name: W[b + "mixer." + name])
    return norm(x[-1], W["backbone.norm_f.weight"]) @ W["backbone.embeddings.weight"].T


def run(prompt, words):
    text, leads, rows = list(prompt), [], []
    for _ in range(words):
        rows.append([float(v) for v in logits(text)])
        best = np.argsort(rows[-1])[::-1]
        text.append(int(best[0]))
        leads.append(rows[-1][best[0]] - rows[-1][best[1]])
    return dict(prompt=prompt, tokens=text[len(prompt) :], leads=leads, first_logits=rows[0], last_logits=rows[-1])


def long_prompt(n):
    """`n` tokens, each a hash of `n` and its place. The hash gives numbers in [-1.5, 1.5) for this name."""
    return [min(int((v + 1.5) / 3.0 * C["vocab_size"]), C["vocab_size"] - 1) for v in numbers(f"prompt.{n}", n)]


def main():
    stored = b"".join(n.encode() + b"\0" + struct.pack(f"<{W[n].size}f", *W[n].reshape(-1)) for n in sorted(W))
    cases = [run(p, n) for p, n in zip(PROMPTS, WORDS)]
    long = [run(long_prompt(n), LONG_WORDS) for n in LONG]
    # As the family's config.json has it, but for the context, which the family does not name and a server asks for.
    config = dict(C, model_type="mamba2", n_groups=1, layer_norm_epsilon=EPS, tie_word_embeddings=True, max_position_embeddings=CONTEXT)
    print(json.dumps(dict(config=config, weights_sha256=hashlib.sha256(stored).hexdigest(), cases=cases, long=long), indent=1))


if __name__ == "__main__":
    main()
