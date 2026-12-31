#!/usr/bin/env python3
"""The tokens and some logits of a tiny made-up model in 64-bit floats, as `three_values.json`.

The value of a token is its row of the table, plus the value of the token before and that of three tokens before, each
number times a weight of its own: y[t] = x[t] + near * y[t-1] + far * y[t-3]. Before the text there is nothing. The logits
are the products of the last value, over the root of its mean square and scaled, with the rows of a second table.

A plain forward over the whole text, once for every token. It keeps the list of all values and no state. It reads nothing
of Coral's. The weights are made up. Each number is a hash of its tensor's name and its place, and the test makes the same
ones. `far_tokens` are the tokens of the same model that takes the value of two tokens before in place of three.

    python3 three_values.py > three_values.json
"""
import hashlib
import json
import struct

C = dict(hidden_size=8, vocab_size=32, far_distance=3, max_position_embeddings=128)
EPS = 1e-5
PROMPTS = [[3, 17, 5], [9], [1, 2, 3, 4, 5, 6, 7, 8, 9], [30, 30, 11, 0, 25, 13, 7, 7, 19, 2, 28, 14], [21, 4], list(range(31, 2, -2))]
WORDS = [8, 12, 6, 7, 16, 9]
MASK = (1 << 64) - 1
TABLE, ROW = [C["vocab_size"], C["hidden_size"]], [C["hidden_size"]]
SHAPES = {"embed.weight": TABLE, "head.weight": TABLE, "mix.far": ROW, "mix.near": ROW, "norm.weight": ROW}
# How much of the hash each tensor takes. The two weights of a number together stay below 1, so no value grows without end.
TIMES = {"embed.weight": 3.0, "head.weight": 3.0, "mix.far": 1.1, "mix.near": 0.8}


def numbers(name, n):
    """`n` numbers in [-0.5, 0.5) by a hash, times `TIMES`; the norm's scale lies about 1."""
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
        y = y * TIMES[name] if name in TIMES else 1.0 + y
        out.append(struct.unpack("<f", struct.pack("<f", y))[0])
    return out


W = {k: numbers(k, s[0] * (s[1] if len(s) > 1 else 1)) for k, s in SHAPES.items()}


def logits(text, back):
    n, all_values = C["hidden_size"], []
    for t, word in enumerate(text):
        x = W["embed.weight"][n * word : n * (word + 1)]
        near = all_values[t - 1] if t >= 1 else [0.0] * n
        far = all_values[t - back] if t >= back else [0.0] * n
        all_values.append([x[i] + W["mix.near"][i] * near[i] + W["mix.far"][i] * far[i] for i in range(n)])
    y = all_values[-1]
    size = (sum(v * v for v in y) / n + EPS) ** 0.5
    row = [v / size * s for v, s in zip(y, W["norm.weight"])]
    return [sum(r * w for r, w in zip(row, W["head.weight"][n * v : n * (v + 1)])) for v in range(C["vocab_size"])]


def run(prompt, words, back=C["far_distance"]):
    text, leads, rows = list(prompt), [], []
    for _ in range(words):
        rows.append(logits(text, back))
        best = sorted(range(len(rows[-1])), key=lambda v: -rows[-1][v])
        text.append(best[0])
        leads.append(rows[-1][best[0]] - rows[-1][best[1]])
    return text[len(prompt) :], leads, rows


def main():
    stored = b"".join(n.encode() + b"\0" + struct.pack(f"<{len(W[n])}f", *W[n]) for n in sorted(W))
    cases = []
    for prompt, words in zip(PROMPTS, WORDS):
        tokens, leads, rows = run(prompt, words)
        other = run(prompt, words, back=2)[0]
        cases.append(dict(prompt=prompt, tokens=tokens, far_tokens=other, leads=leads, first_logits=rows[0], last_logits=rows[-1]))
    config = dict(C, model_type="external-three-values")
    print(json.dumps(dict(config=config, weights_sha256=hashlib.sha256(stored).hexdigest(), cases=cases), indent=1))


if __name__ == "__main__":
    main()
