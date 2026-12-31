"""A tiny block-diffusion model in 64-bit numbers, straight from its definition: no padding, nothing kept from round to round but the block, and nothing of Coral.

A round takes the whole prompt and the whole block. Every place sees every other. It then fills the surest open places with their best tokens, until as many are filled as the schedule says. The mask id is never put in.

    python3 tiny_block.py > tiny_block.json
    python3 tiny_block.py answers > tiny_answers.json
    python3 tiny_block.py kept > tiny_kept.json

**An answer of several blocks** (`answered`) is made one block after the other: a block begins as masks behind the prompt and the whole blocks before it, and there is no place yet of the blocks after it. The last block has the places that are left.

**A prompt that is taken in word by word** (`kept`): the row of a word is its own and what it sees of the words up to it, by one attention with the first layer's three matrices. A round takes these rows for the prompt's places, and the bare row of the table for each place of the answer. Nothing else changes.

`leads` says for each round by how much each choice was made: the best token before the second best at each place that was filled, and the last place that was filled before the first that was not. A kernel of 32-bit numbers may be off by less.
"""
import hashlib
import json
import struct
import sys

import numpy as np

CONFIG = dict(context=6, block=5, vocab=11, mask=10, schedule=[2, 3, 5], layers=2, hidden=16, ffn=24, heads=2, eps=1e-5)
C = CONFIG
# The third and the fourth differ in their last token alone, and get the same block in their first round and other blocks from the second on. So the second round of one can be told from the other's only by what it
# reads of the prompt: the round before left both the same.
# How many places an answer has: one before the end of a block, at it, one behind it, two whole blocks, a last one that is not full, and three whole ones.
ANSWERS = [4, 5, 6, 10, 12, 15]
PROMPTS = [[3], [7, 1, 4], [7, 0, 3], [7, 0, 5], [5, 8, 6, 1, 0, 3]]


def tensors():
    h, f, v = C["hidden"], C["ffn"], C["vocab"]
    yield "embed_tokens", (v, h)
    yield "embed_places", (C["context"] + C["block"], h)
    for i in range(C["layers"]):
        yield f"layers.{i}.input_norm", (h,)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            yield f"layers.{i}.{name}", (h, h)
        yield f"layers.{i}.ffn_norm", (h,)
        yield f"layers.{i}.gate_proj", (f, h)
        yield f"layers.{i}.up_proj", (f, h)
        yield f"layers.{i}.down_proj", (h, f)
    yield "norm", (h,)
    yield "lm_head", (v, h)


def number(tensor, i, norm):
    """Number `i` of tensor number `tensor`: a multiple of a small power of two, so 32 bits hold it."""
    mixed = (tensor * 7919 + i * 104729 + 577) * 2654435761 % 2**32
    v = (mixed >> 16) % 129 / 32 - 2
    return 1 + v / 8 if norm else v / 2


def made(n, name, shape):
    count = int(np.prod(shape))
    return np.array([number(n, i, "norm" in name) for i in range(count)]).reshape(shape)


W = {name: made(n, name, shape) for n, (name, shape) in enumerate(tensors())}


# The table of places for the longest answer. A longer table has the same first rows.
PLACES = made(1, "embed_places", (C["context"] + max(ANSWERS), C["hidden"]))


def norm(x, name):
    return x / np.sqrt((x**2).mean(axis=1, keepdims=True) + C["eps"]) * W[name]


def bare(prompt):
    return W["embed_tokens"][prompt]


def taken_in(prompt):
    """The row of each word of a prompt, which sees the words up to it and none behind it."""
    x, rows = bare(prompt), []
    heads, dim = C["heads"], C["hidden"] // C["heads"]
    q, k, v = ((x @ W[f"layers.0.{name}"].T).reshape(-1, heads, dim) for name in ("q_proj", "k_proj", "v_proj"))
    for t in range(len(prompt)):
        score = np.einsum("hd,bhd->hb", q[t], k[: t + 1]) / np.sqrt(dim)
        share = np.exp(score - score.max(axis=1, keepdims=True))
        share /= share.sum(axis=1, keepdims=True)
        rows.append(x[t] + np.einsum("hb,bhd->hd", share, v[: t + 1]).reshape(-1))
    return np.array(rows)


def logits(ids, size, words, rows_of):
    """The rows of the last `size` places behind the prompt, the first `words` ids, whose rows are `rows_of` them."""
    n, heads, dim = len(ids), C["heads"], C["hidden"] // C["heads"]
    x = np.concatenate([rows_of(ids[:words]), bare(ids[words:])]) + PLACES[:n]
    for i in range(C["layers"]):
        t = lambda name, y: y @ W[f"layers.{i}.{name}"].T
        y = norm(x, f"layers.{i}.input_norm")
        q, k, v = (t(name, y).reshape(n, heads, dim) for name in ("q_proj", "k_proj", "v_proj"))
        score = np.einsum("ahd,bhd->hab", q, k) / np.sqrt(dim)
        share = np.exp(score - score.max(axis=2, keepdims=True))
        share /= share.sum(axis=2, keepdims=True)
        x = x + t("o_proj", np.einsum("hab,bhd->ahd", share, v).reshape(n, -1))
        y = norm(x, f"layers.{i}.ffn_norm")
        gate = t("gate_proj", y)
        x = x + t("down_proj", gate / (1 + np.exp(-gate)) * t("up_proj", y))
    return norm(x, "norm")[-size:] @ W["lm_head"].T


def fill(before, size, words, rows_of):
    """A block of `size` places behind the words `before`: what it is after each round, and the leads."""
    block, blocks, leads = [C["mask"]] * size, [], []
    for goal in C["schedule"]:
        goal = min(goal, size)
        opened = [j for j in range(size) if block[j] == C["mask"]]
        if goal <= size - len(opened):
            continue
        rows = logits(before + block, size, words, rows_of)[:, : C["mask"]]
        opened = sorted(opened, key=lambda j: -rows[j].max())
        take = goal - (size - len(opened))
        for j in opened[:take]:
            second, best = np.sort(rows[j])[-2:]
            leads.append(best - second)
            block[j] = int(rows[j].argmax())
        if take < len(opened):
            leads.append(rows[opened[take - 1]].max() - rows[opened[take]].max())
        blocks.append(list(block))
    return blocks, leads


def rounds(prompt):
    blocks, leads = fill(prompt, C["block"], len(prompt), bare)
    return dict(prompt=prompt, blocks=blocks, least_lead=float(min(leads)))


def answered(prompt, places, seen=lambda done: done, rows_of=bare):
    """The answer after each round, with the mask in each place that is not filled. `seen`: what a block sees of those before it."""
    done, after, leads = [], [], []
    while len(done) < places:
        blocks, more = fill(prompt + seen(done), min(C["block"], places - len(done)), len(prompt), rows_of)
        after += [done + b + [C["mask"]] * (places - len(done) - len(b)) for b in blocks]
        done, leads = done + blocks[-1], leads + more
    return dict(prompt=prompt, blocks=after, least_lead=float(min(leads)))


def answers(rows_of=bare):
    """For each number of places the answers to all prompts. `blind`: the last answer if a block saw masks in the place of the blocks before it."""
    blind = lambda prompt, n: answered(prompt, n, lambda done: [C["mask"]] * len(done), rows_of)["blocks"][-1]
    return [dict(places=n, cases=[answered(p, n, rows_of=rows_of) | dict(blind=blind(p, n)) for p in PROMPTS]) for n in ANSWERS]


def main():
    if sys.argv[1:] in (["answers"], ["kept"]):
        lines = ",\n".join(json.dumps(a) for a in answers(taken_in if sys.argv[1] == "kept" else bare))
        return print(f'{{"config": {json.dumps(C)},\n"answers": [\n{lines}\n]}}')
    stored = b"".join(n.encode() + b"\0" + struct.pack(f"<{W[n].size}f", *W[n].reshape(-1)) for n in sorted(W))
    cases = [rounds(p) for p in PROMPTS]
    one, other = cases[2]["blocks"], cases[3]["blocks"]
    assert one[0] == other[0] and one[1] != other[1] and one[2] != other[2]
    print(json.dumps(dict(config=C, weights_sha256=hashlib.sha256(stored).hexdigest(), cases=cases), indent=1))


if __name__ == "__main__":
    main()
