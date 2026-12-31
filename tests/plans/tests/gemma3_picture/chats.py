#!/usr/bin/env python3
"""The chats of the tiny Gemma 3 with pictures and the published code's words after them: chats.json beside this file.

Usage: chats.py   (torch 2.14.0, transformers 5.12.1, as tests/hardware/bench/reference/tiny_pictures.py, whose model, pictures and way to ask this takes)

With the encoder's rows another picture seldom changes the tiny model's words, so a path that never looked at a picture could answer most chats right. So the chats are drawn, always the same ones, until
the published code says other words with the other pictures and with the last two rows of each picture exchanged. Behind each chat stands its twin: the same text with the other pictures.
"""
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "hardware/bench/reference"))
import tiny_pictures as tp  # noqa: E402
import torch  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyz .,!?"  # coral_test_plans::tiny::words::LETTERS
MARK, END = "!", ","  # chats.rs
tp.WORDS = 8
tp.LEAD = 0.02  # the CPU's kernels compute in 32 bits
tp.heard = lambda *_: True  # asked below, by the pictures that this test has
# How many letters stand before, between and behind the pictures. A record holds 8 rows.
SHAPES = {"in front": [0, 6], "in the middle": [5, 6], "over the end of a record": [5, 9], "over it at another place": [2, 7], "behind a text longer than the window": [17, 6],
          "two": [3, 5, 4], "two far apart": [4, 13, 5]}

LONG = "over the end of a record"


def prompt_of(content):
    """The words of a chat, by the test's template: a mark before each picture and one behind it."""
    out = []
    for part in content:
        out += [LETTERS.index(MARK), part, LETTERS.index(END)] if isinstance(part, list) else [LETTERS.index(c) for c in part]
    return out


def said(model, prompt, exchanged=False):
    """The greedy words, or None where one leads by too little or is the placeholder's."""
    ids, kinds, pictures = tp.ids_of(prompt)
    pixels = torch.stack([tp.pixels(j) for j in pictures])
    vars(model.model).pop("get_image_features", None)
    words = []
    with torch.no_grad():
        rows = model.model.get_image_features(pixels, return_dict=True).pooler_output
        if exchanged:
            rows = rows[:, [0, 1, 3, 2]]
        model.model.get_image_features = lambda *_, **__: SimpleNamespace(pooler_output=rows)
        for _ in range(tp.WORDS):
            types = torch.tensor([kinds + [0] * len(words)])
            best = model(input_ids=torch.tensor([ids + words]), token_type_ids=types, use_cache=False, pixel_values=pixels).logits[0, -1].topk(2)
            words.append(int(best.indices[0]))
            if float(best.values[0] - best.values[1]) <= tp.LEAD or words[-1] == tp.PLACEHOLDER:
                return None
    return words


def drawn(name, seed, question=""):
    draw, out = random.Random(f"{name} {seed}{question}"), []
    for i, n in enumerate(SHAPES[name]):
        out += ([[(seed + i) % 2]] if i else []) + (["".join(draw.choice(LETTERS[:26]) for _ in range(n))] if n else [])
    return out


def twin(content):
    return [[1 - p[0]] if isinstance(p, list) else p for p in content]


def found(name):
    """The first drawn chat of a shape that needs its pictures, with its twin, and, for LONG, the two that go on from its beginning."""
    torch.set_num_threads(1)
    model, _, _ = tp.load(8)
    for seed in range(20000):
        content = drawn(name, seed)
        right = said(model, prompt_of(content))
        other = right and said(model, prompt_of(twin(content)))
        if not other or other == right or said(model, prompt_of(content), exchanged=True) in (None, right):
            continue
        two = [(name, content), (name + ", the other pictures", twin(content))]
        if name != LONG:
            print(f"{name}: try {seed}", flush=True)
            return two, []
        longer = [*content, "and more."]
        if not said(model, prompt_of(longer)):
            continue
        for more in range(200):
            question = [*content[:-1], drawn(name, seed, f" {more}")[-1]]
            if question[-1][0] != content[-1][0] and said(model, prompt_of(question)):
                print(f"{name}: try {seed}, {more}", flush=True)
                return two, [("a longer question behind the same beginning", longer), ("another question behind the same picture", question)]
    raise SystemExit(f"{name}: no chat shows its picture")


def main():
    with multiprocessing.get_context("spawn").Pool(min(len(SHAPES), os.cpu_count())) as pool:
        all_found = pool.map(found, SHAPES, chunksize=1)
    chats = [c for two, _ in all_found for c in two] + [c for _, more in all_found for c in more] + [("no picture", ["no picture at all."])]
    torch.set_num_threads(1)
    model, _, digest = tp.load(8)
    out = []
    for name, content in chats:
        case = tp.answer(model, prompt_of(content), True)
        if case is None:
            raise SystemExit(f"{name}: a word leads by too little")
        out.append({"shape": name, "content": content, "tokens": case["tokens"], "lead": case["lead"]})
    head = {"code": {"class": "Gemma3ForConditionalGeneration", "transformers": tp.transformers.__version__, "torch": torch.__version__}, "weights_sha256": digest}
    (HERE / "chats.json").write_text(json.dumps(head)[:-1] + ',\n "chats": [\n' + ",\n".join("  " + json.dumps(c) for c in out) + "\n]}\n")
    print(f"chats.json: {len(out)} chats of {tp.WORDS} words, the least lead {min(c['lead'] for c in out)}")


if __name__ == "__main__":
    main()
