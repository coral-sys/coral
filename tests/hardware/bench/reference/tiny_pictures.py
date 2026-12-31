#!/usr/bin/env python3
"""The published code's answers for the tiny Gemma 3 of tiny_checkpoint.py with pictures among its words: tiny_gemma3_pictures.json beside this file.

Usage: tiny_pictures.py [--check]
It writes the file; with --check it compares with the file that is there and ends with 1 if a word differs or a logit by more than TOLERANCE.

Whose code: Gemma3ForConditionalGeneration of transformers 5.12.1. Its own forward puts a picture's rows among the words' and makes the masks. In the cases without
"encoder" the vision tower does not run: a picture is PLACES rows of the text's width, made by tiny_checkpoint.py's rule from the name "picture.J" and times ROWS_TIMES, and
get_image_features gives them. In those with it the whole class runs, tower and projector too, with the weights of tiny_picture_reference.py: picture J is its made_up(J), and the words after
each prompt are others when the prompt's pictures are others, exchanged, or the first one twice (heard).

The file: "places" and "rows_times", "config" (the text model's), "weights_sha256" (tiny_checkpoint.py's) and "cases": the attention "window" (3 is shorter than a picture,
8 is longer, as in the published sizes), the "prompt", a list of words with [J] where picture J stands, the 12 greedy "tokens" after it, the least "lead" of one of them,
"places", all logits at each place of a picture, and "last", those of the row that chose the last word. Each prompt is the first of its shape, by seed, whose words all lead
by over LEAD. Every answer is made twice: from the whole sequence at each word, and with the published code's cache of keys and values, one word at a time.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import tiny_checkpoint
import tiny_picture_reference
import torch
import transformers
from transformers import DynamicCache, Gemma3Config, Gemma3ForConditionalGeneration

FILE = Path(__file__).resolve().parent / "tiny_gemma3_pictures.json"
WORDS, LEAD, TOLERANCE = 12, 0.05, 1e-4
PLACES, ROWS_TIMES = 4, 3
# The word that stands for a place in the published code's input. As in the 27B it is a word of the table too: without a picture it is text.
PLACEHOLDER = 30
# The number of words between the pictures. A list of N numbers has N - 1 pictures.
SHAPES = {"one": [5, 3], "first": [0, 2], "two": [4, 2, 3], "far": [20, 14], "two far apart": [9, 11, 2], "touching": [5, 0, 3], "text": [12], "placeholder as text": [6]}

ENCODED = ["one", "first", "two", "far", "two far apart"]


def rows(picture: int, width: int) -> torch.Tensor:
    raw = tiny_checkpoint.numbers(f"picture.{picture}", PLACES * width, lambda _, x: ROWS_TIMES * x)
    return torch.tensor(struct.unpack(f"<{PLACES * width}f", raw)).reshape(PLACES, width)


def load(window: int) -> tuple[Gemma3ForConditionalGeneration, dict, str]:
    with tempfile.TemporaryDirectory() as folder:
        _, digest = tiny_checkpoint.write("gemma3", Path(folder), None, {"sliding_window": window})
        text = json.loads((Path(folder) / "config.json").read_text())
        from safetensors.torch import load_file
        weights = load_file(Path(folder) / "model.safetensors")
    vision = dict(tiny_picture_reference.CONFIG["vision_config"])
    config = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=PLACES, image_token_index=PLACEHOLDER)
    config._attn_implementation = "eager"
    model = Gemma3ForConditionalGeneration(config).float().eval()
    missing, unknown = model.load_state_dict({k.replace("model.", "model.language_model.", 1): v for k, v in weights.items()}, strict=False)
    model.tie_weights()
    named = sum(tiny_picture_reference.fill(getattr(model.model, part), f"{part}.{inner}")
                for part, inner in (("vision_tower", "vision_model."), ("multi_modal_projector", "")))
    if named != 39:
        raise SystemExit(f"{named} parameters of the picture part, not 39")
    left = [k for k in missing if "vision_tower" not in k and "multi_modal_projector" not in k and k != "lm_head.weight"]
    if left or unknown or model.lm_head.weight is not model.model.language_model.embed_tokens.weight:
        raise SystemExit(f"the checkpoint does not fit the class: {left} {unknown}")
    return model, text, digest


def ids_of(prompt: list) -> tuple[list[int], list[int], list[int]]:
    """The published code's input: the words, 1 at each place of a picture, and the pictures in order."""
    ids, kinds, pictures = [], [], []
    for item in prompt:
        place = isinstance(item, list)
        ids += [PLACEHOLDER] * PLACES if place else [item]
        kinds += [1] * PLACES if place else [0]
        pictures += item if place else []
    return ids, kinds, pictures


def pixels(picture: int) -> torch.Tensor:
    v = tiny_picture_reference.CONFIG["vision_config"]
    shape = (v["num_channels"], v["image_size"], v["image_size"])
    return (torch.tensor(tiny_picture_reference.made_up(picture, math.prod(shape)), dtype=torch.float32).reshape(shape) / 255 - 0.5) / 0.5


def others(pictures: int) -> list[list[int]]:
    """Wrong pictures in the places of the right ones: others altogether, the two exchanged, and the first one twice."""
    return [[j + 7 for j in range(pictures)]] + ([[1, 0], [0, 0]] if pictures == 2 else [])


def heard(model: Gemma3ForConditionalGeneration, prompt: list, words: list[int]) -> bool:
    """The words after `prompt` are others with each of the wrong pictures: words alone tell whether the picture was looked at."""
    ids, kinds, pictures = ids_of(prompt)
    types = torch.tensor([kinds + [0] * (WORDS - 1)])
    for wrong in others(len(pictures)):
        with torch.no_grad():
            said = model(input_ids=torch.tensor([ids + words[:-1]]), token_type_ids=types, use_cache=False, pixel_values=torch.stack([pixels(j) for j in wrong])).logits[0]
        best = said[len(ids) - 1:].topk(2)
        # At the first word that differs both ways have read the same words, so greedy choice says another one there.
        first = next((i for i, w in enumerate(words) if int(best.indices[i, 0]) != w), None)
        if first is None or float(best.values[first, 0] - best.values[first, 1]) <= LEAD:
            return False
    return True


def answer(model: Gemma3ForConditionalGeneration, prompt: list, encoder: bool) -> dict | None:
    ids, kinds, pictures = ids_of(prompt)
    width = model.config.text_config.hidden_size
    if encoder:
        vars(model.model).pop("get_image_features", None)
    else:
        model.model.get_image_features = lambda *_, **__: SimpleNamespace(pooler_output=torch.stack([rows(j, width) for j in pictures]))
    seen = dict(pixel_values=torch.stack([pixels(j) for j in pictures])) if pictures else {}

    def whole(words: list[int]) -> torch.Tensor:
        types = torch.tensor([kinds + [0] * len(words)])
        return model(input_ids=torch.tensor([ids + words]), token_type_ids=types, use_cache=False, **seen).logits[0]

    words, leads, row = [], [], None
    with torch.no_grad():
        for _ in range(WORDS):
            row = whole(words)[-1]
            best = row.topk(2)
            leads.append(float(best.values[0] - best.values[1]))
            words.append(int(best.indices[0]))
            if leads[-1] <= LEAD or (pictures and words[-1] == PLACEHOLDER):  # the published code would take that word for a place
                return None
        if encoder and not heard(model, prompt, words):
            return None
        cache = DynamicCache(config=model.config.text_config)
        got = model(input_ids=torch.tensor([ids]), token_type_ids=torch.tensor([kinds]), use_cache=True, past_key_values=cache, **seen).logits[0]
        far = float((got - whole([])).abs().max())
        for word in words[:-1]:
            got = model(input_ids=torch.tensor([[word]]), use_cache=True, past_key_values=cache).logits[0]
        far = max(far, float((got[-1] - row).abs().max()))
        if far > TOLERANCE:
            raise SystemExit(f"with the cache a logit is {far} away: {prompt}")
        at = whole([])[torch.tensor(kinds) == 1]
    digits = lambda t: [round(x, 5) for x in t.tolist()]  # noqa: E731
    return {"prompt": prompt, "tokens": words, "lead": round(min(leads), 5), "places": [digits(r) for r in at], "last": digits(row)}


def made(shape: str, seed: int) -> list:
    draw = random.Random(f"{shape} {seed}")
    prompt = []
    for j, n in enumerate(SHAPES[shape]):
        prompt += ([[j - 1]] if j else []) + [draw.randrange(1, PLACEHOLDER) for _ in range(n)]
    if shape == "placeholder as text":
        prompt[2] = PLACEHOLDER
    return prompt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if transformers.__version__ != "5.12.1":
        raise SystemExit(f"transformers {transformers.__version__}, not 5.12.1")
    torch.set_num_threads(1)
    kept = json.loads(FILE.read_text())["cases"] if a.check else None
    cases, text, digest = [], {}, ""
    for window, encoder in ((3, False), (8, False), (8, True)):
        model, text, digest = load(window)
        for shape in SHAPES if not encoder else ENCODED:
            if kept:
                case = answer(model, kept[len(cases)]["prompt"], encoder)
            else:
                case = next(c for c in (answer(model, made(shape, seed), encoder) for seed in range(5000)) if c)
            cases.append({"shape": shape, "window": window, "encoder": encoder} | (case or {}))
    if kept:
        words = sum(k["tokens"] != c.get("tokens") for k, c in zip(kept, cases, strict=True))
        flat = [[x for r in [*c.get("places", []), c.get("last", [])] for x in r] for c in (*kept, *cases)]
        far = max(abs(x - y) for k, c in zip(flat[:len(kept)], flat[len(kept):]) for x, y in zip(k, c, strict=True))
        print(f"other words after {words} of {len(cases)} prompts; largest difference of a logit {far:.1e}")
        sys.exit(words > 0 or far > TOLERANCE)
    text["sliding_window"] = 3
    head = {"code": {"class": "Gemma3ForConditionalGeneration", "transformers": transformers.__version__, "torch": torch.__version__, "dtype": "float32, on the CPU"},
            "places": PLACES, "rows_times": ROWS_TIMES, "weights_sha256": digest, "config": text}
    lines = ",\n".join("  " + json.dumps(c) for c in cases)
    FILE.write_text(json.dumps(head)[:-1] + ',\n "cases": [\n' + lines + "\n]}\n")
    print(f"{FILE.name}: {len(cases)} prompts of {WORDS} words, the least lead {min(c['lead'] for c in cases)}")


if __name__ == "__main__":
    main()
