#!/usr/bin/env python3
"""pictures.py SQUAD.json TOKENIZER.json SEED POOL.jsonl: the pool of requests with a picture, in the client's form.

96 sessions of two requests. Each request has a picture of its own, drawn here: shapes in front of a hill, and a white
sign with a number. With it comes a passage of an English Wikipedia article and something to do with both; a third of
the requests ask what a person asked about that very passage. Passages and questions are SQuAD 1.1's (train-v1.1.json,
CC BY-SA 4.0). No picture and no passage comes twice, so a server's prefix cache finds nothing but the first tokens.

A line a session: {"name", "turns": [[prompt tokens, the most answer tokens], ..], "messages": [[message], ..]}. Nobody
recorded answers to these requests: an answer goes on until the model ends it, or to 2,048 tokens. Only the counts of
prompt tokens need the model's tokenizer (Gemma 3's; the package `tokenizers`).

Same seed and same files, same bytes on every machine: the pictures are drawn with whole numbers and written as PNGs
without compression, by the standard library alone.
"""
import base64
import json
import math
import random
import re
import struct
import sys
import zlib

SESSIONS, REQUESTS, MOST = 96, 2, 2048
PICTURE_TOKENS = 256
SIZES = ((640, 480), (480, 640), (800, 600), (1024, 768))
DIGITS = ("01110 10001 10011 10101 11001 10001 01110", "00100 01100 00100 00100 00100 00100 01110",
          "01110 10001 00001 00110 01000 10000 11111", "11110 00001 00001 01110 00001 00001 11110",
          "00010 00110 01010 10010 11111 00010 00010", "11111 10000 11110 00001 00001 10001 01110",
          "00110 01000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000",
          "01110 10001 10001 01110 10001 10001 01110", "01110 10001 10001 01111 00001 00010 01100")
SKY, HILL, WHITE, BLACK, SHAPES = 64, 64, 65, 66, 67  # places in the palette; the sky has the first 64
FIRST = ("Write the number on the white sign first.", "Which number stands on the white sign? Begin with it.",
         "Begin your answer with the number on the sign.", "First give the number that the sign in the picture shows.")
TASKS = ("Then answer from the text: {q}", "Then sum up the text in three sentences.",
         "Then describe the picture for somebody who cannot see it, and say in one sentence what the text is about.",
         "Then answer from the text, and quote the sentence that says it: {q}",
         "Then list the shapes in the picture with their colours, and after them the names of people and places in the text.",
         "Then write three questions that the text answers, each with its answer.")


def png(rows, palette):
    """An indexed PNG of `rows` (one byte a pixel), its data in stored blocks."""
    data = b"".join(b"\0" + bytes(r) for r in rows)
    parts = [data[i:i + 65535] for i in range(0, len(data), 65535)]
    stored = b"".join(struct.pack("<BHH", i == len(parts) - 1, len(p), 65535 - len(p)) + p for i, p in enumerate(parts))
    out = b"\x89PNG\r\n\x1a\n"
    for name, body in ((b"IHDR", struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 3, 0, 0, 0)),
                       (b"PLTE", b"".join(map(bytes, palette))),
                       (b"IDAT", b"\x78\x01" + stored + struct.pack(">I", zlib.adler32(data))), (b"IEND", b"")):
        out += struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
    return out


def draw(rng, size):
    """(the picture's PNG, the number on its sign)"""
    w, h = size
    colour = lambda: [rng.randrange(256) for _ in range(3)]
    top, bottom = colour(), colour()
    palette = [[a + (b - a) * i // (SKY - 1) for a, b in zip(top, bottom)] for i in range(SKY)]
    palette += [colour(), [255] * 3, [0] * 3]
    knots = [h * rng.randrange(40, 80) // 100 for _ in range(6)]
    hill = []
    for x in range(w):
        k, rest = divmod(x * 5, w)
        hill.append(knots[k] + (knots[k + 1] - knots[k]) * rest // w)
    rows = [bytearray(HILL if y >= e else SKY * y // h for e in hill) for y in range(h)]

    def fill(y, left, right, index):
        left, right = max(left, 0), min(right, w)
        if 0 <= y < h and left < right:
            rows[y][left:right] = bytes([index]) * (right - left)

    for index in range(SHAPES, SHAPES + rng.randrange(4, 9)):
        palette.append(colour())
        x, y, r = rng.randrange(w), rng.randrange(h), rng.randrange(h // 20, h // 7)
        is_round = rng.randrange(2)
        for dy in range(-r, r + 1):
            half = math.isqrt(r * r - dy * dy) if is_round else r
            fill(y + dy, x - half, x + half + 1, index)
    number, dot = rng.randrange(100, 1000), h // 60
    wide, high = 21 * dot, 11 * dot  # three digits of 5 dots by 7, a dot between them, two about them
    x, y = rng.randrange(w - wide), rng.randrange(h - high)
    for dy in range(high):
        fill(y + dy, x, x + wide, BLACK)
        if 2 <= dy < high - 2:
            fill(y + dy, x + 2, x + wide - 2, WHITE)
    for place, digit in enumerate(str(number)):
        for j, line in enumerate(DIGITS[int(digit)].split()):
            for i, on in enumerate(line):
                for dy in range(dot if on == "1" else 0):
                    left = x + (2 + 6 * place + i) * dot
                    fill(y + (2 + j) * dot + dy, left, left + dot, BLACK)
    return png(rows, palette), number


def passages(squad, rng):
    """(a passage of 40 to 300 words, a question that it answers), no paragraph twice, one article after another."""
    articles = [[p for p in a["paragraphs"]] for a in squad["data"]]
    while True:
        for paragraphs in articles:
            if not paragraphs:
                return
            p = paragraphs.pop(rng.randrange(len(paragraphs)))
            text, want = p["context"], rng.randrange(40, 300)
            ends = [m.end() for m in re.finditer(r"[.!?](?= [A-Z]|$)", text)]
            ends = [e for e in ends if 40 <= len(text[:e].split()) <= want] or [
                e for e in ends if len(text[:e].split()) >= 40][:1]
            if not ends:
                continue
            asked = [q["question"].strip() for q in p["qas"] if q["question"].strip().endswith("?") and any(
                a["answer_start"] + len(a["text"]) <= ends[-1] for a in q["answers"])]
            if asked:
                yield text[:ends[-1]], asked[rng.randrange(len(asked))]


def message(rng, number, passage, question):
    """(the message of one request, its text)"""
    picture, _ = draw(rng, SIZES[number % len(SIZES)])
    text = "%s %s\n\n%s" % (FIRST[rng.randrange(len(FIRST))], TASKS[number % len(TASKS)].format(q=question), passage)
    url = "data:image/png;base64," + base64.b64encode(picture).decode()
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]}, text


def made_up(seed):
    """Messages like the pool's with none of its pictures or texts: for a warm-up and for tests."""
    rng, number = random.Random(seed), 0
    while True:
        words = " ".join("%d" % rng.randrange(10**6) for _ in range(rng.randrange(10, 60)))
        yield message(rng, number, "The numbers of the day are %s." % words, "Which number comes first?")[0]
        number += 1


def main(squad, tokenizer, seed, pool):
    from tokenizers import Tokenizer
    encode = Tokenizer.from_file(tokenizer).encode
    with open(squad, encoding="utf-8") as f:
        squad = json.load(f)
    rng = random.Random(seed)
    source = passages(squad, rng)
    total = 0
    with open(pool, "w") as f:
        for s in range(SESSIONS):
            turns, messages = [], []
            for r in range(REQUESTS):
                m, text = message(rng, s * REQUESTS + r, *next(source))
                # Gemma 3's chat form; the processor puts the picture's 256 tokens between its marks.
                form = ("<bos><start_of_turn>user\n\n\n<start_of_image><end_of_image>\n\n%s<end_of_turn>\n"
                        "<start_of_turn>model\n" % text.strip())
                turns.append([len(encode(form, add_special_tokens=False).ids) + PICTURE_TOKENS, MOST])
                messages.append([m])
                total += turns[-1][0]
            f.write(json.dumps(dict(name="pictures-%03d" % s, turns=turns, messages=messages), separators=(",", ":")) + "\n")
    print("%d sessions, %d requests, a picture each, %d prompt tokens" % (SESSIONS, SESSIONS * REQUESTS, total))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
