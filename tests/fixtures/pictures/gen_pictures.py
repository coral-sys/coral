#!/usr/bin/env python3
"""Draws the pictures of coral-openai-goldens' tests/pictures.rs and writes what the authors' code makes of each.

The reference is transformers 5.12.1 (the version the Gemma 3 reference model is written against) with torch 2.14.0, torchvision 0.29.0 and Pillow 13.0.0,
on a processor with AVX2: `image_utils.load_image` of the file, then `AutoImageProcessor`'s default class for the published preprocessor_config.json of
Gemma 3, called as `Gemma3Processor` calls it. Its numbers are turned back into the 8-bit samples that they were made of, and checked to be exactly those.

Run once by hand, never by CI, on a CPU, in this directory:

    pip install transformers==5.12.1 pillow==13.0.0 numpy
    pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
    python gen_pictures.py --tokenizer DIR

DIR holds Gemma 3's own tokenizer.json, tokenizer_config.json and chat_template.jinja (the files that tests/fixtures/text/gemma3/golden.json names; not
committed, Gemma Terms of Use) and its config.json; without `--tokenizer` the words are left as they are. `--expected DIR` also writes the bytes themselves,
to look at a difference.

Every picture is drawn here from a seed (shapes, waves and noise: nobody is on them, nothing is taken from elsewhere; CC0). It writes the files and
`golden.json`: the versions, and for each file the SHA-256 of the 3 x 896 x 896 bytes, a plane a colour; and `words.json`: chats with pictures, and the
tokens that `Gemma3Processor` makes of each, a picture's 256 equal ones written as one -256.
"""
import argparse
import hashlib
import io
import json
import pathlib
import struct
import tempfile
import zlib

import numpy as np
import PIL
import torch
import torchvision
import transformers
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, Gemma3Processor
from transformers.image_utils import load_image

HERE = pathlib.Path(__file__).resolve().parent
CONFIG = {
    "do_convert_rgb": None, "do_normalize": True, "do_pan_and_scan": None, "do_rescale": True, "do_resize": True, "image_mean": [0.5, 0.5, 0.5],
    "image_processor_type": "Gemma3ImageProcessor", "image_seq_length": 256, "image_std": [0.5, 0.5, 0.5], "pan_and_scan_max_num_crops": None,
    "pan_and_scan_min_crop_size": None, "pan_and_scan_min_ratio_to_activate": None, "processor_class": "Gemma3Processor", "resample": 2,
    "rescale_factor": 0.00392156862745098, "size": {"height": 896, "width": 896},
}
RNG = np.random.default_rng(20261226)


def drawn(width, height, channels=3, noise=0):
    """Waves of another length in each channel, two flat boxes, and noise of at most `noise` steps."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    out = np.empty((height, width, channels))
    for c in range(channels):
        out[..., c] = 127.5 + 127.5 * np.sin(x / (17 + 9 * c) + c) * np.cos(y / (23 + 5 * c))
    out[height // 5: height // 3, width // 6: width // 2] = np.array([230, 30, 60, 128])[:channels]
    out[height // 2: height * 3 // 4, width // 2: width * 5 // 6] = np.array([10, 90, 240, 255])[:channels]
    if noise:
        out += RNG.integers(-noise, noise + 1, out.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def exif(orientation):
    e = Image.Exif()
    e[0x0112] = orientation
    return e.tobytes()


def save(image, form, **options):
    out = io.BytesIO()
    image.save(out, form, **options)
    return out.getvalue()


def png_by_hand(samples, depth, colour, interlaced=False):
    """A PNG as Pillow does not write it: 16-bit colour, or interlaced. `samples`: height x width x channels."""
    def rows(part):
        big = part.astype(">u2" if depth == 16 else ">u1")
        return b"".join(b"\0" + big[r].tobytes() for r in range(part.shape[0]))
    height, width = samples.shape[:2]
    if interlaced:
        passes = [(0, 0, 8, 8), (0, 4, 8, 8), (4, 0, 8, 4), (0, 2, 4, 4), (2, 0, 4, 2), (0, 1, 2, 2), (1, 0, 2, 1)]
        parts = [samples[y::dy, x::dx] for y, x, dy, dx in passes]
        raw = b"".join(rows(p) for p in parts if p.size)
    else:
        raw = rows(samples)
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, int(interlaced))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def files():
    rgb = lambda *a, **k: Image.fromarray(drawn(*a, **k))
    yield "one-pixel.png", save(Image.new("RGB", (1, 1), (200, 30, 90)), "PNG")
    yield "wide.png", save(rgb(3000, 2, noise=20), "PNG")
    yield "tall.png", save(rgb(3, 2500), "PNG")
    yield "right-size.png", save(rgb(896, 896), "PNG", optimize=True)
    yield "large.jpg", save(rgb(2400, 1700), "JPEG", quality=80)
    yield "alpha.png", save(Image.fromarray(drawn(500, 300, 4), "RGBA"), "PNG")
    yield "grey.png", save(Image.fromarray(drawn(333, 777, 1)[..., 0]), "PNG")
    yield "palette.png", save(rgb(640, 480).quantize(13), "PNG")
    yield "fine.jpg", save(rgb(700, 900, noise=2), "JPEG", quality=95, subsampling=0)
    yield "coarse.jpg", save(rgb(1023, 511, noise=10), "JPEG", quality=30)
    yield "turned.jpg", save(rgb(600, 400), "JPEG", quality=85, exif=exif(6))
    # Forms beyond the ten.
    yield "noise.jpg", save(Image.fromarray(RNG.integers(0, 256, (61, 47, 3), np.uint8)), "JPEG", quality=90, subsampling=1)
    yield "progressive.jpg", save(rgb(411, 305, noise=5), "JPEG", quality=75, progressive=True)
    yield "grey.jpg", save(Image.fromarray(drawn(300, 200, 1)[..., 0]), "JPEG", quality=75)
    yield "cmyk.jpg", save(rgb(320, 200).convert("CMYK"), "JPEG", quality=90)
    yield "one-bit.png", save(Image.fromarray(drawn(101, 77, 1)[..., 0]).convert("1"), "PNG")
    yield "grey-alpha.png", save(Image.fromarray(drawn(90, 60, 2), "LA"), "PNG")
    deep = drawn(80, 50).astype(np.uint16) * 257 + RNG.integers(0, 99, (50, 80, 3), np.uint16)
    yield "grey-16.png", png_by_hand((deep[..., :1] >> 6).astype(np.uint16), 16, 0)
    yield "colour-16.png", png_by_hand(deep, 16, 2)
    yield "interlaced.png", png_by_hand(drawn(75, 43), 8, 2, interlaced=True)
    for n in range(2, 9):
        yield f"turn-{n}.png", save(rgb(40, 25, noise=30), "PNG", exif=exif(n))


# Chats whose text meets a picture in each way: before it, behind it, both, a line end beside it, two that touch, two messages.
PICTURE = {"type": "image"}
TEXT = lambda t: {"type": "text", "text": t}
CHATS = {
    "picture then text": [("user", [PICTURE, TEXT("What is in this picture?")])],
    "text, picture, text": [("user", [TEXT("Look at this"), PICTURE, TEXT("and say its colour.")])],
    "line ends beside it": [("user", [TEXT("Look:\n"), PICTURE, TEXT("\n\nWhat colour?")])],
    "two that touch": [("user", [PICTURE, PICTURE, TEXT("Which is larger?")])],
    "two messages": [("user", [PICTURE, TEXT("What is it?")]), ("assistant", [TEXT("A box.")]), ("user", [TEXT("And this?"), PICTURE])],
}


def words(processor, tokenizer_dir):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    template = (pathlib.Path(tokenizer_dir) / "chat_template.jinja").read_text()
    both = Gemma3Processor(processor, tokenizer, chat_template=template)
    one, out = load_image(str(HERE / "one-pixel.png")), []
    for name, chat in CHATS.items():
        messages = [{"role": role, "content": parts} for role, parts in chat]
        text = both.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        pictures = [one for _, parts in chat for p in parts if p is PICTURE]
        # As apply_chat_template(tokenize=True) calls it: the template has written the first word.
        ids = both(text=text, images=pictures, add_special_tokens=False)["input_ids"][0]
        short = []
        for i in ids:
            if i != both.image_token_id:
                short.append(int(i))
            elif short[-1] < 0:
                short[-1] -= 1
            else:
                short.append(-1)
        assert [n for n in short if n < 0] == [-256] * len(pictures), (name, short)
        out.append({"name": name, "messages": messages, "ids": short})
    (HERE / "words.json").write_text(json.dumps({"place": both.image_token_id, "chats": out}, indent=1) + "\n")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--expected", type=pathlib.Path)
    args.add_argument("--tokenizer")
    args = args.parse_args()
    assert torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512"), "torchvision resizes 8-bit pixels as whole numbers only there"
    versions = {m.__name__: m.__version__.split("+")[0] for m in (transformers, torch, torchvision, PIL)}
    want = {"transformers": "5.12.1", "torch": "2.14.0", "torchvision": "0.29.0", "PIL": "13.0.0"}
    assert versions == want, versions
    with tempfile.TemporaryDirectory() as d:
        (pathlib.Path(d) / "preprocessor_config.json").write_text(json.dumps(CONFIG))
        processor = AutoImageProcessor.from_pretrained(d)
    assert type(processor).__name__ == "Gemma3ImageProcessor", type(processor)
    golden = {}
    for name, data in files():
        (HERE / name).write_bytes(data)
        numbers = processor(load_image(str(HERE / name)), do_convert_rgb=True, return_tensors="np")["pixel_values"]
        assert numbers.shape == (1, 3, 896, 896) and numbers.dtype == np.float32
        samples = np.rint((numbers[0].astype(np.float64) * 0.5 + 0.5) * 255)
        assert np.abs(samples / 127.5 - 1 - numbers[0]).max() < 1e-6, f"{name}: the numbers are not of 8-bit samples"
        samples = samples.astype(np.uint8)
        golden[name] = hashlib.sha256(samples.tobytes()).hexdigest()
        if args.expected:
            (args.expected / f"{name}.u8").write_bytes(samples.tobytes())
    (HERE / "golden.json").write_text(json.dumps({"versions": versions, "sha256": golden}, indent=1) + "\n")
    if args.tokenizer:
        words(processor, args.tokenizer)


if __name__ == "__main__":
    main()
