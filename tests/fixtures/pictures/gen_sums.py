#!/usr/bin/env python3
"""Writes `sums.json`: small PNGs, each with one thing wrong in its check sums or its end, and what Pillow 13.0.0 does with each.

Run once by hand, never by CI, in this directory: `pip install pillow==13.0.0`, then `python gen_sums.py`. Read by coral-openai-goldens'
tests/pictures.rs. For each case: the file, in base64, and `pillow`: null when Pillow refuses it, else the name of the first case that gives the same
pixels (turned by EXIF and made RGB, as transformers' `load_image` does). The picture is drawn here: nobody is on it, CC0.
"""
import base64
import io
import json
import pathlib
import struct
import zlib

import PIL
from PIL import Image, ImageOps

W, H, ROW = 40, 25, 121
RAW = b"".join(b"\0" + bytes((x * 7 + y * 13 + c * 50) % 256 for x in range(W) for c in range(3)) for y in range(H))
Z = zlib.compress(RAW, 9)
WRONG = Z[:-1] + bytes([Z[-1] ^ 1])  # another Adler-32


def chunk(kind, data, wrong=False):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) ^ wrong)


def png(head=False, before=(), pixels=((Z,),), behind=(), end=chunk(b"IEND", b"")):
    """`head`: a wrong sum of IHDR. The others: the chunks there, each its data (and kind), and True for a wrong sum."""
    parts = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0), head)]
    parts += [chunk(*c) for c in before] + [chunk(b"IDAT", *c) for c in pixels] + [chunk(*c) for c in behind]
    return b"".join(parts) + end


def cases():
    turned = Image.Exif()
    turned[0x0112] = 6
    turned = turned.tobytes()[6:]
    text, colours = (b"tEXt", b"a\0b"), (b"iCCP", b"a\0\0" + zlib.compress(b"x" * 200))
    yield "honest", png()
    yield "turned", png(before=[(b"eXIf", turned)])
    yield "IHDR", png(head=True)
    yield "tEXt before", png(before=[(*text, True)])
    yield "iCCP before", png(before=[(*colours, True)])
    yield "eXIf before", png(before=[(b"eXIf", turned, True)])
    yield "gAMA before", png(before=[(b"gAMA", struct.pack(">I", 45455), True)])
    yield "unknown before", png(before=[(b"zzZz", b"1", True)])
    yield "right sums before", png(before=[text, colours, (b"zzZz", b"1")])
    yield "IDAT", png(pixels=[(Z, True)])
    yield "first IDAT of two", png(pixels=[(Z[:300], True), (Z[300:],)])
    yield "second IDAT of two", png(pixels=[(Z[:300],), (Z[300:], True)])
    yield "tEXt behind", png(behind=[(*text, True)])
    yield "eXIf behind, right", png(behind=[(b"eXIf", turned)])
    yield "eXIf behind", png(behind=[(b"eXIf", turned, True)])
    yield "IEND", png(end=chunk(b"IEND", b"", True))
    yield "Adler", png(pixels=[(WRONG,)])
    yield "Adler, IDAT in two", png(pixels=[(WRONG[:300],), (WRONG[300:],)])
    yield "Adler in an IDAT of its own", png(pixels=[(Z[:-4],), (WRONG[-4:],)])
    yield "Adler in two halves", png(pixels=[(Z[:-2],), (WRONG[-2:],)])
    yield "Adler left out", png(pixels=[(Z[:-4],)])
    yield "half of Adler", png(pixels=[(Z[:-2],)])
    yield "no IEND", png(end=b"")
    yield "cut in IEND", png()[:-6]
    yield "cut in the sum of IDAT", png(end=b"")[:-2]
    yield "cut in the last row", png(pixels=[(Z[:-30],)])
    yield "bytes behind the pixels", png(pixels=[(Z + b"xyz",)])
    yield "a row too many", png(pixels=[(zlib.compress(RAW + RAW[:ROW], 9),)])
    yield "a row too few", png(pixels=[(zlib.compress(RAW[:-ROW], 9),)])
    yield "unknown critical before", png(before=[(b"ZZZZ", b"1")])


def main():
    assert PIL.__version__ == "13.0.0", PIL.__version__
    out, first = [], {}
    for name, file in cases():
        try:
            pixels = ImageOps.exif_transpose(Image.open(io.BytesIO(file))).convert("RGB")
            pillow = first.setdefault((pixels.size, pixels.tobytes()), name)
        except (OSError, SyntaxError) as e:
            pillow = None
            print(f"{name}: refused: {type(e).__name__}")
        else:
            print(f"{name}: as {pillow}")
        out.append({"name": name, "pillow": pillow, "file": base64.b64encode(file).decode()})
    path = pathlib.Path(__file__).resolve().parent / "sums.json"
    path.write_text(json.dumps({"PIL": PIL.__version__, "cases": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
