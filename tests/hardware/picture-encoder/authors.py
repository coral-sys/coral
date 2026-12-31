#!/usr/bin/env python3
"""The authors' picture encoder (transformers, Gemma 3 4B) on a set of pictures: the reference folder and the limit that encoder.py reads.

    authors.py OUT

It runs in vLLM's ROCm image on one MI210 and knows nothing of our encoder. Environment: WEIGHTS (the 4B's folder, with config.json),
PICTURES (a folder of <name>.u8, 3 x 896 x 896 bytes each), INNER (one more such file: the picture whose rows inside the tower are kept).
OUT gets pictures.u8, want.f32, inner.u8, x<layer>.f32, the 16-bit rows (authors16-*, for a second pair of eyes) and limit.json. README.md states the rule; the factors that the limit is made with are set below.
"""
import glob
import hashlib
import json
import os
import pathlib
import sys

import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers import Gemma3Config
from transformers.models.gemma3.modeling_gemma3 import Gemma3MultiModalProjector
from transformers.models.siglip.modeling_siglip import SiglipVisionModel

INSIDE = (0, 1, 2, 14, 27)  # 0: behind the patches and positions; n: behind layer n
MEDIAN, ROWS_99, LARGEST, BEHIND = 1.25, 1.25, 1.5, 1.25


def off(ours, authors, axis=None):
    """Root mean square of the difference over that of the authors' numbers."""
    return np.sqrt(((ours - authors) ** 2).sum(axis) / (authors**2).sum(axis))


def short(name):
    return name.split("vision_model.")[-1].split("projector.")[-1]


def encoder(folder, tensors, dtype, attention):
    """The authors' tower and projector in one format: a function from 8-bit pixels to the places' rows and the rows inside the tower."""
    config = Gemma3Config(**json.loads((folder / "config.json").read_text()))
    config.vision_config._attn_implementation = attention
    tower, projector, filled = SiglipVisionModel(config.vision_config), Gemma3MultiModalProjector(config), 0
    for part in (tower, projector):
        for name, p in part.named_parameters():
            p.data = tensors[short(name)].to("cuda", dtype)
            filled += 1
        part.to("cuda").eval()
    if filled != len(tensors):
        raise SystemExit(f"{filled} parameters for {len(tensors)} tensors")
    inside = {}

    def keep(place):
        def hook(_, __, result):
            inside[place] = (result[0] if isinstance(result, tuple) else result).reshape(4096, 1152).float().cpu().contiguous().numpy()

        return hook

    parts = {short(name): m for name, m in tower.named_modules()}
    for place in INSIDE:
        parts["embeddings" if place == 0 else f"encoder.layers.{place - 1}"].register_forward_hook(keep(place))

    def run(pixels):
        x = (2 * torch.from_numpy(pixels.copy()).float() - 255) / 255
        rows = projector(tower(pixel_values=x[None].to("cuda", dtype)).last_hidden_state)[0]
        return rows.float().cpu().contiguous().numpy().astype(np.float64), {k: v.astype(np.float64) for k, v in inside.items()}

    return run


def main():
    out, weights, pictures = pathlib.Path(sys.argv[1]), pathlib.Path(os.environ["WEIGHTS"]), pathlib.Path(os.environ["PICTURES"])
    out.mkdir(parents=True)
    tensors = {short(k): v for f in sorted(glob.glob(f"{weights}/*.safetensors")) for k, v in load_file(f).items() if "vision_tower" in k or "multi_modal_projector" in k}
    names = sorted(p.name for p in pictures.glob("*.u8"))
    pixels = np.stack([np.fromfile(pictures / n, np.uint8).reshape(3, 896, 896) for n in names])
    inner = np.fromfile(os.environ["INNER"], np.uint8).reshape(3, 896, 896)
    pixels.tofile(out / "pictures.u8")
    inner.tofile(out / "inner.u8")
    rows, inside = {}, {}
    with torch.no_grad():
        for mode, dtype, attention in (("32 bits", torch.float32, "sdpa"), ("16 bits, sdpa", torch.bfloat16, "sdpa"), ("16 bits, eager", torch.bfloat16, "eager")):
            run = encoder(weights, tensors, dtype, attention)
            rows[mode] = np.stack([run(p)[0] for p in pixels])
            inside[mode] = run(inner)[1]
    want = rows["32 bits"]
    want.astype(np.float32).tofile(out / "want.f32")
    for place, x in inside["32 bits"].items():
        x.astype(np.float32).tofile(out / f"x{place}.f32")
    for short_name, mode in (("sdpa", "16 bits, sdpa"), ("eager", "16 bits, eager")):
        rows[mode].astype(np.float32).tofile(out / f"authors16-{short_name}.f32")
        for place, x in inside[mode].items():
            x.astype(np.float32).tofile(out / f"authors16-{short_name}-x{place}.f32")
    have = {}
    for mode in ("16 bits, sdpa", "16 bits, eager"):
        e = off(rows[mode], want, -1)
        have[mode] = {"median_picture": float(np.median(off(rows[mode], want, (1, 2)))), "rows_99": float(np.quantile(e, 0.99)), "largest_row": float(e.max()),
                      "behind_layer": {str(p): float(off(inside[mode][p], inside["32 bits"][p])) for p in INSIDE}}
        print(mode, have[mode], flush=True)
    base = have["16 bits, sdpa"]
    limit = {"median_picture": MEDIAN * base["median_picture"], "rows_99": ROWS_99 * base["rows_99"], "largest_row": LARGEST * base["largest_row"],
             "behind_layer": {p: BEHIND * v for p, v in base["behind_layer"].items()}}
    second = all(have["16 bits, eager"][k] <= limit[k] for k in ("median_picture", "rows_99", "largest_row"))
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    made = {"transformers": transformers.__version__, "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    if second:  # encoder.py takes a folder by its limit.json, so a failed rule writes none
        (out / "limit.json").write_text(json.dumps({"pictures": len(names), **limit, "authors": have, "made_with": made, "names": names, "sha256": sums}, indent=1) + "\n")
    print("LIMIT", limit)
    print("RESULT:", "the authors' second attention passes the limit" if second else "NO RULE: the authors' second attention fails the limit")
    return 0 if second else 1


if __name__ == "__main__":
    raise SystemExit(main())
