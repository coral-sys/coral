#!/usr/bin/env python3
"""The published code's rows for two made-up pictures and a tiny Gemma 3 picture part: tiny_gemma3_picture.json beside this file.

Usage: tiny_picture_reference.py [--check]
It writes the file; with --check it compares with the file that is there and ends with 1 if a number differs by more than TOLERANCE of the largest.

The code is that of Hugging Face transformers, which the authors wrote: SiglipVisionModel and Gemma3MultiModalProjector, as Gemma3Model.get_image_features calls them. The
weights are made from the checkpoint's names by tiny_checkpoint.py's rule, the pictures by the rule of made_up in tests/plans/src/authors/siglip.rs, and the bytes become
numbers as the image processor makes them: over 255, then less 0.5 and over 0.5.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import tiny_checkpoint
import torch
import transformers
from transformers.models.gemma3.modeling_gemma3 import Gemma3MultiModalProjector
from transformers.models.siglip.modeling_siglip import SiglipVisionModel

FILE = Path(__file__).resolve().parent / "tiny_gemma3_picture.json"
TOLERANCE, SEEDS = 1e-5, (0, 1)
MASK = 2**64 - 1
CONFIG = {
    "model_type": "gemma3", "text_config": {"hidden_size": 24}, "mm_tokens_per_image": 4,
    "vision_config": {
        "attention_dropout": 0.0, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 15, "image_size": 16, "intermediate_size": 20, "layer_norm_eps": 1e-05,
        "model_type": "siglip_vision_model", "num_attention_heads": 3, "num_channels": 3, "num_hidden_layers": 2, "patch_size": 2, "torch_dtype": "float32",
        "vision_use_head": False},
}


def made_up(seed: int, n: int) -> list[int]:
    out = []
    for i in range(n):
        x = (seed + 1) * 0x9E3779B97F4A7C15 & MASK ^ i * 0xFF51AFD7ED558CCD & MASK
        x ^= x >> 33
        out.append((x * 0xC4CEB9FE1A85EC53 & MASK) >> 56)
    return out


def fill(module: torch.nn.Module, prefix: str) -> int:
    """Every parameter of `module` by its checkpoint name. How many there are."""
    names = 0
    with torch.no_grad():
        for name, p in module.named_parameters():
            data = tiny_checkpoint.numbers(prefix + name.removeprefix("vision_model."), math.prod(p.shape), tiny_checkpoint.plain)
            p.copy_(torch.tensor(struct.unpack(f"<{p.numel()}f", data)).reshape(p.shape))
            names += 1
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    config = transformers.Gemma3Config(**json.loads(json.dumps({k: v for k, v in CONFIG.items() if k != "model_type"})))
    config.vision_config._attn_implementation = "eager"
    tower, projector = SiglipVisionModel(config.vision_config).float().eval(), Gemma3MultiModalProjector(config).float().eval()
    named = fill(tower, "vision_tower.vision_model.") + fill(projector, "multi_modal_projector.")
    if named != 39:
        raise SystemExit(f"{named} parameters, not 39")
    cases = []
    for seed in SEEDS:
        v = CONFIG["vision_config"]
        shape = (1, v["num_channels"], v["image_size"], v["image_size"])
        pixels = (torch.tensor(made_up(seed, math.prod(shape)), dtype=torch.float32).reshape(shape) / 255 - 0.5) / 0.5
        with torch.no_grad():
            rows = projector(tower(pixel_values=pixels).last_hidden_state)[0]
        cases.append({"seed": seed, "rows": [[round(x, 7) for x in r] for r in rows.tolist()]})
    if a.check:
        kept = json.loads(FILE.read_text())["cases"]
        flat = [[x for c in cs for r in c["rows"] for x in r] for cs in (kept, cases)]
        far = max(abs(x - y) for x, y in zip(*flat, strict=True)) / max(map(abs, flat[0]))
        print(f"the largest difference is {far:.1e} of the largest number")
        sys.exit(far > TOLERANCE)
    head = {"code": {"class": "SiglipVisionModel, Gemma3MultiModalProjector", "transformers": transformers.__version__, "torch": torch.__version__,
                     "dtype": "float32, on the CPU"}, "config": CONFIG}
    FILE.write_text(json.dumps(head)[:-1] + ',\n "cases": [\n' + ",\n".join("  " + json.dumps(c) for c in cases) + "\n]}\n")
    print(f"{FILE.name}: {len(cases)} pictures, {named} tensors")


if __name__ == "__main__":
    main()
