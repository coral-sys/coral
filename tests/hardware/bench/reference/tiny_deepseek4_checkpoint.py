#!/usr/bin/env python3
"""Tiny DeepSeek-V4 checkpoints in the published one's names, shapes and number formats: config.json and model.safetensors, the same bytes at every run.

No two widths that meet are equal, and each stored number comes from the hash of its tensor's name and its place, so a test in another language makes the same model without
a file. The drafter (mtp.*) is left out unless `drafter` asks for it. MODELS has the models: three layers with neither the index nor the router, the first of which attends to its window alone.

Usage: tiny_deepseek4_checkpoint.py MODEL DIR [--exchange TENSOR TENSOR]
It prints the SHA-256 of the numbers: every tensor in the order of the names, its name, a zero byte, its bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[4] / "std/models/configs/deepseek_v4_flash.config.json"
OWN = dict(
    vocab_size=300, hidden_size=128, moe_intermediate_size=384, num_hidden_layers=3, num_hash_layers=3, num_attention_heads=16, head_dim=96, qk_rope_head_dim=32,
    q_lora_rank=256, o_groups=4, o_lora_rank=160, n_routed_experts=12, num_experts_per_tok=3, index_n_heads=12, index_head_dim=64, index_topk=512,
    swiglu_limit=2.0, rms_norm_eps=0.001, hc_eps=0.002, max_position_embeddings=512, dspark_target_layer_ids=[0, 1, 2])
# Every layer's experts are named by a table over the words (num_hash_layers). Every block's entry is attended: the code chooses among entries, by its index, for blocks of 4 words alone.
MODELS = {
    "blocks_8": dict(sliding_window=12, compress_ratios=[0, 8, 8, 0, 0, 0]),  # short blocks and a short window: a prompt of a few words has several of each
    "blocks_128": dict(sliding_window=128, compress_ratios=[0, 128, 128, 0, 0, 0]),  # both as published
}
# The size of the plain numbers of a role: the largest is just below it. The first ending that fits a name counts.
SIZES = [("embed.weight", 1), ("head.weight", 0.5), ("gate.weight", 0.25), ("gate.bias", 0.5), ("attn_sink", 2), ("ape", 1), ("compressor.wkv.weight", 0.125),
         ("compressor.wgate.weight", 0.25), ("weights_proj.weight", 0.125), ("markov_w1.weight", 1), ("markov_w2.weight", 0.125), ("confidence_head.proj.weight", 0.125), ("_fn", 0.125), ("_base", 1), ("_scale", 1)]
MASK = 2**64 - 1
STEPS = [1, 5, 7, 11]  # each without a common factor with the 12 experts, so a word's experts differ


def config(model: str, changes: dict[str, object] = {}) -> dict:
    out = json.loads(CONFIG.read_text())
    for key, value in (OWN | MODELS[model] | changes).items():
        if key not in out:
            raise SystemExit(f"the published configuration has no {key}")
        out[key] = value
    return out


def hashes(name: str, n: int) -> list[int]:
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = (seed ^ b) * 0x100000001B3 & MASK
    mixed = ((x ^ x >> 33) * 0xFF51AFD7ED558CCD & MASK for x in (seed ^ (i * 0x9E3779B97F4A7C15 & MASK) for i in range(n)))
    return [x ^ x >> 33 for x in mixed]


def prompt(words: int, vocab: int) -> list[int]:
    return [x % vocab for x in hashes(f"prompt/{words}", words)]


def shapes(c: dict, drafter: bool = False) -> dict[str, tuple[str, list[int]]]:
    """Each stored tensor's number format and shape."""
    h, inner, q, d, copies = c["hidden_size"], c["moe_intermediate_size"], c["q_lora_rank"], c["head_dim"], c["hc_mult"]
    heads, groups, rank = c["num_attention_heads"], c["o_groups"], c["o_lora_rank"]
    out: dict[str, tuple[str, list[int]]] = {}

    def fp8(name: str, rows: int, cols: int) -> None:
        out[f"{name}.weight"] = ("F8_E4M3", [rows, cols])
        out[f"{name}.scale"] = ("F8_E8M0", [-(-rows // 128), -(-cols // 128)])

    def fp4(name: str, rows: int, cols: int) -> None:
        out[f"{name}.weight"] = ("I8", [rows, cols // 2])
        out[f"{name}.scale"] = ("F8_E8M0", [rows, cols // 32])

    def compressor(name: str, ratio: int, width: int) -> None:
        both = width * (2 if ratio == 4 else 1)
        out[f"{name}.ape"] = ("F32", [ratio, both])
        out[f"{name}.norm.weight"] = ("BF16", [width])
        out[f"{name}.wkv.weight"] = out[f"{name}.wgate.weight"] = ("BF16", [both, h])

    out["embed.weight"] = out["head.weight"] = ("BF16", [c["vocab_size"], h])
    out["norm.weight"] = ("BF16", [h])
    out |= {"hc_head_fn": ("F32", [copies, copies * h]), "hc_head_base": ("F32", [copies]), "hc_head_scale": ("F32", [1])}
    layers = c["num_hidden_layers"]
    if drafter:  # its layers count on behind the model's; the first has the tensors in front of them, the last those behind
        first, last, targets = "mtp.0", f"mtp.{len(c['compress_ratios']) - layers - 1}", len(c["dspark_target_layer_ids"])
        fp8(f"{first}.main_proj", h, h * targets)
        out |= {f"{first}.main_norm.weight": ("BF16", [h]), f"{last}.norm.weight": ("BF16", [h]), f"{last}.confidence_head.proj.weight": ("BF16", [1, h + c["dspark_markov_rank"]]),
                f"{last}.hc_head_fn": ("F32", [copies, copies * h]), f"{last}.hc_head_base": ("F32", [copies]), f"{last}.hc_head_scale": ("F32", [1])}
        out |= {f"{last}.markov_head.{part}.weight": ("BF16", [c["vocab_size"], c["dspark_markov_rank"]]) for part in ("markov_w1", "markov_w2")}
    for layer in range(len(c["compress_ratios"]) if drafter else layers):
        p = f"layers.{layer}" if layer < layers else f"mtp.{layer - layers}"
        a, f = f"{p}.attn", f"{p}.ffn"
        for part in ("attn", "ffn"):
            mixes = copies * (copies + 2)
            out |= {f"{p}.{part}_norm.weight": ("BF16", [h]), f"{p}.hc_{part}_fn": ("F32", [mixes, copies * h]), f"{p}.hc_{part}_base": ("F32", [mixes]),
                    f"{p}.hc_{part}_scale": ("F32", [3])}
        out |= {f"{a}.attn_sink": ("F32", [heads]), f"{a}.q_norm.weight": ("BF16", [q]), f"{a}.kv_norm.weight": ("BF16", [d])}
        fp8(f"{a}.wq_a", q, h)
        fp8(f"{a}.wq_b", heads * d, q)
        fp8(f"{a}.wkv", d, h)
        fp8(f"{a}.wo_a", groups * rank, heads * d // groups)
        fp8(f"{a}.wo_b", h, groups * rank)
        ratio = c["compress_ratios"][layer]
        if ratio:
            compressor(f"{a}.compressor", ratio, d)
        if ratio == 4:
            compressor(f"{a}.indexer.compressor", ratio, c["index_head_dim"])
            fp8(f"{a}.indexer.wq_b", c["index_n_heads"] * c["index_head_dim"], q)
            out[f"{a}.indexer.weights_proj.weight"] = ("BF16", [c["index_n_heads"], h])
        out[f"{f}.gate.weight"] = ("BF16", [c["n_routed_experts"], h])
        if layer < c["num_hash_layers"]:
            out[f"{f}.gate.tid2eid"] = ("I64", [c["vocab_size"], c["num_experts_per_tok"]])
        else:
            out[f"{f}.gate.bias"] = ("F32", [c["n_routed_experts"]])
        for block, make in [(f"{f}.shared_experts", fp8), *((f"{f}.experts.{e}", fp4) for e in range(c["n_routed_experts"]))]:
            make(f"{block}.w1", inner, h)
            make(f"{block}.w2", h, inner)
            make(f"{block}.w3", inner, h)
    return out


def stored(name: str, kind: str, shape: list[int], c: dict) -> bytes:
    """The bytes of a tensor: every code of its format but a NaN, or plain numbers that the format holds exactly."""
    if kind == "I64":
        experts = c["n_routed_experts"]
        rows = [(x % experts, STEPS[(x >> 32) % 4]) for x in hashes(name, shape[0])]
        return struct.pack(f"<{math.prod(shape)}q", *((first + j * step) % experts for first, step in rows for j in range(shape[1])))
    x = hashes(name, math.prod(shape))
    if kind == "F8_E4M3":
        return bytes([v % 127 | v % 254 // 127 << 7 for v in x])
    if kind == "F8_E8M0":
        least = 121 if ".experts." in name else 116
        return bytes([least + v % 3 for v in x])
    if kind == "I8":
        return bytes([v & 255 for v in x])
    if name.endswith("norm.weight"):
        numbers = [1 + (v % 127 - 63) / 128 for v in x]
    else:
        size = next(s for end, s in SIZES if name.endswith(end))
        numbers = [size * (v % 255 - 127) / 128 for v in x] if kind == "BF16" else [size * (v % (2**21 - 1) - (2**20 - 1)) / 2**20 for v in x]
    data = struct.pack(f"<{len(x)}f", *numbers)
    if kind == "F32":
        return data
    if any(data[0::4]) or any(data[1::4]):  # a bfloat16 is the upper half of a float32
        raise SystemExit(f"{name}: a number is not one of the format")
    out = bytearray(2 * len(x))
    out[0::2], out[1::2] = data[2::4], data[3::4]
    return bytes(out)


def write(folder: Path, model: str, exchange: tuple[str, str] | None = None, changes: dict[str, object] = {}, drafter: bool = False) -> tuple[dict, str, dict[str, str]]:
    """Writes the two files. The result: the configuration, the SHA-256 of the numbers, and the first 12 digits of each tensor's own."""
    c = config(model, changes)
    tensors = shapes(c, drafter)
    data = {name: stored(name, *kind, c) for name, kind in tensors.items()}
    if exchange:
        x, y = exchange
        if tensors[x] != tensors[y]:
            raise SystemExit(f"{x} and {y} are not of one format and shape")
        data[x], data[y] = data[y], data[x]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(c, indent=1, sort_keys=True) + "\n")
    head, at = {}, 0
    for name in sorted(data):
        head[name] = {"dtype": tensors[name][0], "shape": tensors[name][1], "data_offsets": [at, at + len(data[name])]}
        at += len(data[name])
    top = json.dumps(head, separators=(",", ":")).encode()
    top += b" " * (-len(top) % 8)
    digest = hashlib.sha256()
    with (folder / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(top)) + top)
        for name in sorted(data):
            f.write(data[name])
            digest.update(name.encode() + bytes(1) + data[name])
    return c, digest.hexdigest(), {name: hashlib.sha256(data[name]).hexdigest()[:12] for name in sorted(data)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--exchange", nargs=2, metavar="TENSOR")
    a = ap.parse_args()
    _, digest, tensors = write(a.dir, a.model, a.exchange)
    print(f"{len(tensors)} tensors, {(a.dir / 'model.safetensors').stat().st_size} bytes, sha256 {digest}")


if __name__ == "__main__":
    main()
