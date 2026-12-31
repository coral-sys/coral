#!/usr/bin/env python3
"""The tiny DeepSeek-V4 in the form "numbers as on an H100": the published code with five places replaced by the formulas of vLLM 0.34.0's kernels, each by a function of its own.

Usage: tiny_deepseek4_card.py --authors DIR --to DIR [--model full|table|blocks_8|blocks_128] [--jobs N] [--form NAME]...
MODEL "full" has every kind of layer, "table" the same but for the router: every layer's experts are named by the table of the word. "blocks_8" and "blocks_128" are the
reference's own, without the index: their forms have the other three places alone.
It writes tiny_deepseek4_MODEL_NAME.json for each form: "card" has all five places as on a card, "card-but-PLACE" that one as the authors have it, "authors" none. The form of a
file is tiny_deepseek4_reference.py's, with "form" beside it. All in 64-bit numbers, so of all rounding only the steps to FP8, FP4 and, in the logits, bfloat16 are left.

Two places more in which vLLM's kernels have another formula are not replaced here, for no number of these models comes so low: the least scale of every product's input (vLLM 2^-33, its
csrc/quantization/w8a8/fp8/per_token_group_quant.cu; the authors 2^-22), and an expert's share, which vLLM multiplies in behind the second product (model_executor/layers/fused_moe/
moe_fused_mul_sum.py) and the authors before that rounding: by the exact scale that is one value, but where a group's largest number is below 448e-30.

Which value belongs to equal ones is part of a form too: of equal scores the lower block or expert is taken, of equal logits the lower word. vLLM promises no order; a case says
under "equal" at which of its words more than one had the largest logit, and which they were.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import tiny_deepseek4_checkpoint as checkpoint
import tiny_deepseek4_reference as reference

checkpoint.MODELS["full"] = dict(  # every kind of layer: no blocks, blocks of 4 with the index, blocks of 128; experts by a table and by the router
    num_hidden_layers=7, num_hash_layers=3, sliding_window=128, compress_ratios=[0, 0, 4, 128, 4, 128, 4, 0, 0, 0], max_position_embeddings=2304, dspark_target_layer_ids=[4, 5, 6])
checkpoint.MODELS["table"] = checkpoint.MODELS["full"] | dict(num_hash_layers=7)
LONG = [(512, 12), (64, 255), (64, 256), (64, 257), (64, 308)]  # an index of 64 blocks leaves some out from word 260 on, as the published 512 do from word 2,052 on
CASES = reference.CASES | dict.fromkeys(("full", "table"), LONG)
RECORDED = reference.RECORDED | dict.fromkeys(("full", "table"), [(64, 257), (64, 308)])
STEPPED = reference.STEPPED | dict.fromkeys(("full", "table"), [(64, 257, 248)])
PLACES = {  # each with vLLM's file, below vllm/, and what it does there
    "index-fp8": "the index's queries and stored keys: FP8, one scale for a vector, the least power of two that is at least max(largest, 1e-4) / 448 (the authors: FP4, one for 32) "
                 "[models/deepseek_v4/common/ops/fused_compress_quant_cache.py, models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py]",
    "index-unturned": "the same without a Hadamard turn in front (the authors: with one) [the same files]",
    "groups-fp8": "what goes into the grouped product: FP8, a scale for 128 numbers of a group, the least power of two that is at least max(largest, 1e-10) / 448 (the authors: not "
                  "rounded) [models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py]",
    "experts-exact-scale": "what goes into a routed expert's second product: FP8, a scale for 128, max(largest / 448, 1e-30) itself (the authors: up to a power of two, least 1e-4 / "
                           "448) [Humming 0.1.19, include/humming/kernel/process_input/quantization.cuh, quant_group]",
    "logits-bf16": "the logits rounded to bfloat16 (the authors: float32) [model_executor/layers/logits_processor.py]",
}


# ---------------------------------------------------------------- the formulas
# How many numbers lay in the middle of two FP8 codes, in this process: exactly there, and so near that the last bits of 64-bit arithmetic had chosen. By who rounds.
MIDDLES = {"a card's places": [0, 0], "the authors' roundings": [0, 0]}
BITS = [36]  # see `codes`; --bits 34 and 38 have to give the same files


def codes(x: object, scale: object) -> object:
    """x over its scale as an FP8 number: cut at 448, to the nearest, halves to the even one.

    With an exact scale a number does lie in the middle of two codes: where swiglu_limit cut both it and the largest of its group, their ratio is that of two exact products.
    There the last bit of 64-bit arithmetic would choose. So the quotient is first rounded to 36 bits (BITS) after its first: what is as near to a middle as that is in the middle.
    A kernel's quotient has 24 bits, so it cannot tell such a number from the middle either."""
    import tile_words
    x = (x / scale).clamp(-448, 448)
    count("a card's places", x)
    return tile_words.on_grid(tile_words.on_grid(x, -6, BITS[0]), -6, 3)


def count(who: str, x: object) -> None:
    import tile_words
    y = tile_words.on_grid(x, -6, BITS[0])
    middle = (tile_words.on_grid(y, -6, 4) == y) & (tile_words.on_grid(y, -6, 3) != y)
    MIDDLES[who][0] += int((middle & (x == y)).sum())
    MIDDLES[who][1] += int((middle & (x != y)).sum())


def two_above(x: object) -> object:
    """The least power of two that is at least x."""
    import torch
    part, power = torch.frexp(x.to(torch.float64))
    return (power.long() - (part == 0.5).long() + 1023 << 52).view(torch.float64)


def index_vector(x: object) -> object:
    scale = two_above(x.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448)
    return codes(x, scale) * scale


def before_groups(x: object) -> object:
    parts = x.unflatten(-1, (-1, 128))
    scale = two_above(parts.abs().amax(-1, keepdim=True).clamp(min=1e-10) / 448)
    return (codes(parts, scale) * scale).flatten(-2)


def expert_scale(x: object) -> object:
    return (x.unflatten(-1, (-1, 128)).abs().amax(-1) / 448).clamp(min=1e-30)


def logits_row(x: object) -> object:
    import tile_words
    return tile_words.on_grid(x, -126, 7)


# ---------------------------------------------------------------- in the published code's place
def index_fp8(model: object) -> None:
    model.fp4_act_quant = lambda x, block, inplace: x.copy_(index_vector(x))


def index_unturned(model: object) -> None:
    model.rotate_activation = lambda x: x


def groups_fp8(model: object) -> None:
    import torch
    einsum = torch.einsum
    model.before_groups = before_groups  # by the model's name, where the recorder sees it
    torch.einsum = lambda text, *x: einsum(text, model.before_groups(x[0]), x[1]) if text == "bsgd,grd->bsgr" else einsum(text, *x)


def experts_exact_scale(model: object) -> None:
    import torch
    linear = model.linear

    def second(x: object, weight: object, bias: object = None) -> object:
        if weight.dtype != torch.float4_e2m1fn_x2 or weight.size(0) != checkpoint.OWN["hidden_size"]:
            return linear(x, weight, bias)
        scale = expert_scale(x)
        of = codes(x.unflatten(-1, (-1, 128)), scale.unsqueeze(-1)).flatten(-2)
        return model.fp4_gemm(of.to(torch.float8_e4m3fn).contiguous(), scale, weight, weight.scale.float(), torch.float32)
    model.linear = second


def logits_bf16(model: object) -> None:
    forward = model.ParallelHead.forward
    model.ParallelHead.forward = lambda self, *a, **k: logits_row(forward(self, *a, **k))


def lower_first(model: object) -> None:
    """Of equal scores the lower number, in the index and in the router."""
    import torch

    def topk(x: object, k: int, dim: int = -1) -> object:
        values, order = torch.sort(x, dim=dim, descending=True, stable=True)
        return values.narrow(dim, 0, k), order.narrow(dim, 0, k)
    torch.Tensor.topk = topk


REPLACE = {"index-fp8": index_fp8, "index-unturned": index_unturned, "groups-fp8": groups_fp8, "experts-exact-scale": experts_exact_scale, "logits-bf16": logits_bf16}
FORMS = {"card": list(PLACES), **{f"card-but-{p}": [q for q in PLACES if q != p] for p in PLACES}, "authors": []}


def places_of(model: str) -> list[str]:
    """The places that the model has: without blocks of 4 words there is no index."""
    return [p for p in PLACES if not p.startswith("index-") or 4 in checkpoint.MODELS[model]["compress_ratios"]]


def counted(model: object) -> None:
    """Counts what the published act_quant is given; it rounds as before."""
    act_quant = model.act_quant

    def also(x: object, size: int, *rest: object) -> object:
        parts = x.unflatten(-1, (-1, size))
        count("the authors' roundings", parts / two_above(parts.abs().amax(-1, keepdim=True).clamp(min=1e-4) / 448))
        return act_quant(x, size, *rest)
    model.act_quant = also


def replaced(form: str, model: object) -> object:
    def put() -> None:
        for place in FORMS[form]:
            REPLACE[place](model)
        lower_first(model)
        counted(model)
    return put


def job(bits: int, args: tuple) -> dict:
    """One prompt of one form, in a process of its own: `answers` of the reference, whose `fault` names the form here."""
    BITS[0] = bits
    reference.faults = lambda model: {form: replaced(form, model) for form in FORMS}
    return reference.answers(*args) | {"middles": MIDDLES}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--authors", type=Path, required=True)
    ap.add_argument("--to", type=Path, required=True)
    ap.add_argument("--model", choices=checkpoint.MODELS, default="full")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--bits", type=int, default=36)
    ap.add_argument("--form", action="append", choices=FORMS)
    a = ap.parse_args()
    places = places_of(a.model)
    forms = a.form or ["card", *(f"card-but-{p}" for p in places), "authors"]
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        c, digest, tensors = checkpoint.write(folder, a.model)
        reference.convert(folder, a.authors, c["n_routed_experts"])
        jobs = [(folder, a.authors, True, *x, None, form, reference.WORDS, x in RECORDED[a.model]) for form in forms for x in CASES[a.model]]
        jobs += [(folder, a.authors, True, *x, form) for form in forms if form in ("card", "authors") for x in STEPPED[a.model]]
        with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            results = list(zip(jobs, pool.map(functools.partial(job, a.bits), jobs)))
    a.to.mkdir(parents=True, exist_ok=True)
    for form in forms:
        cases, operators = [], {}
        for args, r in results:
            if args[6] != form:
                continue
            if "farthest" in r:
                print(f"{form}: {r['prompt']} words, the first {r['first']} whole and then one at a time: {r['other words']} other best words, farthest logit {r['farthest']:.1e}")
                continue
            values, acted, middles = r.pop("values", None), r.pop("acted", None), r.pop("middles")
            print(f"{form} p{r['prompt']}: least lead {min(r['margins']):.2e}, words with equals {len(r.get('equal', []))}, numbers in the middle of two codes [exactly, nearly] {middles}" + (f", acted {acted}" if acted else ""))
            if values:
                operators[f"k{r['index_topk']}-p{r['prompt']}"] = {k: reference.short(reference.picked(k, *v)) for k, v in values.items() if ".expert_" not in k}
            cases.append(reference.short(r))
        head = {"model": "deepseek4", "form": {"name": form, "places": {p: "card" if p in FORMS[form] else "authors" for p in places}, "of a card": {p: PLACES[p] for p in places},
                "equal scores and logits": "the lower number"}, "code": {"published, SHA-256": reference.PUBLISHED}, "weights_sha256": digest, "tensors_sha256": tensors, "config": c}
        lines = ",\n".join("  " + json.dumps(x) for x in cases)
        parts = ",\n".join(f'  "{k}": {{\n' + ",\n".join(f"   {json.dumps(n)}: {json.dumps(x)}" for n, x in v.items()) + "\n  }" for k, v in operators.items())
        file = a.to / f"tiny_deepseek4_{a.model}_{form}.json"
        file.write_text(json.dumps(head)[:-1] + ',\n "cases": [\n' + lines + '\n],\n "operators": {\n' + parts + "\n}}\n")
        print(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.name}  {file.stat().st_size}")


if __name__ == "__main__":
    main()
