#!/usr/bin/env python3
"""The scores of transformers behind a reference's OWN words, in float32: how far each word of a 16-bit reference stands below the best word of the same model without
rounding. A judge of a 16-bit server reads its other words here: one that lies within the tie bound of the best is a near tie, not a fault.

Usage: word_scores.py MODEL_DIR REFERENCE OUT [--device-map auto | --device cpu] [--top 64] [--no-sums]
REFERENCE is a file of hf_reference.py, OUT a `.json` or `.json.gz` (refio.py). The checkpoint's files are held to the reference's SHA-256 first; --no-sums is for a tiny
model, which has none. For each prompt the prompt and the words before the last are fed in chunks of CHUNK tokens, not one word at a time, so this is not what a word-by-word run gives bit by bit.

OUT: `how` (versions, format, the reference and its weights), and `cases`, one a prompt in the reference's order: `prompt` and `tokens` as in the reference, and `top`, for each
word the best `--top` words with their scores, the best first. OUT is written whole at the end; the last line says how many words are not the best one here.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
import transformers
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refio  # noqa: E402

CHUNK = 512  # as hf_reference.py's --prefill-chunk for its long prompts


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scores(model, prompt: list[int], words: list[int], device) -> torch.Tensor:
    """The scores that choose each of `words` behind `prompt`: those of position len(prompt) - 1 and of the ones after it (words x vocabulary)."""
    ids = torch.tensor([prompt + words[:-1]], device=device)
    first, cache, rows = len(prompt) - 1, None, []
    with torch.no_grad():
        for s in range(0, first, CHUNK):
            out = model(input_ids=ids[:, s:min(s + CHUNK, first)], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        for s in range(first, ids.shape[1], CHUNK):
            part = ids[:, s:s + CHUNK]
            out = model(input_ids=part, past_key_values=cache, use_cache=True, logits_to_keep=part.shape[1])
            cache = out.past_key_values
            rows.append(out.logits[0].float().cpu())
    return torch.cat(rows)


def best(got: torch.Tensor, top: int) -> list[list[list[int | float]]]:
    values, ids = torch.topk(got, min(top, got.shape[1]), dim=1)
    return [[[i, v] for i, v in zip(a, b)] for a, b in zip(ids.tolist(), values.tolist())]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("reference")
    p.add_argument("out")
    p.add_argument("--device-map")
    p.add_argument("--device", default="cpu")
    p.add_argument("--top", type=int, default=64)
    p.add_argument("--no-sums", action="store_true")
    a = p.parse_args()
    ref = refio.read_json(a.reference)
    want = ref.get("weights_sha256") or {}
    if not a.no_sums:
        with ThreadPoolExecutor(16) as pool:
            got = dict(zip(want, pool.map(lambda n: sha256(f"{a.model_dir}/{n}"), want)))
        if not want or got != want:
            print(f"not the reference's weights: {[n for n in want if got[n] != want[n]] or 'it names none'}")
            return 1
    kw = {"dtype": torch.float32, "attn_implementation": "sdpa"}
    if a.device_map:
        model = AutoModelForCausalLM.from_pretrained(a.model_dir, device_map=a.device_map, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model_dir, **kw).to(a.device)
    model.eval()
    kinds = sorted({str(q.dtype) for q in model.parameters()})
    if kinds != ["torch.float32"]:
        print(f"the model holds other numbers than float32: {kinds}")
        return 1
    device = model.get_input_embeddings().weight.device
    cases = [{"prompt": c["prompt"], "tokens": c["tokens"], "top": best(scores(model, c["prompt"], c["tokens"], device), a.top)} for c in ref["cases"]]
    how = {
        "script": "word_scores.py", "dtype": "float32", "transformers": transformers.__version__, "torch": torch.__version__,
        "experts_implementation": getattr(model.config.get_text_config(), "_experts_implementation", None),
        "reference": os.path.basename(a.reference), "weights_index_sha256": ref.get("weights_index_sha256"),
    }
    refio.write_json(a.out, {"how": how, "cases": cases})
    other = [(i, k) for i, c in enumerate(cases) for k, (w, t) in enumerate(zip(c["tokens"], c["top"])) if t[0][0] != w]
    print(f"{sum(len(c['tokens']) for c in cases)} words of {len(cases)} prompts; another word is the best at {len(other)}: {other}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
