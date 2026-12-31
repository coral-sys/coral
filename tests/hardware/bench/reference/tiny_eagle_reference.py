#!/usr/bin/env python3
"""The draft tokens of EAGLE's published code for the tiny head of tiny_checkpoint.py (eagle_deepseek): tiny_eagle_deepseek.json beside this file.

Usage: tiny_eagle_reference.py --authors DIR [--file FILE]
       tiny_eagle_reference.py --authors DIR --check [--exchange TENSOR TENSOR] [--set KEY=JSON]...    ends with 1 at a difference from the file; the last two make a wrong head
DIR has the published files of PUBLISHED, held against their sums before anything runs. No line of them is changed. They run in 64-bit numbers: where the code asks for 32 bits it gets 64
(`wide`), so a reader in 64 bits has to give its numbers to about 1e-9. The draft tokens come from the code's own loop, `Model.topK_genrate`, with one candidate a step (top_k=1): a chain, as a
server uses it. The head that it is given is the model's, and records what it gives. The rows of the model are made up: what a model computes is no part of its draft head.

It runs downloaded code: run it in a container without a network.

The file: "config", "weights_sha256", "code" and "cases": a "prompt", whose last token the model has just picked, the DRAFTS "tokens" behind it, the "margins" by which each leads the next best,
and "logits", those that chose each; "last" are the last of them.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import struct
import sys
import tempfile
import types
from pathlib import Path

import tiny_checkpoint

FILE = Path(__file__).resolve().parent / "tiny_eagle_deepseek.json"
MODEL, DRAFTS, LEAD, FAR = "eagle_deepseek", 5, 0.05, 1e-9
PUBLISHED = {  # github.com/SafeAILab/EAGLE at cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b, folder eagle/model, Apache-2.0
    "cnets1.py": "adf4cb86aba30610b05f3b78742d1e448c4523c8e96b92501b9de37419979261",
    "configs.py": "14ae62877cd9ab12c9076fc70fe940714b9ca980865b00ba974de340df2d1ac5",
    "utils_c.py": "fa7bee5ea870200756bd48bb27c1dbfb2e8f1d42f4e9c832d6b5d1681ca97f58",
    "choices.py": "5ab95137f63b61f756057927b2af427ffa0bc351384d99e334a9da853fcbfa7e",
}
LENGTHS = (2, 3, 7, 12, 25, 40)


def prompts() -> list[list[int]]:
    """Of the texts made from a seed, for each length the first whose draft tokens all lead by over LEAD and are of three kinds or more: `answers` looks for it."""
    return [[1 + int((tiny_checkpoint.number(1000 * n + seed, i) + 0.5) * 30) for i in range(n)] for n in LENGTHS for seed in range(200)]


def wide() -> None:
    import torch

    torch.set_default_dtype(torch.float64)
    torch.float32 = torch.float64
    torch.Tensor.float = torch.Tensor.double


def answers(folder: Path, authors: Path, asked: list[list[int]] | None) -> list[dict]:
    """The cases of the prompts in `asked`, or of those that `prompts` offers."""
    import torch

    stored = torch.float32
    wide()
    sys.path.insert(0, str(authors.resolve().parent))
    of = authors.resolve().name
    code = importlib.import_module(f"{of}.cnets1")
    # The values as they stand: the code reads them by name, and its own class of a configuration hands them to transformers, whose versions from 5 on change `rope_scaling`.
    config = types.SimpleNamespace(pad_token_id=None, **json.loads((folder / "config.json").read_text()))
    raw = (folder / "model.safetensors").read_bytes()
    start = 8 + struct.unpack("<Q", raw[:8])[0]
    rows = {k: v for k, v in json.loads(raw[8:start]).items() if k != "__metadata__"}
    w = {k: torch.frombuffer(bytearray(raw[start + v["data_offsets"][0]:start + v["data_offsets"][1]]), dtype=stored).reshape(v["shape"]).double()
         for k, v in rows.items()}
    model = code.Model(config, total_tokens=DRAFTS + 1, depth=DRAFTS - 1, top_k=1).double().eval()
    own = {k.removeprefix("drafter."): v for k, v in w.items() if k.startswith("drafter.")}
    model.load_state_dict(own | {"embed_tokens.weight": w["model.embed_tokens.weight"]}, strict=True)
    model.init_tree()
    out = []
    for prompt in asked or prompts():
        if not asked and out and len(out[-1]["prompt"]) == len(prompt):
            continue
        logits = []

        def head(row: torch.Tensor) -> torch.Tensor:
            given = row @ w["lm_head.weight"].T
            logits.append(given[0].tolist())
            return given

        model.reset_kv()
        tokens, *_ = model.topK_genrate(w["rows"][None, : len(prompt) - 1], torch.tensor([prompt]), head, None)
        tokens = tokens[0].tolist()
        assert tokens[0] == prompt[-1] and len(tokens) == DRAFTS + 1 == len(logits) + 1, tokens
        best = [sorted(row, reverse=True) for row in logits]
        margins = [round(b[0] - b[1], 6) for b in best]
        if asked or (min(margins) > LEAD and len(set(tokens[1:])) > 2):
            out.append(dict(prompt=prompt, tokens=tokens[1:], margins=margins, logits=logits, last=logits[-1]))
    if not asked and [len(c["prompt"]) for c in out] != list(LENGTHS):
        raise SystemExit("no text of some length has draft tokens that lead")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--authors", type=Path, required=True)
    ap.add_argument("--file", type=Path, default=FILE)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--exchange", nargs=2, metavar="TENSOR")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    a = ap.parse_args()
    for name, digest in PUBLISHED.items():
        if hashlib.sha256((a.authors / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} is not the published file")
    kept = json.loads(a.file.read_text()) if a.check else None
    with tempfile.TemporaryDirectory() as d:
        _, digest = tiny_checkpoint.write(MODEL, Path(d), a.exchange, {k: json.loads(v) for k, v in (c.split("=", 1) for c in a.set)})
        config = json.loads((Path(d) / "config.json").read_text())
        cases = answers(Path(d), a.authors, [c["prompt"] for c in kept["cases"]] if kept else None)
    if not kept:
        made = dict(config=config, weights_sha256=digest, code=list(PUBLISHED.values()), cases=cases)
        a.file.write_text(json.dumps(made, indent=1).replace("\n    ", " ").replace("\n   ]", "]") + "\n")
        print(f"{a.file.name}: {len(cases)} prompts, {DRAFTS} draft tokens each, the least lead {min(min(c['margins']) for c in cases)}")
        return
    far = max(abs(x - y) for c, k in zip(cases, kept["cases"], strict=True) for p, q in zip(c["logits"], k["logits"], strict=True) for x, y in zip(p, q, strict=True))
    same = [c["tokens"] for c in cases] == [k["tokens"] for k in kept["cases"]]
    print(f"tokens {'the same' if same else 'DIFFER'}, logits differ by up to {far:.3g}")
    if not same or not far <= FAR or math.isnan(far):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
