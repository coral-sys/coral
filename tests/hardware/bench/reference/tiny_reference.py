#!/usr/bin/env python3
"""The published code's answers for a tiny model (tiny_checkpoint.py): tiny_<model>.json beside this file.

Usage: tiny_reference.py MODEL [--authors DIR] [--check] [--exchange TENSOR TENSOR] [--set KEY=JSON]...
It writes the file; with --check it compares with the file that is there and ends with 1 if a word differs or a logit by more than TOLERANCE. --exchange and --set make
a wrong model, which --check has to refuse.

The file: "config" (the whole config.json), "weights_sha256" (tiny_checkpoint.py's), "code" (the class, its versions) and "cases": a prompt, the WORDS greedy "tokens"
(one for the models in ONE) after it, the "margins" by which each leads the next best, and "last", all logits of the row that chose the last token. Each margin is over LEAD, so a right server in
float32 gives the same words; some faults change no word and are seen in "last" alone.

Whose code: Qwen3.6 and Gemma 3 by the classes in transformers, which their authors wrote. DeepSeek-V2 by the two files that its authors published with the checkpoint
(PUBLISHED, in --authors DIR), imported unchanged: the class in transformers 5.12.1 leaves out the gain on the attention scores. Those files need a transformers before 5.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import tiny_checkpoint
import torch
import transformers

HERE = Path(__file__).resolve().parent
WORDS, LEAD, TOLERANCE = 12, 0.05, 1e-4
ONE = {"gemma3_window"}  # The models asked for one word a prompt: their prompts are the beginnings of one text, on both sides of the window of 1,024 words, so one walk over the text answers all.
LENGTHS, TEXT = (700, 1023, 1024, 1025, 3000), 7  # Of 40 texts whose five words lead by over LEAD, the one on which a wrong window or order of layers moves the logits most.


def text(seed: int, n: int) -> list[int]:
    """`n` words of 1 to 30, by the rule of the weights' numbers."""
    return [1 + int((tiny_checkpoint.number(seed, i) + 0.5) * 30) for i in range(n)]


PUBLISHED = {  # huggingface.co/deepseek-ai/DeepSeek-V2-Lite at 604d5664dddd88a0433dbae533b7fe9472482de0
    "configuration_deepseek.py": "6de5e7445ab490a16482027b131d5bd6a003da9b58a182a11432115fac84ce59",
    "modeling_deepseek.py": "7d8e5221095286eea991137760893fd7ba52727c0b4ebf48ec09e8bc56b45b9c",
}
# Of 240 made from a seed those whose words all lead by over LEAD, and of these six that see the most planted faults: two tensors of one shape exchanged, a wrong setting.
PROMPTS = {
    "gemma3": [
        [24, 26, 8], [20, 1, 26, 8, 21], [10, 17, 16, 1, 11, 20, 28, 13, 29], [9, 20, 23, 8, 28, 22, 1, 28, 29, 28, 20, 13, 11, 30],
        [28, 15, 1, 7, 10, 23, 23, 21, 1, 18, 4, 27, 10, 17, 29, 24, 11, 25, 18, 21, 19],
        [9, 29, 18, 2, 1, 8, 25, 29, 3, 17, 27, 6, 2, 17, 7, 7, 15, 10, 8, 16, 17, 12, 11, 13, 21, 3, 7, 20, 6, 7, 22, 20, 10, 30, 19, 14, 20, 16, 12, 1],
    ],
    "deepseek": [
        [24, 12, 3], [22, 3, 3, 28, 1], [27, 9, 12, 11, 11, 4, 10, 8, 28], [22, 19, 16, 4, 21, 30, 13, 13, 7, 18, 1, 9, 21, 20],
        [20, 16, 8, 11, 6, 20, 25, 6, 24, 29, 19, 23, 15, 18, 5, 2, 17, 11, 17, 23, 5],
        [1, 19, 6, 17, 21, 3, 25, 6, 7, 8, 6, 10, 29, 26, 4, 2, 26, 11, 29, 24, 5, 3, 27, 15, 5, 8, 2, 24, 10, 12, 2, 19, 3, 15, 7, 26, 8, 22, 6, 4],
    ],
    "deepseek_dense": [
        [24, 12, 3], [6, 12, 10, 3, 6], [10, 1, 6, 7, 28, 11, 26, 19, 26], [5, 25, 20, 27, 22, 22, 23, 3, 15, 28, 30, 8, 28, 13],
        [3, 10, 2, 28, 13, 2, 24, 9, 11, 24, 5, 9, 26, 13, 26, 4, 28, 22, 10, 4, 14],
        [22, 22, 26, 21, 20, 1, 18, 1, 30, 27, 21, 5, 13, 24, 18, 29, 4, 15, 1, 25, 14, 20, 22, 14, 9, 30, 12, 14, 13, 20, 15, 2, 4, 16, 25, 2, 21, 23, 23, 1],
    ],
    "qwen36": [
        [23, 25, 22], [12, 15, 30, 9, 22], [10, 17, 16, 1, 11, 20, 28, 13, 29], [24, 8, 13, 18, 13, 6, 16, 26, 9, 28, 20, 11, 23, 8],
        [4, 9, 29, 25, 5, 22, 19, 2, 12, 3, 3, 24, 4, 10, 11, 8, 9, 17, 2, 12, 1],
        [28, 3, 15, 25, 28, 12, 7, 6, 5, 15, 30, 27, 2, 12, 19, 11, 26, 6, 19, 16, 16, 1, 19, 8, 29, 29, 20, 2, 15, 21, 6, 17, 7, 13, 15, 4, 11, 9, 5, 6],
    ],
}


def published_deepseek(folder: Path, authors: Path) -> torch.nn.Module:
    for name, digest in PUBLISHED.items():
        if hashlib.sha256((authors / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} is not the published file")
    sys.path.insert(0, str(authors.resolve().parent))
    config_class = importlib.import_module(f"{authors.resolve().name}.configuration_deepseek").DeepseekV2Config
    model_class = importlib.import_module(f"{authors.resolve().name}.modeling_deepseek").DeepseekV2ForCausalLM
    config = json.loads((folder / "config.json").read_text())
    model = model_class(config_class(**{k: v for k, v in config.items() if k != "auto_map"}, attn_implementation="eager")).float()
    raw = (folder / "model.safetensors").read_bytes()
    start = 8 + struct.unpack("<Q", raw[:8])[0]
    rows = {k: v for k, v in json.loads(raw[8:start]).items() if k != "__metadata__"}
    part = {k: raw[start + v["data_offsets"][0]:start + v["data_offsets"][1]] for k, v in rows.items()}
    model.load_state_dict({k: torch.frombuffer(bytearray(part[k]), dtype=torch.float32).reshape(v["shape"]) for k, v in rows.items()}, strict=True)
    return model


def load(folder: Path, authors: Path | None) -> torch.nn.Module:
    if json.loads((folder / "config.json").read_text())["model_type"] == "deepseek_v2":
        if not authors:
            raise SystemExit("DeepSeek needs --authors DIR, the folder of the two published files")
        return published_deepseek(folder, authors).eval()
    # The experts one after another: the other form multiplies them as one block by a function of torch that refuses blocks as small as these.
    model, said = transformers.AutoModelForCausalLM.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager", output_loading_info=True)
    if any(said.values()):
        raise SystemExit(f"the checkpoint does not fit the class: {said}")
    return model.eval()


PROMPTS["gemma3_window"] = [text(TEXT, n) for n in LENGTHS]


def greedy(model: torch.nn.Module, prompt: list[int], words: int) -> dict:
    """Every word from the whole sequence, without a cache of keys and values."""
    tokens, margins, row = list(prompt), [], None
    for _ in range(words):
        with torch.no_grad():
            row = model(torch.tensor([tokens]), use_cache=False).logits[0, -1]
        best = row.topk(2)
        margins.append(round(float(best.values[0] - best.values[1]), 6))
        tokens.append(int(best.indices[0]))
    return {"prompt": prompt, "tokens": tokens[len(prompt):], "margins": margins, "last": [round(x, 6) for x in row.tolist()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=PROMPTS)
    ap.add_argument("--authors", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--exchange", nargs=2, metavar="TENSOR")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    a = ap.parse_args()
    if (a.exchange or a.set) and not a.check:
        ap.error("a wrong model is for --check alone")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        changes = {k: json.loads(v) for k, v in (c.split("=", 1) for c in a.set)}
        _, digest = tiny_checkpoint.write(a.model, Path(folder), a.exchange, changes)
        config = json.loads((Path(folder) / "config.json").read_text())
        model = load(Path(folder), a.authors)
    many = 1 if a.model in ONE else WORDS
    cases = [greedy(model, p, many) for p in PROMPTS[a.model]]
    file = HERE / f"tiny_{a.model}.json"
    if a.check:
        kept = json.loads(file.read_text())["cases"]
        words = sum(k["tokens"] != c["tokens"] for k, c in zip(kept, cases, strict=True))
        far = max(abs(x - y) for k, c in zip(kept, cases) for x, y in zip(k["last"], c["last"], strict=True))
        print(f"{a.model}: other words after {words} of {len(cases)} prompts; largest difference of a logit {far:.1e}")
        sys.exit(words > 0 or far > TOLERANCE)
    low = min(m for c in cases for m in c["margins"])
    if low <= LEAD:
        raise SystemExit(f"a word leads by {low} alone")
    name = type(model).__name__ + (" of the authors' files, SHA-256 " + ", ".join(PUBLISHED.values()) if a.model.startswith("deepseek") else "")
    head = {"model": a.model, "code": {"class": name, "transformers": transformers.__version__, "torch": torch.__version__, "dtype": "float32, on the CPU"},
            "weights_sha256": digest, "config": config}
    lines = ",\n".join("  " + json.dumps(c) for c in cases)
    file.write_text(json.dumps(head)[:-1] + ',\n "cases": [\n' + lines + "\n]}\n")
    print(f"{file.name}: {len(cases)} prompts, {many} words behind each, the least lead {low}")


if __name__ == "__main__":
    main()
