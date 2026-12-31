#!/usr/bin/env python3
"""What the published DeepSeek-V4 code guesses with its drafter ("DSpark"), for a tiny model of tiny_deepseek4_checkpoint.py: tiny_deepseek4_drafter_MODEL.json beside this file.

Usage: tiny_deepseek4_drafter.py MODEL --authors DIR [--file FILE]
       tiny_deepseek4_drafter.py MODEL --authors DIR --check [--fault NAME]    ends with 1 at a difference from the file
The code runs as tiny_deepseek4_reference.py says: the published files, held against their sums, unchanged, with 64-bit numbers. Here its drafter is on, by its own settings. Their generate.py
never calls the drafter, so the order of the calls is ours, after forward_spec's own text and the example at the end of model.py: the prompt whole, where the drafter only keeps rows, then one
word at a time, and behind each the block of guesses. The guesses are not taken: every told word is the model's own.

It runs downloaded code: run it in a container without a network.

The file: "config" (with a dspark_noise_token_id that the small vocabulary has), "weights_sha256", "code" and "cases". A case has the length of its prompt, and "steps": for each word behind the
prompt the word, the 5 guesses behind it, by how much each leads the next best, and the logits that they were picked from, up to KEPT of each row, at the places i * length // KEPT; and "from": the
same numbers of the row that the drafter goes on from (main_hidden).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import tiny_deepseek4_checkpoint as checkpoint
import tiny_deepseek4_reference as reference

HERE = Path(__file__).resolve().parent
CHANGES = {"dspark_noise_token_id": 299}
# Of each model: the prompts, and the words told behind each. The window has 12 rows in the one and 128 in the other: the prompts and their words lie below it, reach it and pass it.
CASES = {"blocks_8": [(1, 3), (11, 3), (17, 4)], "blocks_128": [(126, 4), (200, 2)]}
KEPT = reference.KEPT


def faults(model: object) -> dict[str, object]:
    """One wrong step each, by another function in the place of one that the code calls."""
    import torch
    lists, spec = model.get_dspark_topk_idxs, model.Transformer.forward_spec

    def only_before(win: int, bsz: int, each: int, at: int) -> object:  # a row of the block does not see those behind it
        rows = lists(win, bsz, each, at).clone()
        for i in range(each):
            rows[:, i][rows[:, i] > win + i] = -1
        return rows

    return {
        "block-sees-only-what-is-before": lambda: setattr(model, "get_dspark_topk_idxs", only_before),
        "past-without-its-last-row": lambda: setattr(model, "get_dspark_topk_idxs", lambda w, b, e, at: torch.where(lists(w, b, e, at) == at % w, -1, lists(w, b, e, at))),
        "one-place-too-early": lambda: setattr(model.Transformer, "forward_spec", lambda s, ids, hidden, at=0: spec(s, ids, hidden, at - 1 if at > 1 else at)),
    }


def few(row: list[float]) -> list[float]:
    return row if len(row) <= KEPT else [row[i * len(row) // KEPT] for i in range(KEPT)]


def answers(folder: Path, authors: Path, c: dict, words: int, after: int, fault: str | None) -> dict:
    import torch
    plain = reference.settings
    drafter = dict(n_mtp_layers=len(c["compress_ratios"]) - c["num_hidden_layers"], dspark_block_size=c["dspark_block_size"], dspark_noise_token_id=c["dspark_noise_token_id"],
                   dspark_target_layer_ids=tuple(c["dspark_target_layer_ids"]), dspark_markov_rank=c["dspark_markov_rank"])
    reference.settings = lambda *a: plain(*a) | drafter
    model, net = reference.network(folder, authors, True, c["index_topk"], None)
    if fault:
        faults(model)[fault]()
    prompt = checkpoint.prompt(words, c["vocab_size"])
    word, _, hidden = net(torch.tensor([prompt]), 0)
    if net.forward_spec(word, hidden, 0) is not None:
        raise SystemExit("the drafter guesses behind a prompt")
    steps = []
    for i in range(after):
        told = int(word[0])
        word, _, hidden = net(torch.tensor([[told]]), words + i)
        guesses, logits, _ = net.forward_spec(word, hidden, words + i)
        if int(guesses[0, 0]) != int(word[0]):
            raise SystemExit("the block does not begin with the model's word")
        best = logits[0].sort(descending=True, stable=True).values
        steps.append({"word": int(word[0]), "guesses": guesses[0, 1:].tolist(), "leads": (best[:, 0] - best[:, 1]).tolist(), "logits": [few(row) for row in logits[0].tolist()],
                      "from": few(hidden[0, -1].tolist())})
    return {"prompt": words, "steps": steps}


def job(args: tuple) -> dict:
    try:
        return answers(*args)
    except SystemExit as e:  # its words would be lost with the process
        raise RuntimeError(str(e)) from e


def far(a: object, b: object) -> float:
    if isinstance(a, dict):
        return max((far(a[k], b[k]) for k in a), default=0.0) if a.keys() == b.keys() else float("inf")
    if isinstance(a, list):
        return max((far(x, y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else float("inf")
    return abs(a - b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=CASES)
    ap.add_argument("--authors", type=Path, required=True)
    ap.add_argument("--file", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fault")
    a = ap.parse_args()
    if a.fault and not a.check:
        ap.error("a wrong step is for --check alone")
    file = a.file or HERE / f"tiny_deepseek4_drafter_{a.model}.json"
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        c, digest, _ = checkpoint.write(folder, a.model, None, CHANGES, True)
        reference.convert(folder, a.authors, c["n_routed_experts"])
        # An executor and no Pool: a process that ends here ends the run, where a Pool would wait for its answer for ever.
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
            cases = reference.short(list(pool.map(job, [(folder, a.authors, c, *case, a.fault) for case in CASES[a.model]])))
    for case in cases:
        print(f"{case['prompt']} words: guesses {[s['guesses'] for s in case['steps']]}, least lead {min(min(s['leads']) for s in case['steps']):.2e}")
    if a.check:
        kept = json.loads(file.read_text())
        if kept["weights_sha256"] != digest or kept["config"] != c:
            raise SystemExit("the checkpoint is not the one of the file")
        words = lambda cases: [[s["word"], *s["guesses"]] for case in cases for s in case["steps"]]  # noqa: E731
        numbers = lambda cases: [[s[k] for k in ("leads", "logits", "from")] for case in cases for s in case["steps"]]  # noqa: E731
        other, d = sum(x != y for x, y in zip(words(kept["cases"]), words(cases))), far(numbers(kept["cases"]), numbers(cases))
        print(f"DIFFERS: {other} blocks with other words, the farthest number {d:.1e} off" if other or d > reference.FAR else f"the same: the farthest number is {d:.1e} off")
        sys.exit(bool(other) or d > reference.FAR)
    head = {"model": "deepseek4 with its drafter", "code": "Transformer of the published files, SHA-256 " + ", ".join(reference.PUBLISHED.values()) + ", in 64-bit numbers", "weights_sha256": digest, "config": c}
    file.write_text(json.dumps(head)[:-1] + ',\n "cases": [\n' + ",\n".join("  " + json.dumps(x) for x in cases) + "\n]}\n")
    print(f"{file.name}: {file.stat().st_size} bytes, sha256 {hashlib.sha256(file.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
