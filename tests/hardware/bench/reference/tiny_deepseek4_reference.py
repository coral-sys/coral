#!/usr/bin/env python3
"""The published DeepSeek-V4 code's answers for a tiny model of tiny_deepseek4_checkpoint.py: tiny_deepseek4_MODEL.json beside this file.

Usage: tiny_deepseek4_reference.py MODEL --authors DIR [--jobs N] [--file FILE] [--out DIR]    writes the file, and every recorded value of every operator to DIR
       tiny_deepseek4_reference.py MODEL --authors DIR --check [--exchange TENSOR TENSOR] [--set KEY=JSON]... [--fault NAME]
--check compares with the file that is there and ends with 1 at a difference, naming the first operator whose numbers differ; --exchange, --set and --fault make a wrong
model, which it has to refuse.

DIR of --authors has the published model.py, kernel.py, convert.py and config.json, held against the sums in PUBLISHED before anything runs. No line of them is changed:
kernel.py runs on tile_words.py in the place of its CUDA compiler, convert.py on our checkpoint, model.py in one process, so that its sums over cards are not reached, and with
its drafter switched off by its own setting (dspark_block_size=0). Recorder only looks: it wraps functions and hands on what they give. The run is "wide": 64-bit numbers stand in the place of bfloat16 and float32, so that of all rounding only
the FP8, FP4 and E8M0 steps of the model itself are left. A reader in 64 bits has to give its numbers to about 1e-9. With --plain the code runs as it stands too.

It runs downloaded code: run it in a container without a network. With MKL_CBWR=AVX2, ATEN_CPU_CAPABILITY=avx2 and OMP_NUM_THREADS=1 torch 2.14.0+cpu gives the
files that are here byte for byte.

The file: "config", "weights_sha256", "tensors_sha256" (the first 12 digits of each tensor's own), "code", "cases" and "operators". A case has its run, its index_topk, the length of its prompt (tiny_deepseek4_checkpoint.prompt makes
the words), the WORDS greedy "tokens", by how much each leads the next best, and the logits that chose the first and the last of them. "operators" has, in the order of the
run, each operator's output at the last word of a prompt in the wide run: up to KEPT numbers, those at the places i * length // KEPT.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import tiny_deepseek4_checkpoint as checkpoint

HERE = Path(__file__).resolve().parent
WORDS, KEPT, FAR = 64, 64, 1e-9
# The four sums stand in this order in a file's "code".
PUBLISHED = {  # huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 at 7872f01b1d1fe23eabc4c98b48bffcef5a386062, folder inference
    "model.py": "c0c19e6c9fa439bac7fbb1c5bc1868232dfd5aa2f439a548d0e33dcc2a9edd3f",
    "kernel.py": "59b325083d7103975cba025bd0d60ea343bb82d8fff53088afb7c04bd380c0c2",
    "convert.py": "6efe65ebc66b18c9f2656816608f941cacfe20da79c2dee19040ecbee8b42bfe",
    "config.json": "c90861f3d10a9e4ef5954f8f1a34c529d480da1c5799f84660028f4e38e14e71",
}
# The code's own names of the settings, and ours. The two published configurations give the same values under them (`settings` checks it).
NAMES = dict(
    vocab_size="vocab_size", dim="hidden_size", moe_inter_dim="moe_intermediate_size", n_layers="num_hidden_layers", n_hash_layers="num_hash_layers",
    n_heads="num_attention_heads", n_routed_experts="n_routed_experts", n_shared_experts="n_shared_experts", n_activated_experts="num_experts_per_tok",
    score_func="scoring_func", route_scale="routed_scaling_factor", swiglu_limit="swiglu_limit", q_lora_rank="q_lora_rank", head_dim="head_dim",
    rope_head_dim="qk_rope_head_dim", norm_eps="rms_norm_eps", o_groups="o_groups", o_lora_rank="o_lora_rank", window_size="sliding_window",
    compress_ratios="compress_ratios", compress_rope_theta="compress_rope_theta", rope_theta="rope_theta", index_n_heads="index_n_heads",
    index_head_dim="index_head_dim", index_topk="index_topk", hc_mult="hc_mult", hc_sinkhorn_iters="hc_sinkhorn_iters", hc_eps="hc_eps", expert_dtype="expert_dtype")
SCALING = dict(original_seq_len="original_max_position_embeddings", rope_factor="factor", beta_fast="beta_fast", beta_slow="beta_slow")
# Of each model: the prompts as (index_topk, length), around the ends of its blocks; those whose operators are recorded; and prompts again, their first words whole and the
# others one at a time, as (index_topk, length, first words). No layer here has the index that index_topk is for.
CASES = {"blocks_8": [(512, n) for n in (3, 7, 8, 9, 16, 17, 41)], "blocks_128": [(512, n) for n in (127, 128, 129, 260)]}
RECORDED = {"blocks_8": [(512, 17)], "blocks_128": [(512, 129)]}
STEPPED = {"blocks_8": [(512, 17, 1), (512, 41, 10)], "blocks_128": [(512, 129, 1)]}


def settings(c: dict, authors: Path) -> dict:
    """The arguments of the code's ModelArgs for a configuration in the checkpoint's own keys."""
    def renamed(c: dict) -> dict:
        return {k: c[v] for k, v in NAMES.items()} | {k: c["rope_scaling"][v] for k, v in SCALING.items()}

    theirs, ours = json.loads((authors / "config.json").read_text()), renamed(json.loads(checkpoint.CONFIG.read_text()))
    if wrong := [k for k in ours if theirs.get(k, 1e-6 if k.endswith("_eps") else None) != ours[k]]:
        raise SystemExit(f"the two published configurations differ in {wrong}")
    own = dict(max_batch_size=1, max_seq_len=c["max_position_embeddings"], temperature=0, n_mtp_layers=0, dspark_block_size=0, dspark_target_layer_ids=())
    return {k: v for k, v in theirs.items() if k not in ours} | renamed(c) | own


def rows(x: object, words: int) -> object:
    return x.reshape(words, -1)


# What to keep of a call, by the part of a layer in which it happens and the function's name ("" is the part itself): pairs of a name and rows, a row for each word.
# "?" stands for attn or ffn, the half of the layer that is running.
SEEN = {
    ("", "hc_pre"): lambda n, out, a: {"?_mix": rows(out[0], n), "?_mix_post": rows(out[1], n), "?_mix_comb": rows(out[2], n)},
    ("", "hc_post"): lambda n, out, a: {"?_row": rows(out, n)},
    ("attn_norm", ""): lambda n, out, a: {"attn_norm": rows(out, n)},
    ("attn.q_norm", ""): lambda n, out, a: {"q_low": rows(out, n)},
    ("attn.wq_b", ""): lambda n, out, a: {"q": rows(out, n)},
    ("attn.indexer", "fp4_act_quant"): lambda n, out, a: {"index_q": rows(out, n)},
    ("attn.indexer.weights_proj", ""): lambda n, out, a: {"index_weights": rows(out, n)},
    ("attn.indexer.compressor", ""): lambda n, out, a: {"index_entries": out[0]} if out is not None else {},
    ("attn.indexer", "topk"): lambda n, out, a: {"index_score": rows(a[0], n)} if a[0].numel() else {},
    ("attn.indexer", ""): lambda n, out, a: {"index_chosen": rows(out, n)} if out.numel() else {},
    ("attn", "sparse_attn"): lambda n, out, a: {"q_turned": rows(a[0], n), "kv": a[1][0, :n], "attended": rows(out, n)} | ({"entries": a[1][0, n:]} if a[1].size(1) > n else {}),
    ("attn", "before_groups"): lambda n, out, a: {"rounded_back": rows(out, n)},  # of tiny_deepseek4_card.py alone
    ("attn.wo_b", ""): lambda n, out, a: {"grouped": rows(a[0], n)},
    ("attn", ""): lambda n, out, a: {"attn": rows(out, n)},
    ("ffn_norm", ""): lambda n, out, a: {"ffn_norm": rows(out, n)},
    ("ffn.gate", "topk"): lambda n, out, a: {"gate_score": a[0]},
    ("ffn.gate", ""): lambda n, out, a: {"gate_weights": out[0], "experts": out[1]},
    ("ffn.shared_experts", ""): lambda n, out, a: {"shared": out},
    ("ffn", ""): lambda n, out, a: {"ffn": rows(out, n)},
    (None, "hc_head"): lambda n, out, a: {"head_mix": rows(out, n)},
    (None, "head_norm"): lambda n, out, a: {"head_norm": rows(out, n)},
}
BLOCKS = ("entries", "index_entries")  # a row for each block, not for each word


class Recorder:
    """Keeps what SEEN names of one forward over a prompt, and counts what acted: the experts taken, the cuts of swiglu_limit, the choices that left entries out."""

    def __init__(self, model: object, net: object):
        import torch
        self.net, self.path, self.values, self.words = net, [None], None, 0
        for owner, name in [(model.Block, "hc_pre"), (model.Block, "hc_post"), (model.Block, "hc_head"), (model, "sparse_attn"), (model, "fp4_act_quant"),
                            (model, "apply_rotary_emb"), (model, "before_groups"), (torch.Tensor, "topk")]:
            if hasattr(owner, name):
                self._wrap(owner, name)
        for name, module in net.named_modules():
            parts = name.split(".")
            if parts[0] == "layers" and len(parts) > 1:
                module.register_forward_pre_hook(functools.partial(self._enter, int(parts[1]), ".".join(parts[2:])))
                module.register_forward_hook(self._leave)
        net.norm.register_forward_hook(lambda _m, a, out: self._see("head_norm", out, a))

    def _wrap(self, owner: object, name: str) -> None:
        call = getattr(owner, name)

        def wrapped(*args: object, **kwargs: object) -> object:
            out = call(*args, **kwargs)
            self._see(name, out, args)
            return out
        setattr(owner, name, wrapped)

    def _enter(self, layer: int, part: str, *_: object) -> None:
        self.layer = layer
        self.path.append(part)

    def _leave(self, _module: object, args: tuple, out: object) -> None:
        self._see("", out, args)
        self.path.pop()

    def _see(self, function: str, out: object, args: tuple) -> None:
        if self.values is None:
            return
        part = self.path[-1]
        for name, x in SEEN.get((part, function), lambda *_: {})(self.words, out, args).items():
            half = "ffn" if f"{self.layer}.attn_row" in self.values else "attn"
            self._keep(f"{self.layer}.{name.replace('?', half)}" if part is not None else name, x)
        if (part, function) == ("attn", "apply_rotary_emb") and len(args) == 3:  # turned back, in place, in the last places of a head
            head = self.values[f"{self.layer}.attended"].unflatten(-1, (out.size(2), -1))
            self._keep(f"{self.layer}.turned_back", self.last(rows(out, self.words)).unflatten(-1, (out.size(2), -1)), head)
        if part and part.startswith("ffn.experts.") and part.count(".") == 2:
            self.acted["experts"].add((self.layer, int(part.split(".")[2])))
            if self.whole:
                for name, x in zip(("in", "weights", "out"), (*args, out)):
                    self.values[f"{self.layer}.expert_{part.split('.')[2]}_{name}"] = x.clone()
        if part and part.endswith((".w1", ".w3")):
            limit = self.net.layers[self.layer].ffn.shared_experts.swiglu_limit
            up = part.endswith(".w3")
            self.acted["up cut" if up else "gate cut"] += int(((out.abs() if up else out) > limit).sum())
        if (part, function) == ("attn.indexer", "topk"):
            open_ = args[0].isfinite().sum(-1)
            self.acted["choices that left out"] += int((open_ > args[1]).sum())
            if args[0].size(-1) > args[1]:
                best = self.topk(args[0], args[1] + 1, dim=-1)[0]
                self.acted["choices between equals"] += int(((best[..., -1] == best[..., -2]) & best[..., -1].isfinite()).sum())

    def last(self, x: object) -> object:
        return x if self.whole else x[-1:]

    def _keep(self, name: str, x: object, head: object = None) -> None:
        if name in self.values:
            raise SystemExit(f"{name} happens twice")
        if head is not None:
            import torch
            x = torch.cat([head[..., :-x.size(-1)], x], -1).flatten(-2)
        elif name.split(".")[-1] not in (*BLOCKS, "kv"):
            x = self.last(x)
        self.values[name] = x.clone()

    def over(self, words: int, whole: bool, run: object) -> tuple[dict, dict]:
        """The values of `run()`, which is one forward over `words` words. Of a prompt that is not kept `whole`: rows of the last word, but all of the keys."""
        import torch
        self.topk = lambda x, k, dim: torch.topk(x, k, dim=dim)
        self.values, self.words, self.whole = {}, words, whole
        self.acted = {"experts": set(), "up cut": 0, "gate cut": 0, "choices that left out": 0, "choices between equals": 0}
        run()
        values, self.values = self.values, None
        return values, self.acted | {"experts": len(self.acted["experts"])}


def faults(model: object) -> dict[str, object]:
    """One wrong operator each: the text of the code stays, a function that it calls is another."""
    import torch

    def other(owner: object, name: str, make: object) -> object:
        return lambda: setattr(owner, name, make(getattr(owner, name)))

    def no_sink(f: object) -> object:
        return lambda q, kv, sink, *a: f(q, kv, torch.full_like(sink, -100.0), *a)

    return {
        "sinkhorn-3-steps": other(model, "hc_split_sinkhorn", lambda f: lambda m, s, b, n, steps, eps: f(m, s, b, n, 3, eps)),
        "attention-without-sink": other(model, "sparse_attn", no_sink),
        "output-not-turned-back": other(model, "apply_rotary_emb", lambda f: lambda x, c, inverse=False: x if inverse else f(x, c)),
        "keys-not-rounded": other(model, "act_quant", lambda f: lambda x, *a: x if a[-1] is True else f(x, *a)),
        "window-one-word-shorter": other(model, "get_window_topk_idxs", lambda f: lambda win, *a: torch.where(f(win, *a) == f(win, *a).amax(-1, keepdim=True) - win + 1, -1, f(win, *a))),
        "blocks-one-word-late": other(model, "get_compress_topk_idxs", lambda f: lambda r, b, n, at, off: torch.cat([torch.full_like(f(r, b, n, at, off)[:, :1], -1), f(r, b, n, at, off)[:, :-1]], 1)),
        "input-a-little-larger": other(model, "act_quant", lambda f: lambda x, *a: f(x, *a) if a[-1] is True else f(x * (1 + 2**-5), *a)),
    }


def published(authors: Path) -> None:
    """Ends the program unless each of the authors' files is the published one: asked before any of them runs."""
    for name, digest in PUBLISHED.items():
        if hashlib.sha256((authors / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} is not the published file")


def network(folder: Path, authors: Path, wide: bool, topk: int, fault: str | None) -> tuple[object, object]:
    """The code's own class with the weights that its own convert.py made of the checkpoint."""
    published(authors)
    import torch
    from safetensors.torch import load_file

    import tile_words
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    weights = load_file(folder / "converted/model0-mp1.safetensors")
    tile_words.install(wide)
    sys.path.insert(0, str(authors))
    sys.dont_write_bytecode = True
    model = importlib.import_module("model")
    torch.set_default_dtype(torch.bfloat16)
    if fault:
        faults(model)[fault]()
    c = json.loads((folder / "config.json").read_text())
    net = model.Transformer(model.ModelArgs(**settings(c | {"index_topk": topk}, authors)))
    packed = {k: weights.pop(k) for k in list(weights) if weights[k].dtype == torch.float4_e2m1fn_x2}
    for k, x in packed.items():  # two numbers in a byte: torch only stores this type, so its bytes are copied
        net.get_parameter(k).data.view(torch.uint8).copy_(x.view(torch.uint8))
    left = net.load_state_dict(weights, strict=False)
    # The drafter's table of words and head are the model's own, under a second name.
    missing = {k for k in left.missing_keys if not (k.startswith("mtp.") and k.endswith((".embed.weight", ".head.weight")))}
    if left.unexpected_keys or missing != set(packed):
        raise SystemExit(f"the checkpoint does not fit the class: {left}")
    return model, net


def answers(folder: Path, authors: Path, wide: bool, topk: int, words: int, first: int | None, fault: str | None, after: int = WORDS, keep: bool = False) -> dict:
    """One prompt, with the values of its operators for `keep`. With `first`: its first words whole, the others one at a time, and how far each row of logits then lies from the row of the whole prompt."""
    import torch
    model, net = network(folder, authors, wide, topk, fault)
    recorder = Recorder(model, net)
    start = {k: b.clone() for k, b in net.named_buffers()}
    every = []  # all rows of logits, from the code's own head
    net.head.register_forward_pre_hook(lambda m, a: every.append(type(m).forward(m, a[0], full_logits=True)[0]))

    def forward(tokens: list[int], at: int) -> object:
        return net(torch.tensor([tokens]), at)[1][0]

    prompt = checkpoint.prompt(words, net.embed.vocab_size)
    out = {"run": "wide" if wide else "plain", "index_topk": topk, "prompt": words}
    values, acted = {}, None
    if keep:
        values, acted = recorder.over(words, words < 100, lambda: forward(prompt, 0))
    else:
        forward(prompt, 0)
    whole = every.pop()
    if first is not None:
        for k, b in net.named_buffers():  # a new chat: the code clears nothing, and a prompt under 4 words would read the last one's partial sums
            b.copy_(start[k])
        every.clear()
        for at in [0, *range(first, words)]:
            forward(prompt[:first] if at == 0 else prompt[at:at + 1], at)
        far = (torch.cat(every) - whole).abs().amax(-1)
        return out | {"first": first, "farthest": float(far.max()), "other words": int((torch.cat(every).argmax(-1) != whole.argmax(-1)).sum())}
    row, tokens, margins = whole[-1], [], []
    out["first"] = row.tolist()
    for i in range(after):
        best = torch.sort(row, descending=True, stable=True)  # of equal logits the lower word
        tokens.append(int(best.indices[0]))
        margins.append(float(best.values[0] - best.values[1]))
        if margins[-1] == 0:
            out.setdefault("equal", []).append([i, best.indices[best.values == best.values[0]].tolist()])
        if i + 1 < after:
            row = forward(tokens[-1:], words + i)
    out |= {"tokens": tokens, "margins": margins, "last": row.tolist()}
    return out | ({"acted": acted, "values": {k: (list(v.shape), v.double().flatten().numpy()) for k, v in values.items()}} if keep else {})


def job(args: tuple) -> dict:
    return answers(*args)


def convert(folder: Path, authors: Path, experts: int) -> None:
    published(authors)
    out = subprocess.run([sys.executable, "-I", authors / "convert.py", "--hf-ckpt-path", folder, "--save-path", folder / "converted", "--n-experts", str(experts),
                          "--model-parallel", "1", "--expert-dtype", "fp4"], capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(out.stderr)


def picked(name: str, shape: list[int], numbers: object) -> list[float]:
    """The last row of an operator's output, up to KEPT of its numbers."""
    row = numbers.reshape(shape[0], -1)[-1].tolist()
    return row if len(row) <= KEPT else [row[i * len(row) // KEPT] for i in range(KEPT)]


def short(x: object) -> object:
    """12 digits: more than a comparison to FAR needs, and a file that a last bit of a host's library does not change often."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, list):
        return [short(i) for i in x]
    return {k: short(v) for k, v in x.items()} if isinstance(x, dict) else x


def differ(kept: dict, made: dict) -> list[str]:
    """What is not the same, the first operator first."""
    def far(a: list, b: list) -> float:
        return max((abs(x - y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else float("inf")

    out = []
    for run, operators in made["operators"].items():
        for name, numbers in operators.items():
            if (d := far(kept["operators"][run].get(name, []), numbers)) > FAR:
                out.append(f"{run}: operator {name} differs by {d:.1e}")
    key = lambda c: (c["run"], c["index_topk"], c["prompt"])  # noqa: E731
    old = {key(c): c for c in kept["cases"]}
    for c in made["cases"]:
        whole = len(c["tokens"]) == WORDS
        if c["tokens"] != old[key(c)]["tokens"][:len(c["tokens"])]:
            out.append(f"{key(c)}: other words")
        if c["run"] == "wide" and (d := max(far(c[n], old[key(c)][n]) for n in ("first", "last")[:1 + whole])) > FAR:
            out.append(f"{key(c)}: logits differ by {d:.1e}")
    return out


def save(file: Path, values: dict) -> None:
    head, at, data = {}, 0, []
    for k, (shape, x) in values.items():
        head[k] = {"dtype": "F64", "shape": shape, "data_offsets": [at, at + 8 * x.size]}
        at += 8 * x.size
        data.append(x.astype("<f8").tobytes())
    top = json.dumps(head, separators=(",", ":")).encode()
    top += b" " * (-len(top) % 8)
    file.write_bytes(struct.pack("<Q", len(top)) + top + b"".join(data))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=checkpoint.MODELS)
    ap.add_argument("--authors", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--file", type=Path)
    ap.add_argument("--plain", action="store_true", help="also the code with its own bfloat16 and float32")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--short", action="store_true", help="with --check: the operators and the first word of the recorded prompts alone")
    ap.add_argument("--exchange", nargs=2, metavar="TENSOR")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    ap.add_argument("--fault")
    a = ap.parse_args()
    if (a.exchange or a.set or a.fault or a.short) and not a.check:
        ap.error("a wrong model or a part of the cases is for --check alone")
    file = a.file or HERE / f"tiny_deepseek4_{a.model}.json"
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        c, digest, tensors = checkpoint.write(folder, a.model, a.exchange)
        changes = {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}
        if unknown := [k for k in changes if k not in c]:
            raise SystemExit(f"the configuration has no {unknown}")
        (folder / "config.json").write_text(json.dumps(c | changes, indent=1, sort_keys=True) + "\n")
        convert(folder, a.authors, c["n_routed_experts"])
        recorded = RECORDED[a.model]
        cases = recorded if a.short else CASES[a.model]
        runs = (True, False) if a.plain else (True,)
        jobs = [(folder, a.authors, wide, *x, None, a.fault, 1 if a.short else WORDS, x in recorded) for wide in runs for x in cases]
        jobs += [] if a.check else [(folder, a.authors, wide, *s, None) for wide in runs for s in STEPPED[a.model]]
        order = sorted(range(len(jobs)), key=lambda i: -jobs[i][4])  # the longest first
        with ProcessPoolExecutor(a.jobs, mp_context=__import__("multiprocessing").get_context("spawn"), max_tasks_per_child=1) as pool:
            done = dict(zip(order, pool.map(job, [jobs[i] for i in order])))
    results = [done[i] for i in range(len(jobs))]
    operators, plain_cases = {}, []
    for r in results:
        if "farthest" in r:
            print(f"{r['run']} index_topk {r['index_topk']}: {r['prompt']} words, the first {r['first']} whole and then one at a time: {r['other words']} other best words, "
                  f"farthest logit {r['farthest']:.1e}")
            continue
        values, acted = r.pop("values", None), r.pop("acted", None)
        plain_cases.append(short(r))
        name = f"{r['run']}-k{r['index_topk']}-p{r['prompt']}"
        print(f"{name}: least lead {min(r['margins']):.2e}, {len(set(r['tokens']))} different words" + (f", acted {acted}" if acted else ""))
        if values:
            if r["run"] == "wide":
                operators[f"k{r['index_topk']}-p{r['prompt']}"] = {k: short(picked(k, *v)) for k, v in values.items() if ".expert_" not in k}
            if a.out:
                a.out.mkdir(parents=True, exist_ok=True)
                save(a.out / f"{name}.safetensors", values)
    made = {"cases": plain_cases, "operators": operators}
    if a.check:
        kept = json.loads(file.read_text())
        if kept["config"] == c and not a.exchange and kept["weights_sha256"] != digest:
            raise SystemExit("the checkpoint is not the one of the file")
        found = differ(kept, made)
        print(*found[:3], f"{len(found)} differences", sep="\n")
        sys.exit(bool(found))
    import torch
    head = {"model": "deepseek4", "code": {"class": "Transformer of the published files, SHA-256 " + ", ".join(PUBLISHED.values()), "torch": torch.__version__, "runs": {
        "plain": "bfloat16 and float32, on the CPU", "wide": "64-bit numbers for both, on the CPU"}}, "weights_sha256": digest, "tensors_sha256": tensors, "config": c}
    lines = ",\n".join("  " + json.dumps(x) for x in plain_cases)
    parts = ",\n".join(f'  "{k}": {{\n' + ",\n".join(f"   {json.dumps(n)}: {json.dumps(x)}" for n, x in v.items()) + "\n  }" for k, v in operators.items())
    file.write_text(json.dumps(head)[:-1] + ',\n "cases": [\n' + lines + '\n],\n "operators": {\n' + parts + "\n}}\n")
    print(f"{file.name}: {len(plain_cases)} cases, {file.stat().st_size} bytes, sha256 {hashlib.sha256(file.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
