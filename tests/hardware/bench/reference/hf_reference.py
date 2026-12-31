#!/usr/bin/env python3
"""Hugging Face reference run for the output oracle (Llama 3.1 8B, Gemma 3 27B, Qwen3.6, DeepSeek-V2-Lite).

Greedy-decodes each prompt (raw text, the tokenizer's default special tokens) with the transformers model and writes
two files:
- OUT (JSON, gzip-compressed deterministically when OUT ends in .json.gz, as every reference over 1 MB is):
  the greedy reference ("cases": per prompt its token ids, the generated "tokens", and per token
  the float32 top-1 minus top-2 "margins", the second candidate "seconds", the "top" highest float32 logits as
  [id, value] pairs, and "bf16_picks", the argmax of the logits cast to bf16, first index on a tie);
- OUT without its .json / .json.gz extension + ".ids": "prompt ids|reference ids" per prompt.

Usage: hf_reference.py --model-dir DIR --out FILE [--device cuda:0|cpu] [--device-map auto]
       [--dtype float32|bfloat16|auto] [--dequantize] [--head-dtype model|float32] [--hash-weights]
       [--max-new-tokens N] [--top K] [--prompt TEXT]... [--prompts-file FILE] [--long-prompt TOKENS[:SEED]]...
       [--ids-file FILE] [--threads N] [--record KEY=VALUE]...
       [--attn eager|sdpa|flash_attention_2] [--prefill-chunk N]
--prompts-file reads one prompt per line, with "\\n" standing for a newline (prompts.txt: the 21 parity prompts).
--ids-file FILE adds one case per JSON line, its "context" token ids run as the prompt exactly (no tokenizer, no
special tokens added): with --max-new-tokens 1 it is the teacher-forced reference of contexts some other run produced.
--long-prompt adds a seeded long prompt of exactly TOKENS ids (long_prompts.py: a logbook with 32 vault notes spread
through it, then a request for every code in order); SEED defaults to TOKENS. On a model with a sliding window the
prompt must be longer than 4 windows, so its first notes are read only through the global layers.
--attn picks transformers' attention (default eager, which holds a full score matrix: long prompts need sdpa or
flash_attention_2). --prefill-chunk N runs the prompt through the model N tokens at a time into the cache, then decodes
greedily one token at a time, computing logits only for the last position (a 120K prompt in one pass would hold a
120K by 128K-vocabulary logits matrix); 0 (default) uses model.generate.
--dtype auto keeps a quantized checkpoint's own format (block-FP8 weights run through transformers' FineGrainedFP8
linear layers) and the config's dtype elsewhere; --dequantize loads such a checkpoint dequantized to bf16 instead.
--head-dtype float32 runs the output head (lm_head) in float32 on the upcast hidden state, so "margins", "top" and
"bf16_picks" come from float32 logits when the model body is bf16. --device-map auto splits the model over every
visible GPU (accelerate's placement) instead of moving it to --device. --hash-weights records each *.safetensors
file's sha256, and files_sha256: the sha256 of each model config and tokenizer file a server reads (refio's
CHECKPOINT_FILES, those present). The JSON keeps the command line ("argv",
file paths by base name) and each --record KEY=VALUE ("record": facts the script cannot read, such as the container
image tag). On a GPU, the caller sets CUDA_VISIBLE_DEVICES (one device unless --device-map is given).
"""
import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import sys
import time

import torch
import transformers

from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_prompts  # noqa: E402
import refio  # noqa: E402

DEFAULT_PROMPTS = ["The capital of France is"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def checkpoint_meta(model_dir, hash_weights):
    """The checkpoint's identity: its REVISION line (if any), its quantization config, and its weight files."""
    meta = {"model": os.path.basename(os.path.normpath(model_dir))}
    rev = os.path.join(model_dir, "REVISION")
    if os.path.exists(rev):  # "<hub repo> <commit>", written by the fetch tool
        meta["revision"] = open(rev).read().strip()
        meta["model"] = meta["revision"].split()[0]
    with open(os.path.join(model_dir, "config.json")) as f:
        q = json.load(f).get("quantization_config")
    meta["quantization"] = {k: v for k, v in q.items() if k != "modules_to_not_convert"} if q else None
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        meta["weights_index_sha256"] = sha256(index)
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if hash_weights:
        with concurrent.futures.ThreadPoolExecutor(16) as ex:
            meta["weights_sha256"] = dict(zip([os.path.basename(s) for s in shards], ex.map(sha256, shards)))
        meta["files_sha256"] = {n: sha256(os.path.join(model_dir, n)) for n in refio.CHECKPOINT_FILES
                                if os.path.isfile(os.path.join(model_dir, n))}
    else:
        meta["weights"] = [os.path.basename(s) for s in shards]
    return meta


def dtype_label(args, quantization):
    """The weights' precision as run: the --dtype for a plain checkpoint, else the quantized or dequantized path."""
    if not quantization:
        return args.dtype
    if args.dequantize:
        return ("bf16" if args.dtype in ("auto", "bfloat16") else args.dtype) + "-dequantized"
    return f"{quantization.get('quant_method')}-block (transformers FineGrainedFP8)"


def greedy_chunked(model, ids, n, chunk):
    """Greedy decode of `n` tokens after `ids` (1 x L): the prompt in chunks of `chunk` into the model's cache, then
    one token per step. Returns the tokens and each step's logits row (1 x vocab), as model.generate's output_logits."""
    cache, logits = None, None
    with torch.no_grad():
        for s in range(0, ids.shape[1], chunk):
            out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = out.past_key_values, out.logits[:, -1, :]
        gen, rows = [], []
        for _ in range(n):
            rows.append(logits)
            t = int(logits[0].argmax().item())
            gen.append(t)
            nxt = torch.tensor([[t]], device=ids.device)
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache, logits = out.past_key_values, out.logits[:, -1, :]
    return gen, rows


def sliding_window(model_dir):
    """The checkpoint's sliding window (its text config's), or None."""
    with open(os.path.join(model_dir, "config.json")) as f:
        c = json.load(f)
    return c.get("text_config", c).get("sliding_window")


def route_argv(argv):
    """The command line as the reference keeps it: the paths of --model-dir, --out, --prompts-file and --ids-file by
    their base names (no host path)."""
    out, it = [], iter(argv)
    for a in it:
        out.append(a)
        if a in ("--model-dir", "--out", "--prompts-file", "--ids-file"):
            v = next(it, "")
            out.append(os.path.basename(os.path.normpath(v)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--device-map", help="e.g. auto: split the model over the visible GPUs instead of --device")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "auto"])
    ap.add_argument("--dequantize", action="store_true", help="load a quantized checkpoint dequantized")
    ap.add_argument("--head-dtype", default="model", choices=["model", "float32"])
    ap.add_argument("--hash-weights", action="store_true", help="record each weight file's sha256")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--prompt", action="append")
    ap.add_argument("--prompts-file")
    ap.add_argument("--long-prompt", action="append", default=[], help="TOKENS[:SEED]: a seeded long prompt")
    ap.add_argument("--ids-file", help="JSON lines whose \"context\" token ids are prompts run as given (no tokenizer)")
    ap.add_argument("--attn", default="eager", choices=["eager", "sdpa", "flash_attention_2"])
    ap.add_argument("--prefill-chunk", type=int, default=0, help="prefill N tokens at a time (0: model.generate)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: torch's default)")
    ap.add_argument("--top", type=int, default=8, help="highest float32 logits kept per token (the judge's \"top\")")
    ap.add_argument("--record", action="append", default=[], metavar="KEY=VALUE",
                    help="a fact of the route this script cannot read itself (the container image tag), kept in the JSON")
    args = ap.parse_args()
    bad = [r for r in args.record if "=" not in r or not r.split("=", 1)[0]]
    if bad:
        ap.error(f"--record wants KEY=VALUE (got {bad[0]!r})")
    if args.threads:
        torch.set_num_threads(args.threads)
    prompts = list(args.prompt or [])
    if args.prompts_file:
        with open(args.prompts_file) as f:
            prompts += [l.rstrip("\n").replace("\\n", "\n") for l in f if l.strip()]
    longs = [long_prompts.parse_case(s) for s in args.long_prompt]
    contexts = []
    if args.ids_file:
        with open(args.ids_file) as f:
            contexts = [json.loads(l)["context"] for l in f if l.strip()]
    prompts = prompts or ([] if longs or contexts else DEFAULT_PROMPTS)
    window = sliding_window(args.model_dir)
    for n, _ in longs:
        if window and n <= 4 * window:
            ap.error(f"--long-prompt {n}: not past 4 sliding windows ({window} tokens each)")
    dtype = args.dtype if args.dtype == "auto" else getattr(torch, args.dtype)
    meta = checkpoint_meta(args.model_dir, args.hash_weights)

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    t0 = time.time()
    # Of a checkpoint with text and vision only the text model is loaded.
    kw = {"dtype": dtype, "attn_implementation": args.attn}
    if args.dequantize:
        from transformers import FineGrainedFP8Config

        kw["quantization_config"] = FineGrainedFP8Config(dequantize=True)
    if args.device_map:
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, device_map=args.device_map, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, **kw).to(args.device)
    model.eval()
    if args.head_dtype == "float32":
        head = model.get_output_embeddings()
        head.float()
        head.register_forward_pre_hook(lambda _m, a: (a[0].float(),) + tuple(a[1:]))
    in_device = model.get_input_embeddings().weight.device
    # Generate exactly N tokens with no end-of-turn stop and no end-of-sequence mask (min_new_tokens would set the
    # end ids' logits to -inf, so the reference could not pick end_of_turn where the model does).
    model.generation_config.eos_token_id = None
    load_s = time.time() - t0

    inputs = [(text, tok(text).input_ids, None) for text in prompts]
    specials = tok("").input_ids
    for n, seed in longs:
        pids, offsets = long_prompts.build(lambda t: tok(t, add_special_tokens=False).input_ids, specials, n, seed)
        inputs.append((None, pids, {"tokens": n, "seed": seed, "needle_offsets": offsets}))
    for j, ids in enumerate(contexts):
        inputs.append((None, ids, {"ids_file": os.path.basename(args.ids_file), "line": j + 1}))
    runs = []
    for text, pids, long_meta in inputs:
        ids = torch.tensor([pids], device=in_device)
        if args.prefill_chunk:
            gen, logit_rows = greedy_chunked(model, ids, args.max_new_tokens, args.prefill_chunk)
        else:
            with torch.no_grad():
                out = model.generate(
                    ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            gen, logit_rows = out.sequences[0, ids.shape[1]:].tolist(), out.logits
        margins, seconds, tops, bf16_picks = [], [], [], []
        for step in logit_rows:
            row = step[0].float()
            vals, idx = torch.topk(row, args.top)
            margins.append(vals[0].item() - vals[1].item())
            seconds.append(idx[1].item())
            tops.append([[i, v] for i, v in zip(idx.tolist(), vals.tolist())])
            # The argmax of the logits cast to bf16, first index on a tie (the served head's own tie-break).
            r16 = row.to(torch.bfloat16)
            bf16_picks.append(int((r16 == r16.max()).nonzero()[0].item()))
        runs.append({
            "prompt": ids[0].tolist(),
            "tokens": gen,
            "margins": margins,
            "seconds": seconds,
            "top": tops,
            "bf16_picks": bf16_picks,
            "generated_text": tok.decode(gen),
        })
        # A short case keeps its text; a long one its recipe (long_prompts.build: tokens, seed, note offsets); an
        # --ids-file case the file and line its ids came from.
        if long_meta is None:
            runs[-1]["text"] = text
        elif "ids_file" in long_meta:
            runs[-1]["ids_from"] = long_meta
        else:
            runs[-1]["long_prompt"] = long_meta
        print(json.dumps({k: runs[-1][k] for k in ("prompt", "tokens", "margins")}), flush=True)

    # The greedy reference: "cases" with prompt, tokens, margins, seconds, top and bf16_picks, and what was run. A
    # committed file may lack some of these fields; regenerating it adds them.
    refio.write_json(args.out, {
            "dtype": dtype_label(args, meta["quantization"]),
            "torch": torch.__version__,
            "load_s": load_s,
            **meta,
            "transformers": transformers.__version__,
            "dequantize": args.dequantize,
            "head_dtype": args.head_dtype,
            "device": args.device_map and f"device_map={args.device_map}" or args.device,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("TRANSFORMERS_")},
            "experts_implementation": getattr(model.config.get_text_config(), "_experts_implementation", None),
            "max_new_tokens": args.max_new_tokens,
            "attn": args.attn,
            "prefill_chunk": args.prefill_chunk,
            # The command line as run (every flag, paths by their base names) and the facts --record names.
            "argv": route_argv(sys.argv[1:]),
            "record": dict(r.split("=", 1) for r in args.record),
            "cases": runs,
        })
    # The `.ids` file: one line per prompt, "prompt ids|reference ids".
    with open(refio.ids_path(args.out), "w") as f:
        for r in runs:
            f.write(",".join(map(str, r["prompt"])) + "|" + ",".join(map(str, r["tokens"])) + "\n")


if __name__ == "__main__":
    main()
