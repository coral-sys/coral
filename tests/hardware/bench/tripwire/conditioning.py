"""How well-conditioned a prompt set is for the output tripwire: Hugging Face bf16 against fp32 on the same model.

The tripwire passes a server's token when it is within X nats of vLLM's top-1 (X at most 1.25). That cap only means
something where the model is sure of its next token. This measures how far precision alone moves the answer: the fp32 model writes
each request's greedy continuation, the bf16 model reads the same tokens (prompt plus fp32 continuation, one forward
pass), and at every position we take the gap below bf16's top-1 of the token fp32 chose. Reported per request: the gap
at its first position where bf16's top-1 differs from fp32's token (where the tripwire would look) and the largest gap
over all positions; then the largest and the 95th percentile of each over the set.

A text trace is tokenized with the model's tokenizer and its special tokens (BOS); a token-id trace is used as is.
Needs torch and transformers (no server). One model is loaded at a time (fp32, then bf16), so the peak is the fp32
copy: --fp32-device and --bf16-device each name one device (cuda:0) or GPU indices (0,1) to split the model over, and
may be the same (fp32 Gemma 3 27B is about 108 GB, Qwen3.6-35B-A3B about 140 GB: two 80 GB GPUs).

  python3 conditioning.py --model DIR --trace prompts/real64.jsonl [--limit N] [--max-tokens 128] --out spread.json
"""
import argparse
import json
import math


def load_prompts(path, limit):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def summarize(per):
    """The largest and 95th-percentile first-divergence gap and largest gap over the requests (nats)."""
    def p95(xs):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)] if xs else None
    first = [r["first_gap"] for r in per if r["first_gap"] is not None]
    worst = [r["max_gap"] for r in per]
    return {"requests": len(per), "diverged": len(first),
            "first_gap_max": max(first) if first else 0.0, "first_gap_p95": p95(first) or 0.0,
            "max_gap_max": max(worst) if worst else 0.0, "max_gap_p95": p95(worst) or 0.0}


def gaps(logp_bf16, chosen):
    """Per position: (gap below bf16's top-1 of the chosen token, whether bf16's top-1 differs)."""
    out = []
    for lp, t in zip(logp_bf16, chosen):
        top = max(range(len(lp)), key=lp.__getitem__)
        out.append((lp[top] - lp[t], top != t))
    return out


def greedy(model, ids, n, device):
    """n greedy tokens after `ids`, end-of-sequence included like any other token (as vLLM's ignore_eos run writes
    them): `generate` would stop there, or with min_new_tokens mask it, which would make the fp32 run pick a token
    the bf16 model rightly puts far below its top-1."""
    import torch
    out, past = [], None
    x = torch.tensor([ids], device=device)
    for _ in range(n):
        o = model(x, past_key_values=past, use_cache=True)
        past = o.past_key_values
        t = int(o.logits[0, -1].argmax())
        out.append(t)
        x = torch.tensor([[t]], device=device)
    return out


def load(path, dtype, where):
    """The model at `path` in `dtype` on `where` (one device, or GPU indices "0,1" to split it over), and the device
    its inputs go to."""
    from transformers import AutoModelForCausalLM
    if "," in where:
        gpus = [int(x) for x in where.split(",")]
        import torch
        mem = {g: torch.cuda.get_device_properties(g).total_memory for g in gpus}
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, device_map="auto", max_memory=mem).eval()
        return m, "cuda:%d" % gpus[0]
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(where).eval(), where


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--fp32-device", default="cuda:0", help="a device, or comma-separated GPU indices to split over")
    ap.add_argument("--bf16-device", default="cuda:0", help="a device, or comma-separated GPU indices to split over")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    # One model at a time: fp32 writes every continuation, is freed, then bf16 reads them. So both may use the same
    # devices, and the peak is the fp32 copy alone (fp32 Gemma 3 27B, about 108 GB, fits two 80 GB GPUs).
    reqs = []
    m32, d32 = load(a.model, torch.float32, a.fp32_device)
    for r in load_prompts(a.trace, a.limit):
        p = r["prompt"]
        ids = tok(p, add_special_tokens=True)["input_ids"] if isinstance(p, str) else list(p)
        n = min(a.max_tokens, int(r.get("max_tokens", a.max_tokens)))
        with torch.no_grad():
            reqs.append((r.get("id"), ids, greedy(m32, ids, n, d32)))
    del m32
    torch.cuda.empty_cache()
    m16, d16 = load(a.model, torch.bfloat16, a.bf16_device)
    per = []
    for rid, ids, g in reqs:
        with torch.no_grad():
            full = torch.tensor([ids + g], device=d16)
            logits = m16(full).logits[0, len(ids) - 1:len(ids) - 1 + len(g)].float()
            lp = torch.log_softmax(logits, dim=-1).cpu().tolist()
        gs = gaps(lp, g)
        first = next((gap for gap, differs in gs if differs), None)
        per.append({"id": rid, "prompt_len": len(ids), "bos": ids[0] == tok.bos_token_id,
                    "first_gap": first, "max_gap": max(gap for gap, _ in gs)})
        print("%s: first divergence gap %s, largest gap %.3f" % (
            rid, "-" if first is None else "%.3f" % first, per[-1]["max_gap"]), flush=True)
    doc = {"model": a.model, "trace": a.trace, "max_tokens": a.max_tokens, "torch": torch.__version__,
           "summary": summarize(per), "requests": per}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc["summary"]))


if __name__ == "__main__":
    main()
