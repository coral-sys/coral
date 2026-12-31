#!/usr/bin/env python3
"""vLLM baseline for an output-oracle reference: greedy tokens and decode speed on the same GPU.

1. Greedy-decodes every prompt of the reference's id file (`hf_reference.py` writes it: `prompt ids|generated ids`
   per line) for as many tokens as the reference has, one prompt at a time, and counts positions that match.
2. Decode speed at batch size c (each of `--batch` values): c copies of prompt 0 (distinct requests, no prefix
   caching), n tokens each with ignore_eos. Decode tok/s per stream = (n - 1) / (t(n) - t(1)), where t(k) is the
   best of 3 wall times of a k-token generate call; aggregate = c times that.

Usage: vllm_bench.py --model-dir DIR --ref FILE.ids --out FILE.json [--batch 1,2,4,8] [--steps 32,256]
       [--trust-remote-code] [--text-only]
--trust-remote-code: the checkpoint's own modelling code (DeepSeek-V2-Lite). --text-only: a multimodal checkpoint
serves text alone (Gemma 3).
Run with exactly one visible GPU (CUDA_VISIBLE_DEVICES set by the caller).
"""
import argparse
import json
import time

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", default="1")
    ap.add_argument("--steps", default="32,256")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--text-only", action="store_true")
    args = ap.parse_args()

    refs = []
    for line in open(args.ref):
        if line.strip():
            p, g = line.strip().split("|")
            refs.append(([int(t) for t in p.split(",")], [int(t) for t in g.split(",")]))

    extra = {"limit_mm_per_prompt": {"image": 0}} if args.text_only else {}
    llm = LLM(model=args.model_dir, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85,
              trust_remote_code=args.trust_remote_code, enable_prefix_caching=False, **extra)

    # 1. Token parity with the reference, batch 1.
    parity = []
    total = match = 0
    for i, (p, want) in enumerate(refs):
        sp = SamplingParams(temperature=0.0, max_tokens=len(want), ignore_eos=True)
        out = llm.generate([{"prompt_token_ids": p}], sp, use_tqdm=False)[0].outputs[0]
        got = list(out.token_ids)
        same = sum(a == b for a, b in zip(got, want))
        first = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), None)
        total += len(want)
        match += same
        parity.append({"prompt": i, "match": same, "of": len(want), "first_diff": first, "got": got})
        print(f"parity prompt {i}: {same}/{len(want)} first_diff {first}", flush=True)
    print(f"PARITY {match}/{total}", flush=True)

    # 2. Decode speed.
    speed = []
    p0 = refs[0][0]
    steps = [int(s) for s in args.steps.split(",")]
    for c in [int(b) for b in args.batch.split(",")]:
        reqs = [{"prompt_token_ids": p0} for _ in range(c)]

        def best(n):
            sp = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
            llm.generate(reqs, sp, use_tqdm=False)
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                llm.generate(reqs, sp, use_tqdm=False)
                ts.append(time.perf_counter() - t0)
            return min(ts)

        t1 = best(1)
        for n in steps:
            tn = best(n)
            per = (n - 1) / (tn - t1)
            speed.append({"batch": c, "tokens": n, "t1_s": t1, "tn_s": tn, "per_stream_tok_s": per,
                          "aggregate_tok_s": c * per})
            print(f"SPEED batch {c} tokens {n}: {per:.1f} tok/s per stream, {c * per:.1f} tok/s aggregate", flush=True)

    import vllm
    json.dump({"vllm": vllm.__version__, "parity": {"match": match, "total": total, "prompts": parity},
               "speed": speed}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
