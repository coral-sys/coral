"""Turn a natural-text prompt set into a benchmark trace (JSON Lines of `id`, `prompt`, `max_tokens`).

Speculative decoding accepts more drafts on natural text than on the synthetic word lists of scenario 10, and vLLM's
own speculative-decoding numbers are measured on chat data, so the headline runs use one of these:

- a ShareGPT-style JSON file (a list of `{"conversations": [{"from": "human", "value": ...}, ...]}`, as vLLM's
  `benchmark_serving --dataset-name sharegpt` reads), or
- a JSON Lines file of `{"messages": [{"role": "user", "content": ...}, ...]}` rows (chat fine-tuning sets).

Each row's first user turn becomes one prompt, sent as plain text (no chat template, so every server receives the
same bytes). Rows whose first user turn is empty or longer than --max-chars are skipped, in order.

    python3 natural_trace.py IN OUT [--limit 128] [--max-tokens 256] [--max-chars 4000]
    TRACE=OUT draft_model/run_vllm.sh 4 out/s10-natural
"""
import argparse
import json


def first_user_turn(row):
    for turn in row.get("conversations") or []:
        if turn.get("from") in ("human", "user"):
            return turn.get("value") or ""
    for turn in row.get("messages") or []:
        if turn.get("role") == "user":
            return turn.get("content") or ""
    return ""


def rows_of(path):
    with open(path) as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            yield from json.load(f)
        else:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-chars", type=int, default=4000)
    a = ap.parse_args()
    n = 0
    with open(a.out, "w") as out:
        for row in rows_of(a.inp):
            if n >= a.limit:
                break
            text = first_user_turn(row).strip()
            if not text or len(text) > a.max_chars:
                continue
            out.write(json.dumps({"id": "n%04d" % n, "prompt": text, "max_tokens": a.max_tokens}) + "\n")
            n += 1
    print("%d prompts -> %s" % (n, a.out))


if __name__ == "__main__":
    main()
