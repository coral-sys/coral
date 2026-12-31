#!/usr/bin/env python3
"""Regenerate the stop-string goldens (`qwen3_6/stop_golden.json`) from vLLM's own detokenizer.

A stop string is matched on the detokenized output text, not on token ids, and vLLM does it in its incremental
detokenizer (`vllm.v1.engine.detokenizer`): after each step it appends the new tokens' text, runs `check_stop_strings`
over the new characters, truncates the text at the match (or after it, with `include_stop_str_in_output`), and while
streaming holds back the last `max(len(stop)) - 1` characters, which might be the start of a stop string. A token
that ends the request at the engine (an end-of-sequence id or one of `stop_token_ids`) adds no text unless
`include_stop_str_in_output` is set. None of this needs the model: this script feeds fixed token ids, one per step,
through vLLM's own `IncrementalDetokenizer` exactly as its output processor does, and records what each step streams.

Run once by hand, on a CPU (no GPU, no weights), in the vLLM environment the parity baselines run in (vLLM 0.34.0
with transformers 5.22.2 and tokenizers 0.23.3; the versions are written into the header):

    CUDA_VISIBLE_DEVICES= <vllm venv>/bin/python gen_stop_goldens.py <qwen3_6 dir>

`<qwen3_6 dir>` holds Qwen3.6's upstream tokenizer files, checked against the sha256 in `qwen3_6/golden.json`.
Qwen3.6's tokenizer is Apache-2.0 and committed beside this script, so the golden test runs in ordinary CI.

Each case in `stop_golden.json` holds the request's `stop` (a string or a list, as the client sent it),
`include_stop_str_in_output`, `stop_token_ids`, the generated ids fed one per step (`ids`), and vLLM's result: the
text each step streams (`deltas`, one per step fed until the request finished), the whole `text`, the `finish_reason`
(`stop` or `length`), the `stop_reason` (the matched string, the stop token id, or null) and the output token ids it
keeps (`kept_ids`). The generator asserts the property each case is named for (a stop spanning tokens really spans
two or more tokens, and so on).
"""
import hashlib
import json
import os
import pathlib
import sys
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import tokenizers  # noqa: E402
import transformers  # noqa: E402
import vllm  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.tokenizers import get_tokenizer  # noqa: E402
from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer, IncrementalDetokenizer  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
# The files are the ones Qwen3.6's chat and encode goldens were made from: their sha256 in that golden's header.
PINNED = json.loads((HERE / "qwen3_6" / "golden.json").read_text())["sha256"]

PROMPT = "Write one line:"
# The generated text: ASCII words, then multi-byte characters (a two-byte é and ï, a three-byte ☕), so a stop string
# and the stream's holdback cross characters that are more than one byte.
OUTPUT = "Hello world! The quick brown fox jumps over the lazy dog. naïve café ☕ end."


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(tok, prompt_ids, ids, stop, include, stop_token_ids):
    """Feed `ids` one per step through vLLM's detokenizer as its output processor does; what each step streams."""
    params = SamplingParams(
        stop=stop, include_stop_str_in_output=include, stop_token_ids=stop_token_ids, skip_special_tokens=True
    )
    req = types.SimpleNamespace(
        request_id="golden", prompt_token_ids=prompt_ids, prompt_embeds=None, sampling_params=params
    )
    d = IncrementalDetokenizer.from_new_request(tok, req)
    assert isinstance(d, FastIncrementalDetokenizer), type(d)
    deltas = []
    finish, reason = "length", None
    for k, t in enumerate(ids):
        # The engine ends a request at a stop token id (vLLM's `check_stop`) before the detokenizer sees it.
        stop_terminated = t in stop_token_ids
        matched = d.update([t], stop_terminated)
        finished = stop_terminated or matched is not None or k + 1 == len(ids)
        if matched is not None:
            finish, reason = "stop", matched
        elif stop_terminated:
            finish, reason = "stop", t
        deltas.append(d.get_next_output_text(finished, delta=True))
        if finished:
            break
    return {
        "deltas": deltas,
        "text": d.output_text,
        "finish_reason": finish,
        "stop_reason": reason,
        "kept_ids": list(d.output_token_ids),
    }


def main():
    (src,) = sys.argv[1:]
    src = pathlib.Path(src)
    files = {name: sha256(src / name) for name in PINNED}
    for name, want in PINNED.items():
        if files[name] != want:
            sys.exit(f"{src / name}: sha256 {files[name]} is not the pinned {want}")
    tok = get_tokenizer(str(src))
    prompt_ids = tok.encode(PROMPT, add_special_tokens=False)
    ids = tok.encode(OUTPUT, add_special_tokens=False)
    texts = [tok.decode([t]) for t in ids]
    assert tok.decode(ids) == OUTPUT

    def tokens_holding(s):
        """How many of the generated tokens the first occurrence of `s` in the output overlaps."""
        at = OUTPUT.index(s)
        n, pos = 0, 0
        for t in texts:
            if pos < at + len(s) and at < pos + len(t):
                n += 1
            pos += len(t)
        return n

    dog = ids[[k for k, t in enumerate(texts) if t == " dog"][0]]
    cases = []

    def case(name, stop, stop_token_ids=(), check=None):
        if check is not None:
            assert check(), name
        for include in (False, True):
            r = run(tok, prompt_ids, ids, stop, include, list(stop_token_ids))
            cases.append(
                {
                    "name": name,
                    "stop": stop,
                    "include_stop_str_in_output": include,
                    "stop_token_ids": list(stop_token_ids),
                    "ids": ids,
                    **r,
                }
            )

    case("no_stop", [])
    case("never_matches", ["zzz"])
    case("one_token", [" quick"], check=lambda: " quick" in texts)
    case("spans_tokens", ["brown fox"], check=lambda: tokens_holding("brown fox") >= 2)
    case("inside_a_token", ["ump"], check=lambda: tokens_holding("ump") == 1 and "ump" not in texts)
    case("at_the_first_token", ["Hello"], check=lambda: OUTPUT.startswith("Hello") and texts[0].startswith("Hello"))
    case("earliest_of_several", ["lazy", "quick"], check=lambda: OUTPUT.index("quick") < OUTPUT.index("lazy"))
    case("a_string_not_a_list", "fox")
    case("multibyte_characters", ["é ☕"], check=lambda: len("é ☕".encode()) > len("é ☕"))
    case("at_the_last_token", [" end."], check=lambda: OUTPUT.endswith(" end."))
    case("stop_token_id", [], stop_token_ids=[dog])
    case("stop_token_id_before_a_stop_string", ["lazy dog. na"], stop_token_ids=[dog])

    out = {
        "generator": "gen_stop_goldens.py",
        "vllm": vllm.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "files": files,
        "prompt": PROMPT,
        "prompt_ids": prompt_ids,
        "output": OUTPUT,
        "cases": cases,
    }
    path = HERE / "qwen3_6" / "stop_golden.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {path}: {len(cases)} cases")


if __name__ == "__main__":
    main()
