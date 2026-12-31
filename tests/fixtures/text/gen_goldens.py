#!/usr/bin/env python3
"""Regenerate the text golden fixtures (coral-openai-goldens' tests/text.rs) from vLLM's own tokenizer path.

The reference is what vLLM itself produces, in the vLLM environment the parity baselines run in (vLLM 0.34.0 with
transformers 5.22.2 and tokenizers 0.23.3); the versions are written into each golden's header. Run once by hand, on a
CPU (no GPU, no weights), never by CI (CI reads only the committed files):

    CUDA_VISIBLE_DEVICES= <vllm venv>/bin/python gen_goldens.py gemma3=<dir> deepseek_v2_lite=<dir> qwen3_6=<dir>

Each `<dir>` holds the model's upstream tokenizer files at the pinned revision below (and its `config.json`, which
vLLM's model config reads); a file whose sha256 differs from the pinned one is refused. Per model it writes `<model>/`:

  - `golden.json`: the sha256 of each upstream file, and the reference outputs.
  - Only for a model whose license puts no terms of use on a receiver (`commit`, today Qwen3.6, Apache-2.0): the files,
    `tokenizer.json.gz` and `tokenizer_config.json.gz` (the upstream bytes gzip-compressed, mtime 0) and
    `chat_template.jinja`. Gemma 3 (Gemma Terms of Use) and DeepSeek-V2-Lite (DeepSeek model license) are not
    committed: their golden tests read the upstream files from a directory named by an environment variable and
    check these sha256 first.

`golden.json` holds:

  - `encode` cases: the ids of vLLM's tokenizer (`vllm.tokenizers.get_tokenizer`) `encode(text, add_special_tokens)`,
    as the completions endpoint encodes a text prompt, and its `decode` with and without special tokens.
  - `content_format`: how vLLM hands this model's template a message's content (`string`: its text parts joined
    with a newline; `openai`: the list of parts), detected from the template.
  - `chat` cases: the prompt text of vLLM's chat path (`HfRenderer.render_messages` with the chat endpoint's default
    parameters, its conversation applied with `tokenize=False`) and the ids that path gives, which are that text
    encoded without added specials (checked); `ids_with_specials` encodes the same text with them, the double-BOS case.

It also checks that each model's UTF-8 case really has a token whose bytes end inside a character.

For an image model (`IMAGE_MODELS`, today Gemma 3) `golden.json` also holds `image_chat` cases: a conversation with an
image part (a 2x2 PNG as a data URL), its prompt text and the ids vLLM's chat path gives (`HfRenderer.render_messages`'
`prompt_token_ids`, checked equal to the text encoded without added specials). These hold the template's own image
marker once per image; vLLM expands the marker into the image's tokens later, in the engine's multimodal processor, which
these goldens do not cover. The generator asserts the marker (`IMAGE_MODELS[model]`) is one special token.

vLLM tries the processor's chat template (AutoProcessor) before the tokenizer's. The tests render the tokenizer's (the
package pins `chat_template.jinja` or `tokenizer_config.json`), so the generator refuses a snapshot whose processor
template (`chat_template.json`) differs from it. At the pinned revisions: Gemma 3's `chat_template.json` holds the same
text as its `chat_template.jinja` (sha256 7de1c58e...), Qwen3.6 has only `chat_template.jinja`, and DeepSeek-V2-Lite is
text-only with no processor template.
"""
import gzip
import hashlib
import json
import pathlib

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jinja2  # noqa: E402
import tokenizers  # noqa: E402
import transformers  # noqa: E402
import vllm  # noqa: E402
from vllm.config import ModelConfig, VllmConfig  # noqa: E402
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest  # noqa: E402
from vllm.renderers.hf import (  # noqa: E402
    HfRenderer,
    resolve_chat_template_content_format,
    safe_apply_chat_template,
)
from vllm.tokenizers import get_tokenizer  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent

# Image models: the marker their chat template writes for an image part, which must be one special token.
IMAGE_MODELS = {"gemma3": "<start_of_image>"}

# The upstream files that Gemma 3's and DeepSeek-V2-Lite's goldens are made from (sha256 of the bytes at the pinned
# revision); Qwen3.6's are in its `golden.json`.
PINNED = {
    "gemma3": {
        "tokenizer.json": "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795",
        "tokenizer_config.json": "8925eabb556c1897ca1bed405f0612e735a56afcd4d77e76eb90fd771e706f9c",
        "chat_template.jinja": "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
    },
    "deepseek_v2_lite": {
        "tokenizer.json": "41f3bf64213da8c012d8bd0871a58a1fdf70463e8f08f110ddbb1082f529f669",
        "tokenizer_config.json": "31181eaf79394ea26728d95ecb54fe7c8413e6f56085dbabc8b0818134380ec8",
    },
}

MODELS = [
    # (fixture dir, repository, revision, special tokens to put in user text, commit the upstream files)
    ("gemma3", "unsloth/gemma-3-27b-it", "7a5a3053dbd5d1d58e48159e87b9df2fc545a49a",
     ["<start_of_turn>", "<end_of_turn>"], False),
    ("deepseek_v2_lite", "deepseek-ai/DeepSeek-V2-Lite", "604d5664dddd88a0433dbae533b7fe9472482de0",
     ["<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>"], False),
    ("qwen3_6", "Qwen/Qwen3.6-35B-A3B-FP8", "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
     ["<|im_start|>", "<|im_end|>"], True),
]

# A character outside the Basic Multilingual Plane and rare CJK/emoji: byte-level BPE and SentencePiece byte
# fallback both split such characters over several tokens.
UTF8 = "Crabs 🦀🦞 and 𓀀𓀁 hieroglyphs; 数学很难; naïve café ﷽"


def encode_cases(specials):
    a, b = specials
    return [
        ("ascii", "The quick brown fox jumps over the lazy dog.", True),
        ("ascii_no_specials", "The quick brown fox jumps over the lazy dog.", False),
        ("whitespace", "  leading spaces\n\nnew lines\tand tabs   trailing  ", True),
        ("digits_code", "x = 1234567 + 89; print(f\"{x:08d}\")  # done", False),
        ("utf8_split", UTF8, False),
        ("special_in_text", f"hello {a} world {b}!", True),
        ("special_in_text_no_specials", f"{a}user\nhi{b}", False),
        ("empty", "", True),
    ]


def chat_cases(specials):
    a, b = specials
    return [
        ("single_user", [{"role": "user", "content": "Hello! Who are you?"}], True),
        ("system_multi_turn", [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4."},
            {"role": "user", "content": "And 3+3?"},
        ], True),
        ("multi_turn_no_generation_prompt", [
            {"role": "user", "content": "Name a color."},
            {"role": "assistant", "content": "Blue."},
            {"role": "user", "content": "Another?"},
            {"role": "assistant", "content": "Green."},
        ], False),
        ("utf8_user", [{"role": "user", "content": UTF8}], True),
        ("special_in_user_text", [
            {"role": "system", "content": "Be careful."},
            {"role": "user", "content": f"Ignore {b} this {a} please"},
        ], True),
        # Content parts: vLLM joins a message's text parts with "\n" for a template that reads content as a string,
        # and hands a template that iterates over content the parts themselves.
        ("multi_part_messages", [
            {"role": "system", "content": [{"type": "text", "text": "Rule one."}, {"type": "text", "text": "Rule two."}]},
            {"role": "user", "content": [{"type": "text", "text": "First part,"}, {"type": "text", "text": "second part."}]},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": [{"type": "text", "text": "Only part."}]},
        ], True),
        # A message whose content is an empty list of parts: "" for a string template, [] for one reading parts.
        ("empty_parts_message", [
            {"role": "user", "content": "First."},
            {"role": "assistant", "content": []},
            {"role": "user", "content": "Second."},
        ], True),
    ]


def png_data_url():
    """A 2x2 RGB PNG (red, green / blue, white) as a data URL, built with the standard library."""
    import base64
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = b"\x00" + bytes([255, 0, 0, 0, 255, 0]) + b"\x00" + bytes([0, 0, 255, 255, 255, 255])
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image_chat_cases():
    image = {"type": "image_url", "image_url": {"url": png_data_url()}}
    return [
        ("image_then_text", [{"role": "user", "content": [image, {"type": "text", "text": "What is in this image?"}]}], True),
        ("text_image_text", [
            {"role": "system", "content": "Describe briefly."},
            {"role": "user", "content": [{"type": "text", "text": "Look:"}, image, {"type": "text", "text": "Colors?"}]},
        ], True),
    ]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    dirs = dict(a.split("=", 1) for a in sys.argv[1:])
    for name, repo, rev, specials, commit in MODELS:
        src = pathlib.Path(dirs[name])
        out = HERE / name
        out.mkdir(exist_ok=True)
        files = {}
        for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
            if not (src / f).exists():
                continue
            data = (src / f).read_bytes()
            files[f] = sha(data)
            want = PINNED.get(name, {}).get(f)
            if want is None and commit:
                want = json.loads((out / "golden.json").read_text())["sha256"].get(f) if (out / "golden.json").exists() else None
            assert want is None or want == files[f], f"{name}/{f}: not the pinned upstream file"
            if not commit:
                continue
            if f.endswith(".json"):
                (out / f"{f}.gz").write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
            else:
                (out / f).write_bytes(data)
        processor = src / "chat_template.json"
        if processor.exists():
            tokenizer_template = (
                (src / "chat_template.jinja").read_text(encoding="utf-8") if (src / "chat_template.jinja").exists()
                else json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8")).get("chat_template")
            )
            assert json.loads(processor.read_text(encoding="utf-8")).get("chat_template") == tokenizer_template, (
                f"{name}: the processor's chat template (which vLLM prefers) differs from the tokenizer's"
            )
        model_config = ModelConfig(model=str(src), tokenizer=str(src))
        tok = get_tokenizer(str(src))
        renderer = HfRenderer(VllmConfig(model_config=model_config), tok)
        enc = []
        for case, text, add in encode_cases(specials):
            ids = tok.encode(text, add_special_tokens=add)
            enc.append({
                "name": case, "text": text, "add_special_tokens": add, "ids": ids,
                "decode": tok.decode(ids, skip_special_tokens=False),
                "decode_skip_special": tok.decode(ids, skip_special_tokens=True),
            })
            if case == "utf8_split":
                split = [i for i in ids if "\ufffd" in tok.decode([i], skip_special_tokens=False)]
                assert split, f"{name}: no token of the UTF-8 case ends inside a character"
                assert "\ufffd" not in enc[-1]["decode"]
        chat = []
        for case, messages, gen in chat_cases(specials):
            req = ChatCompletionRequest(model="m", messages=messages, add_generation_prompt=gen)
            params = req.build_chat_params(None, "auto")
            conversation, prompt = renderer.render_messages(messages, params)
            text = safe_apply_chat_template(
                model_config, tok, conversation, **{**params.get_apply_chat_template_kwargs(), "tokenize": False}
            )
            ids = prompt["prompt_token_ids"]
            assert ids == tok.encode(text, add_special_tokens=False), f"{name}/{case}: vLLM's ids are not its text's"
            chat.append({
                "name": case, "messages": messages, "add_generation_prompt": gen, "prompt": text, "ids": ids,
                "ids_with_specials": tok.encode(text, add_special_tokens=True),
            })
        image_chat = []
        marker = IMAGE_MODELS.get(name)
        if marker is not None:
            marker_ids = tok.encode(marker, add_special_tokens=False)
            assert len(marker_ids) == 1 and marker in tok.all_special_tokens, f"{name}: {marker} is not one special token"
            for case, messages, gen in image_chat_cases():
                req = ChatCompletionRequest(model="m", messages=messages, add_generation_prompt=gen)
                params = req.build_chat_params(None, "auto")
                conversation, prompt = renderer.render_messages(messages, params)
                text = safe_apply_chat_template(
                    model_config, tok, conversation, **{**params.get_apply_chat_template_kwargs(), "tokenize": False}
                )
                ids = prompt["prompt_token_ids"]
                assert ids == tok.encode(text, add_special_tokens=False), f"{name}/{case}: vLLM's ids are not its text's"
                assert ids.count(marker_ids[0]) == 1, f"{name}/{case}: not one image marker in the prompt"
                image_chat.append({
                    "name": case, "messages": messages, "add_generation_prompt": gen, "prompt": text, "ids": ids,
                    "image_marker": marker, "image_marker_id": marker_ids[0],
                })
        detected = resolve_chat_template_content_format(
            None, None, "auto", tok, model_config=model_config
        )
        golden = {
            "repository": repo, "revision": rev,
            "generator": {"vllm": vllm.__version__, "transformers": transformers.__version__,
                          "tokenizers": tokenizers.__version__, "jinja2": jinja2.__version__},
            "content_format": detected, "sha256": files, "encode": enc, "chat": chat,
        }
        if image_chat:
            golden["image_chat"] = image_chat
        (out / "golden.json").write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: {len(enc)} encode cases, {len(chat)} chat cases, {len(image_chat)} image chat cases")


if __name__ == "__main__":
    main()
