"""Llama 3.1's chat form for words.py and words2.py, by the checkpoint's own chat template (LLAMA names the folder of Meta-Llama-3.1-8B-Instruct, whose tokenizer_config.json holds it). That template knows text alone. A call
of a tool is written as Meta's own form for this model has it, {"name": .., "parameters": {..}} as the answer's text, behind what the answer says beside it; a tool's result comes under the role ipython."""
import json, os

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

BOS, END = "<|begin_of_text|>", "<|eot_id|>"
MARK = "<|start_header_id|>assistant<|end_header_id|>\n\n"
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
with open(os.environ["LLAMA"] + "/tokenizer_config.json") as f:
    its = env.from_string(json.load(f)["chat_template"])


def plain(m):
    """A message as a role and a text: its calls in Meta's form, one a line."""
    text = m.get("content") or ""
    text = text if isinstance(text, str) else "\n".join(p.get("text", "") for p in text)
    calls = []
    for c in m.get("tool_calls") or []:
        c = c.get("function") or c
        a = c.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                a = {"arguments": a}
        calls.append(json.dumps({"name": c["name"], "parameters": a if isinstance(a, dict) else {}}, ensure_ascii=False))
    text = "\n\n".join(x for x in (text.strip(), "\n".join(calls)) if x)
    for mark in ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>", "<|python_tag|>", "<|end_of_text|>"):
        assert mark not in text, "a text that holds one of the form's own marks"
    return {"role": "ipython" if m["role"] == "tool" else m["role"], "content": text}


def head(messages, name):
    """The session's name, so that no two begin alike, and what the agent was told at first."""
    told = plain(messages[0])["content"] if messages[0]["role"] == "system" else ""
    return f"{BOS}<|start_header_id|>system<|end_header_id|>\n\n" + f"Session {name}.\n\n{told}".strip() + END


def render(messages):
    assert messages[-1]["role"] == "assistant", "a run ends with an answer"
    text = its.render(messages=[plain(m) for m in messages], bos_token=BOS)
    assert text.startswith(BOS) and text.endswith(MARK), "the template begins a text and asks for an answer"
    text = text[len(BOS):-len(MARK)]
    assert text.startswith("<|start_header_id|>user<|end_header_id|>\n\n") and text.endswith(END), "a run is a question first and an answer last"
    assert text.count(MARK) == sum(m["role"] == "assistant" for m in messages), "each answer begins with the mark"
    return text
