"""DeepSeek-V2-Lite-Chat's form for words.py and words2.py, by the checkpoint's own chat template (DSV2 names the folder of DeepSeek-V2-Lite-Chat, whose tokenizer_config.json holds it): "User: .." and two line breaks, "Assistant: .."
and the end mark. That template knows a user, an assistant and a system text, and drops any other role without a word. The model was not trained to call tools: a call is written as text in the answer, one JSON line each, and a tool's
result comes back as the user's next message. Where a user's message follows a user's message, both stand, as the template has them."""
import json, os

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

BOS, END = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
MARK = "\n\nAssistant:"  # the text behind which the model writes; its first token is a line break of the question's end
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
with open(os.environ["DSV2"] + "/tokenizer_config.json") as f:
    its = env.from_string(json.load(f)["chat_template"])


def plain(m):
    """A message as a role that the template knows and a text."""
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
        calls.append(json.dumps({"name": c["name"], "arguments": a if isinstance(a, dict) else {}}, ensure_ascii=False))
    text = "\n\n".join(x for x in (text.strip(), "\n".join(calls)) if x)
    for mark in (BOS, END, MARK):
        assert mark not in text, "a text that holds one of the form's own marks"
    assert m["role"] in ("system", "user", "assistant", "tool"), f"a role that the form does not know: {m['role']}"
    return {"role": "user" if m["role"] == "tool" else m["role"], "content": text}


def head(messages, name):
    """The session's name, so that no two begin alike, and what the agent was told at first: the template's system text."""
    told = plain(messages[0])["content"] if messages[0]["role"] == "system" else ""
    return its.render(messages=[{"role": "system", "content": f"Session {name}.\n\n{told}".strip()}], bos_token=BOS, eos_token=END)


def render(messages):
    assert messages[-1]["role"] == "assistant", "a run ends with an answer"
    text = its.render(messages=[plain(m) for m in messages], bos_token=BOS, eos_token=END)
    assert text.startswith(BOS + "User: ") and text.endswith(END), "a run is a question first and an answer last"
    text = text[len(BOS):]
    # An answer behind an answer has no question's end in front of it, so no mark: such a run is not taken.
    assert text.count(MARK) == sum(m["role"] == "assistant" for m in messages), "each answer stands behind the mark"
    return text
