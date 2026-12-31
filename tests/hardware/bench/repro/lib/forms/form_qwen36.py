"""Qwen3.6's chat form for words.py, by the model's own chat_template.jinja (QWEN_TEMPLATE names the file). The agent thinks: its turn begins with <think>, as the template's own start of an answer does; a recorded turn has no thought in it, so it is empty there."""
import json, os
from jinja2.sandbox import ImmutableSandboxedEnvironment
its = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
its.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
def no(m): raise ValueError(m)
its.globals["raise_exception"] = no
with open(os.environ["QWEN_TEMPLATE"]) as f:
    t = f.read()
for a in ("{%- generation %}", "{%- endgeneration %}"):
    assert t.count(a) == 1
    t = t.replace(a, "")
t = its.from_string(t)
MARK = "<|im_start|>assistant\n<think>"
USER = "<|im_start|>user\n"

def plain(m):
    m = {k: v for k, v in m.items() if v is not None}
    m.setdefault("content", "")
    if m.get("tool_calls"):
        m["tool_calls"] = [c | dict(function=c["function"] | dict(arguments=json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"])) for c in m["tool_calls"]]
    return m

def head(messages, name):
    """The session's name, so that no two begin alike, and what the agent was told at first, with its tools."""
    m = messages[0] if messages[0]["role"] == "system" else dict(role="system", content="")
    text = t.render(messages=[dict(role="system", content=f"Session {name}.\n\n{m.get('content') or ''}"), dict(role="user", content="x")], tools=m.get("tools") or None)
    return text[: text.rindex(USER)]

def render(messages):
    text = t.render(messages=[plain(m) for m in messages], tools=None, preserve_thinking=True)
    assert text.startswith(USER) and text.endswith("<|im_end|>\n"), "a run is a question first and an answer last"
    return text
