"""Gemma 3's chat form for words.py (KM1-K2's maker), letter for letter what the model's own chat_template.jinja writes (test_form.py holds it against that file).
Gemma knows two roles, user and model, that take turns, no system role and no tool role: its template puts what the system says in front of the first question. So here: head() opens the first user turn with it, a run's text begins inside a user turn and ends by opening the next one, and runs can stand behind each other. A tool's answer is a user turn; a call is written in the model's turn as the JSON that Google's own guide for Gemma 3 asks for, {"name": .., "parameters": ..}. Turns of one role in a row are joined, for the template refuses them."""
import json
USER, MARK, END = "<start_of_turn>user\n", "<start_of_turn>model\n", "<end_of_turn>\n"

def said(m):
    c = m.get("content") or ""
    c = c if isinstance(c, str) else "\n".join(x.get("text") or "" for x in c)
    calls = []
    for t in m.get("tool_calls") or []:
        f = t["function"]; a = f["arguments"]
        calls.append(json.dumps(dict(name=f["name"], parameters=json.loads(a) if isinstance(a, str) else a), ensure_ascii=False))
    return "\n".join(x for x in (c.strip(), *calls) if x)

def turns(messages):
    """[(user or model, text)], taking turns, a question first and an answer last."""
    out = []
    for m in messages:
        r, s = "model" if m["role"] == "assistant" else "user", said(m)
        for x in (USER.split("\n")[0], END.strip(), "<bos>", "<eos>", "<start_of_image>", "<end_of_image>", "<image_soft_token>"): s = s.replace(x, "")   # words of the text itself never close a turn
        s = s.strip()
        if not s: continue
        if out and out[-1][0] == r: out[-1] = (r, out[-1][1] + "\n\n" + s)
        else: out.append((r, s))
    while out and out[0][0] == "model": out.pop(0)
    while out and out[-1][0] == "user": out.pop()
    return out   # nothing left: a run without a question and an answer, which words.py passes over

def head(messages, name):
    """The session's name, so that no two begin alike, and what the agent was told at first, with its tools: inside the first user turn, as the template has it."""
    m = messages[0] if messages[0]["role"] == "system" else {}
    tools = json.dumps(m["tools"], ensure_ascii=False) if m.get("tools") else ""
    return "<bos>" + USER + "\n\n".join(x for x in (f"Session {name}.", said(m), tools) if x) + "\n\n"

def render(messages):
    """From inside a user turn to inside the next one."""
    return "".join(s + END + (MARK if r == "user" else USER) for r, s in turns(messages))
