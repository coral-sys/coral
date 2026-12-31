"""DeepSeek-V4's chat form for words.py, by the authors' own encoding_dsv4.py (in the folder of the weights, `encoding/`; V4_ENCODING names the folder), without thinking."""
import importlib.util, os

spec = importlib.util.spec_from_file_location("encoding_dsv4", os.environ["V4_ENCODING"] + "/encoding_dsv4.py")
its = importlib.util.module_from_spec(spec)
spec.loader.exec_module(its)
MARK = its.ASSISTANT_SP_TOKEN + its.thinking_end_token


def head(messages, name):
    """The begin mark, the session's name, so that no two begin alike, and what the agent was told at first, with its tools."""
    m = messages[0] if messages[0]["role"] == "system" else dict(role="system", content="")
    text = its.encode_messages([m | dict(content=f"Session {name}.\n\n{m['content']}"), dict(role="user", content="")], thinking_mode="chat")
    return text[: text.rindex(its.USER_SP_TOKEN)]


def render(messages):
    text = its.encode_messages(messages, thinking_mode="chat", add_default_bos_token=False)
    assert text.startswith(its.USER_SP_TOKEN) and text.endswith(its.eos_token), "a run is a question first and an answer last"
    return text
