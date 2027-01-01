"""A plain forward pass of Gemma 3's text part, written apart from Coral: whole texts, no pages, one array a weight. In 32-bit floats, or rounded to 16 bits behind each operator (`rounded`), to see how much rounding alone moves."""
import json
import struct
from pathlib import Path

import ml_dtypes
import numpy as np

BF16 = np.dtype(ml_dtypes.bfloat16)


def bf16(x):
    return x.astype(np.float32).astype(BF16).astype(np.float32)


def config_of(folder):
    c = json.loads((Path(folder) / "config.json").read_text())["text_config"]
    c["prefix"] = "language_model.model."
    return c


def whole(c, layer):
    """Whether `layer` sees the whole text."""
    return (layer + 1) % c["sliding_window_pattern"] == 0


def tensors(c):
    h, f, d, q, kv = c["hidden_size"], c["intermediate_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    p, of = c["prefix"], {}
    of[f"{p}embed_tokens.weight"] = c["vocab_size"], h
    for i in range(c["num_hidden_layers"]):
        l = f"{p}layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            of[f"{l}{name}.weight"] = (h,)
        of[f"{l}self_attn.q_proj.weight"], of[f"{l}self_attn.o_proj.weight"] = (q * d, h), (h, q * d)
        of[f"{l}self_attn.k_proj.weight"] = of[f"{l}self_attn.v_proj.weight"] = kv * d, h
        of[f"{l}self_attn.q_norm.weight"] = of[f"{l}self_attn.k_norm.weight"] = (d,)
        of[f"{l}mlp.gate_proj.weight"] = of[f"{l}mlp.up_proj.weight"] = f, h
        of[f"{l}mlp.down_proj.weight"] = h, f
    of[f"{p}norm.weight"] = (h,)
    return of


def make_checkpoint(folder, c, seed=3):
    """Drawn weights for a small model. The norms behind the parts of a layer have a gain of about 2 and those of q and k too, so that the choice hangs on the attention and an attention on few positions."""
    rng, head, body, at = np.random.default_rng(seed), {}, [], 0
    for name, shape in tensors(c).items():
        x = rng.standard_normal(shape, np.float32)
        if "embed" in name:
            x /= np.sqrt(c["hidden_size"])
        elif len(shape) == 2:
            x /= np.sqrt(shape[1])
        elif "post_" in name or "q_norm" in name or "k_norm" in name:
            x = 1 + 0.3 * x
        else:
            x = 0.3 * x
        raw = x.astype(BF16).tobytes()
        head[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        at += len(raw)
        body.append(raw)
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "small.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(body))


def read(folder):
    out = {}
    for path in Path(folder).glob("*.safetensors"):
        data = path.read_bytes()
        n = struct.unpack("<Q", data[:8])[0]
        for name, v in json.loads(data[8 : 8 + n]).items():
            a, b = v["data_offsets"]
            out[name] = np.frombuffer(data[8 + n + a : 8 + n + b], BF16).reshape(v["shape"]).astype(np.float32)
    return out


def forward(c, w, tokens, rounded=False):
    """The logits behind each position of one text."""
    r = bf16 if rounded else (lambda x: x.astype(np.float32))
    p, n, d = c["prefix"], len(tokens), c["head_dim"]
    heads, kv = c["num_attention_heads"], c["num_key_value_heads"]

    def norm(x, name):
        return r(x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * (1 + w[name]))

    def turned(x, kind):
        theta = c["rope_theta"] if kind else c["rope_local_base_freq"]
        slow = c["rope_scaling"]["factor"] if kind else 1.0
        a = np.arange(n)[:, None] / theta ** (np.arange(0, d, 2) / d) / slow
        cos, sin = (r(np.concatenate([f(a)] * 2, 1))[:, None] for f in (np.cos, np.sin))
        a, b = x[..., : d // 2], x[..., d // 2 :]
        return r(x * cos + np.concatenate([-b, a], -1) * sin)

    x = r(w[f"{p}embed_tokens.weight"][np.asarray(tokens)] * bf16(np.sqrt(np.float32(c["hidden_size"]))))
    past = np.arange(n)[:, None] - np.arange(n)
    for i in range(c["num_hidden_layers"]):
        l, kind = f"{p}layers.{i}.", whole(c, i)
        y = norm(x, f"{l}input_layernorm.weight")
        q, k, v = (r(y @ w[f"{l}self_attn.{z}_proj.weight"].T).reshape(n, -1, d) for z in "qkv")
        q = turned(norm(q, f"{l}self_attn.q_norm.weight"), kind)
        k = turned(norm(k, f"{l}self_attn.k_norm.weight"), kind)
        k, v = (np.repeat(z, heads // kv, 1) for z in (k, v))
        s = np.einsum("thd,mhd->htm", q, k) / np.sqrt(np.float32(c["query_pre_attn_scalar"]))
        s = np.where((past >= 0) & (kind | (past < c["sliding_window"])), s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        a = r(np.einsum("htm,mhd->thd", s, v)).reshape(n, -1)
        x = r(x + norm(r(a @ w[f"{l}self_attn.o_proj.weight"].T), f"{l}post_attention_layernorm.weight"))
        y = norm(x, f"{l}pre_feedforward_layernorm.weight")
        g, u = (r(y @ w[f"{l}mlp.{z}_proj.weight"].T) for z in ("gate", "up"))
        g = 0.5 * g * (1 + np.tanh(np.sqrt(np.float32(2 / np.pi)) * (g + np.float32(0.044715) * g**3)))
        x = r(x + norm(r(r(g * u) @ w[f"{l}mlp.down_proj.weight"].T), f"{l}post_feedforward_layernorm.weight"))
    return norm(x, f"{p}norm.weight") @ w[f"{p}embed_tokens.weight"].T
