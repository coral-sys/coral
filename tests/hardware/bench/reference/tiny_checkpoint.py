#!/usr/bin/env python3
"""A tiny checkpoint of a model for the published code: config.json and model.safetensors of a few thousand numbers, the same bytes at every run.

The sizes are those of the tiny model that the tests of the model's graph and plan use (std/models/<model>/src/reference.rs, tests/plans/src/authors), and the numbers
are made by the same rule there: x of number i of a tensor comes from the FNV-1a hash of the tensor's checkpoint name and from i and lies in [-0.5, 0.5); the model's own
rule makes the number from x. So nobody commits weights, and the published code (tiny_reference.py), the graph, the forward by hand and a session that serves the plan
speak of one model.

Usage: tiny_checkpoint.py MODEL DIR [--exchange TENSOR TENSOR] [--set KEY=JSON]...   MODEL: one of MODELS
--exchange gives two tensors of one shape each other's numbers, --set another value of the configuration: a wrong model, to see that a reference is not blind to it.
It prints the SHA-256 of the numbers (every tensor in the order of the names: its name, a zero byte, its float32 bytes), which the reference keeps.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
from collections.abc import Callable
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[4] / "std/models/configs"
MASK = 2**64 - 1


def number(seed: int, i: int) -> float:
    x = seed ^ (i * 0x9E3779B97F4A7C15 & MASK)
    x ^= x >> 33
    x = x * 0xFF51AFD7ED558CCD & MASK
    x ^= x >> 33
    return x % 1_000_000 / 1_000_000 - 0.5


def numbers(name: str, n: int, rule: Callable[[str, float], float]) -> bytes:
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = (seed ^ b) * 0x100000001B3 & MASK
    return struct.pack(f"<{n}f", *(rule(name, number(seed, i)) for i in range(n)))


def qwen36(c: dict) -> dict[str, list[int]]:
    t = c["text_config"]
    h, d, inner, shared = t["hidden_size"], t["head_dim"], t["moe_intermediate_size"], t["shared_expert_intermediate_size"]
    keys, values = t["linear_num_key_heads"] * t["linear_key_head_dim"], t["linear_num_value_heads"] * t["linear_value_head_dim"]
    q, kv, heads, e = t["num_attention_heads"] * d, t["num_key_value_heads"] * d, t["linear_num_value_heads"], t["num_experts"]
    out = {"model.language_model.embed_tokens.weight": [t["vocab_size"], h], "model.language_model.norm.weight": [h], "lm_head.weight": [t["vocab_size"], h]}
    mixers = {
        "linear_attention": {"linear_attn.in_proj_qkv.weight": [2 * keys + values, h], "linear_attn.in_proj_z.weight": [values, h], "linear_attn.in_proj_b.weight": [heads, h],
                             "linear_attn.in_proj_a.weight": [heads, h], "linear_attn.conv1d.weight": [2 * keys + values, 1, t["linear_conv_kernel_dim"]],
                             "linear_attn.A_log": [heads], "linear_attn.dt_bias": [heads], "linear_attn.norm.weight": [t["linear_value_head_dim"]],
                             "linear_attn.out_proj.weight": [h, values]},
        "full_attention": {"self_attn.q_proj.weight": [2 * q, h], "self_attn.k_proj.weight": [kv, h], "self_attn.v_proj.weight": [kv, h], "self_attn.o_proj.weight": [h, q],
                           "self_attn.q_norm.weight": [d], "self_attn.k_norm.weight": [d]},
    }
    for layer, kind in enumerate(t["layer_types"]):
        of = mixers[kind] | {
            "input_layernorm.weight": [h], "post_attention_layernorm.weight": [h], "mlp.gate.weight": [e, h], "mlp.experts.gate_up_proj": [e, 2 * inner, h],
            "mlp.experts.down_proj": [e, h, inner], "mlp.shared_expert.gate_proj.weight": [shared, h], "mlp.shared_expert.up_proj.weight": [shared, h],
            "mlp.shared_expert.down_proj.weight": [h, shared], "mlp.shared_expert_gate.weight": [1, h]}
        out |= {f"model.language_model.layers.{layer}.{k}": v for k, v in of.items()}
    return out


def gated(block: str, inner: int, h: int) -> dict[str, list[int]]:
    return {f"{block}.gate_proj.weight": [inner, h], f"{block}.up_proj.weight": [inner, h], f"{block}.down_proj.weight": [h, inner]}


def deepseek(c: dict) -> dict[str, list[int]]:
    h, heads, latent, nope, rope, value = c["hidden_size"], c["num_attention_heads"], c["kv_lora_rank"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    out = {"model.embed_tokens.weight": [c["vocab_size"], h], "model.norm.weight": [h], "lm_head.weight": [c["vocab_size"], h]}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        out |= {f"{p}.input_layernorm.weight": [h], f"{p}.post_attention_layernorm.weight": [h], f"{p}.self_attn.q_proj.weight": [heads * (nope + rope), h],
                f"{p}.self_attn.kv_a_proj_with_mqa.weight": [latent + rope, h], f"{p}.self_attn.kv_a_layernorm.weight": [latent],
                f"{p}.self_attn.kv_b_proj.weight": [heads * (nope + value), latent], f"{p}.self_attn.o_proj.weight": [h, heads * value]}
        if layer < c["first_k_dense_replace"]:
            out |= gated(f"{p}.mlp", c["intermediate_size"], h)
            continue
        out[f"{p}.mlp.gate.weight"] = [c["n_routed_experts"], h]
        for e in range(c["n_routed_experts"]):
            out |= gated(f"{p}.mlp.experts.{e}", c["moe_intermediate_size"], h)
        out |= gated(f"{p}.mlp.shared_experts", c["n_shared_experts"] * c["moe_intermediate_size"], h)
    return out


def gemma3(c: dict) -> dict[str, list[int]]:
    h, d, inner = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    q, kv = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    out = {"model.embed_tokens.weight": [c["vocab_size"], h], "model.norm.weight": [h]}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        out |= {f"{p}.{n}_layernorm.weight": [h] for n in ("input", "post_attention", "pre_feedforward", "post_feedforward")}
        out |= {f"{p}.self_attn.q_proj.weight": [q, h], f"{p}.self_attn.k_proj.weight": [kv, h], f"{p}.self_attn.v_proj.weight": [kv, h],
                f"{p}.self_attn.o_proj.weight": [h, q], f"{p}.self_attn.q_norm.weight": [d], f"{p}.self_attn.k_norm.weight": [d]}
        out |= gated(f"{p}.mlp", inner, h)
    return out


def eagle(c: dict) -> dict[str, list[int]]:
    """A draft head (EAGLE), by the names a server gives its tensors, with the model's table and head that it reads, and `rows`: made-up rows of the model, a prompt's one after another."""
    h, kv = c["hidden_size"], c["hidden_size"] // c["num_attention_heads"] * c["num_key_value_heads"]
    out = {"model.embed_tokens.weight": [c["vocab_size"], h], "lm_head.weight": [c["vocab_size"], h], "rows": [c["max_position_embeddings"], h],
           "drafter.fc.weight": [h, 2 * h], "drafter.fc.bias": [h], "drafter.layers.0.self_attn.q_proj.weight": [h, h], "drafter.layers.0.self_attn.k_proj.weight": [kv, h],
           "drafter.layers.0.self_attn.v_proj.weight": [kv, h], "drafter.layers.0.self_attn.o_proj.weight": [h, h], "drafter.layers.0.post_attention_layernorm.weight": [h]}
    return out | gated("drafter.layers.0.mlp", c["intermediate_size"], h)


def plain(_name: str, x: float) -> float:
    return x


def outputs_raised(name: str, x: float) -> float:
    """2 more for the norms of a layer's two outputs. Gemma's head is its embedding table and the embedding is scaled up: without the 2 the tiny model mostly repeats
    its last word, whatever its layers compute."""
    return x + 2 if "post_attention_layernorm" in name or "post_feedforward_layernorm" in name else x


def norms_near_one(name: str, x: float) -> float:
    """A norm's weights near 1, as in a trained model, and all others three times as large: with x alone no greedy word of the tiny DeepSeek leads the next by 0.05."""
    return 1 + x / 2 if "norm" in name else 3 * x


def rows_stay(name: str, x: float) -> float:
    """For a head whose row goes from step to step without a norm: with matrices as large as in `norms_near_one` it grows tenfold a step, and attention then sees one row alone."""
    if "norm" in name:
        return 1 + x / 2
    return 3 * x if name == "lm_head.weight" else 2 * x if name.endswith(("q_proj.weight", "k_proj.weight", "rows", "embed_tokens.weight", "bias")) else x / 2


# A model: its published settings, the tiny model's own values, by their place in it, its tensors, and the rule of its numbers.
MODELS = {
    "gemma3": ("gemma3_27b.config.json", {"text_config": dict(
        hidden_size=24, head_dim=8, num_attention_heads=6, num_key_value_heads=2, num_hidden_layers=4, intermediate_size=28, query_pre_attn_scalar=12,
        sliding_window=3, sliding_window_pattern=2, vocab_size=32, max_position_embeddings=64, torch_dtype="float32")}, gemma3, outputs_raised),
    "qwen36": ("qwen36_35b_a3b.config.json", {"text_config": dict(
        hidden_size=12, head_dim=16, num_attention_heads=6, num_key_value_heads=2, num_hidden_layers=4, full_attention_interval=2,
        layer_types=["linear_attention", "full_attention"] * 2, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=5, linear_value_head_dim=6,
        num_experts=5, num_experts_per_tok=3, moe_intermediate_size=8, shared_expert_intermediate_size=7, rms_norm_eps=0.01, vocab_size=32, max_position_embeddings=64, dtype="float32",
        rope_parameters=dict(rope_theta=100))}, qwen36, plain),
    "deepseek": ("deepseek_v2_lite.config.json", dict(
        hidden_size=10, intermediate_size=14, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=3, qk_nope_head_dim=4, qk_rope_head_dim=8, kv_lora_rank=6,
        v_head_dim=5, n_routed_experts=5, num_experts_per_tok=2, moe_intermediate_size=3, routed_scaling_factor=2.5, rms_norm_eps=0.01, vocab_size=32,
        max_position_embeddings=64, torch_dtype="float32"), deepseek, norms_near_one),
}
# The published draft head of DeepSeek-V2-Lite-Chat, in small.
MODELS["eagle_deepseek"] = ("eagle_deepseek_v2_lite.config.json", dict(hidden_size=24, intermediate_size=14, num_attention_heads=3, num_key_value_heads=3, rms_norm_eps=0.01, rope_theta=100,
                            vocab_size=32, max_position_embeddings=64, torch_dtype="float32"), eagle, rows_stay)
# Gemma with the published window and the published order of its layers, of which the sixth sees every place.
file, own, tensors_of, rule_of = MODELS["gemma3"]
MODELS["gemma3_window"] = (file, {"text_config": own["text_config"] | dict(sliding_window=1024, sliding_window_pattern=6, num_hidden_layers=7, max_position_embeddings=4096)}, tensors_of, rule_of)
# The small DeepSeek with three layers of the plain feed-forward: a plan without experts comes first.
file, own, tensors_of, rule_of = MODELS["deepseek"]
MODELS["deepseek_dense"] = (file, own | {"first_k_dense_replace": 3}, tensors_of, rule_of)


# What the published code was given besides, when the answers were made: keys that std/models/configs leaves out, since Coral reads none of them.
BESIDES = {
    "gemma3_27b.config.json": {
        "text_config": {"attention_dropout": 0.0, "cache_implementation": "hybrid", "initializer_range": 0.02, "use_cache": True},
    },
    "qwen36_35b_a3b.config.json": {
        "image_token_id": 248056,
        "text_config": {"attention_dropout": 0.0, "bos_token_id": 248044, "initializer_range": 0.02, "output_router_logits": False, "pad_token_id": None, "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10]}, "router_aux_loss_coef": 0.001, "use_cache": True},
        "transformers_version": "4.57.1",
        "video_token_id": 248057,
        "vision_config": {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304, "model_type": "qwen3_5_moe", "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053,
    },
    "deepseek_v2_lite.config.json": {
        "attention_dropout": 0.0,
        "auto_map": {"AutoConfig": "configuration_deepseek.DeepseekV2Config", "AutoModel": "modeling_deepseek.DeepseekV2Model", "AutoModelForCausalLM": "modeling_deepseek.DeepseekV2ForCausalLM"},
        "aux_loss_alpha": 0.001,
        "bos_token_id": 100000,
        "initializer_range": 0.02,
        "pretraining_tp": 1,
        "seq_aux": True,
        "transformers_version": "4.33.1",
        "use_cache": True,
    },
    "eagle_deepseek_v2_lite.config.json": {
        "bos_token_id": 100000,
        "eos_token_id": 100001,
        "initializer_range": 0.02,
        "pretraining_tp": 1,
        "torch_dtype": "float32",
        "transformers_version": "4.32.0.dev0",
        "use_cache": True,
    },
}


def joined(config: dict, more: dict) -> dict:
    """`config` with the keys of `more`, none of which it has: one that both have is refused."""
    out = copy.deepcopy(config)
    for key, value in more.items():
        if key in out and not (isinstance(value, dict) and isinstance(out[key], dict)):
            raise SystemExit(f"{key} stands in the settings and in BESIDES")
        out[key] = joined(out.get(key, {}), value) if isinstance(value, dict) else value
    return out


def merged(config: dict, own: dict) -> dict:
    """`config` with the values of `own`, each of which it has already: a misspelt one is no new one."""
    out = copy.deepcopy(config)
    for key, value in own.items():
        if key not in out:
            raise SystemExit(f"the published configuration has no {key}")
        out[key] = merged(out[key], value) if isinstance(value, dict) else value
    return out


def write(model: str, dir: Path, exchange: tuple[str, str] | None = None, changes: dict[str, object] = {}) -> tuple[dict[str, list[int]], str]:
    """Writes the two files. The result: the tensors' shapes and the SHA-256 of the numbers."""
    file, own, shapes, rule = MODELS[model]
    config = merged(joined(json.loads((CONFIGS / file).read_text()), BESIDES[file]), own)
    if model.startswith("gemma3"):  # the text model alone, under the name of its class
        config = config["text_config"] | {"architectures": ["Gemma3ForCausalLM"], "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 31}
    tensors = shapes(config)
    data = {k: numbers(k, math.prod(s), rule) for k, s in tensors.items()}
    if exchange:
        x, y = exchange
        if tensors[x] != tensors[y]:
            raise SystemExit(f"{x} and {y} have two shapes")
        data[x], data[y] = data[y], data[x]
    text = config.get("text_config", config)
    for key, value in changes.items():  # after the tensors: their sizes stay
        *path, last = key.split(".")
        nested = {last: value}
        for step in reversed(path):
            nested = {step: nested}
        text |= merged(text, nested)
    dir.mkdir(parents=True, exist_ok=True)
    (dir / "config.json").write_text(json.dumps(config, indent=1, sort_keys=True) + "\n")
    head, at = {}, 0
    for k in sorted(data):
        head[k] = {"dtype": "F32", "shape": tensors[k], "data_offsets": [at, at + len(data[k])]}
        at += len(data[k])
    top = json.dumps({"__metadata__": {"format": "pt"}, **head}, separators=(",", ":")).encode()
    top += b" " * (-len(top) % 8)
    (dir / "model.safetensors").write_bytes(struct.pack("<Q", len(top)) + top + b"".join(data[k] for k in sorted(data)))
    return tensors, hashlib.sha256(b"".join(k.encode() + bytes(1) + data[k] for k in sorted(data))).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--exchange", nargs=2, metavar="TENSOR")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    a = ap.parse_args()
    changes = {k: json.loads(v) for k, v in (c.split("=", 1) for c in a.set)}
    tensors, sum_of = write(a.model, a.dir, a.exchange, changes)
    print(f"{a.model}: {len(tensors)} tensors, {sum(map(math.prod, tensors.values()))} numbers, sha256 {sum_of}")


if __name__ == "__main__":
    main()
