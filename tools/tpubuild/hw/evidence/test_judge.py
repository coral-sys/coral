#!/usr/bin/env python3
"""judge.py on eight simulated chips with a small random Llama (needs jax): the best word lies 0 behind, the second best by the lead, another one further, at every size of text up to 1,024. python3 test_judge.py"""
import json, os, struct, sys, tempfile
os.environ["XLA_FLAGS"], os.environ["JAX_PLATFORMS"] = "--xla_force_host_platform_device_count=8", "cpu"
sys.path.insert(0, os.environ.get("LLAMA_STEP", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import jax, numpy as np
from jax.sharding import Mesh, PartitionSpec as P
import judge, llama_step as ls
from placed import bf16

ls.L, ls.DIM, ls.FF, ls.VOCAB = 2, 256, 512, 1024
d, r = tempfile.mkdtemp(), np.random.default_rng(1)
shapes = {"model.embed_tokens.weight": (1024, 256), "model.norm.weight": (256,), "lm_head.weight": (1024, 256)}
for i in range(2):
    n = f"model.layers.{i}."
    shapes |= {n + "input_layernorm.weight": (256,), n + "post_attention_layernorm.weight": (256,), n + "self_attn.q_proj.weight": (4096, 256), n + "self_attn.k_proj.weight": (1024, 256), n + "self_attn.v_proj.weight": (1024, 256),
               n + "self_attn.o_proj.weight": (256, 4096), n + "mlp.up_proj.weight": (512, 256), n + "mlp.gate_proj.weight": (512, 256), n + "mlp.down_proj.weight": (256, 512)}
head, data, at = {}, [], 0
for k, s in shapes.items():
    b = bf16(np.ones(s) if "norm" in k else r.normal(size=s) / 16).tobytes()
    head[k] = dict(dtype="BF16", shape=s, data_offsets=[at, at + len(b)])
    data.append(b)
    at += len(b)
h = json.dumps(head).encode()
h += b" " * (-len(h) % 8)
open(d + "/m.safetensors", "wb").write(struct.pack("<Q", len(h)) + h + b"".join(data))

mesh = Mesh(np.array(jax.devices()[:8]), ("d",))
p = ls.load(d, mesh, False)
f = jax.jit(jax.shard_map(lambda p, x: ls.make_whole(p, x, 8), mesh=mesh, in_specs=(ls.specs(p), P()), out_specs=P(), check_vma=False))
own = []
for size, K, rows in ((100, 128, 32), (300, 384, 16), (1000, 1024, 8)):  # the judge's own shapes: at another length the second and third best may change places
    ids = r.integers(0, 1024, size).tolist()
    b = np.zeros((rows, K), np.int32)
    b[0, :size] = ids
    best, _, two = (np.asarray(x)[:1, :size] for x in f(p, b))
    for name, word in (("best", best[0, -1]), ("second", two[0, -1, 1]), ("other", next(w for w in range(1024) if w not in two[0, -1]))):
        own.append(dict(name=f"{name} {size}", ids=ids, words=[int(word)]))
with open(d + "/answers", "w") as to:
    to.writelines(json.dumps(o) + "\n" for o in own)
sys.argv = ["judge.py", d, d + "/answers", d + "/judged"]
judge.main()
got = {o["name"]: o for o in map(json.loads, open(d + "/judged"))}
assert set(got) == {o["name"] for o in own}
for n, o in got.items():
    b, g = o["behind"][0], o["lead"][0]
    print(n, b, g)
    assert g > 0 and (b == 0 if n.startswith("best") else b == g if n.startswith("second") else b >= g), (n, b, g)
print("JUDGE 9 of 9")
