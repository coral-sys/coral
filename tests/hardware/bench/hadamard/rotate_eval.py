"""Measure an online signed block Walsh-Hadamard rotation at Llama's norm-then-block sites (the HadamardRotate
rule's contract, in the git tag archive/pre-v11-cutover): the kernel applies a weightless RMS norm, rotates its output by the orthonormal Q, and runs
each block's input projections (q, k, v; gate, up; head) on weights folded offline to W diag(gamma) Q.

Reports (1) parity of the rotated model against the unrotated one in bf16 (max-abs logit difference and KL), (2) the
max-abs of the activations entering those projections before and after rotation, and (3) INT8 quality: perplexity
and KL against the unrotated bf16 model with per-token symmetric INT8 activations and per-channel symmetric INT8
weights at the rotated projections, rotated vs unrotated.
"""
import argparse, glob, json, math, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--k", type=int, default=0, help="block exponent; 0 = largest power of two dividing d_model")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tokens", type=int, default=2048)
p.add_argument("--chunk", type=int, default=512)
p.add_argument("--text", required=True)
a = p.parse_args()
torch.manual_seed(a.seed)
dev = "cuda"

def walsh(k):
    h = torch.ones(1, 1)
    for _ in range(k):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h

def rotation(n, k, seed):
    b = 1 << k
    assert n % b == 0
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    q = torch.block_diag(*([walsh(k)] * (n // b))) * signs[:, None]  # D_s blockdiag(H), whose product with its transpose is b I
    return q / math.sqrt(b)  # orthonormal

tok = AutoTokenizer.from_pretrained(a.model)
text = open(a.text).read()
ids = tok(text, return_tensors="pt").input_ids[0][: a.tokens].to(dev)
print(f"tokens {ids.numel()}", flush=True)

def load():
    return AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()

SITES = []  # (norm module, [linear modules]) per norm-then-block site

def sites(m):
    out = []
    for layer in m.model.layers:
        at = layer.self_attn
        out.append((layer.input_layernorm, [at.q_proj, at.k_proj, at.v_proj]))
        out.append((layer.post_attention_layernorm, [layer.mlp.gate_proj, layer.mlp.up_proj]))
    out.append((m.model.norm, [m.lm_head]))
    return out

def rotate_model(m, q):
    """Fold gamma and Q into each site's projections; the norm becomes weightless and its output is rotated online."""
    qd = q.to(dev, torch.float32)
    for norm, lins in sites(m):
        gamma = norm.weight.detach().float()
        for lin in lins:
            w = lin.weight.detach().float()
            lin.weight.data = (w * gamma[None, :] @ qd).to(torch.bfloat16)  # W' = W diag(gamma) Q
        norm.weight.data = torch.ones_like(norm.weight)
        norm.register_forward_hook(lambda mod, inp, out: (out.float() @ qd).to(out.dtype))  # u = norm(x) Q
    return m

STATS = {}

def watch(m, tag):
    hs = []
    for i, (norm, lins) in enumerate(sites(m)):
        def hook(mod, inp, i=i):
            x = inp[0].detach().float()
            STATS.setdefault(tag, {}).setdefault(i, 0.0)
            STATS[tag][i] = max(STATS[tag][i], x.abs().max().item())
        hs.append(lins[0].register_forward_pre_hook(hook))
    return hs

def int8(m):
    """Per-channel symmetric INT8 weights and per-token symmetric INT8 activations at every rotated projection."""
    for norm, lins in sites(m):
        for lin in lins:
            w = lin.weight.detach().float()
            s = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
            lin.weight.data = ((w / s).round().clamp(-127, 127) * s).to(torch.bfloat16)
            def pre(mod, inp):
                x = inp[0].float()
                s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127
                return ((x / s).round().clamp(-127, 127) * s).to(inp[0].dtype)
            lin.register_forward_pre_hook(pre)
    return m

@torch.no_grad()
def run(m):
    logits = []
    for s in range(0, ids.numel(), a.chunk):
        logits.append(m(ids[s : s + a.chunk][None]).logits[0].float())
    return torch.cat(logits)

def ppl(lg):
    lp = torch.log_softmax(lg[:-1], -1)
    nll = -lp.gather(1, ids[1:, None]).mean().item()
    return math.exp(nll)

def kl(ref, lg):
    p = torch.log_softmax(ref, -1)
    q = torch.log_softmax(lg, -1)
    return (p.exp() * (p - q)).sum(-1).mean().item()

res = {}
m = load()
n = m.config.hidden_size
k = a.k or (n & -n).bit_length() - 1
k = min(k, 14)
q = rotation(n, k, a.seed)
print(f"d_model {n}, block 2^{k}, Q Q^T = I err {((q @ q.T) - torch.eye(n)).abs().max().item():.2e}", flush=True)
h = watch(m, "unrotated")
base = run(m)
for x in h: x.remove()
res["bf16_ppl"] = ppl(base)
m = rotate_model(m, q)
h = watch(m, "rotated")
rot = run(m)
for x in h: x.remove()
res["rotated_bf16_ppl"] = ppl(rot)
res["parity_logit_max_abs"] = (rot - base).abs().max().item()
res["parity_kl"] = kl(base, rot)
res["parity_top1_agree"] = (rot.argmax(-1) == base.argmax(-1)).float().mean().item()
del m; torch.cuda.empty_cache()
m = int8(load())
lg = run(m)
res["int8_unrotated_ppl"] = ppl(lg); res["int8_unrotated_kl"] = kl(base, lg)
del m; torch.cuda.empty_cache()
m = int8(rotate_model(load(), q))
lg = run(m)
res["int8_rotated_ppl"] = ppl(lg); res["int8_rotated_kl"] = kl(base, lg)
u, r = STATS["unrotated"], STATS["rotated"]
res["act_max_abs_unrotated_max"] = max(u.values()); res["act_max_abs_rotated_max"] = max(r.values())
res["act_max_abs_unrotated_median"] = sorted(u.values())[len(u) // 2]
res["act_max_abs_rotated_median"] = sorted(r.values())[len(r) // 2]
res["per_site_max_abs"] = {i: [round(u[i], 3), round(r[i], 3)] for i in u}
res.update(model=a.model, k=k, seed=a.seed, tokens=ids.numel())
print(json.dumps(res, indent=1))
