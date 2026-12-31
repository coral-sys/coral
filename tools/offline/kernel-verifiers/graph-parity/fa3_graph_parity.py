"""FA3 parity on H100: Coral's pinned FA3 cubins against vLLM's own FA3 launch, inside a CUDA graph.

For each Qwen3.6 attention case (head dim 256, bf16, causal, paged KV of 16-token pages; Hq 16 / Hkv 2 at TP1, 8 / 1
at TP2), it captures vLLM's flash_attn_varlen_func (fa_version 3) into a CUDA graph, clones the graph, and swaps every
kernel node whose mangled name is a Coral manifest symbol (or a symbol of a pinned Coral cubin) for Coral's function,
keeping the node's parameter blobs, grid, block and shared memory. Both graphs are instantiated and replayed: outputs
are compared bit for bit and each against an fp32 reference; times are graph replays (prepare + forward + combine),
median of 200; a second replay of Coral's graph must give the same bytes.

usage: python fa3_graph_parity.py CUBIN_DIR MANIFEST_DIR [CASE ...] [--nodes] [--names] [--causal-sub]
  CUBIN_DIR     <entry>.cubin per sm90-fa3 entry, built by tools/kbuild/cuda_rebuild.py (digests = manifests)
  MANIFEST_DIR  std/kernels/h100/kernels/sm90-fa3/manifests
  --nodes       print every captured kernel node's name, grid, block and shared bytes
  --names       print the nearest Coral symbol for a kernel no cubin holds
  --causal-sub  swap a not-causal forward for its causal twin (params stay vLLM's not-causal ones, so a fault here
                is expected; it shows params and instance must agree)
Run with the vLLM venv's python, one GPU (CUDA_VISIBLE_DEVICES), LD_LIBRARY_PATH/LD_PRELOAD/LD_AUDIT unset and a
whole-run timeout.
"""
import ctypes as C
import json
import statistics
import sys
from pathlib import Path

import torch

cubins, manifests = Path(sys.argv[1]), Path(sys.argv[2])
cu = C.CDLL("libcuda.so.1")


def ck(r, what):
    if r != 0:
        s = C.c_char_p()
        cu.cuGetErrorString(r, C.byref(s))
        raise RuntimeError(f"{what}: {r} {s.value}")


class KP(C.Structure):  # CUDA_KERNEL_NODE_PARAMS_v2
    _fields_ = [("func", C.c_void_p), ("gx", C.c_uint), ("gy", C.c_uint), ("gz", C.c_uint), ("bx", C.c_uint),
                ("by", C.c_uint), ("bz", C.c_uint), ("smem", C.c_uint), ("params", C.c_void_p), ("extra", C.c_void_p),
                ("kern", C.c_void_p), ("ctx", C.c_void_p)]


def manifest(entry):
    d = {}
    for l in (manifests / f"{entry}.manifest").read_text().splitlines():
        t = l.split(" ", 1)
        if t[0] in ("symbol", "block", "shared", "code-sha256"):
            d[t[0]] = t[1]
    return d


torch.cuda.init()
torch.zeros(1, device="cuda")
coral = {}  # symbol -> (entry, CUfunction, shared)
MODS = []  # (entry, CUmodule, shared): every pinned cubin, for symbols with no manifest entry
SUB = "--causal-sub" in sys.argv
for cub in sorted(cubins.glob("*.cubin")):
    entry = cub.stem
    m = manifest(entry)
    mod = C.c_void_p()
    data = cub.read_bytes()
    ck(cu.cuModuleLoadData(C.byref(mod), data), f"load {entry}")
    fn = C.c_void_p()
    ck(cu.cuModuleGetFunction(C.byref(fn), mod, m["symbol"].encode()), f"func {entry}")
    sh = int(m["shared"])
    if sh > 48 * 1024:
        ck(cu.cuFuncSetAttribute(fn, 8, sh), f"smem {entry}")  # MAX_DYNAMIC_SHARED_SIZE_BYTES
    coral[m["symbol"]] = (entry, fn, sh)
    MODS.append((entry, mod, sh))
print("coral entries:", sorted(e for e, _, _ in coral.values()))

from vllm.vllm_flash_attn import flash_attn_varlen_func  # noqa: E402


def fname(fn):
    s = C.c_char_p()
    ck(cu.cuFuncGetName(C.byref(s), C.c_void_p(fn)), "name")
    return s.value.decode()


KEEP = []  # torch graphs whose private memory pools back the captured buffers


def graph_of(fnc):
    """Capture fnc() into a CUgraph through torch (so its allocations live in the graph's private pool)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fnc()
    torch.cuda.synchronize()
    tg = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(tg):
        fnc()
    KEEP.append(tg)
    return C.c_void_p(tg.raw_cuda_graph())


def kernel_nodes(g):
    n = C.c_size_t(0)
    ck(cu.cuGraphGetNodes(g, None, C.byref(n)), "nodes")
    arr = (C.c_void_p * n.value)()
    ck(cu.cuGraphGetNodes(g, arr, C.byref(n)), "nodes")
    out = []
    for node in arr:
        t = C.c_int()
        ck(cu.cuGraphNodeGetType(C.c_void_p(node), C.byref(t)), "type")
        if t.value == 0:  # KERNEL
            p = KP()
            ck(cu.cuGraphKernelNodeGetParams_v2(C.c_void_p(node), C.byref(p)), "getparams")
            out.append((node, p))
    return out


def instantiate(g):
    e = C.c_void_p()
    ck(cu.cuGraphInstantiateWithFlags(C.byref(e), g, C.c_ulonglong(0)), "instantiate")
    return e


def replay(e, n=1):
    s = torch.cuda.current_stream()
    for _ in range(n):
        ck(cu.cuGraphLaunch(e, C.c_void_p(s.cuda_stream)), "launch")


def time_graph(e, iters=200):
    replay(e, 5)
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        replay(e)
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    return statistics.median(ts)


def reference(q, kc, vc, cu_q, seqused, bt, scale, hkv):
    """fp32 causal paged attention, per sequence (bottom-right aligned causal mask, as FA3)."""
    outs = []
    b = len(seqused)
    hq = q.shape[1]
    page = kc.shape[1]
    for i in range(b):
        q0, q1 = cu_q[i], cu_q[i + 1]
        L = seqused[i]
        pages = bt[i, : (L + page - 1) // page]
        k = kc[pages].reshape(-1, hkv, kc.shape[-1])[:L].float()
        v = vc[pages].reshape(-1, hkv, vc.shape[-1])[:L].float()
        qq = q[q0:q1].float()
        k = k.repeat_interleave(hq // hkv, dim=1)
        v = v.repeat_interleave(hq // hkv, dim=1)
        s = torch.einsum("qhd,khd->hqk", qq, k) * scale
        nq = q1 - q0
        qpos = torch.arange(L - nq, L, device=q.device)[:, None]
        kpos = torch.arange(L, device=q.device)[None, :]
        s = s.masked_fill(kpos > qpos, float("-inf"))
        outs.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), v))
    return torch.cat(outs)


def case(name, q_lens, k_lens, hq, hkv, num_splits=0, d=256, page=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    b = len(q_lens)
    tq = sum(q_lens)
    max_pages = max((k + page - 1) // page for k in k_lens)
    npages = sum((k + page - 1) // page for k in k_lens) + 8
    q = torch.randn(tq, hq, d, device=dev, dtype=torch.bfloat16)
    kc = torch.randn(npages, page, hkv, d, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(npages, page, hkv, d, device=dev, dtype=torch.bfloat16)
    perm = torch.randperm(npages, device=dev, dtype=torch.int32)
    bt = torch.zeros(b, max_pages, device=dev, dtype=torch.int32)
    at = 0
    for i, k in enumerate(k_lens):
        n = (k + page - 1) // page
        bt[i, :n] = perm[at : at + n]
        at += n
    cu_q = torch.tensor([0] + list(__import__("itertools").accumulate(q_lens)), device=dev, dtype=torch.int32)
    seqused = torch.tensor(k_lens, device=dev, dtype=torch.int32)
    out = torch.empty_like(q)
    scale = d ** -0.5

    def call():
        flash_attn_varlen_func(q, kc, vc, max(q_lens), cu_q, max(k_lens), seqused_k=seqused, softmax_scale=scale,
                               causal=True, block_table=bt, out=out, fa_version=3, num_splits=num_splits)

    g = graph_of(call)
    nodes = kernel_nodes(g)
    names = [fname(p.func) for _, p in nodes]
    if "--nodes" in sys.argv:
        for (_, p), nm in zip(nodes, names):
            print(json.dumps({"node": nm, "grid": [p.gx, p.gy, p.gz], "block": [p.bx, p.by, p.bz], "smem": p.smem}))
    clone = C.c_void_p()
    ck(cu.cuGraphClone(C.byref(clone), g), "clone")
    cnodes = kernel_nodes(clone)
    swapped, missing = [], []
    for (node, p), nm in zip(cnodes, [fname(p.func) for _, p in cnodes]):
        hit = coral.get(nm)
        if hit is None and SUB and "FlashAttnFwdSm90" in nm:
            # the causal instance of the same kernel: flip the two Is_causal template bools (mainloop and scheduler)
            flipped = nm[:238] + "1" + nm[239:460] + "1" + nm[461:] if len(nm) > 461 else nm
            if flipped in coral:
                hit = (coral[flipped][0] + "(causal-for-noncausal)",) + coral[flipped][1:]
        if hit is None:
            for entry, mod, sh in MODS:
                fn = C.c_void_p()
                if cu.cuModuleGetFunction(C.byref(fn), mod, nm.encode()) == 0:
                    if sh > 48 * 1024:
                        ck(cu.cuFuncSetAttribute(fn, 8, sh), "smem")
                    hit = (f"{entry}-cubin:other-symbol", fn, sh)
                    print(json.dumps({"other_symbol": nm, "in": entry}))
                    break
        if hit is not None:
            entry, fn, sh = hit
            p.func, p.kern, p.ctx = fn.value, None, None
            ck(cu.cuGraphKernelNodeSetParams_v2(C.c_void_p(node), C.byref(p)), "setparams")
            swapped.append(entry)
        else:
            missing.append(nm[:120])
            if "--names" in sys.argv[3:]:
                import difflib
                best = max(coral, key=lambda c: difflib.SequenceMatcher(None, c, nm).ratio())
                sm = difflib.SequenceMatcher(None, best, nm)
                diffs = [(best[a1:a2], nm[b1:b2], a1) for op, a1, a2, b1, b2 in sm.get_opcodes() if op != "equal"]
                print(json.dumps({"not_coral": nm, "nearest": coral[best][0], "diff (coral, vllm, at)": diffs}))
    ev, ec = instantiate(g), instantiate(clone)
    out.zero_()
    replay(ev)
    torch.cuda.synchronize()
    ref_v = out.clone()
    out.zero_()
    replay(ec)
    torch.cuda.synchronize()
    ref_c = out.clone()
    # replay stability: a second replay of the Coral graph gives the same bytes
    out.zero_()
    replay(ec, 3)
    torch.cuda.synchronize()
    stable = torch.equal(out, ref_c)
    ref = reference(q, kc, vc, cu_q.tolist(), k_lens, bt, scale, hkv)
    tv, tc = time_graph(ev), time_graph(ec)
    r = {
        "case": name, "hq": hq, "hkv": hkv, "tokens": tq, "seqs": b, "max_k": max(k_lens), "num_splits": num_splits,
        "kernels": [n.split("IN5flash")[1][:40] if "IN5flash" in n else n[:60] for n in names],
        "swapped": swapped, "not_coral": missing,
        "bit_equal": torch.equal(ref_v, ref_c),
        "max_diff_coral_vllm": (ref_v.float() - ref_c.float()).abs().max().item(),
        "max_diff_vllm_fp32": (ref_v.float() - ref).abs().max().item(),
        "max_diff_coral_fp32": (ref_c.float() - ref).abs().max().item(),
        "graph_replay_stable": stable,
        "us_vllm": round(tv, 2), "us_coral": round(tc, 2), "ratio_coral_over_vllm": round(tc / tv, 3),
    }
    print(json.dumps(r), flush=True)
    return r


CASES = [
    # decode: one token per sequence
    ("decode_b32_k2048", [1] * 32, [2048] * 32, 16, 2, 0),
    ("decode_b128_k4096", [1] * 128, [4096] * 128, 16, 2, 0),
    ("decode_b8_k32768", [1] * 8, [32768] * 8, 16, 2, 0),
    ("decode_b64_k1024_onesplit", [1] * 64, [1024] * 64, 16, 2, 1),
    ("decode_b32_k2048_tp2", [1] * 32, [2048] * 32, 8, 1, 0),
    # decode with one 2-token row, so vLLM keeps causal=true (the instance Coral's causal-only bind would run)
    ("decode_b32_k2048_causal", [2] + [1] * 31, [2048] * 32, 16, 2, 0),
    ("decode_b128_k4096_causal", [2] + [1] * 127, [4096] * 128, 16, 2, 0),
    ("decode_b64_k1024_onesplit_causal", [2] + [1] * 63, [1024] * 64, 16, 2, 1),
    # split count: FA3's heuristic (0, picks above 32 here) against vLLM's graph-mode cap of 32
    ("decode_b128_k4096_s32", [1] * 128, [4096] * 128, 16, 2, 32),
    ("decode_b128_k4096_s64", [1] * 128, [4096] * 128, 16, 2, 64),
    ("decode_b8_k32768_s32", [1] * 8, [32768] * 8, 16, 2, 32),
    ("decode_b8_k32768_s64", [1] * 8, [32768] * 8, 16, 2, 64),
    ("decode_b32_k8192_s0", [1] * 32, [8192] * 32, 16, 2, 0),
    ("decode_b32_k8192_s32", [1] * 32, [8192] * 32, 16, 2, 32),
    ("decode_b16_k16384_s0", [1] * 16, [16384] * 16, 16, 2, 0),
    ("decode_b16_k16384_s32", [1] * 16, [16384] * 16, 16, 2, 32),
    ("decode_b4_k65536_s0", [1] * 4, [65536] * 4, 16, 2, 0),
    ("decode_b4_k65536_s32", [1] * 4, [65536] * 4, 16, 2, 32),
    ("decode_b32_k8192_tp2_s0", [1] * 32, [8192] * 32, 8, 1, 0),
    ("decode_b32_k8192_tp2_s32", [1] * 32, [8192] * 32, 8, 1, 32),
    # MTP k=3 verify: 4 query tokens per sequence
    ("mtp4_b32_k2048", [4] * 32, [2048] * 32, 16, 2, 0),
    # prefill and mixed
    ("prefill_b4_q512", [512] * 4, [512] * 4, 16, 2, 0),
    ("prefill_b1_q4096", [4096], [4096], 16, 2, 0),
    ("mixed_2x512_30x1", [512, 512] + [1] * 30, [512, 1024] + [2048] * 30, 16, 2, 0),
]
want = {a for a in sys.argv[3:] if not a.startswith("--")}
for c in CASES:
    if want and c[0] not in want:
        continue
    try:
        case(*c)
    except Exception as e:  # report and keep going
        print(json.dumps({"case": c[0], "error": repr(e)[:400]}), flush=True)
