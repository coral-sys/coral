"""H100 litmus for the punica LoRA entries (specs/lora_shrink_*.json, specs/lora_expand_*.json).

Runs inside the vLLM 0.33.0 image (its lora/ops/triton_ops files are byte-identical to src/vllm_tree's; checked at
start) on one GPU. For each case (model shape, rank, max_loras, projection, token count) it:

  1. launches each entry from its spec: the spec's constants and specializations, the spec's warps and stages, the
     launch grid vLLM's wrapper computes, after a host check that every runtime argument meets the spec's
     specializations (a refusal otherwise). With `--objects DIR` (tools/kbuild/cuda_rebuild.py's OUT) and line
     info off, each entry's first launch checks that the bytes it ran are the pinned object (its manifest's
     code-sha256 and DIR/<entry>.cubin);
  2. compares against the oracle (lora_oracle.py) in steps_floor, against vLLM's own op on the same inputs, and
     checks that the spec launch reused vLLM's JIT compilation (same specialization, same cubin bytes);
  3. runs the arms: read-only operands unchanged, guard elements past every extent unchanged, unmapped tokens
     (adapter -1) unchanged, two different initial outputs, CUDA-graph replay equal to eager;
  4. runs the negative controls, which must fail: a wrong adapter index (metadata naming the next slot), a mutated
     oracle (the next adapter's weights), and a launch whose rank-8 strides break the spec's divisibility;
  5. times vLLM's op and the spec launch: GPU time per call from a CUDA graph of 20 calls, median of 50 replays.

Prints one LITMUS line per arm and a JSON summary line per case. Usage:
  python3 lora_litmus.py --specs ../specs [--objects DIR] [--quick]

The oracle-agreement arms judge each entry against its declared precision bound. The LoRA entries have no catalog
contract, so no bound is declared and those arms FAIL.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora_oracle import delta_ref, expand_ref, shrink_ref, steps_floor  # noqa: E402

import vllm  # noqa: E402
from vllm.lora.ops.triton_ops import lora_expand_op, lora_shrink_op  # noqa: E402
from vllm.lora.ops.triton_ops.lora_expand_op import _lora_expand, _lora_expand_kernel  # noqa: E402
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta  # noqa: E402
from vllm.lora.ops.triton_ops.lora_shrink_op import _lora_shrink, _lora_shrink_kernel  # noqa: E402

DEV = torch.device("cuda")
# The spec launch compiles the same verbatim kernels with M left unspecialized, as the ahead-of-time object is (vLLM's
# JIT also builds M == 1 and M % 16 == 0 variants; the object serves every M with the generic one).
SPEC_SHRINK = triton.jit(do_not_specialize=["M"])(_lora_shrink_kernel.fn)
SPEC_EXPAND = triton.jit(do_not_specialize=["M"])(_lora_expand_kernel.fn)
GUARD = 64
MODELS = {"llama31_8b": dict(h=4096, q=4096, kv=1024, inter=14336), "llama32_1b": dict(h=2048, q=2048, kv=512, inter=8192)}
FAILS = []
PINNED_CHECKED = set()


def say(entry, arm, ok, note=""):
    print(f"LITMUS {entry} {arm} {'PASS' if ok else 'FAIL'}{(' (' + note + ')') if note else ''}", flush=True)
    if not ok:
        FAILS.append(f"{entry} {arm} {note}")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def guarded(shape, dtype, fill):
    """A tensor of `shape` whose storage is followed by GUARD elements of a fixed pattern."""
    n = math.prod(shape)
    flat = torch.empty(n + GUARD, dtype=dtype, device=DEV)
    flat[n:].view(torch.uint8).fill_(0x5A)
    view = flat[:n].view(shape)
    fill(view)
    return view, flat


def guard_ok(flat, shape):
    n = math.prod(shape)
    return bool((flat[n:].view(torch.uint8) == 0x5A).all())


# ---- metadata (independent of vLLM's LoRAKernelMeta; compared against it) ------------------------------------------
def make_meta(mapping, max_loras):
    m = mapping.shape[0]
    order = torch.sort(mapping, stable=True).indices.to(torch.int32)
    ids, counts = torch.unique(mapping, sorted=True, return_counts=True)
    lora_ids = torch.full((max_loras + 1,), -1, dtype=torch.int32, device=DEV)
    lora_ids[: ids.numel()] = ids.to(torch.int32)
    ntok = torch.zeros(max_loras + 1, dtype=torch.int32, device=DEV)
    ntok[: counts.numel()] = counts.to(torch.int32)
    start = torch.zeros(max_loras + 2, dtype=torch.int32, device=DEV)
    start[1: 1 + counts.numel()] = torch.cumsum(counts, 0).to(torch.int32)
    return dict(order=order[:m].contiguous(), ntok=ntok, start=start, ids=lora_ids)


# ---- spec-driven launch ------------------------------------------------------------------------------------------
class Refused(Exception):
    pass


def check_arg(name, ty, v):
    """The spec's specialization `ty` of runtime argument `name` holds for value `v` (else Refused)."""
    if ty is None:
        return
    if ty == "one":
        if v != 1:
            raise Refused(f"{name}: spec says 1, launch passes {v}")
        return
    if ty.startswith("*"):
        dt, _, al = ty[1:].partition(":")
        want = {"bf16": torch.bfloat16, "fp32": torch.float32, "i32": torch.int32, "i64": torch.int64,
                "u64": torch.uint64}[dt]
        if not torch.is_tensor(v) or v.dtype != want:
            raise Refused(f"{name}: spec says {ty}, launch passes {getattr(v, 'dtype', type(v))}")
        if al and v.data_ptr() % int(al.rstrip('S')):
            raise Refused(f"{name}: pointer not {al}-byte aligned")
        return
    base, _, div = ty.partition(":")
    if base in ("i32", "i64"):
        if not isinstance(v, int) or (base == "i32" and not -2**31 <= v < 2**31):
            raise Refused(f"{name}: spec says {ty}, launch passes {v!r}")
        if div and v % int(div):
            raise Refused(f"{name}: spec says divisible by {div}, launch passes {v}")


def spec_launch(spec, kernel, grid, args, objects=None):
    """Launch `kernel` with runtime `args` (dict by parameter name) under the spec. Returns the compiled kernel."""
    params = spec["params"]
    runtime, consts = [], {}
    for name, ty in params.items():
        if isinstance(ty, str) or ty is None:
            check_arg(name, ty, args[name])
            if ty == "one":
                consts[name] = 1
            elif ty is None:
                consts[name] = None
            else:
                runtime.append((name, args[name]))
        else:
            consts[name] = ty
    kw = dict(consts)
    kw.update({n: v for n, v in runtime})
    for n in list(kw):
        if params.get(n) == "one":
            kw[n] = 1
    # num_ctas=1 as vLLM passes it (the Triton default; it is part of the JIT cache key)
    ck = kernel[grid](**kw, num_warps=spec["num_warps"], num_ctas=1, num_stages=spec["num_stages"])
    if objects is not None and spec["entry"] not in PINNED_CHECKED:
        # the bytes this launch ran are the pinned object: the build manifest's code-sha256 and the built file's
        PINNED_CHECKED.add(spec["entry"])
        ran = hashlib.sha256(ck.asm["cubin"]).hexdigest()
        pin = objects["pins"][spec["entry"]]
        built = sha_file(os.path.join(objects["dir"], spec["entry"] + ".cubin"))
        say(spec["entry"], "launched_bytes_are_pinned_object", ran == pin == built,
            f"launched {ran[:16]}, manifest {pin[:16]}, built file {built[:16]}")
    return ck


def cache_entries(fn):
    out = {}
    for dc in fn.device_caches.values():
        for d in dc:
            if isinstance(d, dict):
                for k, v in d.items():
                    if hasattr(v, "asm"):
                        out[repr(k)] = hashlib.sha256(v.asm["cubin"]).hexdigest()
    return out


# ---- one case ----------------------------------------------------------------------------------------------------
def pick_shrink(specs, s, m):
    small = m < 128
    return specs[f"lora_shrink_bf16_s{s}_m32_n16_k{256 if small else 32}_sk{64 if small else 8}_g8_w4_s2"]


def pick_expand(specs, s, rank):
    even = rank % 32 == 0
    tag = f"s{s}" if s != 3 else "s3v"
    return specs[f"lora_expand_bf16_{tag}_m64_n{128 if s == 1 else 64}_k32_w4_s1_{'evenk' if even else 'oddk'}"]


def shrink_args(x, lora_a, out, meta, m, rank, k, scaling):
    s = len(lora_a)
    a3 = [a.squeeze(1) for a in lora_a]
    lptr = a3[0] if s == 1 else torch.tensor([a.data_ptr() for a in a3], dtype=torch.uint64, device=DEV)
    return dict(input_ptr=x, lora_ptr=lptr, out_ptr=out, M=m, N=rank, K=k,
                token_indices_sorted_by_lora_ids=meta["order"], num_tokens_per_lora=meta["ntok"],
                lora_token_start_loc=meta["start"], lora_ids=meta["ids"], scaling=scaling,
                input_d0_stride=x.stride(0), input_d1_stride=x.stride(1), lora_d0_stride=a3[0].stride(0),
                lora_d1_stride=a3[0].stride(1), lora_d2_stride=a3[0].stride(2), output_d0_stride=out.stride(0),
                output_d1_stride=out.stride(-2), output_d2_stride=out.stride(-1), output_split_stride=0)


def expand_args(buf, lora_b, y, meta, m, rank, widths):
    s = len(lora_b)
    b3 = [b.squeeze(1) for b in lora_b]
    same = len(set(widths)) == 1
    starts = [sum(widths[:i]) for i in range(s)]
    t64 = lambda v: torch.tensor(v, dtype=torch.int64, device=DEV)  # noqa: E731
    if s == 1:
        lptr, sstart = b3[0], 0
    else:
        lptr = torch.tensor([b.data_ptr() for b in b3], dtype=torch.uint64, device=DEV)
        sstart = torch.tensor(starts, dtype=torch.uint64, device=DEV)
    if same:
        d0, d1, d2, hs = b3[0].stride(0), b3[0].stride(1), b3[0].stride(2), widths[0]
    else:
        d0, d1, d2 = t64([b.stride(0) for b in b3]), t64([b.stride(1) for b in b3]), t64([b.stride(2) for b in b3])
        hs = t64(widths)
    return dict(input_ptr=buf, lora_ptr=lptr, out_ptr=y, M=m, N=max(widths), K=rank,
                token_indices_sorted_by_lora_ids=meta["order"], num_tokens_per_lora=meta["ntok"],
                lora_token_start_loc=meta["start"], lora_ids=meta["ids"], slice_start_loc=sstart,
                input_d0_stride=buf.stride(0), input_d1_stride=buf.stride(1), input_d2_stride=buf.stride(2),
                ls_d0_ptr=d0, ls_d1_ptr=d1, ls_d2_ptr=d2, output_d0_stride=y.stride(0),
                output_d1_stride=y.stride(1), output_hs_ptr=hs)


def graph_time(fn, calls=20, replays=50):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    ts = []
    for _ in range(replays):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / calls)
    ts.sort()
    return round(ts[len(ts) // 2], 2)


def run_case(specs, bounds, model, rank, max_loras, proj, m, seed, objects, time_it):
    g = torch.Generator(device=DEV).manual_seed(seed)
    md = MODELS[model]
    k, widths = {"qkv": (md["h"], [md["q"], md["kv"], md["kv"]]), "o": (md["q"], [md["h"]]),
                 "gate_up": (md["h"], [md["inter"], md["inter"]]), "down": (md["inter"], [md["h"]])}[proj]
    s, ntot, scaling = len(widths), sum(widths), 1.0
    rn = lambda *sh, sc=1.0: (torch.randn(*sh, generator=g, device=DEV) * sc)  # noqa: E731
    # mapping: tokens on several adapters and the base model; the last slot is always used (boundary)
    mapping = torch.randint(-1, max_loras, (m,), generator=g, device=DEV, dtype=torch.int32)
    mapping[torch.randint(0, m, (1,), generator=g, device=DEV)] = max_loras - 1
    x, x_flat = guarded((m, k), torch.bfloat16, lambda v: v.copy_(rn(m, k)))
    lora_a = [rn(max_loras, 1, rank, k, sc=k ** -0.5).to(torch.bfloat16) for _ in range(s)]
    lora_b = [rn(max_loras, 1, n, rank, sc=rank ** -0.5).to(torch.bfloat16) for n in widths]
    meta = make_meta(mapping, max_loras)
    vm = LoRAKernelMeta.make(max_loras, m, DEV)
    vm.prepare_tensors(mapping)
    va = vm.meta_args(m, False)
    meta_same = all(torch.equal(a, b) for a, b in [(meta["order"], va[1]), (meta["ntok"], va[2]),
                                                   (meta["start"], va[3]), (meta["ids"], va[4])])
    case = f"{model}/r{rank}/L{max_loras}/{proj}/M{m}"
    sh_spec, ex_spec = pick_shrink(specs, s, m), pick_expand(specs, s, rank)
    she, exe = sh_spec["entry"], ex_spec["entry"]
    say(she, f"{case} metadata_equals_vllm", meta_same)
    ro = {"x": x.clone(), "a": [a.clone() for a in lora_a], "b": [b.clone() for b in lora_b],
          **{f"meta_{n}": v.clone() for n, v in meta.items()}}
    res = {"case": case, "shrink": she, "expand": exe}

    # ---- vLLM's own ops (reference run; buffer zeroed by its wrapper) ----
    vbuf = torch.empty(s, m, rank, dtype=torch.float32, device=DEV)
    y0 = rn(m, ntot).to(torch.bfloat16)
    vy = y0.clone()
    before_s, before_e = cache_entries(_lora_shrink_kernel), cache_entries(_lora_expand_kernel)
    _lora_shrink(x, tuple(lora_a), vbuf, *va, scaling)
    _lora_expand(vbuf, tuple(lora_b), vy, *va, offset_start=0, add_inputs=True)
    torch.cuda.synchronize()
    vs_s, vs_e = cache_entries(_lora_shrink_kernel), cache_entries(_lora_expand_kernel)
    for key in sorted(set(vs_s) - set(before_s)):
        print(f"JITKEY {she} {case} {key}", flush=True)
    for key in sorted(set(vs_e) - set(before_e)):
        print(f"JITKEY {exe} {case} {key}", flush=True)

    # ---- shrink from the spec, two initial outputs (0 as vLLM's caller, then random) ----
    sh_bound, ex_bound = bounds.get(she), bounds.get(exe)
    outs = []
    for name, fill in (("init0", lambda v: v.zero_()), ("initP", lambda v: v.copy_(rn(s, m, rank)))):
        out, out_flat = guarded((s, m, rank), torch.float32, fill)
        out0 = out.clone()
        grid = (sh_spec["params"]["SPLIT_K"] * triton.cdiv(m, 32) * triton.cdiv(rank, 16), s, max_loras + 1)
        spec_launch(sh_spec, SPEC_SHRINK, grid, shrink_args(x, lora_a, out, meta, m, rank, k, scaling), objects)
        torch.cuda.synchronize()
        ref = shrink_ref(x, lora_a, mapping, scaling, out0)
        st = steps_floor(out, ref, 23)
        res[f"shrink_steps_{name}"] = st
        say(she, f"{case} oracle_agreement_{name}", sh_bound is not None and st <= sh_bound,
            f"worst {st:.1f} f32 steps, bound {sh_bound}")
        unm = (mapping == -1)
        say(she, f"{case} unmapped_rows_unchanged_{name}", bool(torch.equal(out[:, unm], out0[:, unm])))
        say(she, f"{case} guard_past_extent_{name}", guard_ok(out_flat, (s, m, rank)) and guard_ok(x_flat, (m, k)))
        outs.append(out)
    sbuf = outs[0]
    vst = steps_floor(vbuf, shrink_ref(x, lora_a, mapping, scaling, torch.zeros_like(vbuf)), 23)
    res["vllm_shrink_steps"] = vst
    res["shrink_bitwise_vs_vllm"] = float((sbuf == vbuf).float().mean())
    # shrink adds split-K partials with f32 atomics in no fixed order, so two runs differ; by the triangle inequality
    # their difference is at most the sum of each run's distance to the oracle (10% slack for the floor's scale)
    say(she, f"{case} vllm_agreement", steps_floor(sbuf, vbuf.double(), 23) <= 1.1 * (res["shrink_steps_init0"] + vst) + 1,
        f"vllm worst {vst:.1f}; spec vs vllm worst {steps_floor(sbuf, vbuf.double(), 23):.1f}; bitwise {res['shrink_bitwise_vs_vllm']:.3f}")

    # ---- expand from the spec on the vLLM buffer (same input as vLLM's expand), two initial outputs ----
    for name, ybase in (("initY", y0), ("initY2", rn(m, ntot).to(torch.bfloat16))):
        y, y_flat = guarded((m, ntot), torch.bfloat16, lambda v: v.copy_(ybase))
        buf_ro = vbuf.clone()
        bn = ex_spec["params"]["BLOCK_N"]
        grid = (triton.cdiv(m, 64) * triton.cdiv(max(widths), bn), s, max_loras + 1)
        spec_launch(ex_spec, SPEC_EXPAND, grid, expand_args(vbuf, lora_b, y, meta, m, rank, widths), objects)
        torch.cuda.synchronize()
        ref, _ = expand_ref(vbuf, lora_b, mapping, ybase)
        st = steps_floor(y, ref, 7)
        res[f"expand_steps_{name}"] = st
        say(exe, f"{case} oracle_agreement_{name}", ex_bound is not None and st <= ex_bound,
            f"worst {st:.1f} bf16 steps, bound {ex_bound}")
        unm = (mapping == -1)
        say(exe, f"{case} unmapped_rows_unchanged_{name}", bool(torch.equal(y[unm], ybase[unm])))
        say(exe, f"{case} guard_past_extent_{name}", guard_ok(y_flat, (m, ntot)))
        say(exe, f"{case} read_only_buffer_{name}", bool(torch.equal(buf_ro, vbuf)))
        if name == "initY":
            say(exe, f"{case} vllm_bitwise", bool(torch.equal(y, vy)), "expand has no atomics: same bytes as vLLM's op")
            yfinal = y.clone()
    res["vllm_expand_steps"] = steps_floor(vy, expand_ref(vbuf, lora_b, mapping, y0)[0], 7)
    res["delta_steps"] = steps_floor(yfinal, delta_ref(x, lora_a, lora_b, mapping, scaling, y0), 7)

    # ---- read-only operands ----
    ok = torch.equal(ro["x"], x) and all(torch.equal(p, q) for p, q in zip(ro["a"], lora_a)) and \
        all(torch.equal(p, q) for p, q in zip(ro["b"], lora_b)) and all(torch.equal(ro[f"meta_{n}"], v) for n, v in meta.items())
    say(she, f"{case} read_only_inputs", ok)

    # ---- replay equals eager (CUDA graph of the spec shrink then expand) ----
    gbuf = torch.zeros(s, m, rank, dtype=torch.float32, device=DEV)
    gy = y0.clone()
    sgrid = (sh_spec["params"]["SPLIT_K"] * triton.cdiv(m, 32) * triton.cdiv(rank, 16), s, max_loras + 1)
    egrid = (triton.cdiv(m, 64) * triton.cdiv(max(widths), ex_spec["params"]["BLOCK_N"]), s, max_loras + 1)
    sa, ea = shrink_args(x, lora_a, gbuf, meta, m, rank, k, scaling), expand_args(gbuf, lora_b, gy, meta, m, rank, widths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        spec_launch(sh_spec, SPEC_SHRINK, sgrid, sa)
        spec_launch(ex_spec, SPEC_EXPAND, egrid, ea)
    gbuf.zero_()
    gy.copy_(y0)
    graph.replay()
    torch.cuda.synchronize()
    rs = steps_floor(gy, delta_ref(x, lora_a, lora_b, mapping, scaling, y0), 7)
    say(exe, f"{case} replay_equals_eager", rs <= max(2 * res["delta_steps"], 2),
        f"replay worst {rs:.1f} vs eager {res['delta_steps']:.1f} bf16 steps vs the unrounded delta; bitwise {bool(torch.equal(gy, yfinal))}")

    # ---- negative controls ----
    used = sorted(set(mapping.tolist()) - {-1})
    bad = dict(meta)
    bad["ids"] = meta["ids"].clone()
    for j in range(max_loras + 1):
        v = int(meta["ids"][j])
        if v != -1:
            bad["ids"][j] = (v + 1) % max_loras  # wrong adapter index
    out = torch.zeros(s, m, rank, dtype=torch.float32, device=DEV)
    spec_launch(sh_spec, SPEC_SHRINK, sgrid, shrink_args(x, lora_a, out, bad, m, rank, k, scaling))
    torch.cuda.synchronize()
    st = steps_floor(out, shrink_ref(x, lora_a, mapping, scaling, torch.zeros_like(out)), 23)
    say(she, f"{case} control_wrong_adapter_index_disagrees", st > 1000 * max(res["shrink_steps_init0"], 1), f"worst {st:.3g}")
    mut = mapping.clone()
    mut[mut != -1] = (mut[mut != -1] + 1) % max_loras
    st = steps_floor(yfinal, expand_ref(vbuf, lora_b, mut, y0)[0], 7)
    say(exe, f"{case} control_mutated_oracle_disagrees", st > 8 * max(res["expand_steps_initY"], 1), f"worst {st:.3g}")
    try:
        small = shrink_args(x, lora_a, sbuf, meta, m, rank, k, scaling)
        small["N"] = 8
        small["output_d1_stride"] = 8
        spec_launch(sh_spec, SPEC_SHRINK, sgrid, small)
        say(she, f"{case} control_rank8_refused", False, "launch was accepted")
    except Refused as e:
        say(she, f"{case} control_rank8_refused", True, str(e))
    del used

    # ---- timing: GPU time per call, from a CUDA graph of 20 calls (no host launch cost), median of 50 replays ----
    if time_it:
        vbuf2 = torch.empty_like(vbuf)
        vy2 = y0.clone()
        res["us_vllm_shrink"] = graph_time(lambda: _lora_shrink(x, tuple(lora_a), vbuf2, *va, scaling))
        res["us_vllm_expand"] = graph_time(lambda: _lora_expand(vbuf2, tuple(lora_b), vy2, *va, offset_start=0, add_inputs=True))
        res["us_spec_shrink"] = graph_time(lambda: (gbuf.zero_(), spec_launch(sh_spec, SPEC_SHRINK, sgrid, sa)))
        res["us_spec_expand"] = graph_time(lambda: spec_launch(ex_spec, SPEC_EXPAND, egrid, ea))
    print("CASE " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--objects")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--ranks", default="16,64")
    ap.add_argument("--loras", default="4,8")
    ap.add_argument("--tokens", default="1,5,64,127,128,300,1024")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    vend = os.path.join(here, "..", "src", "vllm_tree", "vllm", "lora", "ops", "triton_ops")
    for mod in (lora_shrink_op, lora_expand_op):
        f = os.path.basename(mod.__file__)
        same = sha_file(mod.__file__) == sha_file(os.path.join(vend, f))
        print(f"SOURCE {f} image {sha_file(mod.__file__)} vendored-equal {same}", flush=True)
        if not same:
            raise SystemExit("the image's vLLM source differs from src/vllm_tree")
    print(f"ENV vllm {vllm.__version__} triton {triton.__version__} torch {torch.__version__} "
          f"gpu {torch.cuda.get_device_name()}", flush=True)
    specs = {}
    for f in sorted(os.listdir(a.specs)):
        if f.startswith("lora_"):
            d = json.load(open(os.path.join(a.specs, f)))
            specs[d["entry"]] = d
    objects = None
    if a.objects:
        # the built objects (tools/kbuild/cuda_rebuild.py OUT) and their manifests' pins; the JIT must run with line
        # info off (TRITON_DISABLE_LINE_INFO=1), as the build compiles, so its bytes can equal the object's
        if os.environ.get("TRITON_DISABLE_LINE_INFO") != "1":
            raise SystemExit("--objects needs TRITON_DISABLE_LINE_INFO=1 (the build compiles without line info)")
        mdir = os.path.join(a.specs, "..", "manifests")
        pins = {}
        for e in specs:
            text = open(os.path.join(mdir, e + ".manifest")).read()
            pins[e] = next(l.split()[1] for l in text.splitlines() if l.startswith("code-sha256 "))
        objects = {"dir": a.objects, "pins": pins}
    bounds = {}  # entry -> declared bound in f32 steps; empty until the LoRA entries have catalog contracts
    ms = [int(v) for v in a.tokens.split(",")]
    seed = 0
    for model in a.models.split(","):
        for rank in [int(v) for v in a.ranks.split(",")]:
            for L in [int(v) for v in a.loras.split(",")]:
                for proj in ("qkv", "o", "gate_up", "down"):
                    for m in ms:
                        if a.quick and (L == 8 or m not in (5, 300)):
                            continue
                        seed += 1
                        run_case(specs, bounds, model, rank, L, proj, m, seed, objects, time_it=(L == min(int(v) for v in a.loras.split(","))))
    # the spec's compilation is vLLM's: every spec key is a key vLLM's JIT made, with the same cubin bytes
    for name, spec_fn, ref_fn in (("shrink", SPEC_SHRINK, _lora_shrink_kernel), ("expand", SPEC_EXPAND, _lora_expand_kernel)):
        mine, ref = cache_entries(spec_fn), cache_entries(ref_fn)
        for key, cub in sorted(mine.items()):
            # do_not_specialize writes M as ('i32', None); vLLM's JIT at a token count that is not 1 and not divisible
            # by 16 writes the same unspecialized M as ('i32', '')
            vkey = key.replace("('i32', None)", "('i32', '')", 1)
            if vkey not in ref:
                # every token count of this run is 1 or divisible by 16, so vLLM's JIT never built the general variant
                print(f"LITMUS lora_{name} spec_compile_equals_vllm NOT-COMPARED (no token count of this run makes "
                      f"vLLM build the general variant; key {vkey[:120]})", flush=True)
                continue
            say(f"lora_{name}", "spec_compile_equals_vllm", ref.get(vkey) == cub,
                f"cubin {cub[:16]}, vLLM's {str(ref.get(vkey))[:16]}; key {vkey[:300]}")
    print(f"SUMMARY failures {len(FAILS)}")
    for f in FAILS:
        print("FAILED " + f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
