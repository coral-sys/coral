"""H100 parity litmus: Coral's two CuTe-DSL norm objects against FlashInfer 0.7.3 called the way vLLM v0.34.0 calls it.

    python3 fi_cute_norm_parity.py KERNELS_DIR [--rows 1,8,64,512,4096] [--calls 2]

KERNELS_DIR is std/kernels/h100/kernels/sm90-fi-norm. Runs on one H100 in an environment with vLLM v0.34.0's
FlashInfer (flashinfer-python 0.7.3, nvidia-cutlass-dsl 4.8.0, torch), e.g. the vllm/vllm-openai:v0.34.0 image.

For each entry, each row count M and each call, on the same random bf16 inputs (raw bf16 weight):

- FlashInfer's side, as vLLM's Qwen3_5RMSNorm calls it: `flashinfer.norm.gemma_fused_add_rmsnorm(x, residual,
  weight, eps)` (in place on x and residual) and `flashinfer.norm.gemma_rmsnorm(x, weight, eps)` (a new output),
  eps 1e-6, enable_pdl left to FlashInfer.
- Coral's side: the committed cubin's bytes are not in the tree (only their sha256), so the object is the one
  FlashInfer's own compile produces in this environment: the kept cubin of the first call, whose sha256 must equal
  the manifest's `code-sha256` (the same object Coral's build reproduces). It is launched through the driver API from
  the manifest alone: its symbol, block, dynamic shared memory, and one argument per `param` line packed by kind
  (`b<n>`: the by-value tensor struct, its pointer at the offset structs/<entry>.fields names and every other byte
  0xA5, which the object must never read; `i64` M; `f32` eps), grid ceil(M / 4) as the README states.

Checks: every output (the fused entry's x and residual, the plain entry's out) equal FlashInfer's bitwise.

Planted controls (each must be caught):
1. residual binding: the fused launch with mR bound to a zero buffer instead of the residual; its x must differ.
2. weight bias: FlashInfer's plain `rmsnorm` (weight_bias 0) as the reference for the plain entry; must differ.

The last line is `N failure(s)`.
"""

import argparse
import ctypes
import glob
import hashlib
import os
import struct
import sys
import tempfile

HIDDEN = 2048
EPS = 1e-6
ROWS_PER_BLOCK = 4
FUSED = "fi_cute_fused_add_rmsnorm_wb1_bf16_h2048"
PLAIN = "fi_cute_rmsnorm_wb1_bf16_h2048"


def manifest(path):
    out = {"param": [], "abi": []}
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] in ("param", "abi"):
                out[p[0]].append(p[1:])
            elif p[0] in ("symbol", "code-sha256", "block", "shared"):
                out[p[0]] = p[1]
    return out


def fields(path):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if p[:1] == ["field"] and p[3] == "ptr":
                out[p[1]] = int(p[2])
    return out


class Driver:
    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")

    def check(self, r, what):
        if r != 0:
            s = ctypes.c_char_p()
            self.lib.cuGetErrorString(r, ctypes.byref(s))
            raise RuntimeError(f"{what}: CUDA driver error {r} {s.value}")

    def load(self, image, symbol):
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        self.check(self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(image)), "cuModuleLoadData")
        self.check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, symbol.encode()), "cuModuleGetFunction")
        return fn

    def launch(self, fn, grid, block, shared, args, stream):
        """cuLaunchKernel with one kernelParams pointer per argument's packed bytes."""
        bufs = [ctypes.create_string_buffer(a, len(a)) for a in args]
        argv = (ctypes.c_void_p * len(bufs))(*[ctypes.cast(b, ctypes.c_void_p) for b in bufs])
        self.check(self.lib.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, shared, ctypes.c_void_p(stream), argv, None),
                   "cuLaunchKernel")


def pack(m, ptrs, rows, eps=EPS, fill=0xA5):
    """One byte string per `param` line: a `b<n>` struct holds its pointer at its field offset, every other byte
    `fill` (never read by the object); `i64` is the row count, `f32` eps."""
    out = []
    for name, kind, _ in m["param"]:
        if kind.startswith("b"):
            b = bytearray([fill]) * int(kind[1:])
            off = m["fields"][name]
            b[off:off + 8] = ptrs[name].to_bytes(8, "little")
            out.append(bytes(b))
        elif kind == "i64":
            out.append(rows.to_bytes(8, "little"))
        elif kind == "f32":
            out.append(struct.pack("<f", eps))
        else:
            raise SystemExit(f"param {name}: kind {kind} is not one this litmus packs")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernels")
    ap.add_argument("--rows", default="1,8,64,512,4096")
    ap.add_argument("--calls", type=int, default=2)
    a = ap.parse_args()
    dump = tempfile.mkdtemp(prefix="fi-cute-")
    os.environ["CUTE_DSL_KEEP"] = "cubin"
    os.environ["CUTE_DSL_DUMP_DIR"] = dump

    import torch
    import flashinfer
    import flashinfer.norm as fn

    print(f"flashinfer {flashinfer.__version__} torch {torch.__version__} {torch.cuda.get_device_name(0)}")
    dev = torch.device("cuda", 0)
    rows_list = [int(r) for r in a.rows.split(",")]
    fails = [0]

    def say(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg, flush=True)
        if not ok:
            fails[0] += 1

    # FlashInfer's own compile of each kernel (the first call), whose kept cubin is the object under test.
    x0 = torch.randn(8, HIDDEN, dtype=torch.bfloat16, device=dev)
    fn.gemma_fused_add_rmsnorm(x0.clone(), x0.clone(), x0[0].clone(), EPS)
    fn.gemma_rmsnorm(x0, x0[0].clone(), EPS)
    torch.cuda.synchronize()
    cubins = {hashlib.sha256(open(p, "rb").read()).hexdigest(): p for p in glob.glob(f"{dump}/**/*.cubin",
                                                                                   recursive=True)}
    drv = Driver()
    kern = {}
    for e in (FUSED, PLAIN):
        m = manifest(os.path.join(a.kernels, "manifests", f"{e}.manifest"))
        m["fields"] = fields(os.path.join(a.kernels, "structs", f"{e}.fields"))
        p = cubins.get(m["code-sha256"])
        say(p is not None, f"{e}: FlashInfer compiled the object the manifest pins ({m['code-sha256'][:16]}..., "
            f"kept {sorted(h[:16] for h in cubins)})")
        if p is None:
            continue
        m["fn"] = drv.load(open(p, "rb").read(), m["symbol"])
        kern[e] = m
    if len(kern) != 2:
        print(f"{fails[0]} failure(s)")
        return 1
    stream = torch.cuda.current_stream().cuda_stream
    gen = torch.Generator(device=dev).manual_seed(0)

    def launch(e, ptrs, rows):
        m = kern[e]
        grid = (rows + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
        drv.launch(m["fn"], grid, int(m["block"]), int(m["shared"]), pack(m, ptrs, rows), stream)

    def same(t, ref):
        return torch.equal(t.view(torch.int16), ref.view(torch.int16))

    for rows in rows_list:
        for k in range(a.calls):
            x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device=dev, generator=gen) * (1 + k)
            r = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device=dev, generator=gen)
            w = torch.randn(HIDDEN, dtype=torch.bfloat16, device=dev, generator=gen) * 0.1

            xf, rf = x.clone(), r.clone()
            fn.gemma_fused_add_rmsnorm(xf, rf, w, EPS)
            xc, rc = x.clone(), r.clone()
            launch(FUSED, {"mX": xc.data_ptr(), "mR": rc.data_ptr(), "mW": w.data_ptr()}, rows)
            torch.cuda.synchronize()
            say(same(xc, xf) and same(rc, rf), f"{FUSED} M={rows} call {k}: x and residual bitwise equal")

            yf = fn.gemma_rmsnorm(x, w, EPS)
            yc = torch.empty_like(x)
            launch(PLAIN, {"mX": x.data_ptr(), "mW": w.data_ptr(), "mY": yc.data_ptr()}, rows)
            torch.cuda.synchronize()
            say(same(yc, yf), f"{PLAIN} M={rows} call {k}: out bitwise equal")

        # controls, once per row count
        xs, zs = x.clone(), torch.zeros_like(r)
        launch(FUSED, {"mX": xs.data_ptr(), "mR": zs.data_ptr(), "mW": w.data_ptr()}, rows)
        torch.cuda.synchronize()
        say(not same(xs, xf), f"control residual binding M={rows}: caught (x differs)")
        say(not same(yc, fn.rmsnorm(x, w, EPS)), f"control weight bias 0 M={rows}: caught (out differs)")
    print(f"{fails[0]} failure(s)")
    return 1 if fails[0] else 0


if __name__ == "__main__":
    sys.exit(main())
