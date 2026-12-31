"""The logf sweep: Triton's `tl.log` on f32 (libdevice `__nv_logf`, linked flush-to-zero as Triton links it by default,
the same routine the GDN prefill images run) at every f32 operand x >= 1, judged on the GPU against `log` in f64
(libdevice `__nv_log`, within 2^-52 relative, far below an f32 ulp). Not deployed: a host program
launches these kernels from their pinned objects, and none in this tree does. Three entries (specs/logf_ftz_*.json).

- `logf_ftz_sweep`: block b judges operands b * BLOCK .. (b + 1) * BLOCK - 1 of `x_in`. The operand is loaded, not
  computed from the index, so logf sees an opaque value as in the GDN kernels and its instructions are libdevice's own.
  `max(x, 1)` is x for every operand here; it gives LLVM the range fact the GDN operand `1 + exp(.)` carries, so the
  dead subnormal-operand branch folds away as it does there and the logf instructions match those images' one for one
  (an identity test compares their SASS listings). Per block: the largest error in f32 ulps of the reference
  (`|y - ref| * 2^(23 - e)`, e the reference's exponent; at x = 1 the reference is 0 and any nonzero y is an error),
  its operand index, the count of results that are not the reference rounded to nearest, and the count above
  1 ulp + 2^-126. `plant_idx` and `plant_ulps` are the planted control: y at that index moves by that many ulps (pass
  -1 for none).
- `logf_ftz_ref_probe`: at operand indices `idx` (x = the f32 whose bits are 0x3f800000 + idx), logf and the f64
  reference, so the host can check the reference against its own `ln`.
- `logf_ftz_opaque`: logf on a loaded operand with no range fact. Its logf keeps the subnormal-operand branch, so its
  SASS listing is the identity test's refused control; on the GPU it shows what the routine does with subnormal
  operands (it scales them, it does not flush them).
"""
import triton
import triton.language as tl


@triton.jit
def logf_ftz_sweep(x_in, err_out, arg_out, ncr_out, viol_out, plant_idx, plant_ulps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_in + i)
    y = tl.log(tl.maximum(x, 1.0))
    yb = y.to(tl.int32, bitcast=True)
    yb = tl.where(i == plant_idx, yb + plant_ulps, yb)
    y = yb.to(tl.float32, bitcast=True)
    ref = tl.log(x.to(tl.float64))
    rb = ref.to(tl.int64, bitcast=True)
    e = ((rb >> 52) & 0x7FF) - 1023
    ulp = ((e - 23 + 1023) << 52).to(tl.float64, bitcast=True)
    ulp = tl.where(ref > 0.0, ulp, 1.4012984643248171e-45)
    # 1 / ulp, exact (a power of two), so the error needs no f64 division and the image calls no subroutine
    inv = ((23 - e + 1023) << 52).to(tl.float64, bitcast=True)
    inv = tl.where(ref > 0.0, inv, 7.1362384635297994e44)
    d = tl.abs(y.to(tl.float64) - ref)
    err = d * inv
    cr = ref.to(tl.float32)
    ncr = tl.sum((y != cr).to(tl.int32), axis=0)
    viol = tl.sum((d > ulp + 1.1754943508222875e-38).to(tl.int32), axis=0)
    m = tl.max(err, axis=0)
    a = tl.argmax(err, axis=0)
    tl.store(err_out + pid, m)
    tl.store(arg_out + pid, pid * BLOCK + a)
    tl.store(ncr_out + pid, ncr)
    tl.store(viol_out + pid, viol)


@triton.jit
def logf_ftz_ref_probe(idx, y_out, ref_out, n, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mk = o < n
    i = tl.load(idx + o, mask=mk, other=0)
    x = (i + 0x3F800000).to(tl.float32, bitcast=True)
    tl.store(y_out + o, tl.log(x), mask=mk)
    tl.store(ref_out + o, tl.log(x.to(tl.float64)), mask=mk)


@triton.jit
def logf_ftz_opaque(x_in, y_out, n, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mk = o < n
    tl.store(y_out + o, tl.log(tl.load(x_in + o, mask=mk, other=1.0)), mask=mk)
