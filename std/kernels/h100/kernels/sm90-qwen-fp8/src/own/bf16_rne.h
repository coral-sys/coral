// The gfx90a HIP kernels' one f32 -> BF16 rounding: to nearest, ties to even, NaN preserved.
//
// The plain bit operation (add 0x7FFF plus the lowest kept bit, keep the high half) carries a
// NaN whose upper mantissa bits are all ones (0xFF poison bytes, a propagated all-ones payload)
// into the exponent and sign, so such a NaN came out as +0 or -0 and NaN checks downstream
// could not see it. Here a NaN in gives a quiet NaN out: its sign and upper 7 payload bits
// kept, the quiet bit set. Finite values and infinities round exactly as the bit operation does.
//
// CORAL_BF16_NAN_UNSAFE=1 restores the bit operation alone: negative-control objects only
// (litmus, never embedded in serving), so the NaN litmus cases can show they catch it.
#pragma once

#ifndef CORAL_BF16_NAN_UNSAFE
#define CORAL_BF16_NAN_UNSAFE 0
#endif

__device__ __forceinline__ unsigned short bf16_rne(float f) {
  unsigned int u = __float_as_uint(f);
#if !CORAL_BF16_NAN_UNSAFE
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x40u);
#endif
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
