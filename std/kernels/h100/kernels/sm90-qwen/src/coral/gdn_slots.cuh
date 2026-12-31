// The GDN lane-word helpers of the own library entries (gdn_conv_dec.cu): a lane's position word, its cache lane, and
// the ring slots its lane words name. These restate the helpers of std/kernels/h100/images/qwen36.cu (pos_at, lane_at,
// gdn_src_slot, gdn_ring_slot, and the bf16 helpers), since this entry is built outside that program's image. For a
// live lane both copies name the same slots. This one also traps on a write word of 0 in gdn_ring_slot, where
// qwen36.cu has that trap in gdn_out_slot.
#pragma once
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;
typedef long long i64;

#define POS_BITS 20  // a position word: position below, 1 + cache lane above
#define POS_MASK ((1 << POS_BITS) - 1)
#define GDN_TAPS 3   // conv taps kept per channel (kernel width 4)

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
// Round to the nearest bf16 and back: where the reference stores a bf16 tensor.
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The position in position word w, and the cache lane of lane b whose position word is w: -1 when its high bits are 0
// (a padding lane, which reads and writes no recurrent state).
__device__ __forceinline__ int pos_at(int w) { return w & POS_MASK; }
__device__ __forceinline__ i64 lane_at(int w, i64 b) { return (w >> POS_BITS) ? (i64)(w >> POS_BITS) - 1 : -1; }
// The read slot of read word src (src = slot + 1); a live lane's 0 word traps (its host refuses one).
__device__ __forceinline__ i64 gdn_src_slot(int src, bool live) {
    if (live && src <= 0) __trap();
    return (i64)src - 1;
}
// Row j's slot in the ring holding write word out's slot (out > 0): j slots on from it, wrapping inside the ring.
__device__ __forceinline__ i64 gdn_ring_slot(i64 j, i64 depth, int out) {
    if (out <= 0) __trap();
    const i64 w = (i64)out - 1;
    return w - w % depth + (w % depth + j) % depth;
}
