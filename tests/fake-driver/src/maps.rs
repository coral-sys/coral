//! **The fake H100's encoder of tensor maps**, in the place of the driver's
//! `cuTensorMapEncodeTiled`: the 128 bytes that it gives are the request itself. A kernel that
//! loads through a map, as FlashInfer's do, is packed, launched and captured with them as with the
//! driver's, and a map with another number has other bytes. It shows our calls and says nothing of
//! what a map means to a GPU.
use std::ffi::{c_int, c_void};

use coral_driver_cuda::tensormap::{MapBytes, P32, P64};
use coral_backend_gpu::layout::MapAt;

/// `CUDA_ERROR_INVALID_VALUE`.
const INVALID_VALUE: c_int = 1;

/// The stand-in for `cuTensorMapEncodeTiled`: the 128 bytes are the request itself, eight bytes a
/// number up to the strides, then the box, then a byte each.
///
/// # Safety
/// As the driver's: `axes` entries of each array but `strides`, which has one fewer, and a writable
/// map.
pub unsafe extern "C" fn encode(
    map: *mut MapBytes,
    dtype: u32,
    axes: u32,
    addr: *mut c_void,
    dims: P64,
    strides: P64,
    tile: P32,
    steps: P32,
    interleave: u32,
    swizzle: u32,
    l2: u32,
    fill: u32,
) -> c_int {
    let (addr, n) = (addr as u64, axes as usize);
    // SAFETY: the caller passes `axes` entries of each array, one fewer strides, and a writable map.
    let (dims, strides, tile, steps) = unsafe {
        (
            std::slice::from_raw_parts(dims, n),
            std::slice::from_raw_parts(strides, n - 1),
            std::slice::from_raw_parts(tile, n),
            std::slice::from_raw_parts(steps, n),
        )
    };
    let m = MapAt {
        addr,
        elem: dtype,
        dims: dims.to_vec(),
        strides: strides.to_vec(),
        tile: tile.iter().map(|x| u64::from(*x)).collect(),
        swizzle,
        l2,
        fill,
    };
    // The runtime asks for no interleaved map and for no steps between elements.
    if (interleave, steps) != (0, &vec![1; n][..]) {
        return INVALID_VALUE;
    }
    // SAFETY: `map` is the caller's own 128 bytes.
    unsafe { (*map).0 = encoded(&m) };
    0
}

/// **The bytes that [`encode`] writes for `m`**: every number at a place of its own, so that two
/// maps that differ have other bytes.
#[must_use]
pub fn encoded(m: &MapAt) -> [u8; 128] {
    let mut out = [0xee; 128];
    let mut put = |at: usize, b: &[u8]| out[at..at + b.len()].copy_from_slice(b);
    put(0, &m.addr.to_le_bytes());
    for (i, d) in m.dims.iter().enumerate() {
        put(8 + 8 * i, &d.to_le_bytes());
        put(
            80 + 4 * i,
            &u32::try_from(m.tile[i]).unwrap_or(u32::MAX).to_le_bytes(),
        );
    }
    for (i, s) in m.strides.iter().enumerate() {
        put(48 + 8 * i, &s.to_le_bytes());
    }
    let byte = |x: u32| u8::try_from(x).unwrap_or(u8::MAX);
    put(
        105,
        &[
            byte(m.elem),
            m.dims.len().to_le_bytes()[0],
            0,
            byte(m.swizzle),
            byte(m.l2),
            byte(m.fill),
        ],
    );
    out
}
