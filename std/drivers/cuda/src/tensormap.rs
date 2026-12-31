//! **Encoding of tensor map descriptors** (Hopper's TMA, the GPU's tensor copy unit): the driver's
//! `cuTensorMapEncodeTiled` (trust assumption `cuda-tensormap-encode`). It writes one 128-byte
//! `CUtensorMap` from a global address, up to five dimensions with byte strides, a box shape and
//! the interleave, swizzle, L2 and out-of-bounds modes. It needs no context, device or stream and
//! touches nothing but the descriptor it is handed.
//!
//! [`TensorMapEncoder`] holds the driver library and the one entry point. The backend builds every
//! input with `asked` (std/backends/gpu/src/pack/tensormap.rs), verified code that asks only for a
//! map that the driver may encode. This module refuses only a rank outside 1 to 5, since the driver
//! reads `rank` entries of each array.

use std::ffi::{c_int, c_void};

use coral_driver_ffi::gpu::TensorMapArgs;
use coral_driver_ffi::{FfiErr, LoadedLibrary, VendorError};

use crate::CudaClosure;

/// One descriptor's bytes, 64-byte aligned as `CUtensorMap` (`alignas(64)`) is.
#[repr(C, align(64))]
pub struct MapBytes(pub [u8; 128]);

/// `cuTensorMapEncodeTiled(map, dtype, rank, addr, dims, strides, box, elem_strides, interleave,
/// swizzle, l2, oob)` (cuda.h): every enum is a 32-bit C enum.
pub type EncodeFn = unsafe extern "C" fn(
    *mut MapBytes,
    u32,
    u32,
    *mut c_void,
    P64,
    P64,
    P32,
    P32,
    u32,
    u32,
    u32,
    u32,
) -> c_int;
/// A C `const uint64_t*` (`cuuint64_t`).
pub type P64 = *const u64;
/// A C `const uint32_t*` (`cuuint32_t`).
pub type P32 = *const u32;

/// **The driver's descriptor encoder**, from the process's open driver library ([`CudaClosure`]).
/// It holds no device, context or stream.
pub struct TensorMapEncoder {
    encode: EncodeFn,
    // Keeps the driver library open while `encode` may be called.
    _driver: LoadedLibrary,
}

impl TensorMapEncoder {
    /// Resolve the entry point from the driver library of the process's closure; refused when none
    /// is open.
    pub fn open() -> Result<Self, FfiErr> {
        let dr = CudaClosure::opened()?.libcuda().clone();
        // SAFETY: `EncodeFn` is the C signature of `cuTensorMapEncodeTiled` (cuda.h, CUDA 12.0 and later).
        let encode = unsafe { dr.get::<EncodeFn>("cuTensorMapEncodeTiled")? };
        Ok(TensorMapEncoder {
            encode,
            _driver: dr,
        })
    }

    /// **An encoder over a test's own entry point**: only in a build with `--cfg
    /// coral_fake_driver`, which no served build sets.
    ///
    /// # Safety
    /// `encode` has the C signature of `cuTensorMapEncodeTiled` and writes only the 128 bytes it is
    /// handed.
    #[cfg(coral_fake_driver)]
    pub unsafe fn with_entry(encode: EncodeFn, lib: LoadedLibrary) -> Self {
        TensorMapEncoder {
            encode,
            _driver: lib,
        }
    }

    /// **Encode one descriptor**: the driver's 128 bytes for `a`, or its refusal. A rank outside 1
    /// to 5 is refused here, before the call.
    pub fn encode_tensor_map_tiled(&self, a: &TensorMapArgs) -> Result<[u8; 128], VendorError> {
        if !(1..=5).contains(&a.rank) {
            return Err(VendorError::INVALID_VALUE);
        }
        let mut map = MapBytes([0u8; 128]);
        let (d, s, b, e) = (
            a.dims.as_ptr(),
            a.strides.as_ptr(),
            a.box_dims.as_ptr(),
            a.elem_strides.as_ptr(),
        );
        let [il, sw, l2, oob] = a.modes;
        // SAFETY: one vendor call. `map` is a writable, 64-byte-aligned 128-byte buffer (one `CUtensorMap`); each array
        // has at least `rank` (strides: `rank - 1`) entries, since `rank <= 5`; the driver reads only those and writes
        // only `map`. The address is passed as a value: the encoder records it and does not dereference it.
        let r = unsafe {
            (self.encode)(
                &mut map,
                a.dtype,
                a.rank,
                a.addr as *mut c_void,
                d,
                s,
                b,
                e,
                il,
                sw,
                l2,
                oob,
            )
        };
        VendorError::check(r).map(|()| map.0)
    }
}
