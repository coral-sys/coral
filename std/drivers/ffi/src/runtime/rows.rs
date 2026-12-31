//! **One call of the driver for copies at an even distance** (`cuMemcpy3DAsync`), and device
//! buffers that stand so. Which copies they are is decided by checked code ([`rows_at_head`]); here
//! stands the call with the numbers that it gives, and nothing is worked out between the two.
use std::ffi::{c_int, c_void};

use super::{Handle, Status};
use crate::checks::read::TakenCopy;
use crate::checks::rows::{rows_at_head, SliceCopy};
use crate::{DeviceBuffer, DriverRuntime, RawAddr, VendorError};

/// One side of [`Copy3d`], as cuda.h has it. Row `y` of slice `z` begins at
/// `(z * height + y) * pitch` bytes from `host` or `device`, whichever `kind` names.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Copy3dSide {
    /// The first byte of a row, the first row, the first slice and the level of detail: each 0, as
    /// the address says where slice 0 begins.
    pub first: [usize; 4],
    /// `CUmemorytype`: 1 host, 2 device.
    pub kind: c_int,
    /// The host memory's address, null for device memory.
    pub host: *const c_void,
    /// The device memory's address, 0 for host memory.
    pub device: u64,
    /// No array.
    pub array: Handle,
    /// Null, as cuda.h asks.
    pub reserved: Handle,
    /// The bytes from row to row.
    pub pitch: usize,
    /// The rows from slice to slice.
    pub height: usize,
}

/// `CUDA_MEMCPY3D` (cuda.h): `depth` slices of `height` rows of `width` bytes each.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Copy3d {
    pub src: Copy3dSide,
    pub dst: Copy3dSide,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

/// `cuMemcpy3DAsync(copy, stream)`.
pub type Copy3dFn = unsafe extern "C" fn(*const Copy3d, Handle) -> Status;

impl Copy3dSide {
    fn of(at: RawAddr, pitch: usize, height: usize) -> Result<Copy3dSide, VendorError> {
        let (addr, host) = at.parts();
        let place = usize::try_from(addr).map_err(|_| VendorError::INVALID_VALUE)?;
        Ok(Copy3dSide {
            first: [0; 4],
            kind: if host { 1 } else { 2 },
            host: if host {
                std::ptr::with_exposed_provenance(place)
            } else {
                std::ptr::null()
            },
            device: if host { 0 } else { addr },
            array: std::ptr::null_mut(),
            reserved: std::ptr::null_mut(),
            pitch,
            height,
        })
    }
}

impl Copy3d {
    /// The numbers of `c`, each in its place.
    fn of(c: &SliceCopy) -> Result<Copy3d, VendorError> {
        Ok(Copy3d {
            src: Copy3dSide::of(c.src, c.width, c.src_rows)?,
            dst: Copy3dSide::of(c.dst, c.width, c.dst_rows)?,
            width: c.width,
            height: 1,
            depth: c.slices,
        })
    }
}

impl DriverRuntime {
    /// Whether copies at an even distance go by one call, so that device buffers are worth laying
    /// side by side ([`DriverRuntime::malloc_row`]).
    pub fn copies_rows(&self) -> bool {
        self.sym.memcpy_3d.is_some()
    }

    /// How many calls moved the slices of a copy in three dimensions so far: a probe on a card says
    /// by it that there were any.
    pub fn rows_sent(&self) -> u64 {
        self.rows_sent
    }

    /// **`count` device buffers of `len` bytes, side by side in one allocation of the driver**,
    /// each a buffer of its own ([`DriverRuntime::malloc`] says of their bytes). The driver gets
    /// the memory back once all of them were dropped.
    ///
    /// # Errors
    /// As [`DriverRuntime::malloc`]'s, and `INVALID_VALUE` for more bytes in all than an address
    /// can count.
    pub fn malloc_row(&self, len: usize, count: usize) -> Result<Vec<DeviceBuffer>, VendorError> {
        let all = len.checked_mul(count).ok_or(VendorError::INVALID_VALUE)?;
        Ok(self.malloc(all)?.into_parts(len))
    }

    /// Submit `pieces` on stream `s` in their order: those at the head that are the slices of one
    /// copy by one call, where the driver has it, else the first alone; then the rest. The caller
    /// has asked that no capture is open and that each piece `stands`.
    pub(super) fn copy_by_rows(&mut self, s: u32, pieces: &[TakenCopy]) -> Result<(), VendorError> {
        let mut left = pieces;
        while let Some((first, others)) = left.split_first() {
            let rows = self.sym.memcpy_3d.and_then(|call| {
                let wholes = self.device_free.live.wholes();
                rows_at_head(left, &wholes).map(|c| (call, c))
            });
            left = match rows {
                Some((call, c)) => {
                    self.copy_rows(s, call, &c)?;
                    left.get(c.slices..).unwrap_or_default()
                }
                None => {
                    self.copy_one(s, first)?;
                    others
                }
            };
        }
        Ok(())
    }

    /// The one call that moves the slices of `c`.
    fn copy_rows(&mut self, s: u32, call: Copy3dFn, c: &SliceCopy) -> Result<(), VendorError> {
        let st = self.copy_stream(s)?;
        let one = Copy3d::of(c)?;
        self.bind_device()?;
        // SAFETY: by the look's proof (`rows_at_head`) slice `z` of each side is the range of the `z`th copy, where cuda.h
        // has it begin, and no two targets meet. Each of those ranges was accepted (`piece`) and stays allocated while the
        // copy runs (`stands`, which the caller asked). `one` outlives the call, which reads it before it returns.
        VendorError::check(unsafe { call(&one, st) })?;
        self.rows_sent += 1;
        Ok(())
    }
}
