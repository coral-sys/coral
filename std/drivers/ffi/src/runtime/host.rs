//! **Pinned host memory on the shared runtime** ([`MappedHostAlloc`]): each allocation is a range
//! of a block of page-locked memory. The block is freed at the teardown of the runtime that made
//! it, once all its ranges are dropped (`DeviceFree`), or before it once all were given back
//! ([`Idle::give_back`]).
use super::*;
use crate::mem::blocks::Block;
use std::sync::atomic::AtomicBool;

impl DriverRuntime {
    /// **`len` bytes of mapped pinned host memory**, cut from the runtime's blocks (`mem::blocks`),
    /// with the device address of byte 0. Refused before any vendor call for `len == 0` or while a
    /// capture is open, and when the driver gives no block. Its memory is freed at this runtime's
    /// teardown, or before it through [`crate::Idle::give_back`].
    pub fn host_alloc_mapped(&self, len: usize) -> Result<MappedHostAlloc, VendorError> {
        if len == 0 || self.is_capturing() {
            return Err(VendorError::INVALID_VALUE);
        }
        let (block, at) = lock(&self.cut).take(len, |bytes| self.host_block(bytes))?;
        // In range: `host_block` refused a block whose device addresses end past `u64::MAX`.
        let dev = block.dev + at as u64;
        self.device_free.live.hold(RawAddr::MappedHost(dev), len);
        // SAFETY: `at + len` is no more than the block's length (`Cut::take`), so the pointer stays
        // in the driver's allocation.
        let ptr = unsafe { block.ptr.add(at) };
        Ok(MappedHostAlloc {
            ptr,
            len,
            dev,
            device: self.device,
            block,
            given_back: false,
        })
    }

    /// A block of `len` bytes of page-locked memory with the mapped flag, 2 for both vendors, and
    /// the device pointer of byte 0. Refused when the vendor gives no memory; refused too, the
    /// memory freed, when it gives no device pointer, or one from which `len` bytes would run past
    /// the end of the address space.
    fn host_block(&self, len: usize) -> Result<Arc<Block>, VendorError> {
        self.bind_device()?;
        let mut ptr: Handle = std::ptr::null_mut();
        // SAFETY: one-pointer output.
        VendorError::check(unsafe {
            (self.sym.host_alloc)(&mut ptr, len, 2 | self.sym.host_alloc_policy_flag)
        })?;
        if ptr.is_null() {
            return Err(VendorError::INVALID_VALUE);
        }
        let mut dev: Handle = std::ptr::null_mut();
        // SAFETY: one-pointer output; `ptr` is the live mapped allocation just made.
        match VendorError::check(unsafe { (self.sym.host_get_device_pointer)(&mut dev, ptr, 0) }) {
            Ok(()) if !dev.is_null() && (dev as u64).checked_add(len as u64).is_some() => {
                self.device_free
                    .live
                    .hold_whole(RawAddr::MappedHost(dev as u64), len);
                Ok(Arc::new(Block {
                    ptr: ptr.cast(),
                    dev: dev as u64,
                    owner: self.device_free.clone(),
                    dropped: AtomicBool::new(false),
                }))
            }
            r => {
                let lookup = r.err().unwrap_or(VendorError::INVALID_VALUE);
                // Of two failures the larger code is returned.
                Err(match self.host_free(ptr) {
                    Err(freed) if freed.code() > lookup.code() => freed,
                    Err(_) | Ok(()) => lookup,
                })
            }
        }
    }

    /// Frees the block at `ptr`, which no other call frees; without the device current it leaks.
    fn host_free(&self, ptr: Handle) -> Result<(), VendorError> {
        self.bind_device()
            .inspect_err(|_| self.device_free.keep_claim())?;
        // SAFETY: `ptr` is a live pinned allocation of `host_block`, which hands it to nobody else.
        VendorError::check(self.device_free.ended(unsafe { (self.sym.host_free)(ptr) }))
    }
}
