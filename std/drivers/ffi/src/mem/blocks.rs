//! **Mapped pinned host memory, cut from blocks** ([`Cut`]): the driver is asked for [`BLOCK`]
//! bytes at a time, and each allocation is the next range of the block. One driver call per
//! allocation would not do: the kernel limits a process's mappings (65,530 by default), and a host
//! cache can need a hundred thousand small allocations.
//!
//! Two allocations of one block share no page of [`PAGE`] bytes, so a host store into one and a
//! copy into the other are never in the same cache line. No byte is given out twice: a cut only
//! moves forward. So a block's memory comes back once, when the last allocation cut from it is
//! dropped and its runtime cuts no more from it. If every one of them was given back while nothing
//! ran (`Idle::give_back`), the driver gets the block back at once. If one was only dropped, a copy
//! may still use it, so the block is released as every dropped allocation is
//! (`DeviceFree::release`).
//!
//! **Each block is locked in the host's memory** ([`keep_in_memory`]). Pinning alone does not
//! ensure that: the memory that ROCm hands out can still be swapped out by Linux, and ROCm stops
//! all work of the process on the GPU when one of its pages goes. On a full memory node Linux swaps
//! such pages out; bringing them back pushes out others, and the GPU stands still for as long as
//! the node stays full. A locked page is never swapped out.
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::DeviceFree;

/// The bytes that the driver is asked for at a time. An allocation this long or longer gets a block
/// of its own length.
pub(crate) const BLOCK: usize = 64 << 20;
/// Every allocation begins at a multiple of this many bytes from the start of its block.
pub const PAGE: usize = 4096;

/// **A block that the driver gave**: mapped pinned host memory, released once, when its last owner
/// is dropped.
pub(crate) struct Block {
    pub(crate) ptr: *mut u8,
    /// The device address of byte 0.
    pub(crate) dev: u64,
    /// The issuing runtime's free state, which frees it.
    pub(crate) owner: Arc<DeviceFree>,
    /// Whether an allocation of it was only dropped, not given back, so that queued work may still
    /// use its bytes.
    pub(crate) dropped: AtomicBool,
}

// SAFETY: an owned allocation, usable from any host thread; a shared `Block` gives
// its two addresses and nothing else, and whoever has a range of it reads and writes that range
// alone; `DeviceFree` is `Send + Sync`.
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl Drop for Block {
    fn drop(&mut self) {
        self.owner.live.release_whole(self.dev);
        let (ptr, free) = (self.ptr.cast(), self.owner.host_free);
        if self.dropped.load(Ordering::Acquire) {
            self.owner.release(ptr, self.dev, free);
        } else {
            // SAFETY: a live allocation of the driver, whose last owner ends here. Each range of it
            // that was given out came back through `Idle::give_back`, while nothing ran, and `Cut`
            // gives out no more of it.
            unsafe { self.owner.give_back(ptr, free) };
        }
    }
}

/// `MLOCK_ONFAULT`: pages that are in memory are locked at once, and any other as soon as it is
/// brought in. The lock itself brings none in.
const AS_THEY_COME: c_uint = 1;

/// **Asks Linux to keep `len` bytes at `at` in memory until they are given back**, and says whether
/// Linux agreed. It is a hint to the machine, on which nothing proved rests. Linux refuses when the
/// process may lock no more memory (`ulimit -l`); the memory is still valid then. For a driver that
/// itself keeps the pages in memory the lock changes nothing.
pub(crate) fn keep_in_memory(at: *const u8, len: usize) -> bool {
    extern "C" {
        // `<sys/mman.h>`.
        fn mlock2(at: *const c_void, len: usize, flags: c_uint) -> c_int;
    }
    #[cfg(test)]
    ASKED.with_borrow_mut(|asked| asked.push((at as usize, len)));
    // SAFETY: the call reads and writes no byte of the range and moves none. It asks for addresses
    // alone, and refuses a range that is not all mapped.
    unsafe { mlock2(at.cast(), len, AS_THEY_COME) == 0 }
}

#[cfg(test)]
thread_local! {
    /// What this thread asked Linux to keep, each address with its length. The tests' addresses are
    /// not all mapped, and a process may often lock less than a block, so the answer alone does not
    /// show that Linux was asked.
    pub(crate) static ASKED: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The block that is being cut, and how many of its bytes are given out; `None` before the first.
#[derive(Default)]
pub(crate) struct Cut(Option<(Arc<Block>, usize)>);

impl Cut {
    /// **The next `len` bytes**: the block that holds them, and where in it they begin. `make` asks
    /// the driver for a block of the given number of bytes.
    ///
    /// # Errors
    /// The error of `make`, when the driver gives no block. The block that is being cut stays.
    pub(crate) fn take<E>(
        &mut self,
        len: usize,
        make: impl FnOnce(usize) -> Result<Arc<Block>, E>,
    ) -> Result<(Arc<Block>, usize), E> {
        let make = |len| make(len).inspect(|block: &Arc<Block>| _ = keep_in_memory(block.ptr, len));
        if len >= BLOCK {
            return Ok((make(len)?, 0));
        }
        if let Some((block, given)) = &mut self.0 {
            let at = given.next_multiple_of(PAGE);
            if at + len <= BLOCK {
                *given = at + len;
                return Ok((Arc::clone(block), at));
            }
        }
        let block = make(BLOCK)?;
        self.0 = Some((Arc::clone(&block), len));
        Ok((block, 0))
    }
}
