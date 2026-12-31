//! **Where the fakes' memory lies**: allocations of one GPU stand end to end, in the order in which
//! they were made, and the pinned host's likewise on a ground of their own.
//!
//! A driver may do that, and does: two buffers whose sizes are whole numbers of its grain can
//! touch. So whoever takes two buffers that touch for one, and copies over the border between them,
//! does it here too, where the copy is refused ([`crate::recorder`]). The grain here is 256 bytes,
//! the least that the backend asks of a base; a larger one, as AMD's pages, lets fewer buffers
//! touch.
//!
//! An address is given once in the life of a process: freed memory goes back to the system, and its
//! place stays empty. So an address that is kept past the free names nothing, and memory is all
//! zeros when it is given.
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;

/// Whose memory it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Whose {
    /// The GPU of this number.
    Gpu(c_int),
    /// The host's, pinned.
    Host,
}

/// The least number of bytes between two bases.
const GRAIN: usize = 256;
const PAGE: usize = 4096;
/// How many addresses are asked of the system at once: a terabyte, which costs nothing before it is
/// written.
const GROUND: usize = 1 << 40;

extern "C" {
    // `<sys/mman.h>` of Linux.
    fn mmap(
        at: *mut c_void,
        len: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn madvise(at: *mut c_void, len: usize, advice: c_int) -> c_int;
}
/// `PROT_READ | PROT_WRITE`.
const READ_WRITE: c_int = 1 | 2;
/// `MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE`: zeros that take no memory before they are
/// written, and are not held against the machine's.
const ZEROS: c_int = 0x02 | 0x20 | 0x4000;
/// `MADV_DONTNEED`: the pages go back.
const NOT_NEEDED: c_int = 4;

/// The addresses that are left of each owner's ground: the next one, and the end.
static LEFT: Mutex<BTreeMap<Whose, (usize, usize)>> = Mutex::new(BTreeMap::new());

/// The bytes that an allocation of `len` takes up: whole grains.
fn whole(len: usize) -> Option<usize> {
    len.max(1).checked_next_multiple_of(GRAIN)
}

/// **`len` bytes of zeros of `whose`, right after the ones given before.** `None`: the system gives
/// no addresses.
pub(crate) fn take(whose: Whose, len: usize) -> Option<*mut u8> {
    let size = whole(len)?;
    let mut left = LEFT.lock().ok()?;
    let (at, end) = left.get(&whose).copied().unwrap_or((0, 0));
    let (at, end) = if size <= end - at {
        (at, end)
    } else {
        // A page is left over at the end, so that no two grounds touch.
        let asked = size
            .checked_next_multiple_of(PAGE)?
            .checked_add(PAGE)?
            .max(GROUND);
        // SAFETY: a new mapping at an address of the system's choice, over none that is there.
        let new = unsafe { mmap(std::ptr::null_mut(), asked, READ_WRITE, ZEROS, -1, 0) };
        // `MAP_FAILED` is the address -1.
        if new.is_null() || new as isize == -1 {
            return None;
        }
        (new as usize, new as usize + asked - PAGE)
    };
    left.insert(whose, (at + size, end));
    Some(at as *mut u8)
}

/// Gives the memory of an allocation back, but for a page that it shares with a neighbour. Its
/// addresses are given to nobody again.
///
/// # Safety
/// [`take`] gave `at` for `len` bytes, and nobody uses them any more.
pub(crate) unsafe fn give_back(at: u64, len: usize) {
    let (Ok(at), Some(size)) = (usize::try_from(at), whole(len)) else {
        return;
    };
    let (from, to) = (at.next_multiple_of(PAGE), (at + size) / PAGE * PAGE);
    if from < to {
        // SAFETY: whole pages of one allocation, which the caller says that nobody uses. If the system keeps them, they are kept.
        let _kept = unsafe { madvise(from as *mut c_void, to - from, NOT_NEEDED) };
    }
}
