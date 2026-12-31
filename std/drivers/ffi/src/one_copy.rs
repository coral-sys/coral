//! **Host memory for one copy** ([`HostPages`]) **and the pinned ring that sends it** ([`Ring`]). A
//! server's load buffer has addresses from the moment it is made, but memory only from a fill to
//! the end of the send that follows. So a load holds one buffer and the ring, not a second copy of
//! every weight.
//!
//! The ring is a few pieces of mapped pinned memory ([`MappedHostAlloc`]), each with an event of
//! its own. A send writes the buffer's bytes into them, one thread per piece, and queues each
//! piece's copy with its event recorded behind it. A piece is written again only once that event
//! has completed. The buffer's pages go back to the machine as soon as their bytes are in the ring,
//! so no copy ever names the buffer itself.
use std::ffi::{c_int, c_void};

use crate::mem::{EventHandle, MappedHostAlloc, RawAddr};
use crate::runtime::{Idle, DriverRuntime};
use crate::VendorError;
use crate::checks::book::RingBook;

extern "C" {
    // `<sys/mman.h>`.
    fn mmap(
        at: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
    fn munmap(at: *mut c_void, len: usize) -> c_int;
    fn madvise(at: *mut c_void, len: usize, advice: c_int) -> c_int;
}
/// `PROT_READ | PROT_WRITE`.
const READ_WRITE: c_int = 1 | 2;
/// `MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE`: zeros private to this process, with no page in
/// memory before it is written.
const ADDRESSES_ALONE: c_int = 0x2 | 0x20 | 0x4000;
/// `MADV_DONTNEED`: the pages go at once, and the next read of them gives zeros.
const NOT_NEEDED: c_int = 4;
/// The least that one thread fills. `FILLERS` is the most threads that fill at once.
const PART: usize = 2 << 20;
const FILLERS: usize = 8;

/// **Addresses of this process, with memory only where they were written since the pages last went
/// back.** The driver does not know the buffer: no copy names it, and a [`Ring`] sends its bytes.
pub struct HostPages {
    at: *mut u8,
    len: usize,
}

// SAFETY: a mapping that this value alone owns, usable from any thread.
unsafe impl Send for HostPages {}

impl HostPages {
    /// `len` bytes of addresses that read as zeros, with no page in memory. Linux is not asked for
    /// large pages (`MADV_HUGEPAGE`): where a machine's free memory is fragmented, a thread that
    /// writes there waits while Linux compacts it.
    ///
    /// # Errors
    /// `INVALID_VALUE` for a length of 0, or when Linux cannot map that many addresses.
    pub fn new(len: usize) -> Result<Self, VendorError> {
        // SAFETY: a new mapping at an address that Linux chooses; it changes no other. Linux refuses a length of 0.
        let at = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                READ_WRITE,
                ADDRESSES_ALONE,
                -1,
                0,
            )
        };
        // `MAP_FAILED` is the last address.
        if at.addr() == usize::MAX {
            return Err(VendorError::INVALID_VALUE);
        }
        Ok(HostPages { at: at.cast(), len })
    }

    /// The address of byte 0.
    pub fn addr(&self) -> u64 {
        self.at.expose_provenance() as u64
    }

    /// The bytes.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping has `len` readable bytes, every one a zero or what was written, and
        // lives as long as this value, which alone writes it.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }

    /// **Copies `bytes`, as many as the buffer has, into it**, each to its place. Several threads
    /// write a part each: every fill of a load writes pages that are not in memory yet, and making
    /// those pages takes a thread longer than copying the bytes.
    ///
    /// # Panics
    /// When `bytes` has another length; nothing is written then.
    pub fn fill(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.len, "a buffer of another length");
        let part = self.len.div_ceil(FILLERS).next_multiple_of(PART);
        std::thread::scope(|threads| {
            for (to, from) in self.bytes_mut().chunks_mut(part).zip(bytes.chunks(part)) {
                threads.spawn(move || to.copy_from_slice(from));
            }
        });
    }

    /// The bytes, for writing.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `bytes`, and nobody else has a reference while this one lives.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}

impl Drop for HostPages {
    fn drop(&mut self) {
        // SAFETY: the mapping that `new` made, which ends here once. No copy names it, so none can still read it.
        unsafe { munmap(self.at.cast(), self.len) };
    }
}

/// Gives the pages of `part` back to the machine; its bytes read as zeros from here on. This is a
/// hint: if Linux keeps the pages, the bytes stay valid and the memory is only not freed.
///
/// # Safety
/// `part` begins at a page of a [`HostPages`], and ends at one or at that value's last byte.
unsafe fn let_go(part: &mut [u8]) {
    // SAFETY: whole pages of a private mapping without a file, which `part` alone can reach: zeros are as good bytes as any.
    unsafe { madvise(part.as_mut_ptr().cast(), part.len(), NOT_NEEDED) };
}

/// **Who makes a send's calls to the driver**, a few at a time: the waits for a group of pieces,
/// then their copies. Between the two the host copies bytes, for as long as that takes, so an
/// implementation that puts a time limit on each call does not count the host's own work in it.
pub trait DriverCalls {
    /// Makes `call` on the runtime and returns its result.
    ///
    /// # Errors
    /// The call's own error, or why it was not made.
    fn call<T>(
        &mut self,
        call: impl FnOnce(&mut DriverRuntime) -> Result<T, VendorError>,
    ) -> Result<T, VendorError>;
}

/// Makes each call directly, without a limit.
impl DriverCalls for DriverRuntime {
    fn call<T>(
        &mut self,
        call: impl FnOnce(&mut DriverRuntime) -> Result<T, VendorError>,
    ) -> Result<T, VendorError> {
        call(self)
    }
}

/// One piece: its memory, the event behind its last copy, and whether it was ever sent.
struct Piece {
    mem: MappedHostAlloc,
    done: EventHandle,
    sent: bool,
}

/// **The pinned pieces that a load's bytes go through**, of one runtime.
pub struct Ring {
    pieces: Vec<Piece>,
    /// Whose turn it is, and whether a send did not finish: then a copy that no event covers may
    /// still be using a piece, and nothing is sent any more.
    book: RingBook,
}

impl Ring {
    /// `pieces` pieces of `size` bytes, filled by `hands` threads at a time, each with an event
    /// made with `flags`.
    ///
    /// # Errors
    /// `INVALID_VALUE` for no piece, no thread or a size that is not whole pages; otherwise the
    /// driver's refusal of the memory or of an event.
    pub fn new(
        rt: &mut DriverRuntime,
        (pieces, size): (usize, usize),
        hands: usize,
        flags: u32,
    ) -> Result<Self, VendorError> {
        let book = RingBook::new(pieces, size, hands)
            .filter(|_| size % crate::mem::blocks::PAGE == 0)
            .ok_or(VendorError::INVALID_VALUE)?;
        let make = |_| {
            Ok(Piece {
                mem: rt.host_alloc_mapped(size)?,
                done: rt.event_create(flags)?,
                sent: false,
            })
        };
        Ok(Ring {
            pieces: (0..pieces).map(make).collect::<Result<_, VendorError>>()?,
            book,
        })
    }

    /// **Send all bytes of `from` to the device address `to` on stream `s`, and give its pages
    /// back.** It returns once every byte is in the ring and each piece's copy is queued with its
    /// event behind it; it waits on the host for a piece whose last copy still runs. What is queued
    /// on `s` later runs behind the last copy. `driver` makes the calls, none of which copies a
    /// byte on the host.
    ///
    /// # Errors
    /// `INVALID_VALUE`, with nothing sent and `from` as it was, when `to` is not that much device
    /// memory of the runtime or an earlier send failed. Any failure after that, whatever its code,
    /// may leave copies queued and bytes of `from` gone, and the ring sends nothing more.
    pub fn send(
        &mut self,
        driver: &mut impl DriverCalls,
        s: u32,
        to: u64,
        from: &mut HostPages,
    ) -> Result<(), VendorError> {
        if !driver.call(|rt| Ok(rt.covers_device(to, from.len as u64)))? || !self.book.begin() {
            return Err(VendorError::INVALID_VALUE);
        }
        let size = self.book.piece_bytes();
        let mut to = to;
        let mut left = from.bytes_mut();
        while !left.is_empty() {
            let turn = self.book.turn(left.len());
            let group = &mut self.pieces[turn.first..turn.first + turn.count];
            let (now, later) = left.split_at_mut(turn.bytes);
            left = later;
            driver.call(|rt| {
                for piece in group.iter().filter(|p| p.sent) {
                    rt.event_sync(piece.done)?;
                }
                Ok(())
            })?;
            std::thread::scope(|threads| {
                for (piece, part) in group.iter_mut().zip(now.chunks_mut(size)) {
                    threads.spawn(move || {
                        piece.mem.write(0, part);
                        // SAFETY: `part` begins a multiple of `size`, whole pages, behind the
                        // mapping's first byte, and only the last part is shorter than that.
                        unsafe { let_go(part) };
                    });
                }
            });
            driver.call(|rt| {
                for (piece, part) in group.iter_mut().zip(now.chunks(size)) {
                    rt.copy_raw(
                        s,
                        RawAddr::Device(to),
                        RawAddr::MappedHost(piece.mem.dev_addr()),
                        part.len(),
                    )?;
                    rt.event_record_on(s, piece.done)?;
                    piece.sent = true;
                    to += part.len() as u64;
                }
                Ok(())
            })?;
            self.book.sent(turn.count);
        }
        self.book.finish();
        Ok(())
    }

    /// **Ends the ring while nothing runs**: its memory goes back to the driver at once
    /// ([`Idle::give_back`]), except the block that the runtime is still cutting; its events end
    /// with the runtime. A ring that is only dropped keeps its memory until then too.
    pub fn give_back(self, idle: &mut Idle<'_>) {
        for piece in self.pieces {
            idle.give_back(piece.mem);
        }
    }
}
