//! **New device memory holds zeros before anybody has its address** ([`DriverRuntime::malloc`]).
//! The fake driver hands out memory that still holds another process's bytes, and it carries out a
//! `memset_async` only when its stream is waited for, as a GPU may. Without the call, or without
//! the wait, the bytes are still the other process's.
use super::*;
use std::cell::RefCell;

/// The size of the one allocation in bytes, and the byte that another process left in all of it.
const LEN: usize = 4096;
const OTHERS: u8 = 0xA5;

thread_local! {
    /// The memory that the fake driver allocated last.
    static MEMORY: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// The memsets that wait for their stream: the stream, the first address, the byte to write and
    /// the byte count.
    static ASKED: RefCell<Vec<(usize, usize, u8, usize)>> = const { RefCell::new(Vec::new()) };
    /// The calls, in order.
    static CALLS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

fn called(what: &'static str) {
    CALLS.with_borrow_mut(|c| c.push(what));
}

unsafe extern "C" fn malloc(p: *mut Handle, len: usize) -> c_int {
    called("malloc");
    MEMORY.with_borrow_mut(|m| {
        *m = vec![OTHERS; len];
        unsafe { *p = m.as_mut_ptr().cast() };
    });
    0
}
unsafe extern "C" fn memset(p: Handle, byte: c_int, len: usize, stream: Handle) -> c_int {
    called("memset");
    ASKED.with_borrow_mut(|a| a.push((stream.addr(), p.addr(), byte.to_le_bytes()[0], len)));
    0
}
unsafe extern "C" fn wait(stream: Handle) -> c_int {
    called("wait");
    ASKED.with_borrow_mut(|a| {
        for (_, at, byte, len) in a.extract_if(.., |x| x.0 == stream.addr()) {
            MEMORY.with_borrow_mut(|m| {
                assert_eq!(
                    (at, len <= m.len()),
                    (m.as_ptr().addr(), true),
                    "bytes of no allocation"
                );
                m[..len].fill(byte);
            });
        }
    });
    0
}
unsafe extern "C" fn free(_: Handle) -> c_int {
    called("free");
    0
}
/// Every stream has its own address, so a wait for another stream leaves a memset undone.
unsafe extern "C" fn stream(p: *mut Handle, _: c_uint) -> c_int {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    unsafe { *p = std::ptr::without_provenance_mut(0x100 * NEXT.fetch_add(1, SeqCst)) };
    0
}
unsafe extern "C" fn fails(_: Handle) -> c_int {
    called("wait");
    999
}
unsafe extern "C" fn sets_nothing(_: Handle, _: c_int, _: usize, _: Handle) -> c_int {
    called("memset");
    999
}

fn syms() -> CoreSyms {
    CoreSyms {
        malloc,
        memset_async: memset,
        stream_synchronize: wait,
        free,
        stream_create_with_flags: stream,
        ..fake()
    }
}

/// The calls since this was last asked.
fn calls() -> Vec<&'static str> {
    CALLS.with_borrow_mut(std::mem::take)
}

#[test]
fn new_memory_holds_zeros_when_its_address_is_told() {
    let rt = unsafe { DriverRuntime::new(syms(), vec![], 0) }.unwrap();
    calls();
    let b = rt.malloc(LEN).unwrap();
    assert_eq!(calls(), ["malloc", "memset", "wait"]);
    MEMORY.with_borrow(|m| {
        assert_eq!((b.addr(), m.len()), (m.as_ptr().addr() as u64, LEN));
        let left = m.iter().filter(|x| **x != 0).count();
        assert_eq!(left, 0, "bytes that another process left");
    });
}

/// Nobody gets memory that was not set: the caller gets an error and no address. The memory is
/// freed at the runtime's teardown, unless teardown's own wait fails too: then it is leaked.
#[test]
fn memory_that_was_not_set_is_given_to_nobody() {
    for (what, syms, asked) in [
        (
            "no memset",
            CoreSyms {
                memset_async: sets_nothing,
                ..syms()
            },
            &["malloc", "memset"][..],
        ),
        (
            "no end of it",
            CoreSyms {
                stream_synchronize: fails,
                ..syms()
            },
            &["malloc", "memset", "wait"],
        ),
    ] {
        let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
        calls();
        assert_eq!(rt.malloc(LEN).err().map(|e| e.code()), Some(999), "{what}");
        assert_eq!(calls(), asked, "{what}");
        drop(rt);
        // If a wait fails, the runtime does not free memory that may be in use.
        assert_eq!(calls().contains(&"free"), what == "no memset", "{what}");
    }
}

/// While a capture is open, the memset would go into the graph and no wait is allowed, so no memory
/// is given.
#[test]
fn no_memory_is_given_while_a_capture_is_open() {
    let mut rt = unsafe { DriverRuntime::new(syms(), vec![], 0) }.unwrap();
    assert_eq!(status_of(rt.begin_capture()), 0);
    calls();
    assert_eq!(rt.malloc(LEN).err(), Some(VendorError::INVALID_VALUE));
    assert_eq!(calls(), [""; 0]);
}
