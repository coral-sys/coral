//! Host memory for one copy and the ring that sends it (`HostPages`, `Ring`), on a fake driver
//! whose copies run as late as they may: a copy reads its bytes only when the host waits for an
//! event recorded behind it, or for its stream.
use super::*;
use crate::mem::blocks::PAGE;
use crate::{DriverCalls, HostPages, Ring};
use std::cell::RefCell;

/// What the driver has queued, in order: a copy (to, from, bytes), or an event's record.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Queued {
    Copy(usize, usize, usize),
    Event(usize),
}

thread_local! {
    /// The work that is queued and has not run.
    static QUEUE: RefCell<Vec<Queued>> = const { RefCell::new(Vec::new()) };
    /// Every copy (`C`, its byte count) and every host wait for an event (`W`, the event), in
    /// order.
    static LOG: RefCell<Vec<(char, usize)>> = const { RefCell::new(Vec::new()) };
    /// How many more copies the driver takes before it refuses one.
    static REFUSE: RefCell<usize> = const { RefCell::new(usize::MAX) };
}

/// Runs the queue up to the last record of `event`, or all of it for `None`.
fn run_until(event: Option<usize>) {
    let ready = QUEUE.with_borrow_mut(|q| {
        let n = event.map_or(q.len(), |e| {
            q.iter()
                .rposition(|x| *x == Queued::Event(e))
                .map_or(0, |at| at + 1)
        });
        q.drain(..n).collect::<Vec<_>>()
    });
    for one in ready {
        if let Queued::Copy(to, from, n) = one {
            // SAFETY: `copy_raw` let only live allocations through: the card's memory of the test and a piece of the ring.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n) };
        }
    }
}

fn late() -> CoreSyms {
    unsafe extern "C" fn copy(
        to: Handle,
        from: *const c_void,
        n: usize,
        _: c_int,
        _: Handle,
    ) -> c_int {
        let left = REFUSE.with_borrow_mut(|r| std::mem::replace(r, r.wrapping_sub(1)));
        if left == 0 {
            return 7;
        }
        LOG.with_borrow_mut(|l| l.push(('C', n)));
        QUEUE.with_borrow_mut(|q| q.push(Queued::Copy(to as usize, from as usize, n)));
        0
    }
    unsafe extern "C" fn event(e: *mut Handle, _: c_uint) -> c_int {
        static NEXT: AtomicUsize = AtomicUsize::new(0x100);
        unsafe { *e = NEXT.fetch_add(1, SeqCst) as Handle };
        0
    }
    unsafe extern "C" fn record(e: Handle, _: Handle) -> c_int {
        QUEUE.with_borrow_mut(|q| q.push(Queued::Event(e as usize)));
        0
    }
    unsafe extern "C" fn wait(e: Handle) -> c_int {
        LOG.with_borrow_mut(|l| l.push(('W', e as usize)));
        run_until(Some(e as usize));
        0
    }
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        run_until(None);
        0
    }
    CoreSyms {
        memcpy: copy,
        event_create_with_flags: event,
        event_record: record,
        event_synchronize: wait,
        stream_synchronize: sync,
        ..fake()
    }
}

/// A runtime on that driver, and `len` bytes of its GPU's memory.
fn card(len: usize) -> (DriverRuntime, DeviceBuffer) {
    // SAFETY: the fakes keep to their signatures.
    let rt = unsafe { DriverRuntime::new(late(), vec![], 0) }.unwrap();
    let at = Box::into_raw(vec![0xEEu8; len].into_boxed_slice()).cast();
    // SAFETY: a live allocation that nobody else has; the fake's `free` frees nothing.
    let to = unsafe { DeviceBuffer::from_raw(&rt, at, len) };
    (rt, to)
}

/// What the GPU's memory holds once everything queued has run.
fn held(to: &DeviceBuffer) -> Vec<u8> {
    run_until(None);
    // SAFETY: the allocation of `card`, of so many bytes.
    unsafe { std::slice::from_raw_parts(to.as_raw().cast::<u8>(), to.len()) }.to_vec()
}

/// `len` nonzero bytes that vary with the offset and with `seed`, so misplaced bytes and another
/// buffer's bytes show.
fn bytes(seed: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            (i.wrapping_mul(31) ^ (i >> 8) ^ (i >> 16) ^ seed.wrapping_mul(97)).to_le_bytes()[0] | 1
        })
        .collect()
}

fn filled(from: &[u8]) -> HostPages {
    let mut p = HostPages::new(from.len()).unwrap();
    p.bytes_mut().copy_from_slice(from);
    p
}

/// How many pages of `p` are in memory, as Linux tells it (`mincore`). That call covers this range
/// alone, while a line of `/proc/self/smaps` can cover a neighbour too, since Linux merges mappings
/// that touch.
fn in_memory(p: &HostPages) -> usize {
    pages_in_memory(p.bytes().as_ptr(), p.bytes().len())
}

/// [`in_memory`] for the `len` bytes at `at`, a live mapping.
fn pages_in_memory(at: *const u8, len: usize) -> usize {
    extern "C" {
        // `<sys/mman.h>`.
        fn mincore(at: *mut c_void, len: usize, there: *mut u8) -> c_int;
    }
    let mut there = vec![0u8; len.div_ceil(PAGE)];
    // SAFETY: the call reads no byte of the range, a live mapping, and writes a byte a page into `there`.
    let said = unsafe { mincore(at.cast_mut().cast(), len, there.as_mut_ptr()) };
    assert_eq!(said, 0, "mincore refused the range");
    there.iter().filter(|t| **t & 1 == 1).count()
}

/// **Every byte of every buffer reaches its place on the GPU, though each copy reads its piece as
/// late as it may.** Buffers of many lengths go through rings of several shapes, one after the
/// other: more than the ring holds, one byte more or less than a piece, a single byte. No copy is
/// longer than a piece, and the host waits for a piece only once all of them have been used.
/// Planted in the ring's own code, each fails this test: a piece written before its last copy ended
/// (mutant `M-ffi-common-ring-piece-too-early`), a last piece a byte short
/// (`M-ffi-common-ring-last-byte-lost`), a piece at its neighbour's place
/// (`M-ffi-common-ring-at-the-neighbour`), pages that go back before their bytes are in the ring
/// (`M-ffi-common-ring-pages-first`).
#[test]
fn a_ring_brings_every_byte_to_its_place_under_late_copies() {
    for (pieces, hands) in [(1, 1), (3, 1), (4, 2), (5, 2), (8, 4), (2, 4)] {
        let lens = [
            9 * PAGE,
            1,
            PAGE - 1,
            PAGE,
            PAGE + 1,
            23 * PAGE + 5,
            2 * PAGE,
            8 * PAGE - 1,
        ];
        let (mut rt, to) = card(lens.iter().sum());
        let mut ring = Ring::new(&mut rt, (pieces, PAGE), hands, 0).unwrap();
        let (mut want, mut copies) = (vec![], vec![]);
        LOG.take();
        for (seed, len) in lens.into_iter().enumerate() {
            let from = bytes(seed, len);
            let mut p = filled(&from);
            ring.send(&mut rt, 0, to.addr() + want.len() as u64, &mut p)
                .unwrap();
            want.extend(from);
            copies.extend((0..len.div_ceil(PAGE)).map(|i| PAGE.min(len - i * PAGE)));
        }
        let log = LOG.take();
        let seen: Vec<_> = log.iter().filter(|c| c.0 == 'C').map(|c| c.1).collect();
        assert_eq!(
            seen, copies,
            "a copy a piece, the last as long as what is left"
        );
        assert_eq!(
            log.iter().filter(|c| c.0 == 'W').count(),
            copies.len() - pieces,
            "a wait for each piece that is used again"
        );
        assert!(
            log[..pieces.min(9)].iter().all(|c| c.0 == 'C'),
            "none before all were used"
        );
        assert!(
            held(&to) == want,
            "the card holds other bytes: {pieces} pieces, {hands} threads"
        );
    }
}

/// **A buffer has memory only from its fill to the end of its send, and the same addresses
/// throughout**, by Linux's own account of the mapping. It can be filled and sent again. Planted:
/// pages that never go back (mutant `M-ffi-common-ring-keeps-the-pages`).
#[test]
fn a_buffer_has_memory_only_between_its_fill_and_its_send() {
    const LEN: usize = 64 * PAGE;
    let (mut rt, to) = card(LEN);
    let mut ring = Ring::new(&mut rt, (4, 8 * PAGE), 2, 0).unwrap();
    let mut p = HostPages::new(LEN).unwrap();
    let at = p.addr();
    assert_eq!((p.bytes().len(), at % PAGE as u64), (LEN, 0));
    assert_eq!(in_memory(&p), 0, "addresses alone");
    for seed in [3, 4] {
        let from = bytes(seed, LEN);
        p.bytes_mut().copy_from_slice(&from);
        assert_eq!(
            in_memory(&p),
            LEN / PAGE,
            "control: a filled buffer is in memory"
        );
        ring.send(&mut rt, 0, to.addr(), &mut p).unwrap();
        assert_eq!(
            (in_memory(&p), p.addr()),
            (0, at),
            "its pages went back before the send returned"
        );
        assert!(held(&to) == from);
    }
}

/// **A fill by several threads puts each byte at its place**: for a buffer shorter than one
/// thread's least part, of exactly one part, a byte more or less, of several parts, and too long
/// for one such part per thread. A source of another length is refused before a byte is written.
#[test]
fn a_fill_by_threads_puts_every_byte_at_its_place() {
    for len in [
        1,
        PAGE + 1,
        (2 << 20) - 1,
        2 << 20,
        (2 << 20) + 1,
        (6 << 20) + 5,
        (17 << 20) + 3,
    ] {
        let from = bytes(5, len);
        let mut p = HostPages::new(len).unwrap();
        p.fill(&from);
        assert!(p.bytes() == from, "{len} bytes");
        let short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.fill(&from[1..])));
        assert!(
            short.is_err() && p.bytes() == from,
            "a byte too few, {len} bytes"
        );
    }
}

/// **The host never copies bytes inside a call to the driver**, so a time limit on a call does not
/// depend on how fast the host copies. The buffer's pages go back as their bytes are copied, and
/// none goes back within a call. A call holds the work of at most one group of pieces.
#[test]
fn the_host_copies_between_the_calls_to_the_driver() {
    struct Looks<'a>(&'a mut DriverRuntime, *const u8, Vec<(usize, usize, usize)>);
    impl DriverCalls for Looks<'_> {
        fn call<T>(
            &mut self,
            call: impl FnOnce(&mut DriverRuntime) -> Result<T, VendorError>,
        ) -> Result<T, VendorError> {
            let (before, had) = (pages_in_memory(self.1, 9 * PAGE), LOG.with_borrow(Vec::len));
            let r = call(self.0);
            self.2.push((
                before,
                pages_in_memory(self.1, 9 * PAGE),
                LOG.with_borrow(Vec::len) - had,
            ));
            r
        }
    }
    let (mut rt, to) = card(9 * PAGE);
    let mut ring = Ring::new(&mut rt, (4, PAGE), 2, 0).unwrap();
    let mut p = filled(&bytes(2, 9 * PAGE));
    let mut looks = Looks(&mut rt, p.bytes().as_ptr(), vec![]);
    LOG.take();
    ring.send(&mut looks, 0, to.addr(), &mut p).unwrap();
    let seen = looks.2;
    assert!(
        seen.iter().all(|(before, after, _)| before == after),
        "the host copied within a call: {seen:?}"
    );
    assert!(
        seen.iter().all(|(.., did)| *did <= 2),
        "more than a group in one call: {seen:?}"
    );
    assert_eq!(
        (seen[0].0, seen[seen.len() - 1].1),
        (9, 0),
        "control: all pages went, between calls"
    );
}

/// **A refused send changes nothing; a send that fails midway is the ring's last.** Refused before
/// the first copy, with the buffer unchanged: a destination that is not the runtime's device
/// memory, or that is one byte too short. A copy that the driver refuses midway is an error, and so
/// is every later send, since a piece may be under a copy that no event covers. No ring is made
/// without a piece or a thread, or with pieces that are not whole pages, and no buffer is empty.
#[test]
fn a_ring_refuses_what_it_cannot_send_and_ends_with_a_failed_copy() {
    let (mut rt, to) = card(4 * PAGE);
    for ((pieces, size), hands) in [
        ((0, PAGE), 1),
        ((1, PAGE), 0),
        ((1, PAGE + 1), 1),
        ((1, 0), 1),
    ] {
        assert_eq!(
            Ring::new(&mut rt, (pieces, size), hands, 0).err(),
            Some(VendorError::INVALID_VALUE)
        );
    }
    assert_eq!(HostPages::new(0).err(), Some(VendorError::INVALID_VALUE));
    let mut ring = Ring::new(&mut rt, (2, PAGE), 2, 0).unwrap();
    let from = bytes(1, 4 * PAGE);
    let mut p = filled(&from);
    let at = to.addr();
    LOG.take();
    for wrong in [at + 1, 0x10] {
        assert_eq!(
            ring.send(&mut rt, 0, wrong, &mut p).err(),
            Some(VendorError::INVALID_VALUE)
        );
        assert!(
            LOG.take().is_empty() && p.bytes() == from,
            "nothing went out, and the buffer is as it was"
        );
    }
    ring.send(&mut rt, 0, at, &mut p).unwrap();
    assert!(held(&to) == from, "control: it sends after a refusal");
    p.bytes_mut().copy_from_slice(&from);
    REFUSE.replace(2);
    assert_eq!(
        ring.send(&mut rt, 0, at, &mut p).err().map(|e| e.code()),
        Some(7),
        "the driver's own code"
    );
    REFUSE.replace(usize::MAX);
    LOG.take();
    assert_eq!(
        ring.send(&mut rt, 0, at, &mut p).err(),
        Some(VendorError::INVALID_VALUE)
    );
    assert!(LOG.take().is_empty(), "nothing more goes out");
}

/// **A ring given back while nothing runs frees its memory at once**; a dropped one keeps it until
/// its runtime's teardown, since a copy may still read it.
#[test]
fn a_ring_frees_its_memory_only_while_nothing_runs() {
    static FREED: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn free(_: Handle) -> c_int {
        FREED.fetch_add(1, SeqCst);
        0
    }
    let size = crate::mem::blocks::BLOCK;
    // SAFETY: the fakes keep to their signatures.
    let mut rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                host_free: free,
                ..late()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    let [given, dropped] = [(); 2].map(|()| Ring::new(&mut rt, (2, size), 1, 0).unwrap());
    drop(dropped);
    assert_eq!(FREED.load(SeqCst), 0);
    given.give_back(&mut rt.idle().unwrap());
    assert_eq!(
        FREED.load(SeqCst),
        2,
        "the two pieces of the one that was given back"
    );
    drop(rt);
    assert_eq!(FREED.load(SeqCst), 4);
}
