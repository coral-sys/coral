//! Pinned host memory: what `DriverRuntime::host_alloc_mapped` refuses before any vendor call; the
//! blocks that mapped allocations are cut from; and when a mapped buffer's memory is freed. One
//! that was dropped waits for its runtime's teardown and is freed there once; one given back
//! through `Idle` can be freed earlier.
use super::*;
use crate::mem::blocks::{BLOCK, PAGE};
use crate::RawAddr;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pinned memory of no bytes, and any while a capture is open, is refused with no vendor call.
/// Control: outside the capture one allocation reaches the vendor.
#[test]
fn host_memory_is_never_empty_and_not_made_during_a_capture() {
    static ALLOCS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn alloc(p: *mut Handle, len: usize, _: c_uint) -> c_int {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        unsafe { *p = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast() }
        0
    }
    let syms = CoreSyms {
        host_alloc: alloc,
        ..fake()
    };
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let refused = Some(VendorError::INVALID_VALUE);
    assert_eq!(rt.host_alloc_mapped(0).err(), refused);
    assert_eq!(status_of(rt.begin_capture()), 0);
    assert_eq!(rt.host_alloc_mapped(8).err(), refused);
    assert_eq!(ALLOCS.load(Ordering::SeqCst), 0, "no vendor call");
    assert_eq!(end_ok(&mut rt), 0);
    assert_eq!(rt.host_alloc_mapped(8).map(|m| m.len()), Ok(8));
    assert_eq!(ALLOCS.load(Ordering::SeqCst), 1);
}

/// **Every call for pinned memory passes the vendor's memory-policy flag** beside the mapped one.
/// For a vendor without such a flag, the call passes the mapped one alone.
#[test]
fn each_call_for_pinned_memory_has_the_policys_flag() {
    static FLAGS: Mutex<Vec<c_uint>> = Mutex::new(Vec::new());
    unsafe extern "C" fn alloc(p: *mut Handle, len: usize, flags: c_uint) -> c_int {
        FLAGS.lock().unwrap().push(flags);
        unsafe { *p = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast() }
        0
    }
    for (by_policy, want) in [(0x2000_0000, [0x2000_0002]), (0, [2])] {
        let syms = CoreSyms {
            host_alloc: alloc,
            host_alloc_policy_flag: by_policy,
            ..fake()
        };
        let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
        let _mapped = rt.host_alloc_mapped(WHOLE).unwrap();
        assert_eq!(std::mem::take(&mut *FLAGS.lock().unwrap()), want);
    }
}

/// The length of a whole block. Such an allocation has its own block, so each one shows as its own
/// driver call.
const WHOLE: usize = BLOCK;

/// The driver's calls for pinned memory in the test below: the length of each block asked for, and
/// each block freed.
static ASKED: Mutex<(Vec<usize>, Vec<usize>)> = Mutex::new((Vec::new(), Vec::new()));

/// **Half a million slots take about a thousand blocks.** The driver is asked for [`BLOCK`] bytes
/// at a time, except for a slot of that length or longer, which has its own block; later slots are
/// still cut from the block that was current before it. Each slot lies whole in its block, behind
/// the one before it, and no two share a page. Nothing is freed while the runtime is open,
/// whichever slots are dropped. At teardown each block without a live slot is freed once, and each
/// other block with its last slot. Linux is asked to keep each block in memory, whole and once.
/// Planted: a cut that advances by a page too few (mutant `M-ffi-common-cut-a-page-short`).
#[test]
fn slots_are_cut_from_blocks_one_behind_the_other() {
    unsafe extern "C" fn alloc(p: *mut Handle, len: usize, _: c_uint) -> c_int {
        // Addresses only: no byte is read or written here. Each block starts a page after the end
        // of the one before.
        static NEXT: AtomicUsize = AtomicUsize::new(1 << 40);
        ASKED.lock().unwrap().0.push(len);
        unsafe {
            *p = NEXT.fetch_add(len.next_multiple_of(PAGE) + PAGE, Ordering::SeqCst) as Handle
        }
        0
    }
    unsafe extern "C" fn free(p: Handle) -> c_int {
        ASKED.lock().unwrap().1.push(p as usize);
        0
    }
    let calls = || ASKED.lock().unwrap().clone();
    let rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                host_alloc: alloc,
                host_free: free,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    // Discard what an earlier test on this thread asked for.
    crate::mem::blocks::ASKED.take();
    // One byte past a page, then slots up to a block's last byte, with one between them that has
    // its own block.
    let mut slots = vec![];
    for len in [
        PAGE + 1,
        1,
        PAGE,
        BLOCK - 4 * PAGE,
        1,
        WHOLE,
        BLOCK - PAGE,
        1,
    ] {
        slots.push(rt.host_alloc_mapped(len).unwrap());
    }
    let of: Vec<(u64, u64)> = slots
        .iter()
        .map(|m| (m.block.dev, (m.dev_addr() - m.block.dev) / PAGE as u64))
        .collect();
    let [first, second, own, third] = [of[0].0, of[4].0, of[5].0, of[7].0];
    let want = [
        (first, 0),
        (first, 2),
        (first, 3),
        (first, 4),
        (second, 0),
        (own, 0),
        (second, 1),
        (third, 0),
    ];
    assert_eq!(
        of, want,
        "each at the next page behind the one before, to a block's last byte"
    );
    assert_eq!(calls().0, [BLOCK, BLOCK, WHOLE, BLOCK]);
    // Each block whole and once, as the driver gave it: a slot cut from it later asks for nothing.
    let block = |i: usize, len| (slots[i].block.ptr as usize, len);
    let kept = crate::mem::blocks::ASKED.take();
    assert_eq!(
        kept,
        [
            block(0, BLOCK),
            block(4, BLOCK),
            block(5, WHOLE),
            block(7, BLOCK)
        ],
        "Linux is asked to keep it"
    );
    // Many small allocations, as a host cache of offloaded KV state needs.
    const LEN: usize = 128 << 10;
    const MANY: usize = 500_000;
    let mut many: Vec<_> = (0..MANY)
        .map(|_| rt.host_alloc_mapped(LEN).unwrap())
        .collect();
    // The block being cut already has one page taken, so it holds one of these slots fewer.
    let in_a_block = BLOCK / LEN;
    assert_eq!(
        calls().0.len(),
        4 + (MANY + 1 - in_a_block).div_ceil(in_a_block),
        "a call a block"
    );
    let page = PAGE as u64;
    let ends = |m: &MappedHostAlloc| m.dev_addr() - m.block.dev + m.len() as u64;
    assert!(
        many.iter().all(|m| ends(m) <= BLOCK as u64),
        "whole in its block"
    );
    let all: Vec<_> = slots
        .iter()
        .chain(&many)
        .map(|m| {
            (
                m.dev_addr() / page,
                (m.dev_addr() + m.len() as u64).div_ceil(page),
            )
        })
        .collect();
    let mut sorted = all.clone();
    sorted.sort_unstable();
    assert!(
        sorted.windows(2).all(|w| w[0].1 <= w[1].0),
        "two of them share a page"
    );
    // A copy may name one slot, never a range across two, even though they are adjacent.
    let of_rt = rt.device_free();
    let live = &of_rt.live;
    let at = many[0].dev_addr();
    assert!(
        live.covers(RawAddr::MappedHost(at), LEN as u64)
            && !live.covers(RawAddr::MappedHost(at), LEN as u64 + 1)
    );
    let kept = many.pop().unwrap();
    drop(many);
    assert!(
        !live.covers(RawAddr::MappedHost(at), 1),
        "a dropped slot is named by no copy"
    );
    slots.truncate(1);
    assert!(
        calls().1.is_empty(),
        "nothing is freed while the runtime is open"
    );
    let (first, last) = (slots[0].block.ptr as usize, kept.block.ptr as usize);
    drop(rt);
    let made = calls().0.len();
    let mut freed = calls().1;
    freed.sort_unstable();
    freed.dedup();
    assert_eq!(
        (freed.len(), calls().1.len()),
        (made - 2, made - 2),
        "each block without a slot is freed once"
    );
    assert!(
        !freed.contains(&first) && !freed.contains(&last),
        "a block was freed under a slot"
    );
    drop((slots, kept));
    assert_eq!(
        calls().1[made - 2..],
        [first, last],
        "the others with their last slot"
    );
}

/// **If the driver refuses a block, only that slot is refused**: the block being cut still has room
/// for smaller ones.
#[test]
fn a_block_that_the_driver_refuses_leaves_the_one_that_is_cut() {
    static FULL: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn alloc(p: *mut Handle, _: usize, _: c_uint) -> c_int {
        unsafe { *p = (1usize << 40) as Handle }
        2 * c_int::from(FULL.load(Ordering::SeqCst) == 1)
    }
    unsafe extern "C" fn free(_: Handle) -> c_int {
        0
    }
    let rt = unsafe {
        DriverRuntime::new(
            CoreSyms {
                host_alloc: alloc,
                host_free: free,
                ..fake()
            },
            vec![],
            0,
        )
    }
    .unwrap();
    let first = rt.host_alloc_mapped(PAGE).unwrap();
    FULL.store(1, Ordering::SeqCst);
    assert_eq!(rt.host_alloc_mapped(WHOLE).err().map(|e| e.code()), Some(2));
    assert_eq!(
        rt.host_alloc_mapped(BLOCK - PAGE + 1)
            .err()
            .map(|e| e.code()),
        Some(2)
    );
    assert_eq!(
        rt.host_alloc_mapped(PAGE).unwrap().dev_addr(),
        first.dev_addr() + PAGE as u64
    );
}

/// **A mapped buffer dropped while its runtime is open is queued: no stream wait and no vendor free
/// before teardown**, which syncs both streams, destroys the graphs and the streams, then frees
/// each buffer once. So a drop returns behind work that never ends, and no graph loses memory it
/// may name. Dropped here: with no capture begun; on an early `?` return; inside a capture (a free
/// is illegal in one, and a stream sync would invalidate it); after a capture, one made before it
/// and one made after it. A buffer whose vendor free fails is not freed again. Negative controls:
/// with the buffer freed at the drop (mutant `M-ffi-common-free-while-open`) the log is not empty
/// before teardown; a forgotten buffer is never freed.
#[test]
fn a_mapped_buffer_dropped_while_its_runtime_is_open_is_freed_once_at_teardown() {
    static LOG: Mutex<Vec<(char, usize)>> = Mutex::new(Vec::new());
    static FAIL_AT: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        LOG.lock().unwrap().push(('S', 0));
        0
    }
    unsafe extern "C" fn free(p: Handle) -> c_int {
        LOG.lock().unwrap().push(('F', p as usize));
        c_int::from(p as usize == FAIL_AT.load(Ordering::SeqCst))
    }
    unsafe extern "C" fn exec_destroy(_: Handle) -> c_int {
        LOG.lock().unwrap().push(('G', 0));
        0
    }
    unsafe extern "C" fn stream_destroy(_: Handle) -> c_int {
        LOG.lock().unwrap().push(('D', 0));
        0
    }
    fn early(rt: &DriverRuntime, seen: &mut usize) -> Result<(), VendorError> {
        let m = rt.host_alloc_mapped(WHOLE)?;
        *seen = usize::try_from(m.dev_addr()).unwrap_or(0);
        VendorError::check(1)
    }
    let log = || LOG.lock().unwrap().clone();
    let syms = CoreSyms {
        host_free: free,
        graph_exec_destroy: exec_destroy,
        stream_synchronize: sync,
        stream_destroy,
        ..fake()
    };
    let mut rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let at = |m: &MappedHostAlloc| usize::try_from(m.dev_addr()).unwrap();
    let no_capture = rt.host_alloc_mapped(WHOLE).unwrap();
    let mut freed = vec![at(&no_capture), 0];
    drop(no_capture);
    assert!(early(&rt, &mut freed[1]).is_err());
    let (inside, before) = (
        rt.host_alloc_mapped(WHOLE).unwrap(),
        rt.host_alloc_mapped(WHOLE).unwrap(),
    );
    let forgotten = rt.host_alloc_mapped(WHOLE).unwrap();
    freed.extend([at(&inside), at(&before)]);
    FAIL_AT.store(at(&before), Ordering::SeqCst);
    std::mem::forget(forgotten);
    assert_eq!(status_of(rt.begin_capture()), 0);
    drop(inside);
    assert_eq!(end_ok(&mut rt), 0);
    drop(before);
    let after = rt.host_alloc_mapped(WHOLE).unwrap();
    freed.push(at(&after));
    drop(after);
    assert_eq!(
        log(),
        [],
        "a drop waited for a stream or freed while the runtime was open"
    );
    drop(rt);
    let mut want = vec![('S', 0), ('S', 0), ('G', 0), ('D', 0), ('D', 0)];
    want.extend(freed.iter().map(|&p| ('F', p)));
    assert_eq!(
        log(),
        want,
        "the streams synced, the graph and the streams destroyed, then each buffer freed once"
    );
}

/// **Memory given back while nothing runs is freed while the runtime is open**, after the wait for
/// both streams: a slot's own block at once, a shared block with its last slot. A block of which
/// any slot was only dropped, before or after, waits for teardown, since a copy may still use it.
/// So does the block that is still being cut, and another runtime's block waits for that runtime's
/// teardown. No copy may name what was given back. Planted: a block that does not ask whether a
/// slot was only dropped (mutant `M-ffi-common-give-back-under-a-copy`).
#[test]
fn what_is_given_back_while_nothing_runs_is_freed_before_teardown() {
    static LOG: Mutex<Vec<(char, usize)>> = Mutex::new(Vec::new());
    unsafe extern "C" fn alloc(p: *mut Handle, len: usize, _: c_uint) -> c_int {
        static NEXT: AtomicUsize = AtomicUsize::new(1 << 41);
        unsafe { *p = NEXT.fetch_add(len, Ordering::SeqCst) as Handle }
        0
    }
    unsafe extern "C" fn free(p: Handle) -> c_int {
        LOG.lock().unwrap().push(('F', p as usize));
        0
    }
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        LOG.lock().unwrap().push(('S', 0));
        0
    }
    let new = || {
        let syms = CoreSyms {
            host_alloc: alloc,
            host_free: free,
            stream_synchronize: sync,
            ..fake()
        };
        unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap()
    };
    let of = |m: &MappedHostAlloc| m.block.ptr as usize;
    let freed = || {
        let log = std::mem::take(&mut *LOG.lock().unwrap());
        log.into_iter()
            .filter(|c| c.0 == 'F')
            .map(|c| c.1)
            .collect::<Vec<_>>()
    };
    let (mut rt, other) = (new(), new());
    let part = |rt: &DriverRuntime| rt.host_alloc_mapped(BLOCK / 2).unwrap();
    // Two blocks of two slots each, a third that is still being cut, and a slot with its own block.
    let ([a, b], [c, d], cut) = ([part(&rt), part(&rt)], [part(&rt), part(&rt)], part(&rt));
    let (own, foreign) = (
        rt.host_alloc_mapped(WHOLE).unwrap(),
        other.host_alloc_mapped(WHOLE).unwrap(),
    );
    assert!(
        of(&a) == of(&b) && of(&c) == of(&d) && of(&b) != of(&c) && of(&d) != of(&cut),
        "the blocks are as said"
    );
    let (whole, shared, mixed, last, theirs) = (of(&own), of(&a), of(&c), of(&cut), of(&foreign));
    let live = rt.device_free();
    let at = own.dev_addr();
    assert!(
        live.live.covers(RawAddr::MappedHost(at), 1),
        "control: a copy may name it before"
    );

    let mut idle = rt.idle().unwrap();
    assert_eq!(
        *LOG.lock().unwrap(),
        [('S', 0), ('S', 0)],
        "both streams were waited for first"
    );
    idle.give_back(own);
    assert_eq!(freed(), [whole], "a block of its own, at once");
    assert!(
        !live.live.covers(RawAddr::MappedHost(at), 1),
        "no copy names it any more"
    );
    idle.give_back(a);
    assert_eq!(freed(), [], "the other slot of the block is held");
    idle.give_back(b);
    assert_eq!(freed(), [shared], "with its last slot, once");
    drop(c);
    idle.give_back(d);
    idle.give_back(cut);
    idle.give_back(foreign);
    assert_eq!(
        freed(),
        [],
        "a slot that was only dropped, a block that is still cut and another runtime's wait for the end"
    );
    drop(rt);
    let mut end = freed();
    end.sort_unstable();
    let mut want = [mixed, last];
    want.sort_unstable();
    assert_eq!(end, want, "each once, at teardown");
    drop(other);
    assert_eq!(freed(), [theirs], "by its own runtime");
}

/// **A teardown whose stream wait fails frees no mapped buffer**, neither one queued before it nor
/// one dropped after it: work still running may use them. Positive control: the test above, where
/// the wait succeeds.
#[test]
fn a_teardown_that_cannot_wait_leaks_every_mapped_buffer() {
    static FREES: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        1
    }
    unsafe extern "C" fn free(_: Handle) -> c_int {
        FREES.fetch_add(1, Ordering::SeqCst);
        0
    }
    let syms = CoreSyms {
        host_free: free,
        stream_synchronize: sync,
        ..fake()
    };
    let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let (queued, late) = (
        rt.host_alloc_mapped(WHOLE).unwrap(),
        rt.host_alloc_mapped(WHOLE).unwrap(),
    );
    drop(queued);
    drop(rt);
    drop(late);
    assert_eq!(
        FREES.load(Ordering::SeqCst),
        0,
        "a buffer was freed under work that may still run"
    );
}

/// **A mapped buffer dropped after its runtime is gone is freed at once, with no stream wait**:
/// teardown synced and destroyed the streams (so nothing is queued and no stream is left to wait
/// on) and destroyed the graphs, and the buffer's shared free state keeps the vendor library loaded
/// until the free.
#[test]
fn a_mapped_buffer_dropped_after_teardown_is_freed_with_no_stream_wait() {
    static LOG: Mutex<Vec<(char, usize)>> = Mutex::new(Vec::new());
    unsafe extern "C" fn sync(_: Handle) -> c_int {
        LOG.lock().unwrap().push(('S', 0));
        0
    }
    unsafe extern "C" fn free(p: Handle) -> c_int {
        LOG.lock().unwrap().push(('F', p as usize));
        0
    }
    let syms = CoreSyms {
        host_free: free,
        stream_synchronize: sync,
        ..fake()
    };
    let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let m = rt.host_alloc_mapped(WHOLE).unwrap();
    let at = usize::try_from(m.dev_addr()).unwrap();
    drop(rt);
    let log = || LOG.lock().unwrap().clone();
    let before = log();
    assert_eq!(
        before,
        [('S', 0), ('S', 0)],
        "teardown synced both streams, freed nothing"
    );
    drop(m);
    assert_eq!(
        log()[before.len()..],
        [('F', at)],
        "freed once, with no stream wait"
    );
}

/// How many kB of the mapping that holds `at` Linux keeps locked, by its own list
/// (`/proc/self/smaps`).
fn locked_at(at: *const u8) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/smaps").ok()?;
    let holds = |l: &str| {
        let (from, to) = l.split(' ').next()?.split_once('-')?;
        let of = |hex| usize::from_str_radix(hex, 16).ok();
        Some((of(from)?..of(to)?).contains(&(at as usize)))
    };
    let behind = text.lines().skip_while(|l| holds(l) != Some(true));
    behind.into_iter().find_map(|l| {
        l.strip_prefix("Locked:")?
            .trim()
            .strip_suffix(" kB")?
            .trim()
            .parse()
            .ok()
    })
}

/// **A page that Linux is asked to keep is locked once it is in memory, and is not brought in for
/// the lock**, by Linux's own account of the mapping. An address where nothing is mapped is
/// refused, with no other effect. The mapping is the test's own and ends with it. Only one page of
/// it is locked, so a small `ulimit -l` is enough.
#[test]
fn a_page_that_is_kept_is_locked_as_it_comes() {
    extern "C" {
        fn mmap(
            at: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn munmap(at: *mut c_void, len: usize) -> c_int;
    }
    use crate::mem::blocks::keep_in_memory;
    // SAFETY: a new private mapping of three pages without a file, for reading and writing (1 | 2, 2 | 0x20).
    let all = unsafe { mmap(std::ptr::null_mut(), 3 * PAGE, 3, 0x22, -1, 0) };
    assert_ne!(all as isize, -1);
    // SAFETY: the page in the middle, so that nothing beside the mapping is seen with it.
    let page = unsafe { all.cast::<u8>().add(PAGE) };
    assert_eq!(
        locked_at(page),
        Some(0),
        "control: nothing is locked before"
    );
    assert!(keep_in_memory(page, PAGE));
    assert_eq!(
        locked_at(page),
        Some(0),
        "no page is brought in for the lock"
    );
    // SAFETY: the page is mapped for writing and is this test's own.
    unsafe { page.write_volatile(7) };
    assert_eq!(
        locked_at(page),
        Some(PAGE as u64 / 1024),
        "the page that was written"
    );
    // SAFETY: the mapping above, which nobody else has.
    assert_eq!(unsafe { munmap(all, 3 * PAGE) }, 0);
    assert!(
        !keep_in_memory((usize::MAX - PAGE + 1) as *const u8, PAGE),
        "an address that no process has"
    );
}

/// **A runtime that has ended knows none of its host memory any more**, though 40,000 slots of a
/// host cache still have their owner. So whoever drops them then, in whatever order, searches no
/// list. Control: while the runtime is open, a copy may name each of them.
#[test]
fn a_runtime_that_ended_has_an_empty_list_of_its_host_memory() {
    const SLOTS: usize = 40_000;
    static FREED: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn alloc(p: *mut Handle, len: usize, _: c_uint) -> c_int {
        // Addresses only: no byte is read or written here.
        static NEXT: AtomicUsize = AtomicUsize::new(1 << 41);
        unsafe { *p = NEXT.fetch_add(len + PAGE, Ordering::SeqCst) as Handle }
        0
    }
    unsafe extern "C" fn free(_: Handle) -> c_int {
        FREED.fetch_add(1, Ordering::SeqCst);
        0
    }
    let syms = CoreSyms {
        host_alloc: alloc,
        host_free: free,
        ..fake()
    };
    let rt = unsafe { DriverRuntime::new(syms, vec![], 0) }.unwrap();
    let slots: Vec<_> = (0..SLOTS)
        .map(|_| rt.host_alloc_mapped(PAGE).unwrap())
        .collect();
    let owner = rt.device_free();
    let known = || {
        let named = |m: &&MappedHostAlloc| owner.live.covers(RawAddr::MappedHost(m.dev_addr()), 1);
        slots.iter().filter(named).count()
    };
    assert_eq!(known(), SLOTS, "control: a copy may name each of them");
    drop(rt);
    assert_eq!(known(), 0, "the runtime has ended");
    assert!(
        owner
            .live
            .wholes()
            .end_around(true, slots[0].dev_addr())
            .is_none(),
        "nor the blocks that they are cut from"
    );
    // The blocks are freed all the same, each with its last slot. 7,919 has no factor in common
    // with the number of slots, so this takes each of them once.
    let mut slots: Vec<_> = slots.into_iter().map(Some).collect();
    for i in 0..SLOTS {
        drop(slots[i * 7_919 % SLOTS].take().expect("each once"));
    }
    assert_eq!(FREED.load(Ordering::SeqCst), (SLOTS * PAGE).div_ceil(BLOCK));
}
