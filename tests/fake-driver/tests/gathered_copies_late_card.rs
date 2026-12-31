//! **Copies that go to the driver together** (`Gpu::copy`, `device/gathered.rs`; compiled only with
//! `--cfg coral_fake_driver`), on a pretend card of this file's own. What is handed to it runs when
//! the test lets it run and not when it is asked for; the pieces of one batch call run in a mixed
//! order; and an event is not done before all that stands in front of it on its stream. So a list
//! that goes too late, a place that is given back too early, or two pieces that touch one byte show
//! in the bytes or in the order of the calls.
//!
//! What it cannot say: whether the real driver keeps a batch call behind what stands in front of it
//! on the stream. A card says that.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#![allow(
    clippy::cast_possible_truncation,
    reason = "addresses of this process, and small numbers of its own"
)]

use coral_backend_hip::HipGpu;
use coral_backend_gpu::device::{CaptureCall, KernelHandle, Ticket};
use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_fake_driver::{fake_device_beside, fake_device_with};
use coral_driver_ffi::{CopyAttributes, CoreSyms, Handle, MappedHostAlloc, RawAddr};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{c_int, c_uint, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

// ---------------------------------------------------------------- the pretend card
/// Target, source and bytes.
type Bytes = (usize, usize, usize);

/// What stands in a stream and has not run.
enum Item {
    Copies(Vec<Bytes>),
    Event(usize),
    /// The stream stands until this event is done.
    Wait(usize),
}

/// A call as the driver got it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    /// One call for many copies, on a stream.
    Batch(Vec<Bytes>, usize),
    /// A copy alone.
    One(Bytes, usize),
    Record(usize, usize),
    Query(usize),
    Sync(usize),
    StreamWait(usize, usize),
    StreamSync(usize),
    Launch(usize),
    Capture,
    Free,
}

struct Pretend {
    streams: BTreeMap<usize, VecDeque<Item>>,
    calls: Vec<Call>,
    /// All runs as it is asked for: while a device opens and ends, and in its waits for idle
    /// streams.
    at_once: bool,
    /// How many batch calls more go well, and how many records of an event.
    good: (usize, usize),
    events: usize,
    /// The source access that the last batch call named for all of its pieces.
    access: Option<c_int>,
    /// The source access that the driver does not know, and its answer to a list that names it, as
    /// a driver of another build may give.
    unknown: Option<(c_int, c_int)>,
    dice: u64,
}

static CARD: Mutex<Pretend> = Mutex::new(Pretend {
    streams: BTreeMap::new(),
    calls: vec![],
    at_once: true,
    good: (usize::MAX, usize::MAX),
    events: 0,
    access: None,
    unknown: None,
    dice: 0x9E37_79B9_7F4A_7C15,
});

const FAILED: c_int = 719;
const INVALID_VALUE: c_int = 1;
/// `hipErrorNotSupported`.
const NOT_SUPPORTED: c_int = 801;
const NOT_READY: c_int = 600;

fn pretend() -> MutexGuard<'static, Pretend> {
    CARD.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Pretend {
    fn dice(&mut self, n: usize) -> usize {
        self.dice ^= self.dice << 13;
        self.dice ^= self.dice >> 7;
        self.dice ^= self.dice << 17;
        (self.dice % n as u64) as usize
    }

    fn waits(&self, event: usize) -> bool {
        self.streams
            .values()
            .flatten()
            .any(|i| matches!(i, Item::Event(e) if *e == event))
    }

    fn put(&mut self, stream: usize, item: Item) {
        self.streams.entry(stream).or_default().push_back(item);
        if self.at_once {
            self.run_all();
        }
    }

    /// The next thing of `stream` runs. `false`: there is none, or it waits.
    fn run_one(&mut self, stream: usize) -> bool {
        match self.streams.get(&stream).and_then(|q| q.front()) {
            None => return false,
            Some(Item::Wait(e)) if self.waits(*e) => return false,
            Some(_) => {}
        }
        if let Some(Item::Copies(mut pieces)) =
            self.streams.get_mut(&stream).and_then(VecDeque::pop_front)
        {
            while !pieces.is_empty() {
                let i = self.dice(pieces.len());
                let (to, from, len) = pieces.swap_remove(i);
                // SAFETY: the runtime saw to it that both lie in live allocations and are apart; the pretend card's memory is the host's.
                unsafe { std::ptr::copy(from as *const u8, to as *mut u8, len) };
            }
        }
        true
    }

    fn run_all(&mut self) {
        let all: Vec<usize> = self.streams.keys().copied().collect();
        while all.iter().any(|s| self.run_one(*s)) {}
    }
}

#[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
unsafe extern "C" fn copy_batch(
    to: *mut Handle,
    from: *mut Handle,
    sizes: *mut usize,
    count: usize,
    attributes: *mut CopyAttributes,
    holds_from: *mut usize,
    num_attributes: usize,
    _: *mut usize,
    stream: Handle,
) -> c_int {
    // SAFETY: three lists of `count` entries.
    let piece = |i| unsafe { (*to.add(i) as usize, *from.add(i) as usize, *sizes.add(i)) };
    let pieces: Vec<Bytes> = (0..count).map(piece).collect();
    let mut c = pretend();
    // SAFETY: one attribute, whose first word is the source's access, and the piece that it holds from. The word is read as a number: the binding's own name for it may be wrong.
    c.access = (num_attributes == 1 && unsafe { *holds_from } == 0)
        .then(|| unsafe { *attributes.cast::<c_int>() });
    c.calls.push(Call::Batch(pieces.clone(), stream as usize));
    if let Some((_, answer)) = c.unknown.filter(|u| c.access == Some(u.0)) {
        return answer;
    }
    if c.good.0 == 0 {
        return FAILED;
    }
    c.good.0 -= 1;
    c.put(stream as usize, Item::Copies(pieces));
    0
}

unsafe extern "C" fn copy(
    to: Handle,
    from: *const c_void,
    len: usize,
    _: c_int,
    stream: Handle,
) -> c_int {
    let (piece, stream) = ((to as usize, from as usize, len), stream as usize);
    let mut c = pretend();
    c.calls.push(Call::One(piece, stream));
    c.put(stream, Item::Copies(vec![piece]));
    0
}

unsafe extern "C" fn record(e: Handle, stream: Handle) -> c_int {
    let mut c = pretend();
    c.calls.push(Call::Record(e as usize, stream as usize));
    if c.good.1 == 0 {
        return FAILED;
    }
    c.good.1 -= 1;
    c.put(stream as usize, Item::Event(e as usize));
    0
}

/// As a real driver: an event that nobody recorded is done.
unsafe extern "C" fn query(e: Handle) -> c_int {
    let mut c = pretend();
    c.calls.push(Call::Query(e as usize));
    if c.waits(e as usize) {
        NOT_READY
    } else {
        0
    }
}

unsafe extern "C" fn sync(e: Handle) -> c_int {
    let mut c = pretend();
    c.calls.push(Call::Sync(e as usize));
    c.run_all();
    0
}

unsafe extern "C" fn stream_sync(s: Handle) -> c_int {
    let mut c = pretend();
    c.calls.push(Call::StreamSync(s as usize));
    c.run_all();
    0
}

unsafe extern "C" fn stream_wait(s: Handle, e: Handle, _: c_uint) -> c_int {
    let mut c = pretend();
    c.calls.push(Call::StreamWait(s as usize, e as usize));
    c.put(s as usize, Item::Wait(e as usize));
    0
}

unsafe extern "C" fn event_create(e: *mut Handle, flags: c_uint) -> c_int {
    assert_eq!(flags, 0, "an event that does not empty the GPU's caches");
    let mut c = pretend();
    c.events += 1;
    // SAFETY: one writable handle.
    unsafe { *e = std::ptr::without_provenance_mut(0xE000 + c.events) };
    0
}

unsafe extern "C" fn freed(_: Handle) -> c_int {
    pretend().calls.push(Call::Free);
    0
}

/// No graph is made on this card: a capture is refused where it begins.
unsafe extern "C" fn begin_capture(_: Handle, _: c_int) -> c_int {
    pretend().calls.push(Call::Capture);
    FAILED
}

#[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
unsafe extern "C" fn launch(
    _: Handle,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    _: c_uint,
    stream: Handle,
    _: *mut Handle,
    _: *mut Handle,
) -> c_int {
    pretend().calls.push(Call::Launch(stream as usize));
    0
}

/// A kernel of one 8-byte parameter.
unsafe extern "C" fn one_word(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

fn on_the_card(s: &mut CoreSyms) {
    s.memcpy = copy;
    s.memcpy_batch = Some(copy_batch);
    s.event_record = record;
    s.event_query = query;
    s.event_synchronize = sync;
    s.stream_synchronize = stream_sync;
    s.stream_wait_event = stream_wait;
    s.event_create_with_flags = event_create;
    s.free = freed;
    s.launch_kernel = launch;
    s.func_get_param_info = Some(one_word);
    s.stream_begin_capture = begin_capture;
}

/// A driver without the batch call.
fn with_no_batch(s: &mut CoreSyms) {
    on_the_card(s);
    s.memcpy_batch = None;
}

// ---------------------------------------------------------------- the device under test
/// The bytes of a piece that waits for others both ways: a copy to the host of 16 KiB or fewer goes
/// at once.
const PIECE: usize = 32 << 10;
/// The bytes that a copy to the host has when it goes at once.
const WORDS: usize = 1 << 10;
/// The pieces that each of the two memories has room for.
const PLACES: usize = 64;

/// One device with a buffer on the card and one in the host's memory.
struct Bench {
    dev: Option<HipGpu>,
    near: u64,
    far: Option<MappedHostAlloc>,
    kernel: KernelHandle,
    _one: MutexGuard<'static, ()>,
}

fn bench_with(edit: fn(&mut CoreSyms), places: usize) -> Bench {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    {
        let mut c = pretend();
        c.streams.clear();
        (c.at_once, c.good, c.events) = (true, (usize::MAX, usize::MAX), 0);
        (c.access, c.unknown) = (None, None);
    }
    let mut dev = fake_device_with(0, edit).expect("a pretend device");
    let near = dev.alloc(places * PIECE).expect("memory on the card");
    let far = dev
        .alloc_host_mem(places * PIECE)
        .expect("memory of the host");
    let code = b"ptx\0";
    let kernel = dev
        .load(code, &coral_tcb::digest::sha256(code), c"k", [1, 1, 1], 0)
        .expect("a kernel");
    let mut c = pretend();
    c.at_once = false;
    c.calls.clear();
    drop(c);
    Bench {
        dev: Some(dev),
        near,
        far: Some(far),
        kernel,
        _one: one,
    }
}

fn bench() -> Bench {
    bench_with(on_the_card, PLACES)
}

impl Drop for Bench {
    /// The device ends with nothing in its streams, also after a failed test.
    fn drop(&mut self) {
        pretend().at_once = true;
        pretend().run_all();
        self.far = None;
        self.dev = None;
    }
}

impl Bench {
    fn dev(&mut self) -> &mut HipGpu {
        self.dev.as_mut().expect("the device")
    }
    /// The address of byte `at` on the card.
    fn near(&self, at: usize) -> RawAddr {
        RawAddr::Device(self.near + at as u64)
    }
    /// The address of byte `at` in the host's memory.
    fn far(&self, at: usize) -> RawAddr {
        RawAddr::MappedHost(self.far.as_ref().expect("the host's memory").dev_addr() + at as u64)
    }
    fn copies(&mut self, stream: u32, to: RawAddr, from: RawAddr, len: usize) -> Ticket {
        self.dev()
            .copy(stream, &[(to, from, len)], true)
            .expect("a copy")
            .expect("its ticket")
    }
    /// Place `from` of the host's memory goes to place `to` of the card.
    fn up(&mut self, stream: u32, to: usize, from: usize) -> Ticket {
        let (to, from) = (self.near(to * PIECE), self.far(from * PIECE));
        self.copies(stream, to, from, PIECE)
    }
    /// Place `from` of the card goes to place `to` of the host's memory.
    fn down(&mut self, stream: u32, to: usize, from: usize) -> Ticket {
        let (to, from) = (self.far(to * PIECE), self.near(from * PIECE));
        self.copies(stream, to, from, PIECE)
    }
    /// `wait`, a wait for idle streams, while the card runs whatever it is handed: that wait asks
    /// again and again, and nobody else would run it.
    fn rests<T>(&mut self, wait: impl FnOnce(&mut HipGpu) -> T) -> T {
        pretend().at_once = true;
        let r = wait(self.dev());
        pretend().at_once = false;
        r
    }
    fn is_done(&mut self, t: &Ticket) -> bool {
        self.dev().query(t).expect("an answer")
    }
    fn launches(&mut self, stream: u32) {
        let args = kernel_args(&[Slot::Null], &[8]).expect("one word");
        let k = self.kernel;
        self.dev()
            .launch(stream, k, &args, [1, 1, 1])
            .expect("a launch");
    }
    /// The bytes at `at`, which nothing writes now.
    fn bytes(at: RawAddr, len: usize) -> &'static mut [u8] {
        let (RawAddr::Device(a) | RawAddr::MappedHost(a)) = at;
        // SAFETY: live memory of the pretend card or the host, and this thread alone uses it.
        unsafe {
            std::slice::from_raw_parts_mut(std::ptr::with_exposed_provenance_mut(a as usize), len)
        }
    }
    fn fills(&self, at: RawAddr, len: usize, with: u8) {
        Self::bytes(at, len).fill(with);
    }
    fn holds(&self, at: RawAddr, len: usize, what: u8) -> bool {
        Self::bytes(at, len).iter().all(|b| *b == what)
    }
}

/// The calls since the last time.
fn calls() -> Vec<Call> {
    std::mem::take(&mut pretend().calls)
}

/// How many pieces each batch call had, of these calls; a copy alone counts as one of one.
fn lists(calls: &[Call]) -> Vec<usize> {
    let pieces = |c: &Call| match c {
        Call::Batch(p, _) => Some(p.len()),
        Call::One(..) => Some(1),
        _ => None,
    };
    calls.iter().filter_map(pieces).collect()
}

/// The copies of a list and its event stand first in `calls`, in this order and with nothing
/// between them.
fn begins_with_a_list(calls: &[Call], pieces: usize) {
    let [Call::Batch(p, on), Call::Record(_, stream), ..] = calls else {
        panic!("not a list and then its event: {calls:?}")
    };
    assert_eq!(
        (p.len(), on),
        (pieces, stream),
        "the pieces of the list, and the stream of it and of its event"
    );
}

// ---------------------------------------------------------------- one call, one event
/// **Many copies one way go by one call with one event behind it**, both ways, and every byte
/// comes. Nothing goes before somebody asks.
#[test]
fn copies_one_way_go_by_one_call_with_one_event() {
    for out in [false, true] {
        let mut b = bench();
        for i in 0..PLACES {
            let at = if out {
                b.near(i * PIECE)
            } else {
                b.far(i * PIECE)
            };
            b.fills(at, PIECE, i as u8 + 1);
        }
        let of = |b: &mut Bench, i: usize| {
            if out {
                b.down(0, PLACES - 1 - i, i)
            } else {
                b.up(0, PLACES - 1 - i, i)
            }
        };
        let tickets: Vec<Ticket> = (0..PLACES).map(|i| of(&mut b, i)).collect();
        assert!(
            calls().is_empty(),
            "a copy went before anybody asked for it"
        );
        assert!(
            tickets.iter().all(|t| !b.is_done(t)),
            "a ticket's end was reported and nothing ran"
        );
        let seen = calls();
        begins_with_a_list(&seen, PLACES);
        assert_eq!(
            seen.iter()
                .filter(|c| matches!(c, Call::Record(..)))
                .count(),
            1,
            "one event a list"
        );
        assert_eq!(lists(&seen), [PLACES], "one call");
        pretend().run_all();
        assert!(
            tickets.iter().all(|t| b.is_done(t)),
            "all ran, and a ticket does not say so"
        );
        for i in 0..PLACES {
            let at = (PLACES - 1 - i) * PIECE;
            let at = if out { b.far(at) } else { b.near(at) };
            assert!(b.holds(at, PIECE, i as u8 + 1), "piece {i}, out: {out}");
        }
    }
}

/// **The driver is told to read each source in the stream's order**, of all pieces. Any other order
/// lets it read a page before the step in front has written it.
#[test]
fn a_list_reads_its_sources_in_the_streams_order() {
    const STREAM: c_int = 1;
    let mut b = bench();
    let t = [b.up(0, 0, 0), b.up(0, 1, 1)];
    b.is_done(&t[0]);
    assert_eq!(
        pretend().access,
        Some(STREAM),
        "source access, one attribute from the first piece on"
    );
}

/// **Without the batch call each piece is a call of its own**, in the order asked, and still with
/// one event behind them all.
#[test]
fn a_driver_without_the_batch_call_gets_the_pieces_one_by_one() {
    let mut b = bench_with(with_no_batch, PLACES);
    let tickets = [b.up(0, 5, 0), b.up(0, 3, 1), b.up(0, 4, 2)];
    assert!(!b.is_done(&tickets[2]));
    let seen = calls();
    let near = |i: usize| b.near as usize + i * PIECE;
    let [Call::One((x, ..), _), Call::One((y, ..), _), Call::One((z, ..), _), Call::Record(..), Call::Query(_)] =
        &seen[..]
    else {
        panic!("not three copies, their event and the question: {seen:?}")
    };
    assert_eq!([*x, *y, *z], [near(5), near(3), near(4)]);
}

/// **A list is cut where the driver's call ends**: 8,192 pieces at the most, none lost and none
/// twice, and each list has its event.
#[test]
fn a_long_list_is_cut() {
    const MANY: usize = 8_192 + 100;
    let mut b = bench();
    let small = PLACES * PIECE / MANY;
    let of = |b: &mut Bench, i: usize| {
        let (to, from) = (b.near(i * small), b.far(i * small));
        b.copies(0, to, from, small)
    };
    let tickets: Vec<Ticket> = (0..MANY).map(|i| of(&mut b, i)).collect();
    assert!(!b.is_done(&tickets[MANY - 1]));
    let seen = calls();
    let went = lists(&seen);
    assert!(
        went.len() > 1 && went.iter().all(|n| *n <= 8_192),
        "{went:?}"
    );
    assert_eq!(
        seen.iter()
            .filter(|c| matches!(c, Call::Record(..)))
            .count(),
        went.len(),
        "an event a list"
    );
    let targets = |c: &Call| {
        if let Call::Batch(p, _) = c {
            p.iter().map(|x| x.0).collect()
        } else {
            vec![]
        }
    };
    let all: Vec<usize> = seen.iter().flat_map(targets).collect();
    assert_eq!(
        (all.len(), all.iter().collect::<BTreeSet<_>>().len()),
        (MANY, MANY)
    );
}

// ---------------------------------------------------------------- the one door
/// **A list never waits for a launch that does not come**: every use of a ticket sends it first,
/// also of a ticket that is none of the list's.
#[test]
fn every_question_sends_the_list_first() {
    type Asks = fn(&mut Bench, &Ticket);
    let asks: [(&str, Asks); 3] = [
        ("a question", |b, t| _ = b.is_done(t)),
        ("a wait", |b, t| b.dev().wait(t).expect("a wait")),
        ("another stream's wait", |b, t| {
            b.dev().wait_device(1, t).expect("a wait on the card")
        }),
    ];
    for (what, ask) in asks {
        for of_the_list in [true, false] {
            let mut b = bench();
            let old = b.up(0, 9, 9);
            assert!(!b.is_done(&old));
            pretend().run_all();
            // The slot of an event that was done once is the list's now: a question that passes the
            // list by would be answered "done".
            let before = b.up(0, 8, 8);
            b.dev().wait(&before).expect("a wait");
            b.dev().recycle(old).expect("the slot goes back");
            calls();
            let list = [b.up(0, 0, 0), b.up(0, 1, 1), b.up(0, 2, 2)];
            assert!(calls().is_empty(), "{what}: it went before anybody asked");
            ask(&mut b, if of_the_list { &list[1] } else { &before });
            let seen = calls();
            begins_with_a_list(&seen, 3);
            assert!(
                seen.len() > 2,
                "{what}: nothing was asked of the driver behind the list: {seen:?}"
            );
        }
    }
}

/// **A question is answered "no" while the list has not run**, though its event was done in an
/// earlier life.
#[test]
fn a_list_that_waits_is_never_reported_as_done() {
    let mut b = bench();
    let old = b.up(0, 0, 0);
    b.dev().wait(&old).expect("a wait");
    b.dev().recycle(old).expect("the slot goes back");
    let list = [b.up(0, 1, 1), b.up(0, 2, 2)];
    assert_eq!(pretend().events, 1, "the event is used again");
    assert!(
        list.iter().all(|t| !b.is_done(t)),
        "reported as done, and nothing of it ran"
    );
    pretend().run_all();
    assert!(list.iter().all(|t| b.is_done(t)));
}

/// **Whatever else goes to the driver goes behind the list and its event**, on the list's stream
/// and on the other.
#[test]
fn what_is_handed_over_later_comes_behind_the_list() {
    type Does = fn(&mut Bench);
    /// Whether a call is the one that was asked for.
    type Is = fn(&Call) -> bool;
    let all: [(&str, Does, Is); 6] = [
        (
            "a launch",
            |b| b.launches(0),
            |c| matches!(c, Call::Launch(_)),
        ),
        (
            "a launch on the other stream",
            |b| b.launches(1),
            |c| matches!(c, Call::Launch(_)),
        ),
        (
            "a copy on the card",
            |b| {
                let (to, from) = (b.near(20 * PIECE), b.near(0));
                b.dev()
                    .copy(0, &[(to, from, PIECE)], false)
                    .expect("a copy");
            },
            |c| matches!(c, Call::One(..)),
        ),
        (
            "two copies to the host",
            |b| {
                let pairs = [21, 22].map(|i| (b.far(i * PIECE), b.near(i * PIECE), PIECE));
                b.dev().copy(0, &pairs, true).expect("two copies");
            },
            |c| matches!(c, Call::One(..)),
        ),
        (
            "a step's words, a small copy to the host",
            |b| {
                let (to, from) = (b.far(21 * PIECE), b.near(21 * PIECE));
                b.copies(0, to, from, WORDS);
            },
            |c| matches!(c, Call::One(..)),
        ),
        (
            "a capture",
            |b| {
                let args = kernel_args(&[Slot::Null], &[8]).expect("one word");
                let id = b.kernel;
                let refused = b.dev().capture(&[CaptureCall::Kernel {
                    id,
                    args: &args,
                    grid: [1, 1, 1],
                }]);
                assert!(refused.is_err(), "this card captures nothing");
            },
            |c| matches!(c, Call::Capture),
        ),
    ];
    for (what, does, is_it) in all {
        let mut b = bench();
        let _list = [b.up(0, 0, 0), b.up(0, 1, 1)];
        does(&mut b);
        let seen = calls();
        assert!(
            seen.len() > 2 && seen[2..].iter().any(is_it),
            "{what}: it never went: {seen:?}"
        );
        begins_with_a_list(&seen, 2);
    }
}

/// **A wait for an idle stream sends the list first**: a drain, and memory of the host that is
/// given back, which the list may read or write. A list that waits makes a stream look idle.
#[test]
fn a_wait_for_idle_streams_sends_the_list_first() {
    // A drain.
    let mut b = bench();
    b.fills(b.far(0), 2 * PIECE, 7);
    let list = [b.up(0, 0, 0), b.up(0, 1, 1)];
    b.rests(HipGpu::drain).expect("a drain");
    begins_with_a_list(&calls(), 2);
    assert!(
        b.holds(b.near(0), 2 * PIECE, 7),
        "the drain is over and the copies did not run"
    );
    assert!(list.iter().all(|t| b.is_done(t)));
    drop(b);

    // Memory given back.
    let mut b = bench();
    b.fills(b.far(0), 2 * PIECE, 9);
    let list = [b.up(0, 0, 0), b.up(0, 1, 1)];
    let far = b.far.take().expect("the host's memory");
    b.rests(|dev| dev.free_host_mem(far));
    begins_with_a_list(&calls(), 2);
    assert!(
        b.holds(b.near(0), 2 * PIECE, 9),
        "the memory was given back before the copies out of it ran"
    );
    assert!(list.iter().all(|t| b.is_done(t)));
}

/// **A device that ends with a list that waits hands nothing over once it has begun to free.** Its
/// tickets can be asked no more.
#[test]
fn a_device_that_ends_frees_nothing_before_a_list_goes() {
    let mut b = bench();
    let _list = [b.up(0, 0, 0), b.up(0, 1, 1)];
    b.dev = None;
    let seen = calls();
    let frees = seen
        .iter()
        .position(|c| matches!(c, Call::Free))
        .expect("the card's memory is freed");
    assert!(
        lists(&seen[frees..]).is_empty(),
        "a copy behind a free: {seen:?}"
    );
}

// ---------------------------------------------------------------- what may be in one list
/// **A list goes one way**: a copy back behind copies out begins a list of its own, though no two
/// of them touch one byte.
#[test]
fn a_list_goes_one_way() {
    let mut b = bench();
    let t = [
        b.up(0, 0, 0),
        b.up(0, 1, 1),
        b.down(0, 5, 5),
        b.down(0, 6, 6),
        b.up(0, 2, 2),
        b.up(0, 3, 3),
    ];
    b.is_done(&t[5]);
    assert_eq!(lists(&calls()), [2, 2, 2]);
}

/// **A list is of one stream.**
#[test]
fn a_list_is_of_one_stream() {
    let mut b = bench();
    let t = [b.up(0, 0, 0), b.up(0, 1, 1), b.up(1, 2, 2), b.up(1, 3, 3)];
    b.is_done(&t[3]);
    let seen = calls();
    assert_eq!(lists(&seen), [2, 2]);
    let on: BTreeSet<usize> = seen
        .iter()
        .filter_map(|c| {
            if let Call::Batch(_, s) = c {
                Some(*s)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(on.len(), 2, "{seen:?}");
}

/// **No piece reads what another one of its list writes**: a page goes out, and comes back at once
/// from the same place of the host, to another page. The order is kept, so the bytes are right.
#[test]
fn no_piece_reads_what_another_one_of_the_list_writes() {
    let mut b = bench();
    for round in 0..20_u8 {
        b.fills(b.near(0), 2 * PIECE, round + 1);
        let t = [
            b.down(0, 7, 0),
            b.down(0, 8, 1),
            b.up(0, 3, 7),
            b.up(0, 4, 8),
        ];
        assert!(!b.is_done(&t[3]));
        pretend().run_all();
        assert!(
            b.holds(b.near(3 * PIECE), 2 * PIECE, round + 1),
            "round {round}: what came back is not what went"
        );
        assert!(
            calls().iter().all(apart),
            "a piece reads what another one of its list writes"
        );
    }
}

/// Whether no two pieces of a call touch a byte that one of them writes.
fn apart(c: &Call) -> bool {
    let Call::Batch(pieces, _) = c else {
        return true;
    };
    let meet = |a: usize, n: usize, b: usize, m: usize| a < b + m && b < a + n;
    pieces.iter().enumerate().all(|(i, x)| {
        pieces
            .iter()
            .enumerate()
            .all(|(j, y)| i == j || !meet(x.0, x.2, y.0, y.2) && !meet(x.0, x.2, y.1, y.2))
    })
}

/// **Two pieces that write one byte are never in one call**: the later one's bytes stay, on the
/// card and in the host's memory. The same place, one inside the other, and one byte at either end;
/// places that touch and do not meet stay together.
#[test]
fn no_two_pieces_of_a_call_write_one_byte() {
    // The first piece writes bytes P to 2P; the second begins at `.1` and has `.2` bytes.
    const P: usize = PIECE;
    let second = [
        ("the same place", P, P, false),
        ("over all of it", 0, 3 * P, false),
        ("inside it", P + 64, 17 << 10, false),
        ("its first byte", 0, P + 1, false),
        ("its last byte", 2 * P - 1, P, false),
        ("just before it", 0, P, true),
        ("just behind it", 2 * P, P, true),
    ];
    for (what, at, len, together) in second {
        for out in [false, true] {
            for _ in 0..8 {
                let mut b = bench();
                let (to, from) = if out {
                    (b.far(0), b.near(0))
                } else {
                    (b.near(0), b.far(0))
                };
                let plus = |a: RawAddr, n: usize| match a {
                    RawAddr::Device(x) => RawAddr::Device(x + n as u64),
                    RawAddr::MappedHost(x) => RawAddr::MappedHost(x + n as u64),
                };
                b.fills(plus(from, 10 * P), P, 1);
                b.fills(plus(from, 20 * P), len, 2);
                // One far away, that both could go with.
                let _far = b.copies(0, plus(to, 40 * P), plus(from, 40 * P), P);
                let _first = b.copies(0, plus(to, P), plus(from, 10 * P), P);
                let last = b.copies(0, plus(to, at), plus(from, 20 * P), len);
                b.is_done(&last);
                let seen = calls();
                assert!(
                    seen.iter().all(apart),
                    "{what}, out: {out}: two pieces of one call write one byte"
                );
                assert_eq!(
                    lists(&seen) == [3],
                    together,
                    "{what}, out: {out}: {:?}",
                    lists(&seen)
                );
                pretend().run_all();
                assert!(
                    b.holds(plus(to, at), len, 2),
                    "{what}, out: {out}: the later copy's bytes are gone"
                );
            }
        }
    }
}

// ---------------------------------------------------------------- the event's slot
/// **An event is not used again while anybody has a ticket of it**, and no ticket goes back whose
/// list still waits.
#[test]
fn an_event_is_free_with_its_last_ticket() {
    let mut b = bench();
    let [x, y, z] = [b.up(0, 0, 0), b.up(0, 1, 1), b.up(0, 2, 2)];
    let x = b
        .dev()
        .recycle(x)
        .expect_err("a ticket of a list that waits went back");
    b.dev().wait(&x).expect("a wait");
    let event = |seen: &[Call]| {
        seen.iter().find_map(|c| {
            if let Call::Record(e, _) = c {
                Some(*e)
            } else {
                None
            }
        })
    };
    let first = event(&calls()).expect("the list's event");
    b.dev().recycle(x).expect("the first ticket goes back");
    b.dev().recycle(y).expect("the second");
    // One ticket is out: the event has to stay as it is, so the next list needs one of its own.
    let other = b.up(0, 3, 3);
    assert!(!b.is_done(&other));
    assert!(
        b.is_done(&z),
        "the ticket that is still out does not say done any more"
    );
    assert_ne!(
        event(&calls()).expect("the second list's event"),
        first,
        "used again while a ticket was out"
    );
    b.dev().recycle(z).expect("the last ticket");
    let third = b.up(0, 4, 4);
    b.dev().wait(&third).expect("a wait");
    assert_eq!(event(&calls()), Some(first), "free with its last ticket");
    assert_eq!(pretend().events, 2);
}

/// **The host's memory of a piece stays its ticket's until the event's end**: a caller that writes
/// there as soon as a ticket may go back never harms a copy. The control: one that writes while the
/// ticket is out does, so this bench would show it.
#[test]
fn a_place_goes_back_only_behind_the_events_end() {
    for careful in [true, false] {
        let mut b = bench();
        b.fills(b.far(0), 2 * PIECE, 1);
        let [x, y] = [b.up(0, 0, 0), b.up(0, 1, 1)];
        let mut out = vec![(x, 0), (y, 1)];
        for asked in [false, true] {
            // The caller asks nothing at first and takes every place that it is given.
            if let Some((t, _)) = out.first().filter(|_| asked) {
                assert!(!b.is_done(t), "reported as done, and nothing ran");
            }
            let tried = std::mem::take(&mut out);
            for (t, place) in tried {
                let done = asked && b.is_done(&t);
                match if done || !asked {
                    b.dev().recycle(t)
                } else {
                    Err(t)
                } {
                    Ok(()) => b.fills(b.far(place * PIECE), PIECE, 9),
                    Err(t) => out.push((t, place)),
                }
            }
        }
        assert_eq!(out.len(), 2, "a place came back before the copy ran");
        if !careful {
            b.fills(b.far(0), PIECE, 9);
        }
        pretend().run_all();
        assert_eq!(
            b.holds(b.near(0), 2 * PIECE, 1),
            careful,
            "careful: {careful}"
        );
        for (t, _) in out {
            assert!(b.is_done(&t));
            b.dev().recycle(t).expect("the end was reported");
        }
    }
}

// ---------------------------------------------------------------- a failure
/// **A list that fails, or whose event does, ends the device for good**: each of its tickets is
/// answered with an error and never with an end, nothing goes a second time, and no more is taken.
/// An earlier event that is over does not hide it. So too when the driver refuses the attribute of
/// a list, its order: the list does not go again without it, nor piece by piece.
#[test]
fn a_failed_list_ends_the_device() {
    let well = (usize::MAX, usize::MAX);
    for (what, good, unknown) in [
        ("the batch call", (1, usize::MAX), None),
        ("the event", (usize::MAX, 1), None),
        ("the attribute, wrong", well, Some(INVALID_VALUE)),
        ("the attribute, not supported", well, Some(NOT_SUPPORTED)),
    ] {
        let mut b = bench();
        // The event was done once: one that was not recorded anew would be reported as done.
        let old = b.up(0, 0, 0);
        let also = b.up(0, 1, 1);
        pretend().good = good;
        b.dev().wait(&old).expect("a wait");
        b.dev().recycle(old).expect("back");
        b.dev().recycle(also).expect("back");
        calls();
        // The one that the list before had, so this list's too.
        let named = pretend().access.expect("one attribute for all pieces");
        pretend().unknown = unknown.map(|answer| (named, answer));
        let list = [b.up(0, 2, 2), b.up(0, 3, 3)];
        assert_eq!(pretend().events, 1, "the same event");
        assert!(
            b.dev().query(&list[0]).is_err(),
            "{what}: the failure is reported"
        );
        assert_eq!(lists(&calls()), [2], "{what}");
        // From here on the driver is well again.
        pretend().good = well;
        pretend().unknown = None;
        for t in &list {
            assert!(b.dev().query(t).is_err(), "{what}: a question");
            assert!(b.dev().wait(t).is_err(), "{what}: a wait");
            assert!(
                b.dev().wait_device(1, t).is_err(),
                "{what}: a wait on the card"
            );
        }
        let (to, from) = (b.near(0), b.far(0));
        assert!(
            b.dev().copy(0, &[(to, from, PIECE)], true).is_err(),
            "{what}: a copy was taken"
        );
        let args = kernel_args(&[Slot::Null], &[8]).expect("one word");
        let k = b.kernel;
        assert!(
            b.dev().launch(0, k, &args, [1, 1, 1]).is_err(),
            "{what}: a launch was taken"
        );
        for t in list {
            assert!(
                b.dev().recycle(t).is_err(),
                "{what}: a ticket went back whose end nobody saw"
            );
        }
        // It comes to rest, and the list does not go once more.
        let rest = b.rests(HipGpu::drain);
        assert!(
            !matches!(
                rest,
                Ok(coral_runtime_plugin::plugin::backend::Drained::Clean)
            ),
            "{what}: a drain that says all is well"
        );
        let seen = calls();
        assert!(
            lists(&seen).is_empty(),
            "{what}: something went behind the failure: {seen:?}"
        );
        assert!(
            !seen.iter().any(|c| matches!(c, Call::Launch(_))),
            "{what}: {seen:?}"
        );
        b.dev = None;
        assert!(
            lists(&calls()).is_empty(),
            "{what}: something went as the device ended"
        );
    }
}

/// **A call that finds the list failing in front of it says that work may be in flight**: pieces of
/// the list may run, whatever became of the call itself. The control: a call that this backend
/// refuses by itself, with nothing waiting, is not.
#[test]
fn a_list_that_fails_in_front_of_a_call_is_reported_as_in_flight() {
    let one_word = kernel_args(&[Slot::Null], &[8]).expect("one word");
    let two = kernel_args(&[Slot::Null, Slot::Null], &[8, 8]).expect("two words");
    for (what, good) in [
        ("the batch call", (0, usize::MAX)),
        ("the event", (usize::MAX, 0)),
    ] {
        for many in [false, true] {
            let mut b = bench();
            let k = b.kernel;
            let own = b
                .dev()
                .launch(0, k, &two, [1, 1, 1])
                .expect_err("sizes that are not the kernel's");
            assert!(!own.in_flight, "control: {own:?}");
            let _list = [b.up(0, 0, 0), b.up(0, 1, 1)];
            pretend().good = good;
            let failed = if many {
                b.dev()
                    .launch_op(0, &[(k, &one_word, [1, 1, 1])], true)
                    .expect_err("the list's failure")
            } else {
                b.dev()
                    .launch(0, k, &one_word, [1, 1, 1])
                    .expect_err("the list's failure")
            };
            assert!(failed.in_flight, "{what}, many: {many}: {failed:?}");
            assert!(
                !calls().iter().any(|c| matches!(c, Call::Launch(_))),
                "{what}: launched behind a failure"
            );
        }
    }
}

/// **Memory of the host that is dropped while a copy out of it waits costs nothing**: it stays
/// until the device ends, as behind a copy that is with the driver, so the copy goes, its bytes
/// come, and the device serves on.
#[test]
fn a_slot_dropped_with_its_copy_waiting_does_not_end_the_device() {
    let mut b = bench();
    b.fills(b.far(0), 2 * PIECE, 5);
    let list = [b.up(0, 0, 0), b.up(0, 1, 1)];
    let next = b.dev().alloc_host_mem(PIECE).expect("another slot");
    b.far = Some(next);
    assert!(!b
        .dev()
        .query(&list[0])
        .expect("the list goes, though its slot was dropped"));
    pretend().run_all();
    assert!(b.is_done(&list[1]) && b.holds(b.near(0), 2 * PIECE, 5));
    b.fills(b.far(0), PIECE, 6);
    let more = b.up(0, 2, 0);
    b.dev().wait(&more).expect("the device serves on");
    assert!(b.holds(b.near(2 * PIECE), PIECE, 6));
}

/// **A wrong piece is refused in its own call**, one in another GPU's memory too, and the pieces
/// before it and behind it go. (AMD's driver would put a piece of another GPU on that GPU's own
/// stream.)
#[test]
fn a_wrong_piece_is_refused_by_itself() {
    let mut b = bench();
    let first = b.up(0, 0, 0);
    let past = (PLACES - 1) * PIECE + 1;
    let mut other = fake_device_beside(0, on_the_card).expect("another GPU");
    let elsewhere = RawAddr::Device(other.alloc(PIECE).expect("its memory"));
    let wrong = [
        (elsewhere, b.far(PIECE), PIECE),
        (b.far(PIECE), elsewhere, PIECE),
        (b.near(past), b.far(0), PIECE),
        (b.near(0), b.far(past), PIECE),
        (b.near(PIECE), b.far(PIECE), 0),
        (RawAddr::Device(0), b.far(PIECE), PIECE),
    ];
    for piece in wrong {
        assert!(b.dev().copy(0, &[piece], true).is_err(), "{piece:?}");
    }
    let second = b.up(0, 1, 1);
    b.dev().wait(&second).expect("a wait");
    assert!(b.is_done(&first));
    assert_eq!(lists(&calls()), [2]);
    pretend().at_once = true;
}

// ---------------------------------------------------------------- against a plain memory
/// What the two memories hold if each copy runs as it is asked for.
struct Plain {
    near: Vec<u8>,
    far: Vec<u8>,
}

/// A copy whose ticket is out: the bytes of the host's memory that it reads, or that it writes and
/// what then lies there unless a later copy writes there too.
struct Out {
    ticket: Ticket,
    at: usize,
    len: usize,
    wrote: Option<Vec<u8>>,
}

/// **20,000 random rounds against a memory where each copy runs as it is asked for**: copies out,
/// back and on the card, of many lengths and at any place, on both streams, each with half of
/// either memory; the card runs in bits, and the host writes a place as soon as its last ticket is
/// done. At every rest both memories are the plain ones.
#[test]
fn random_copies_give_the_memory_of_one_after_another() {
    const ALL: usize = PLACES * PIECE;
    const HALF: usize = ALL / 2;
    let mut b = bench();
    let mut plain = Plain {
        near: vec![0; ALL],
        far: vec![0; ALL],
    };
    let mut out: Vec<Out> = vec![];
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut dice = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let (mut rests, mut ends, mut writes, mut many) = (0, 0, 0, 0);
    for round in 0..20_000_usize {
        let len = [64, 5_000, PIECE, PIECE][dice(4)];
        let (stream, a, c) = (
            dice(2),
            dice(24) * PIECE / 2 + dice(2) * 777,
            dice(24) * PIECE / 2 + dice(2) * 777,
        );
        let (a, c) = (stream * HALF + a, stream * HALF + c);
        match dice(20) {
            0..=6 => {
                let (to, from) = (b.near(a), b.far(c));
                let ticket = b.copies(stream as u32, to, from, len);
                plain.near[a..a + len].copy_from_slice(&plain.far[c..c + len]);
                out.push(Out {
                    ticket,
                    at: c,
                    len,
                    wrote: None,
                });
            }
            7..=13 => {
                let (to, from) = (b.far(c), b.near(a));
                let ticket = b.copies(stream as u32, to, from, len);
                plain.far[c..c + len].copy_from_slice(&plain.near[a..a + len]);
                for o in out
                    .iter_mut()
                    .filter(|o| o.at < c + len && c < o.at + o.len)
                {
                    o.wrote = None;
                }
                out.push(Out {
                    ticket,
                    at: c,
                    len,
                    wrote: Some(plain.far[c..c + len].to_vec()),
                });
            }
            14 if a + len <= c || c + len <= a => {
                let (to, from) = (b.near(a), b.near(c));
                b.dev()
                    .copy(stream as u32, &[(to, from, len)], false)
                    .expect("a copy on the card");
                plain.near.copy_within(c..c + len, a);
            }
            15 => {
                // The host writes where no ticket is out.
                if out.iter().all(|o| o.at + o.len <= c || c + len <= o.at) {
                    b.fills(b.far(c), len, round as u8);
                    plain.far[c..c + len].fill(round as u8);
                    writes += 1;
                }
            }
            16 | 17 => {
                let mut card = pretend();
                let streams: Vec<usize> = card.streams.keys().copied().collect();
                for _ in 0..dice(6) {
                    if let Some(s) = streams.get(dice(streams.len().max(1))) {
                        card.run_one(*s);
                    }
                }
            }
            _ => {
                for o in std::mem::take(&mut out) {
                    if !b.is_done(&o.ticket) {
                        out.push(o);
                        continue;
                    }
                    if let Some(wrote) = &o.wrote {
                        assert!(
                            Bench::bytes(b.far(o.at), o.len) == &wrote[..],
                            "round {round}: reported as done, and other bytes lie there"
                        );
                    }
                    b.dev()
                        .recycle(o.ticket)
                        .expect("a ticket that is done goes back");
                    ends += 1;
                }
            }
        }
        if dice(400) == 0 {
            b.rests(HipGpu::drain).expect("a drain");
            assert!(
                Bench::bytes(b.near(0), ALL) == &plain.near[..],
                "round {round}: the card's memory"
            );
            assert!(
                Bench::bytes(b.far(0), ALL) == &plain.far[..],
                "round {round}: the host's memory"
            );
            rests += 1;
        }
        let seen = calls();
        assert!(
            seen.iter().all(apart),
            "round {round}: two pieces of a list touch one byte"
        );
        many += lists(&seen).iter().filter(|n| **n > 1).count();
    }
    assert!(
        rests > 20 && ends > 5_000 && writes > 50 && many > 500,
        "{rests} rests, {ends} ends, {writes} writes of the host, {many} lists of more than one: too few to say anything"
    );
    let events = pretend().events;
    assert!(
        events < 2_000,
        "{events} events were made: they do not come back"
    );
}

/// **What a piece costs the host's thread as it enters a list**, by the pieces of a round: for a
/// person to read, by hand and in a release build. The pretend driver's own part is in the second
/// number.
#[test]
#[ignore = "a measurement, for a person to read"]
fn time_of_a_piece() {
    for pieces in [20, 1_000, 1_280, 8_192] {
        let mut best = (f64::MAX, f64::MAX);
        for _ in 0..20 {
            let mut b = bench_with(on_the_card, 1 + pieces * 4096 / PIECE);
            // Every second place first, so that what enters later falls between two that wait.
            let of = |i: usize| {
                if i < pieces.div_ceil(2) {
                    2 * i
                } else {
                    2 * (i - pieces.div_ceil(2)) + 1
                }
            };
            let from = std::time::Instant::now();
            let t: Vec<Ticket> = (0..pieces)
                .map(|i| b.copies(0, b.near(of(i) * 4096), b.far(i * 4096), 4096))
                .collect();
            let enters = from.elapsed().as_secs_f64() * 1e6;
            b.is_done(&t[0]);
            let goes = from.elapsed().as_secs_f64() * 1e6 - enters;
            best = (best.0.min(enters), best.1.min(goes));
        }
        println!(
            "PIECES {pieces}: entering {:.1} us, {:.3} us a piece; the call {:.1} us",
            best.0,
            best.0 / pieces as f64,
            best.1
        );
    }
}
