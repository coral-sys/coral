//! **A fake RCCL for CPU runs over two or more fake devices** (outside the trusted base; never in a
//! served build): the eleven entry points hip-ffi's `rccl::with_entries` takes, each with
//! `rccl.h`'s C signature (the unique id passed by pointer). A communicator remembers its group,
//! rank and device. A collective is refused with `ncclInvalidArgument` (4), the reason printed,
//! when the calling thread's current device is not the communicator's, or an operand is not inside
//! one live fake device allocation of that device with the bytes the call reads or writes;
//! otherwise it is recorded in the recorder's call list ([`crate::recorder::Call::Coll`]) and moves
//! no bytes (kernels do nothing on the fake either), but for an all-gather once a test asks for it
//! ([`move_gathers`]). [`mismatches`] then pairs the ranks' calls on each communicator in order: on
//! a GPU a pair that differs in operation, count, type, reduction or root hangs or corrupts; here
//! it is named.
//!
//! **A host wait for a collective that no other rank has joined yet** hangs on a GPU: a collective
//! completes only once every rank of its group has issued its half (a send once its receive is
//! issued). The fake keeps, for each stream, the collectives issued on it that a later event or
//! host wait covers (`on_record`, `on_stream_wait`); a host wait (an event sync, a stream sync)
//! whose collectives miss a half waits a grace ([`set_grace`], 5 s) for another thread to issue it
//! (two threads, one a rank, is legal), and then fails by name ([`unpaired_waits`]) instead of
//! passing; an event query reads not ready meanwhile, and fails the same way once that outlasts the
//! grace. Where one thread drives both ranks, this is how a host wait before every rank's half was
//! issued shows.
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use coral_driver_ffi::Handle;

use crate::faults::{fails, Call as Fault, FAILED};
use crate::recorder::{allocation_of, push, Call};
use crate::test_support::current_device;

pub mod behind;
pub mod fused;
pub mod hang;

type P = *mut c_void;

/// `ncclInvalidArgument`.
pub const INVALID_ARGUMENT: c_int = 4;
/// Bytes of an `ncclUniqueId`.
const ID_BYTES: usize = 128;

/// A collective's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `ncclAllReduce`.
    AllReduce,
    /// `ncclAllGather`.
    AllGather,
    /// `ncclBroadcast`.
    Broadcast,
    /// `ncclReduceScatter`.
    ReduceScatter,
    /// `ncclSend`.
    Send,
    /// `ncclRecv`.
    Recv,
}

/// A communicator as joined: its group's id (the unique id's first 8 bytes), this rank, the group
/// size and the device current at the join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Comm {
    /// The group's id.
    pub group: u64,
    /// This rank.
    pub rank: u32,
    /// The group size.
    pub nranks: u32,
    /// The device current at the join.
    pub device: c_int,
}

/// One collective call (or one side of a pair) on a communicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coll {
    /// The communicator.
    pub comm: Comm,
    /// The kind.
    pub op: Op,
    /// The element count as the call passes it (a gather's send count, a reduce-scatter's receive
    /// count).
    pub count: usize,
    /// The element type code.
    pub dtype: c_int,
    /// The reduction (`ncclSum` 0), or -1 for a call without one.
    pub redop: c_int,
    /// A broadcast's root or a pair's peer, or -1.
    pub root: c_int,
    /// The send operand (0 for a receive).
    pub send: u64,
    /// The receive operand (0 for a send).
    pub recv: u64,
    /// The stream.
    pub stream: u64,
}

impl Coll {
    /// What the ranks of a group must agree on, in a line.
    fn shape(&self) -> String {
        format!(
            "{:?} count {} type {} op {} root {}",
            self.op, self.count, self.dtype, self.redop, self.root
        )
    }
}

/// Every communicator joined, by handle (its index plus one, scaled; never null).
static COMMS: Mutex<Vec<Comm>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
const HANDLE_BASE: u64 = 0xcc00_0000;

fn comm_of(h: P) -> Option<Comm> {
    let i = (h as u64)
        .checked_sub(HANDLE_BASE)?
        .checked_div(16)?
        .checked_sub(1)?;
    COMMS.lock().ok()?.get(usize::try_from(i).ok()?).copied()
}

/// Bytes of one element of type `dtype` (`rccl.h`'s codes), or `None` for a code it lacks.
fn elem_bytes(dtype: c_int) -> Option<usize> {
    match dtype {
        0 | 1 => Some(1),
        6 | 9 => Some(2),
        2 | 3 | 7 => Some(4),
        4 | 5 | 8 => Some(8),
        _ => None,
    }
}

/// A refusal, its reason printed.
fn refuse(why: String) -> c_int {
    eprintln!("fake RCCL: refused: {why}");
    INVALID_ARGUMENT
}

/// How long a host wait, or a query asked again and again, stands for a collective that misses a
/// half, which another thread may still issue, before it fails.
struct Grace {
    lasts: Duration,
    /// Whether one failure takes it away ([`set_grace_once`]).
    once: bool,
}

/// The grace of a wait that does not end by itself: longer than any test.
const NO_GRACE_ENDS: Duration = Duration::from_secs(3600);

impl Grace {
    /// Whether a wait or query that stood for `stood` fails now. Under a grace for one, the first
    /// that is told so takes it: every other one, begun before or after, is told no from then on.
    fn is_over(&mut self, stood: Duration) -> bool {
        let over = stood >= self.lasts;
        if over && self.once {
            *self = Grace {
                lasts: NO_GRACE_ENDS,
                once: false,
            };
        }
        over
    }
}

/// 5 s unless [`set_grace`] or [`set_grace_once`] changed it. Every look of a wait asks it anew, so
/// a change holds for the waits that stand then too.
static GRACE: Mutex<Grace> = Mutex::new(Grace {
    lasts: Duration::from_secs(5),
    once: false,
});

/// **Set how long a host wait waits for a missing half** before it fails (a test that plants one
/// shortens it).
pub fn set_grace(d: Duration) {
    *GRACE.lock().unwrap_or_else(PoisonError::into_inner) = Grace {
        lasts: d,
        once: false,
    };
}

/// **[`set_grace`] for one failure alone**: the first host wait or query that stood for `d` fails.
/// Every other one then stands until its half comes or its communicator is aborted, for an hour at
/// the most, so that how a caller cleans up after the failed one hangs on no clock of the fake.
pub fn set_grace_once(d: Duration) {
    *GRACE.lock().unwrap_or_else(PoisonError::into_inner) = Grace {
        lasts: d,
        once: true,
    };
}

/// Whether a host wait or query that found a half missing since `since` fails now.
fn grace_is_over(since: Instant) -> bool {
    GRACE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_over(since.elapsed())
}

/// A wait or a query for a missing half fails: `line` says which and why.
fn gave_up(line: String) -> c_int {
    eprintln!("fake RCCL: {line}");
    if let Ok(mut u) = UNPAIRED.lock() {
        u.push(line);
    }
    UNPAIRED_WAIT
}
/// The code a host wait that would hang on a GPU returns (`hipErrorUnknown`); its reason is in
/// [`unpaired_waits`].
pub const UNPAIRED_WAIT: c_int = 999;

/// What a host wait after a collective needs before it can end: every rank of a group made at least
/// `n` collectives (not counting sends and receives), or the other side of a pair made at least `n`
/// of its halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Need {
    /// `n` collectives from every rank of `group` (size `nranks`), the last one `op`, made by
    /// `rank`.
    All {
        group: u64,
        nranks: u32,
        n: usize,
        rank: u32,
        op: Op,
    },
    /// `n` receives on rank `to` from rank `from` (`recv` false: `n` sends from `from` to `to`).
    Pair {
        group: u64,
        from: u32,
        to: u32,
        n: usize,
        recv: bool,
    },
}

impl Need {
    /// What identifies the need apart from its count (a later need of the same key covers an
    /// earlier one).
    fn key(&self) -> (u64, u8, u32, u32) {
        match *self {
            Need::All { group, rank, .. } => (group, 0, rank, 0),
            Need::Pair {
                group,
                from,
                to,
                recv,
                ..
            } => (group, 1 + u8::from(recv), from, to),
        }
    }
    fn count(&self) -> usize {
        match *self {
            Need::All { n, .. } | Need::Pair { n, .. } => n,
        }
    }
}

/// A stream's needs, by [`Need::key`].
type Needs = BTreeMap<(u64, u8, u32, u32), Need>;

/// Collectives made, by (group, rank); halves of pairs made, by (group, from, to, is a receive).
#[derive(Default)]
struct Made {
    colls: BTreeMap<(u64, u32), usize>,
    halves: BTreeMap<(u64, u32, u32, bool), usize>,
    /// The needs a host wait on each stream covers, by key, the largest count kept.
    on_stream: BTreeMap<u64, Needs>,
    /// The needs each event's last record covers.
    at_event: BTreeMap<u64, Vec<Need>>,
    /// The communicators aborted, by (group, rank), and from when on their uncompleted collectives
    /// are over.
    aborted: BTreeMap<(u64, u32), Instant>,
    /// The ranks whose GPU stands still ([`hang::hang_next`]), by (group, rank): how many
    /// collectives it did before that.
    stands: BTreeMap<(u64, u32), usize>,
    /// The rank whose GPU stops at its next collective.
    stops_next: Option<u32>,
    /// How often an abort of (group, rank) that waits found that it may not come back yet.
    looks: BTreeMap<(u64, u32), usize>,
}
static MADE: Mutex<Made> = Mutex::new(Made {
    colls: BTreeMap::new(),
    halves: BTreeMap::new(),
    on_stream: BTreeMap::new(),
    at_event: BTreeMap::new(),
    aborted: BTreeMap::new(),
    stands: BTreeMap::new(),
    stops_next: None,
    looks: BTreeMap::new(),
});
/// Every host wait that failed because a collective missed a half, its reason.
static UNPAIRED: Mutex<Vec<String>> = Mutex::new(Vec::new());

impl Made {
    /// Whether an abort ended what this rank's communicator had not done.
    fn over(&self, rank: &(u64, u32)) -> bool {
        self.aborted
            .get(rank)
            .is_some_and(|from| *from <= Instant::now())
    }

    /// How many collectives this rank's GPU did: all it was given, unless it stands still.
    fn done(&self, rank: (u64, u32)) -> usize {
        let given = self.colls.get(&rank).copied().unwrap_or(0);
        self.stands.get(&rank).map_or(given, |n| given.min(*n))
    }
}

fn cover(m: &mut Made, stream: u64, needs: impl IntoIterator<Item = Need>) {
    let on = m.on_stream.entry(stream).or_default();
    for x in needs {
        let e = on.entry(x.key()).or_insert(x);
        if x.count() > e.count() {
            *e = x;
        }
    }
}

/// The halves issued so far of each collective that misses some, by group and by its number there.
type Halves = BTreeMap<(u64, usize), Vec<Coll>>;

/// The element type of the all-gathers that move their bytes, and those of them whose halves are
/// not all issued. `None`: none does.
static GATHERS: Mutex<Option<(c_int, Halves)>> = Mutex::new(None);

/// **Every later all-gather of elements of type `dtype` moves its bytes**: once the last rank has
/// issued its half, each rank's receive operand has every rank's send bytes, rank `r`'s in part
/// `r`.
///
/// A rank's later calls do not wait for that on the fake, as they do on a GPU: one that replays its
/// whole graph first has run what comes after the gather before the bytes move. So a test names an
/// element type after whose gathers nothing in the graph uses the memory of their operands, or has
/// that work wait ([`behind::work_waits_for_gathers`]).
pub fn move_gathers(dtype: c_int) {
    if let Ok(mut g) = GATHERS.lock() {
        *g = Some((dtype, Halves::new()));
    }
}

/// **A wrong all-gather**, among those that move their bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatherFault {
    /// This rank's receive operand keeps what it held.
    KeepsOld(u32),
    /// Each rank's part is where the other's belongs.
    RanksExchanged,
    /// Every rank gets what the gather before this one sent.
    TheOneBefore,
}

/// The fault of the next gather, and what the last one sent.
static WRONG: Mutex<(Option<GatherFault>, Vec<Vec<u8>>)> = Mutex::new((None, Vec::new()));

/// The next all-gather that moves its bytes is wrong as `fault` says, and no later one.
pub fn plant_gather(fault: GatherFault) {
    if let Ok(mut w) = WRONG.lock() {
        w.0 = Some(fault);
    }
}

/// Half `c` of the `n`-th collective of its group and rank is issued: moves the bytes when it is
/// the last one of an all-gather.
fn gathered(c: &Coll, n: usize) -> Result<(), String> {
    let mut all = GATHERS.lock().map_err(|_| "a test panicked in a gather")?;
    let ours = |x: &&mut (c_int, Halves)| c.op == Op::AllGather && c.dtype == x.0;
    let Some((_, waiting)) = all.as_mut().filter(ours) else {
        return Ok(());
    };
    let halves = waiting.entry((c.comm.group, n)).or_default();
    halves.push(*c);
    if halves.len() < c.comm.nranks as usize {
        behind::stands(c);
        return Ok(());
    }
    let halves = waiting.remove(&(c.comm.group, n)).unwrap_or_default();
    let bytes = c.count * elem_bytes(c.dtype).ok_or("an element type")?;
    let mut parts = vec![vec![]; halves.len()];
    for h in &halves {
        *parts.get_mut(h.comm.rank as usize).ok_or("a rank")? =
            crate::bodies::read(h.comm.device, h.send, bytes)?;
    }
    let mut wrong = WRONG.lock().map_err(|_| "a test panicked in a gather")?;
    let fault = wrong.0.take();
    let before = std::mem::replace(&mut wrong.1, parts.clone());
    match fault {
        Some(GatherFault::RanksExchanged) => parts.reverse(),
        Some(GatherFault::TheOneBefore) => parts = before,
        Some(GatherFault::KeepsOld(_)) | None => {}
    }
    let written = halves
        .iter()
        .filter(|h| fault != Some(GatherFault::KeepsOld(h.comm.rank)));
    let moved = written
        .into_iter()
        .try_for_each(|h| crate::bodies::write(h.comm.device, h.recv, &parts.concat()));
    halves.iter().for_each(behind::is_done);
    moved
}

/// Counts collective `c` as made and adds what a later host wait on its stream needs.
fn made(c: &Coll) {
    let Ok(mut m) = MADE.lock() else { return };
    let g = c.comm.group;
    let need = match c.op {
        Op::Send | Op::Recv => {
            let recv = matches!(c.op, Op::Recv);
            let peer = u32::try_from(c.root).unwrap_or(u32::MAX);
            let (from, to) = if recv {
                (peer, c.comm.rank)
            } else {
                (c.comm.rank, peer)
            };
            let k = m.halves.entry((g, from, to, recv)).or_default();
            *k += 1;
            Need::Pair {
                group: g,
                from,
                to,
                n: *k,
                recv: !recv,
            }
        }
        op => {
            let k = m.colls.entry((g, c.comm.rank)).or_default();
            *k += 1;
            let n = *k;
            if let Err(why) = gathered(c, n) {
                eprintln!("fake RCCL: a gather that moved nothing: {why}");
            }
            if m.stops_next.take_if(|r| *r == c.comm.rank).is_some() {
                m.stands.insert((g, c.comm.rank), n - 1);
            }
            Need::All {
                group: g,
                nranks: c.comm.nranks,
                n,
                rank: c.comm.rank,
                op,
            }
        }
    };
    cover(&mut m, c.stream, [need]);
}

/// The group and rank that made the call which raised this need.
fn issuer(x: &Need) -> (u64, u32) {
    match *x {
        Need::All { group, rank, .. } => (group, rank),
        Need::Pair {
            group,
            from,
            to,
            recv,
            ..
        } => (group, if recv { from } else { to }),
    }
}

/// The first need of `needs` not met yet, as a reason (a need of an aborted communicator is met:
/// the abort ended it).
fn missing(m: &Made, needs: &[Need]) -> Option<String> {
    needs.iter().filter(|x| !m.over(&issuer(x))).find_map(|x| match *x {
        Need::All { group, nranks, n, rank, op } => (0..nranks)
            .find(|r| m.done((group, *r)) < n)
            .map(|r| format!("rank {rank}'s collective {n} on group {group:#x} ({op:?}) has no rank {r} half yet")),
        Need::Pair { group, from, to, n, recv } => (m.halves.get(&(group, from, to, recv)).copied().unwrap_or(0) < n)
            .then(|| {
                let (half, side) = if recv { ("receive", to) } else { ("send", from) };
                format!("group {group:#x}: pair {n} from rank {from} to rank {to} has no {half} on rank {side} yet")
            }),
    })
}

/// The needs a host wait on `stream` covers.
fn stream_needs(m: &Made, stream: u64) -> Vec<Need> {
    m.on_stream
        .get(&stream)
        .map(|on| on.values().copied().collect())
        .unwrap_or_default()
}

/// **Event `e` recorded on `stream`**: it covers the collectives issued on the stream so far.
pub(crate) fn on_record(e: u64, stream: u64) {
    if let Ok(mut m) = MADE.lock() {
        let needs = stream_needs(&m, stream);
        m.at_event.insert(e, needs);
    }
}

/// **`stream` waits on event `e`**: a later host wait on the stream covers what the event covers.
pub(crate) fn on_stream_wait(stream: u64, e: u64) {
    if let Ok(mut m) = MADE.lock() {
        let needs = m.at_event.get(&e).cloned().unwrap_or_default();
        cover(&mut m, stream, needs);
    }
}

#[cfg(test)]
thread_local! {
    /// What a test asks in place of the grace for the host waits of its own thread: whether the
    /// wait is over. The grace is the whole process's, and a clock's.
    static OVER: std::cell::RefCell<Option<Box<dyn FnMut() -> bool>>> = const { std::cell::RefCell::new(None) };
}

/// Whether a host wait that began at `since` is over, asked after each look that found a half
/// missing.
fn wait_is_over(since: Instant) -> bool {
    #[cfg(test)]
    if let Some(over) = OVER.with_borrow_mut(|o| o.as_mut().map(|f| f())) {
        return over;
    }
    grace_is_over(since)
}

/// Waits up to the grace until `needs()` is met; else records `what` with the reason and returns
/// [`UNPAIRED_WAIT`].
fn host_wait(what: String, needs: impl Fn(&Made) -> Vec<Need>) -> c_int {
    let since = Instant::now();
    let mut stands = None;
    loop {
        let why = match MADE.lock() {
            Ok(m) => missing(&m, &needs(&m)),
            Err(_) => return 3,
        };
        let Some(why) = why else { return 0 };
        if wait_is_over(since) {
            return gave_up(format!(
                "{what}: {why}; on a GPU this wait hangs (issue every rank's half before a host wait)"
            ));
        }
        stands.get_or_insert_with(hang::Stands::new);
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// **A host wait for event `e`**: 0 once every collective it covers has all its halves.
pub(crate) fn wait_event(e: u64) -> c_int {
    host_wait(format!("host wait for event {e:#x}"), |m| {
        m.at_event.get(&e).cloned().unwrap_or_default()
    })
}

/// **A host wait for every call on `stream`**.
pub(crate) fn wait_stream(stream: u64) -> c_int {
    host_wait(format!("host wait for stream {stream:#x}"), |m| {
        stream_needs(m, stream)
    })
}

/// **Whether event `e` reads as done**: every collective it covers has all its halves (no waiting).
#[cfg(test)]
pub(crate) fn event_ready(e: u64) -> bool {
    MADE.lock()
        .is_ok_and(|m| missing(&m, &m.at_event.get(&e).cloned().unwrap_or_default()).is_none())
}

/// When a query first found each event's collectives missing a half.
static UNMET_SINCE: Mutex<BTreeMap<u64, Instant>> = Mutex::new(BTreeMap::new());

/// **A query of event `e`**: 0 when every collective it covers has all its halves; `NOT_READY`
/// while one misses a half for less than the grace since a query first saw it missing (another
/// thread may still issue it); then [`UNPAIRED_WAIT`], named in [`unpaired_waits`], as a host wait
/// does: polling it would never end on a GPU.
pub(crate) fn query_event(e: u64, not_ready: c_int) -> c_int {
    let why = match MADE.lock() {
        Ok(m) => missing(&m, &m.at_event.get(&e).cloned().unwrap_or_default()),
        Err(_) => return 3,
    };
    let Ok(mut since) = UNMET_SINCE.lock() else {
        return 3;
    };
    let Some(why) = why else {
        since.remove(&e);
        return 0;
    };
    let first = *since.entry(e).or_insert_with(Instant::now);
    if !grace_is_over(first) {
        return not_ready;
    }
    since.remove(&e);
    gave_up(format!("query of event {e:#x}: {why}; on a GPU polling it never ends (issue every rank's half first)"))
}

/// **Collective `c`, captured earlier, issued again by a replay on `stream`**: recorded and counted
/// as one more half of its group, as a call made now.
pub(crate) fn replayed(c: Coll, stream: u64) {
    let c = Coll { stream, ..c };
    push(Call::Coll(c));
    behind::then(c.stream, behind::Work::Half(c));
}

/// **Every host wait or event query that failed because a collective missed a half**, each with its
/// reason, in order.
pub fn unpaired_waits() -> Vec<String> {
    UNPAIRED.lock().map(|u| u.clone()).unwrap_or_default()
}

/// Checks the call's device and operands (each `(address, elements)`), then records it.
fn enqueue(c: Coll, operands: &[(u64, usize)]) -> c_int {
    let here = current_device();
    if here != c.comm.device {
        return refuse(format!(
            "{:?} on rank {}'s communicator (device {}) with device {here} current",
            c.op, c.comm.rank, c.comm.device
        ));
    }
    let Some(elem) = elem_bytes(c.dtype) else {
        return refuse(format!("{:?}: element type {}", c.op, c.dtype));
    };
    for (addr, n) in operands {
        let Some(bytes) = n.checked_mul(elem) else {
            return refuse(format!("{:?}: {n} elements overflow", c.op));
        };
        match allocation_of(*addr) {
            Some((base, len, dev)) if dev == c.comm.device && *addr - base + bytes as u64 <= len as u64 => {}
            Some((base, len, dev)) => {
                return refuse(format!(
                    "{:?} on rank {}: {bytes} bytes at {addr:#x} in an allocation of {len} bytes at {base:#x} on device {dev} (the communicator's device is {})",
                    c.op, c.comm.rank, c.comm.device
                ))
            }
            None => {
                return refuse(format!("{:?} on rank {}: {addr:#x} is in no live device allocation", c.op, c.comm.rank))
            }
        }
    }
    // Inside a capture the collective adds its library nodes; it runs (and counts for host waits)
    // at each replay.
    if crate::graph::capture_coll(c.stream as Handle, c) {
        return 0;
    }
    push(Call::Coll(c));
    behind::then(c.stream, behind::Work::Half(c));
    0
}

/// `ncclGetUniqueId`: a fresh group id in the id's first 8 bytes.
///
/// # Safety
/// `id` is 128 writable bytes.
pub unsafe extern "C" fn get_unique_id(id: *mut u8) -> c_int {
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed).to_le_bytes();
    // SAFETY: the caller's contract: 128 writable bytes.
    unsafe {
        std::ptr::write_bytes(id, 0, ID_BYTES);
        std::ptr::copy_nonoverlapping(n.as_ptr(), id, n.len());
    }
    0
}

/// How `ncclCommInitRank` goes for one rank ([`set_joins`]). One that fails at once is planted by
/// `faults::fail`; the peers of one that fails are not told, as in RCCL before its ranks are
/// connected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Join {
    /// Joins at once, whatever the other ranks do (what a rank not named gets).
    #[default]
    AtOnce,
    /// Joins and returns once every rank of its group has joined, however long that takes, as RCCL
    /// does.
    Waits,
    /// Never joins and does not return.
    Hangs,
    /// Joins, and returns only once [`release_joins`] lets it, then with success: a call that ends
    /// late.
    Late,
    /// Fails with [`FAILED`], and only once every other rank of its group is in the call: a test
    /// that counts what those ranks leave needs them there. When one does not come in this time, it
    /// fails with [`REFUSED_ALONE`], the rank printed.
    Refused(Duration),
}

/// What a [`Join::Refused`] returns when another rank of its group did not come into the call in
/// time; no vendor's status.
pub const REFUSED_ALONE: c_int = 998;

/// How each rank's join goes, by rank, and how many joins [`release_joins`] let go.
static JOINS: Mutex<(Vec<Join>, u64)> = Mutex::new((Vec::new(), 0));
/// The joins waiting now.
static WAITING: AtomicU64 = AtomicU64::new(0);
/// What a join that [`release_joins`] let go returns (`ncclRemoteError`).
pub const JOIN_RELEASED: c_int = 6;

/// **Set how every later join goes**, by rank; a rank past the end joins at once.
pub fn set_joins(by_rank: &[Join]) {
    if let Ok(mut j) = JOINS.lock() {
        j.0 = by_rank.to_vec();
    }
}

/// The joins that wait inside the vendor's call now.
pub fn waiting_joins() -> u64 {
    WAITING.load(Ordering::SeqCst)
}

/// **Let every join that waits now go**, with [`JOIN_RELEASED`], or with success ([`Join::Late`]):
/// a test's clean-up, which no GPU offers.
pub fn release_joins() {
    if let Ok(mut j) = JOINS.lock() {
        j.1 += 1;
    }
}

/// A join that waits inside the call, counted by [`waiting_joins`] until it is dropped.
struct Inside {
    /// The joins let go before it came.
    before: u64,
}

impl Inside {
    fn enter() -> Inside {
        let before = Inside::let_go();
        WAITING.fetch_add(1, Ordering::SeqCst);
        Inside { before }
    }

    fn let_go() -> u64 {
        JOINS.lock().map_or(0, |j| j.1)
    }

    /// Waits until `done`, or until [`release_joins`] (then false).
    fn wait_until(self, done: impl Fn() -> bool) -> bool {
        loop {
            if done() {
                return true;
            }
            if Inside::let_go() != self.before {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        WAITING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The first rank of `c`'s group, `but` left out, that has not joined.
fn absent(c: Comm, but: Option<u32>) -> Option<u32> {
    let Ok(all) = COMMS.lock() else {
        return Some(c.rank);
    };
    (0..c.nranks)
        .find(|r| Some(*r) != but && !all.iter().any(|x| (x.group, x.rank) == (c.group, *r)))
}

/// The end of a [`Join::Refused`]: its code, once every other rank is in the call or `limit` has
/// passed.
fn refused_after_the_others(c: Comm, limit: Duration) -> c_int {
    let end = Instant::now() + limit;
    while let Some(r) = absent(c, Some(c.rank)) {
        if Instant::now() >= end {
            eprintln!("fake RCCL: rank {}'s join waited {limit:?} to be refused: rank {r} is not in the call", c.rank);
            return REFUSED_ALONE;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    FAILED
}

/// `ncclCommInitRank`, as [`set_joins`] says for the rank; [`mismatches`] checks every rank joined.
///
/// # Safety
/// `comm` is one writable handle; `id` is 128 readable bytes.
pub unsafe extern "C" fn comm_init_rank(
    comm: *mut P,
    nranks: c_int,
    id: *const u8,
    rank: c_int,
) -> c_int {
    if fails(Fault::Join) {
        return FAILED;
    }
    let mut g = [0u8; 8];
    // SAFETY: the caller's contract: 128 readable bytes.
    unsafe { std::ptr::copy_nonoverlapping(id, g.as_mut_ptr(), g.len()) };
    let (Ok(rank), Ok(nranks)) = (u32::try_from(rank), u32::try_from(nranks)) else {
        return refuse(format!("rank {rank} of {nranks}"));
    };
    if rank >= nranks {
        return refuse(format!("rank {rank} of {nranks}"));
    }
    let c = Comm {
        group: u64::from_le_bytes(g),
        rank,
        nranks,
        device: current_device(),
    };
    let how = JOINS.lock().map_or(Join::AtOnce, |j| {
        j.0.get(rank as usize).copied().unwrap_or_default()
    });
    // Counted as waiting before the other ranks see that it joined.
    let inside = match how {
        Join::Hangs => {
            let _let_go = Inside::enter().wait_until(|| false);
            return JOIN_RELEASED;
        }
        Join::Refused(limit) => return refused_after_the_others(c, limit),
        Join::AtOnce => None,
        Join::Waits | Join::Late => Some(Inside::enter()),
    };
    let Ok(mut all) = COMMS.lock() else { return 3 };
    all.push(c);
    let h = HANDLE_BASE + 16 * all.len() as u64;
    drop(all);
    if let Some(inside) = inside {
        let whole = inside.wait_until(|| how == Join::Waits && absent(c, None).is_none());
        if how == Join::Waits && !whole {
            return JOIN_RELEASED;
        }
    }
    // SAFETY: the caller's contract: one writable handle.
    unsafe { *comm = h as P };
    push(Call::CommInit(c));
    0
}

/// The ranks whose abort fails, a bit each ([`set_failing_aborts`]).
static ABORTS_FAIL: AtomicU64 = AtomicU64::new(0);
/// What a planted failing abort returns (`ncclInternalError`).
pub const ABORT_FAILED: c_int = 3;

/// **Make every later `ncclCommAbort` of these ranks fail**, ending no collective (a planted
/// fault); every other rank's works.
pub fn set_failing_aborts(ranks: &[u32]) {
    ABORTS_FAIL.store(
        ranks.iter().fold(0, |bits, r| bits | 1 << r),
        Ordering::SeqCst,
    );
}

/// How many communicators (group and rank) had their uncompleted collectives ended: by
/// `ncclCommAbort`, or in [`fused`] by zeros.
pub fn aborts() -> usize {
    MADE.lock().map_or(0, |m| m.aborted.len())
}

/// `ncclCommAbort`: the communicator's uncompleted collectives end, so a host wait for them ends
/// too, as [`hang::set_aborts`] says; or the planted failure of [`set_failing_aborts`].
///
/// # Safety
/// None beyond the C signature: the handle is only compared.
pub unsafe extern "C" fn comm_abort(h: P) -> c_int {
    if let Some(c) = comm_of(h) {
        push(Call::CommEnd(c));
    }
    if fails(Fault::CommEnd) {
        return FAILED;
    }
    if comm_of(h).is_some_and(|c| ABORTS_FAIL.load(Ordering::SeqCst) >> c.rank & 1 == 1) {
        return ABORT_FAILED;
    }
    if let Some(c) = comm_of(h) {
        // A GPU's own hang ends as the abort begins: the call itself may wait.
        crate::hang::aborted(c.device);
        hang::abort(c);
    }
    0
}

fn call(comm: P, f: impl FnOnce(Comm) -> c_int) -> c_int {
    match comm_of(comm) {
        Some(c) => f(c),
        None => refuse(format!("{comm:?} is no communicator")),
    }
}

/// `ncclAllReduce(send, recv, count, type, op, comm, stream)`.
///
/// # Safety
/// None beyond the C signature: operands are only checked against the live fake allocations.
pub unsafe extern "C" fn all_reduce(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    op: c_int,
    comm: P,
    st: P,
) -> c_int {
    call(comm, |c| {
        let x = Coll {
            comm: c,
            op: Op::AllReduce,
            count: n,
            dtype: t,
            redop: op,
            root: -1,
            send: s as u64,
            recv: r as u64,
            stream: st as u64,
        };
        enqueue(x, &[(s as u64, n), (r as u64, n)])
    })
}

/// `ncclAllGather(send, recv, sendcount, type, comm, stream)`.
///
/// # Safety
/// As [`all_reduce`].
pub unsafe extern "C" fn all_gather(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    comm: P,
    st: P,
) -> c_int {
    call(comm, |c| {
        let x = Coll {
            comm: c,
            op: Op::AllGather,
            count: n,
            dtype: t,
            redop: -1,
            root: -1,
            send: s as u64,
            recv: r as u64,
            stream: st as u64,
        };
        enqueue(
            x,
            &[
                (s as u64, n),
                (r as u64, n.saturating_mul(c.nranks as usize)),
            ],
        )
    })
}

/// `ncclBroadcast(send, recv, count, type, root, comm, stream)`: the send operand is read on the
/// root only.
///
/// # Safety
/// As [`all_reduce`].
pub unsafe extern "C" fn broadcast(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    root: c_int,
    comm: P,
    st: P,
) -> c_int {
    call(comm, |c| {
        let x = Coll {
            comm: c,
            op: Op::Broadcast,
            count: n,
            dtype: t,
            redop: -1,
            root,
            send: s as u64,
            recv: r as u64,
            stream: st as u64,
        };
        let on_root = i64::from(c.rank) == i64::from(root);
        let ops: &[(u64, usize)] = if on_root {
            &[(s as u64, n), (r as u64, n)]
        } else {
            &[(r as u64, n)]
        };
        enqueue(x, ops)
    })
}

/// `ncclReduceScatter(send, recv, recvcount, type, op, comm, stream)`.
///
/// # Safety
/// As [`all_reduce`].
pub unsafe extern "C" fn reduce_scatter(
    s: *const c_void,
    r: P,
    n: usize,
    t: c_int,
    op: c_int,
    comm: P,
    st: P,
) -> c_int {
    call(comm, |c| {
        let x = Coll {
            comm: c,
            op: Op::ReduceScatter,
            count: n,
            dtype: t,
            redop: op,
            root: -1,
            send: s as u64,
            recv: r as u64,
            stream: st as u64,
        };
        enqueue(
            x,
            &[
                (s as u64, n.saturating_mul(c.nranks as usize)),
                (r as u64, n),
            ],
        )
    })
}

/// `ncclSend(send, count, type, peer, comm, stream)`.
///
/// # Safety
/// As [`all_reduce`].
pub unsafe extern "C" fn send(
    s: *const c_void,
    n: usize,
    t: c_int,
    peer: c_int,
    comm: P,
    st: P,
) -> c_int {
    call(comm, |c| {
        let x = Coll {
            comm: c,
            op: Op::Send,
            count: n,
            dtype: t,
            redop: -1,
            root: peer,
            send: s as u64,
            recv: 0,
            stream: st as u64,
        };
        enqueue(x, &[(s as u64, n)])
    })
}

/// `ncclRecv(recv, count, type, peer, comm, stream)`.
///
/// # Safety
/// As [`all_reduce`].
pub unsafe extern "C" fn recv(r: P, n: usize, t: c_int, peer: c_int, comm: P, st: P) -> c_int {
    call(comm, |c| {
        let x = Coll {
            comm: c,
            op: Op::Recv,
            count: n,
            dtype: t,
            redop: -1,
            root: peer,
            send: 0,
            recv: r as u64,
            stream: st as u64,
        };
        enqueue(x, &[(r as u64, n)])
    })
}

/// `ncclGroupStart`.
///
/// # Safety
/// None.
pub unsafe extern "C" fn group_start() -> c_int {
    push(Call::Group(true));
    0
}

/// `ncclGroupEnd`.
///
/// # Safety
/// None.
pub unsafe extern "C" fn group_end() -> c_int {
    push(Call::Group(false));
    0
}

/// One ordered pair of ranks' sends and the receiver's matching receives, in call order.
type Pair = (Vec<Coll>, Vec<Coll>);

/// **What the ranks of each group did differently**, each named: a rank that never joined or joined
/// twice, ranks that disagree on the group size; then, rank by rank against rank 0 in call order, a
/// collective whose operation, count, type, reduction or root differs, or one rank making more
/// collectives than another; and per ordered pair of ranks, a send whose matching receive (the same
/// position among that pair's) has another count or type, or is missing.
pub fn mismatches(calls: &[Call]) -> Vec<String> {
    let mut out = vec![];
    let mut groups: BTreeMap<u64, Vec<Comm>> = BTreeMap::new();
    let mut colls: BTreeMap<(u64, u32), Vec<Coll>> = BTreeMap::new();
    let mut pairs: BTreeMap<(u64, u32, u32), Pair> = BTreeMap::new();
    for c in calls {
        match c {
            Call::CommInit(m) => groups.entry(m.group).or_default().push(*m),
            Call::Coll(x) if matches!(x.op, Op::Send) => {
                let peer = u32::try_from(x.root).unwrap_or(u32::MAX);
                pairs
                    .entry((x.comm.group, x.comm.rank, peer))
                    .or_default()
                    .0
                    .push(*x);
            }
            Call::Coll(x) if matches!(x.op, Op::Recv) => {
                let peer = u32::try_from(x.root).unwrap_or(u32::MAX);
                pairs
                    .entry((x.comm.group, peer, x.comm.rank))
                    .or_default()
                    .1
                    .push(*x);
            }
            Call::Coll(x) => colls
                .entry((x.comm.group, x.comm.rank))
                .or_default()
                .push(*x),
            _ => {}
        }
    }
    for (g, members) in &groups {
        let n = members[0].nranks;
        if members.iter().any(|m| m.nranks != n) {
            out.push(format!(
                "group {g}: ranks disagree on the group size: {members:?}"
            ));
        }
        for r in 0..n {
            let k = members.iter().filter(|m| m.rank == r).count();
            if k != 1 {
                out.push(format!("group {g}: rank {r} joined {k} times"));
            }
        }
        let first = colls.get(&(*g, 0)).cloned().unwrap_or_default();
        for r in 1..n {
            let mine = colls.get(&(*g, r)).cloned().unwrap_or_default();
            for (i, (a, b)) in first.iter().zip(&mine).enumerate() {
                if a.shape() != b.shape() {
                    out.push(format!(
                        "group {g}: collective {i}: rank 0 {}, rank {r} {}",
                        a.shape(),
                        b.shape()
                    ));
                }
            }
            if first.len() != mine.len() {
                out.push(format!(
                    "group {g}: rank 0 made {} collectives, rank {r} {}",
                    first.len(),
                    mine.len()
                ));
            }
        }
    }
    for ((g, from, to), (sends, recvs)) in &pairs {
        for (i, (s, r)) in sends.iter().zip(recvs).enumerate() {
            if (s.count, s.dtype) != (r.count, r.dtype) {
                out.push(format!(
                    "group {g}: send {i} from rank {from} to rank {to}: count {} type {}, its receive count {} type {}",
                    s.count, s.dtype, r.count, r.dtype
                ));
            }
        }
        if sends.len() != recvs.len() {
            out.push(format!(
                "group {g}: rank {from} sends {} times to rank {to}, which receives {} times",
                sends.len(),
                recvs.len()
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recorder::{calls_so_far, recording_syms};
    use crate::test_support::set_current_device;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    /// A device allocation of `len` bytes on `device` through the recorder's `malloc`.
    fn alloc(device: c_int, len: usize) -> u64 {
        set_current_device(device);
        let mut p: coral_driver_ffi::Handle = std::ptr::null_mut();
        // SAFETY: one writable pointer.
        let s = unsafe { (recording_syms().malloc)(&mut p, len) };
        assert_eq!(s, 0);
        p as u64
    }

    /// A group of two ranks on devices 0 and 1: its id and the two handles.
    fn two_ranks() -> (u64, [P; 2]) {
        let mut id = [0u8; ID_BYTES];
        // SAFETY: 128 writable bytes.
        assert_eq!(unsafe { get_unique_id(id.as_mut_ptr()) }, 0);
        let mut h = [std::ptr::null_mut(); 2];
        for (r, slot) in (0..2).zip(h.iter_mut()) {
            set_current_device(r);
            // SAFETY: one writable handle, 128 readable bytes.
            assert_eq!(unsafe { comm_init_rank(slot, 2, id.as_ptr(), r) }, 0);
        }
        let mut g = [0u8; 8];
        g.copy_from_slice(&id[..8]);
        (u64::from_le_bytes(g), h)
    }

    /// The recorded calls of group `g` only (tests run at once and share the recorder).
    fn of_group(g: u64) -> Vec<Call> {
        calls_so_far()
            .into_iter()
            .filter(|c| match c {
                Call::CommInit(m) => m.group == g,
                Call::Coll(x) => x.comm.group == g,
                _ => false,
            })
            .collect()
    }

    fn reduce(rank: c_int, h: P, buf: u64, n: usize) -> c_int {
        set_current_device(rank);
        // SAFETY: the fake checks the operands against the live allocations.
        unsafe {
            all_reduce(
                buf as *const c_void,
                buf as P,
                n,
                9,
                0,
                h,
                std::ptr::null_mut(),
            )
        }
    }

    #[test]
    fn matching_all_reduces_on_two_devices_are_recorded_and_agree() {
        let (g, h) = two_ranks();
        let b = [alloc(0, 1024), alloc(1, 1024)];
        assert_eq!(reduce(0, h[0], b[0], 512), 0);
        assert_eq!(reduce(1, h[1], b[1], 512), 0);
        let calls = of_group(g);
        assert_eq!(
            calls.iter().filter(|c| matches!(c, Call::Coll(_))).count(),
            2
        );
        assert!(mismatches(&calls).is_empty(), "{:?}", mismatches(&calls));
    }

    #[test]
    fn planted_a_count_that_differs_on_rank_1_is_named() {
        let (g, h) = two_ranks();
        let b = [alloc(0, 1024), alloc(1, 1024)];
        assert_eq!(reduce(0, h[0], b[0], 512), 0);
        assert_eq!(reduce(1, h[1], b[1], 256), 0);
        let m = mismatches(&of_group(g));
        assert!(
            m.iter()
                .any(|x| x.contains("collective 0") && x.contains("count 256")),
            "{m:?}"
        );
    }

    #[test]
    fn planted_a_missing_collective_and_a_missing_rank_are_named() {
        let (g, h) = two_ranks();
        let b = alloc(0, 1024);
        assert_eq!(reduce(0, h[0], b, 512), 0);
        let m = mismatches(&of_group(g));
        assert!(
            m.iter()
                .any(|x| x.contains("rank 0 made 1 collectives, rank 1 0")),
            "{m:?}"
        );
        let mut id = [0u8; ID_BYTES];
        // SAFETY: 128 writable bytes; one writable handle.
        let mut one: P = std::ptr::null_mut();
        assert_eq!(unsafe { get_unique_id(id.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { comm_init_rank(&mut one, 2, id.as_ptr(), 0) }, 0);
        let mut g2 = [0u8; 8];
        g2.copy_from_slice(&id[..8]);
        let m = mismatches(&of_group(u64::from_le_bytes(g2)));
        assert!(
            m.iter().any(|x| x.contains("rank 1 joined 0 times")),
            "{m:?}"
        );
    }

    #[test]
    fn planted_the_wrong_device_and_an_operand_past_its_allocation_are_refused() {
        let (_, h) = two_ranks();
        let b0 = alloc(0, 1024);
        let b1 = alloc(1, 1024);
        // Rank 0's communicator with device 1 current.
        set_current_device(1);
        // SAFETY: the fake checks the operands.
        let s = unsafe {
            all_reduce(
                b0 as *const c_void,
                b0 as P,
                4,
                9,
                0,
                h[0],
                std::ptr::null_mut(),
            )
        };
        assert_eq!(s, INVALID_ARGUMENT);
        // 1,026 bytes in a 1,024-byte allocation.
        assert_eq!(reduce(0, h[0], b0, 513), INVALID_ARGUMENT);
        // Device 1's buffer on rank 0's communicator.
        assert_eq!(reduce(0, h[0], b1, 4), INVALID_ARGUMENT);
    }

    /// A stream of the test's own (tests run at once; the null stream is shared).
    fn stream(n: u64) -> P {
        (0x5100_0000 + n) as P
    }

    fn reduce_on(rank: c_int, h: P, buf: u64, st: P) -> c_int {
        set_current_device(rank);
        // SAFETY: the fake checks the operands against the live allocations.
        unsafe { all_reduce(buf as *const c_void, buf as P, 64, 9, 0, h, st) }
    }

    /// **A host wait ends once every rank issued its half, and one before that fails by name** (on
    /// a GPU it hangs): rank 0 records an event after its all-reduce; while rank 1 has not issued
    /// its own, a query reads not ready, and a query past the grace and a sync on this thread fail,
    /// the reason naming the missing rank. Then rank 1 issues: the event reads done and both a sync
    /// and a stream sync end. A second thread that issues rank 1's half during rank 0's wait lets
    /// it end (two threads, one a rank, is legal); a stream that waited on the event inherits the
    /// need.
    #[test]
    fn a_host_wait_before_every_ranks_half_is_named() {
        set_grace(Duration::from_millis(500));
        let (g, h) = two_ranks();
        let b = [alloc(0, 1024), alloc(1, 1024)];
        let (s0, s1, e) = (stream(1), stream(2), 0x5200_0001_u64);
        assert_eq!(reduce_on(0, h[0], b[0], s0), 0);
        on_record(e, s0 as u64);
        on_stream_wait(s1 as u64, e);
        assert!(!event_ready(e), "rank 1's half is missing: not ready");
        assert_eq!(
            query_event(e, 600),
            600,
            "a query within the grace reads not ready"
        );
        std::thread::sleep(Duration::from_millis(550));
        assert_eq!(
            query_event(e, 600),
            UNPAIRED_WAIT,
            "a query past the grace fails by name"
        );
        assert!(
            unpaired_waits()
                .iter()
                .any(|l| l.starts_with("query of event")),
            "{:?}",
            unpaired_waits()
        );
        assert_eq!(
            wait_event(e),
            UNPAIRED_WAIT,
            "a sync before rank 1 issued fails"
        );
        let named = unpaired_waits();
        assert!(
            named
                .iter()
                .any(|l| l.contains(&format!("group {g:#x}")) && l.contains("no rank 1 half")),
            "{named:?}"
        );
        assert_eq!(
            wait_stream(s1 as u64),
            UNPAIRED_WAIT,
            "the waiting stream inherits the need"
        );
        assert_eq!(reduce_on(1, h[1], b[1], stream(3)), 0);
        assert!(event_ready(e));
        assert_eq!(wait_event(e), 0);
        assert_eq!(wait_stream(s0 as u64), 0);
        assert_eq!(wait_stream(s1 as u64), 0);

        // Two threads: rank 1's half arrives while rank 0 waits.
        assert_eq!(reduce_on(0, h[0], b[0], s0), 0);
        on_record(e + 1, s0 as u64);
        assert!(!event_ready(e + 1), "rank 1's second half is missing");
        let (h1, b1) = (h[1] as u64, b[1]);
        let at = Arc::new([const { AtomicBool::new(false) }; 2]);
        let theirs = at.clone();
        let other = std::thread::spawn(move || {
            while !theirs[0].load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            let r = reduce_on(1, h1 as P, b1, stream(4));
            theirs[1].store(true, Ordering::SeqCst);
            r
        });
        // No clock: rank 1 issues once the wait has looked, and the wait fails if it still misses
        // the half at a look that began after that.
        let mut issued = false;
        OVER.set(Some(Box::new(move || {
            at[0].store(true, Ordering::SeqCst);
            std::mem::replace(&mut issued, at[1].load(Ordering::SeqCst))
        })));
        assert_eq!(wait_event(e + 1), 0, "it ends with rank 1's half");
        OVER.set(None);
        assert_eq!(other.join().ok(), Some(0));
        assert!(
            mismatches(&of_group(g)).is_empty(),
            "{:?}",
            mismatches(&of_group(g))
        );
    }

    /// Of the waits and queries under a grace for one, begun before the first that fails or after
    /// it, no second one fails; without `once` each does. No clock: a wait's time is passed in.
    #[test]
    fn a_grace_for_one_is_taken_once() {
        let (short, long) = (Duration::from_secs(1), Duration::from_secs(60));
        let mut one = Grace {
            lasts: short,
            once: true,
        };
        assert!(!one.is_over(short / 2), "none fails before its time");
        // Two that stood as long: the first asked takes it, and the other began before that
        // failure.
        assert_eq!(
            [one.is_over(short), one.is_over(short), one.is_over(long)],
            [true, false, false]
        );
        assert!(one.is_over(NO_GRACE_ENDS), "an hour ends each");
        let mut all = Grace {
            lasts: short,
            once: false,
        };
        assert_eq!(
            [
                all.is_over(short),
                all.is_over(short),
                all.is_over(short / 2)
            ],
            [true, true, false]
        );
        // Threads that ask one grace at one time: one of them is told that it fails.
        let one = Mutex::new(Grace {
            lasts: short,
            once: true,
        });
        let ask = || one.lock().is_ok_and(|mut g| g.is_over(long));
        let failed = std::thread::scope(|s| {
            let asked: Vec<_> = (0..8).map(|_| s.spawn(ask)).collect();
            asked
                .into_iter()
                .filter_map(|t| t.join().ok())
                .filter(|f| *f)
                .count()
        });
        assert_eq!(failed, 1);
    }

    /// A send waited for before its receive was issued fails by name; once the receive is issued it
    /// ends.
    #[test]
    fn a_host_wait_for_a_send_before_its_receive_is_named() {
        set_grace(Duration::from_millis(500));
        let (_, h) = two_ranks();
        let (b0, b1) = (alloc(0, 1024), alloc(1, 1024));
        let s0 = stream(10);
        set_current_device(0);
        // SAFETY: the fake checks the operands.
        assert_eq!(unsafe { send(b0 as *const c_void, 64, 7, 1, h[0], s0) }, 0);
        assert_eq!(wait_stream(s0 as u64), UNPAIRED_WAIT);
        assert!(
            unpaired_waits()
                .iter()
                .any(|l| l.contains("no receive on rank 1")),
            "{:?}",
            unpaired_waits()
        );
        set_current_device(1);
        assert_eq!(unsafe { recv(b1 as P, 64, 7, 0, h[1], stream(11)) }, 0);
        assert_eq!(wait_stream(s0 as u64), 0);
    }

    /// An aborted communicator's collective no longer holds a host wait (the abort ended it), as
    /// `ncclCommAbort` does.
    #[test]
    fn an_abort_ends_the_wait_for_an_unpaired_collective() {
        set_grace(Duration::from_millis(500));
        let (_, h) = two_ranks();
        let b = alloc(0, 1024);
        let s0 = stream(20);
        assert_eq!(reduce_on(0, h[0], b, s0), 0);
        assert_eq!(
            wait_stream(s0 as u64),
            UNPAIRED_WAIT,
            "control: before the abort the wait fails"
        );
        // SAFETY: the handle is only compared.
        assert_eq!(unsafe { comm_abort(h[0]) }, 0);
        assert_eq!(wait_stream(s0 as u64), 0);
    }

    #[test]
    fn a_send_and_its_receive_pair_and_a_planted_count_is_named() {
        let (g, h) = two_ranks();
        let (b0, b1) = (alloc(0, 1024), alloc(1, 1024));
        set_current_device(0);
        // SAFETY: the fake checks the operands.
        assert_eq!(
            unsafe { send(b0 as *const c_void, 64, 7, 1, h[0], std::ptr::null_mut()) },
            0
        );
        set_current_device(1);
        assert_eq!(
            unsafe { recv(b1 as P, 64, 7, 0, h[1], std::ptr::null_mut()) },
            0
        );
        assert!(
            mismatches(&of_group(g)).is_empty(),
            "{:?}",
            mismatches(&of_group(g))
        );
        set_current_device(0);
        assert_eq!(
            unsafe { send(b0 as *const c_void, 64, 7, 1, h[0], std::ptr::null_mut()) },
            0
        );
        set_current_device(1);
        assert_eq!(
            unsafe { recv(b1 as P, 32, 7, 0, h[1], std::ptr::null_mut()) },
            0
        );
        let m = mismatches(&of_group(g));
        assert!(
            m.iter().any(|x| x.contains("send 1 from rank 0 to rank 1")),
            "{m:?}"
        );
    }
}
