//! **Where the bytes come from that a chat goes on from**, on the pretend card ([`Card`]): of each
//! place that keeps something for a chat, a page of the pool, a state of the memory, one of the
//! convolution, who wrote it last, a step or the driver's copy out of the host's memory, and what
//! lies in it. The bodies of `states_followed.rs` say each place that a step reads
//! ([`goes_on_from`]) and writes ([`written`]); the driver's copies come by [`edit`], which stands
//! in front of the pretend driver. `kept_judged.rs` reads the lines.
//!
//! **A copy takes time, and its bytes move as late as the queue lets them**: when a kernel runs
//! behind it, or when the host hears of its end. So one that never ran, went elsewhere or was read
//! too early shows in what the next step reads.
//!
//! **The copies may have a queue of their own, the copy stream** ([`Card::own_queue`]): then the
//! two end in either order, an event says something of its own queue alone, and what one queue gave
//! for nothing is asked of the host: a copy takes no place that a step still uses, and no step
//! reads a place before the host heard of its copy's end. Which end comes first is the start's word
//! ([`SLOW`], [`COPIES_FIRST`]), and the card says of each copy which it was.
//!
//! **A place that a copy has is given to nobody before the host heard of the end**
//! ([`Card::given`]): the card sees each launch and each event, so it knows both.
//!
//! The faults ([`PLANTS`]) are made here, so that no code that serves has a switch for one.
//!
//! What it does not show: a kernel's numbers, or that a token is right. It says whose bytes are
//! read.
use coral_driver_ffi::{CoreSyms, Handle};
use coral_ffi_fakes::bodies::{read, write};
use coral_ffi_fakes::test_support::current_device;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// What a place keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Page,
    Memory,
    Convolution,
    /// The rows that a draft model keeps in a page of its own store, laid as a page is.
    Drafts,
}
use Kind::{Convolution, Drafts, Memory, Page};

impl Kind {
    /// What the model itself keeps.
    pub const ALL: [Kind; 3] = [Page, Memory, Convolution];
    /// The bytes of a place: a page has the keys of its rows and after them the values; the memory
    /// 32 heads of 128 by 128 numbers of four bytes; the convolution three rows of 8,192 numbers of
    /// two bytes.
    pub const fn bytes(self) -> u64 {
        match self {
            Page | Drafts => 2 * ROWS as u64 * ROW,
            Memory => 4 * 32 * 128 * 128,
            Convolution => 3 * 8_192 * 2,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Page => "page",
            Memory => "memory",
            Convolution => "convolution",
            Drafts => "drafts",
        }
    }
}

/// The rows of a page.
pub const ROWS: usize = 64;
// The bytes of the keys of one row.
const ROW: u64 = 1_024;

/// How many tokens a place has seen, and their sum.
pub type Said = (u64, u64);

/// `said` with one token more.
pub fn more((count, sum): Said, token: i32) -> Said {
    (
        count + 1,
        sum.wrapping_mul(1_000_003)
            .wrapping_add(1 + u64::from(token.unsigned_abs())),
    )
}

/// The faults, each made at the driver's copies, at a kept state or at what a draft model may look
/// at, and what they leave out.
pub const PLANTS: [&str; 15] = [
    "kept-state-of-another",
    "wrong-source",
    "target-twice",
    "nothing-back",
    "no-memory-back",
    "no-convolution-back",
    "no-last-page-back",
    "no-page-back",
    "end-told-early",
    "copy-fails",
    "copy-out-fails",
    "never-filled",
    "filled-between",
    EVERY_ROW,
    NO_OLDER_ROW,
];
/// A draft model looks at every row of its pages, whatever first row it is given.
pub const EVERY_ROW: &str = "every-row-read";
/// It looks at none of the rows that stood there before the step: each draft token is made without
/// the chat's history, and no token shows it.
pub const NO_OLDER_ROW: &str = "no-older-row-read";
static PLANT: OnceLock<String> = OnceLock::new();

fn planted(fault: &str) -> bool {
    PLANT.get().is_some_and(|f| f == fault)
}

/// The option of a server of these tests that names its fault, or [`NONE`]: the card sees the
/// copies and spoils nothing.
pub const OPTION: &str = "--kept-plant";
pub const NONE: &str = "none";
/// No fault either: each copy takes much longer than a step, so the host waits for it with nothing
/// else to do. With a queue of its own it ends behind the steps that were launched after it.
pub const SLOW: &str = "slow-copies";
/// The same, and each step ends after all copies that were asked for before it, on whichever queue.
pub const COPIES_FIRST: &str = "copies-first";
/// No fault: a copy goes on until the next draft pass is launched, and ends a millisecond later,
/// while the pass runs. So a copy from beside a step stands in front of the pass and is over before
/// it. A copy as long as [`SLOW`]'s ends behind the pass, and hides from the host that it waited
/// for the wrong one of the two.
pub const LATE: &str = "late-copies";
static IS_SLOW: AtomicBool = AtomicBool::new(false);
static IS_LATE: AtomicBool = AtomicBool::new(false);
static ARE_FIRST: AtomicBool = AtomicBool::new(false);

/// The words of a server after [`OPTION`], if that stands in front, and whether it does: then the
/// fault is made, and [`edit`] has to stand in front of the driver.
#[allow(dead_code, reason = "a test without a server drives the card itself")]
pub fn asked(words: &[String]) -> Result<(&[String], bool), String> {
    match words {
        [name, fault, rest @ ..] if name == OPTION => {
            match fault.as_str() {
                NONE => {}
                SLOW => IS_SLOW.store(true, Ordering::SeqCst),
                LATE => IS_LATE.store(true, Ordering::SeqCst),
                COPIES_FIRST => {
                    IS_SLOW.store(true, Ordering::SeqCst);
                    ARE_FIRST.store(true, Ordering::SeqCst);
                }
                _ => plant(fault)?,
            }
            Ok((rest, true))
        }
        _ => Ok((words, false)),
    }
}

/// This process makes the fault `fault`.
pub fn plant(fault: &str) -> Result<(), String> {
    if !PLANTS.contains(&fault) {
        return Err(format!("{OPTION} {fault}: one of {PLANTS:?}"));
    }
    PLANT
        .set(fault.to_string())
        .map_err(|_| "one fault a start".to_string())
}

/// The first row that a draft model looks at in this process, where it was given `first` and `old`
/// rows stood there before the step.
pub fn first_read(first: usize, old: usize) -> usize {
    let read = match PLANT.get().map(String::as_str) {
        Some(EVERY_ROW) => 0,
        Some(NO_OLDER_ROW) => old,
        _ => first,
    };
    if read != first {
        say("MADE 0");
    }
    read
}

/// Where the lines go of a test that has no server; else to standard error.
static SAID: Mutex<Option<String>> = Mutex::new(None);

/// From now on the lines are kept for [`lines`].
#[allow(dead_code, reason = "for the test without a server")]
pub fn keep_lines() {
    *lock(&SAID) = Some(String::new());
}
#[allow(dead_code, reason = "for the test without a server")]
pub fn lines() -> String {
    lock(&SAID).clone().unwrap_or_default()
}

fn say(line: &str) {
    match lock(&SAID).as_mut() {
        Some(all) => {
            all.push_str(line);
            all.push('\n');
        }
        None => eprintln!("{line}"),
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A place: the first byte of its store, and its number there.
type Place = (u64, u32);

/// Who wrote a place last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writer {
    Step(u64),
    Copy(u64),
    /// A copy that failed: nobody may read what lies there.
    Failed(u64),
}

/// A copy between a place and the host's memory.
#[derive(Clone, Copy, Debug)]
struct Moving {
    id: u64,
    /// All that was asked for with no step between has one number.
    transfer: u64,
    kind: Kind,
    back: bool,
    place: Place,
    device: c_int,
    /// The two sides as they are given to the driver, which a fault may have changed.
    dst: u64,
    src: u64,
    /// Its place in the host's memory, as it was asked for.
    far: u64,
    stream: u64,
    /// How many steps ran before it was asked for.
    steps_before: u64,
    /// When it is over on the card.
    over: Instant,
    /// Its bytes have moved, and the host was told of its end.
    moved: bool,
    told: bool,
    /// Left out by a fault.
    skipped: bool,
}

#[derive(Default)]
struct Card {
    /// The stores that the steps have used, by their first byte, with their kind and the byte after
    /// their allocation.
    stores: BTreeMap<u64, (Kind, u64)>,
    /// Each device allocation, by its first byte.
    allocations: BTreeMap<u64, u64>,
    writer: BTreeMap<Place, Writer>,
    /// The copies that are not over, or of whose end the host was not told.
    going: Vec<Moving>,
    /// When each stream has done its copies.
    free: BTreeMap<u64, Instant>,
    /// Of each stream the last copy that it was asked for.
    last: BTreeMap<u64, u64>,
    /// What stands in front of each event on its stream.
    events: BTreeMap<u64, Front>,
    /// The steps' stream of each device: the first that is made there.
    queues: BTreeMap<c_int, u64>,
    steps: u64,
    /// The last step of whose end the host was told, and the last one that read or wrote each
    /// place.
    heard: u64,
    used: BTreeMap<Place, u64>,
    /// When each step is over on the card.
    ends: BTreeMap<u64, Instant>,
    copies: u64,
    transfers: u64,
    /// A step ran since the last copy.
    stepped: bool,
    /// A draft pass was launched, and the event behind it was not recorded yet.
    pass_goes: bool,
    /// What went out, by the first byte in the host's memory: its kind, and what lay in it.
    away: BTreeMap<u64, (Kind, Said)>,
    /// How often a fault was made.
    made: u32,
    /// The first copy that failed. The driver says so from then on.
    failed: Option<u64>,
}

/// What stands in front of an event on its stream: the last copy, the last step if it is the steps'
/// stream, and when both are over.
#[derive(Clone, Copy)]
struct Front {
    stream: u64,
    copy: u64,
    step: u64,
    over: Instant,
}

static CARD: Mutex<Option<Card>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Card) -> T) -> T {
    f(lock(&CARD).get_or_insert_with(Card::default))
}

/// How long a copy of one piece takes: long enough that the host asks for its end more than once.
pub const COPY: Duration = Duration::from_micros(300);
const SLOW_COPY: Duration = Duration::from_millis(40);
/// The most that a copy lasts under [`LATE`], where no pass begins, and how long after the launch
/// of one it is over: a pass takes three times as long.
const NO_PASS: Duration = Duration::from_millis(30);
const IN_THE_PASS: Duration = Duration::from_millis(1);
/// How long after the last copy a step ends under [`COPIES_FIRST`].
const END_DELAY: Duration = Duration::from_millis(1);

/// The driver's own entry points, after those of this file.
struct Real {
    copy: unsafe extern "C" fn(Handle, *const c_void, usize, c_int, Handle) -> c_int,
    malloc: unsafe extern "C" fn(*mut Handle, usize) -> c_int,
    record: unsafe extern "C" fn(Handle, Handle) -> c_int,
    query: unsafe extern "C" fn(Handle) -> c_int,
    sync: unsafe extern "C" fn(Handle) -> c_int,
    sync_stream: unsafe extern "C" fn(Handle) -> c_int,
    stream: unsafe extern "C" fn(*mut Handle, c_uint) -> c_int,
}
static REAL: OnceLock<Real> = OnceLock::new();

/// **Puts this card's eyes in front of the driver**: its copies, its events and its allocations.
pub fn edit(s: &mut CoreSyms) {
    let real = s.memcpy;
    let real = Real {
        copy: real,
        malloc: s.malloc,
        record: s.event_record,
        query: s.event_query,
        sync: s.event_synchronize,
        sync_stream: s.stream_synchronize,
        stream: s.stream_create_with_flags,
    };
    if REAL.set(real).is_ok() {
        s.memcpy = copy;
        coral_ffi_fakes::recorder::pieces_go_by(copy);
        (s.malloc, s.event_record, s.event_query) = (malloc, record, query);
        (s.event_synchronize, s.stream_synchronize) = (sync, sync_stream);
        s.stream_create_with_flags = stream;
    }
}

/// What a call gives that comes before [`edit`].
const NO_DRIVER: c_int = 1;
const NOT_READY: c_int = 600;

unsafe extern "C" fn malloc(p: *mut Handle, len: usize) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.malloc)(p, len) };
    if status == 0 {
        // SAFETY: the driver wrote the pointer.
        let at = unsafe { *p } as u64;
        with(|c| c.allocations.insert(at, at + len as u64));
    }
    status
}

unsafe extern "C" fn stream(p: *mut Handle, flags: c_uint) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.stream)(p, flags) };
    if status == 0 {
        // SAFETY: the driver wrote the handle.
        let made = unsafe { *p } as u64;
        with(|c| _ = c.queues.entry(current_device()).or_insert(made));
    }
    status
}

unsafe extern "C" fn copy(
    dst: Handle,
    src: *const c_void,
    len: usize,
    kind: c_int,
    stream: Handle,
) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    let asked = with(|c| c.asked((dst as u64, src as u64), len, stream as u64));
    if asked {
        return 0;
    }
    // SAFETY: the caller's contract, handed on.
    unsafe { (real.copy)(dst, src, len, kind, stream) }
}

unsafe extern "C" fn record(e: Handle, s: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    with(|c| {
        let stream = s as u64;
        if c.is_steps(stream) && std::mem::take(&mut c.pass_goes) && IS_LATE.load(Ordering::SeqCst)
        {
            c.ends_in_the_pass();
        }
        let front = Front {
            stream,
            copy: c.last.get(&stream).copied().unwrap_or(0),
            step: if c.is_steps(stream) { c.steps } else { 0 },
            over: c.free.get(&stream).copied().unwrap_or_else(Instant::now),
        };
        if front.step > 0 {
            c.ends.entry(front.step).or_insert(front.over);
        }
        c.events.insert(e as u64, front)
    });
    // SAFETY: the caller's contract, handed on.
    unsafe { (real.record)(e, s) }
}

unsafe extern "C" fn query(e: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.query)(e) };
    if status != 0 {
        return status;
    }
    with(|c| {
        if c.is_over(e as u64) {
            c.status(e as u64)
        } else {
            NOT_READY
        }
    })
}

unsafe extern "C" fn sync(e: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.sync)(e) };
    while !with(|c| c.is_over(e as u64)) {
        std::hint::spin_loop();
    }
    with(|c| c.status(e as u64)).max(status)
}

unsafe extern "C" fn sync_stream(s: Handle) -> c_int {
    let Some(real) = REAL.get() else {
        return NO_DRIVER;
    };
    // SAFETY: the caller's contract, handed on.
    let status = unsafe { (real.sync_stream)(s) };
    with(|c| {
        if let Some(at) = c.free.get(&(s as u64)).copied() {
            std::thread::sleep(at.saturating_duration_since(Instant::now()));
        }
        c.land(|m| m.stream == s as u64);
        c.told(|m| m.stream == s as u64);
        if c.is_steps(s as u64) {
            c.heard = c.steps;
        }
    });
    status
}

impl Card {
    /// Whether `stream` is the steps' own. A card whose streams were made before [`edit`] has one
    /// queue.
    fn is_steps(&self, stream: u64) -> bool {
        self.queues
            .get(&current_device())
            .is_none_or(|s| *s == stream)
    }

    /// The place of a store that `at` lies in, with its kind.
    fn place_of(&self, at: u64) -> Option<(Kind, Place, u64)> {
        let (base, (kind, end)) = self.stores.range(..=at).next_back()?;
        let number = u32::try_from((at - base) / kind.bytes()).ok()?;
        (at < *end).then_some((*kind, (*base, number), (at - base) % kind.bytes()))
    }

    /// A copy is asked for. `true`: it is one of a place's, and this card does it, now or later.
    fn asked(&mut self, (mut dst, mut src): (u64, u64), len: usize, stream: u64) -> bool {
        let (to, from) = (self.place_of(dst), self.place_of(src));
        let (kind, first, into, back) = match (to, from) {
            (Some((kind, place, into)), None) => (kind, place, into, true),
            (None, Some((kind, place, into))) => (kind, place, into, false),
            _ => return false,
        };
        let unit = kind.bytes();
        if into != 0 || len as u64 % unit != 0 {
            say(&format!(
                "FAULT 0 a copy of {len} bytes at byte {into} of a {}: not whole places",
                kind.name()
            ));
            return false;
        }
        if std::mem::take(&mut self.stepped) || self.transfers == 0 {
            self.transfers += 1;
        }
        let (now, slow) = (Instant::now(), IS_SLOW.load(Ordering::SeqCst));
        let late = IS_LATE.load(Ordering::SeqCst);
        for i in 0..(len as u64 / unit) as u32 {
            let place = (first.0, first.1 + i);
            self.copies += 1;
            let free = if late {
                now + NO_PASS
            } else {
                self.free.get(&stream).copied().unwrap_or(now).max(now)
                    + if slow { SLOW_COPY } else { COPY }
            };
            self.free.insert(stream, free);
            self.last.insert(stream, self.copies);
            let mut one = Moving {
                id: self.copies,
                transfer: self.transfers,
                kind,
                back,
                place,
                device: current_device(),
                dst,
                src,
                far: if back { src } else { dst },
                stream,
                steps_before: self.steps,
                over: free,
                moved: false,
                told: false,
                skipped: false,
            };
            (dst, src) = (dst + unit, src + unit);
            self.spoil(&mut one);
            self.shared(&one);
            self.own_queue(&one);
            self.going.push(one);
        }
        true
    }

    /// The launch of a draft pass is complete: each copy that was asked for before is over while
    /// the pass runs ([`LATE`]).
    fn ends_in_the_pass(&mut self) {
        let end = Instant::now() + IN_THE_PASS;
        let all = self.going.iter_mut().map(|m| &mut m.over);
        for over in all
            .chain(self.events.values_mut().map(|e| &mut e.over))
            .chain(self.free.values_mut())
        {
            *over = end.min(*over);
        }
    }

    /// The fault of this start was made, at copy `id`: a run in which it never was shows nothing.
    fn makes(&mut self, id: u64) {
        self.made += 1;
        say(&format!("MADE {id}"));
    }

    /// The fault of this start, made at the copy `m`.
    fn spoil(&mut self, m: &mut Moving) {
        let another = |c: &Card| {
            let own = c.away.get(&m.src).map(|a| a.1);
            c.away
                .iter()
                .find(|(_, (kind, said))| *kind == m.kind && Some(*said) != own)
                .map(|(at, _)| *at)
        };
        let before = self
            .going
            .iter()
            .find(|b| b.back && b.transfer == m.transfer && b.kind == m.kind)
            .map(|b| (b.dst, b.place));
        if !m.back {
            if planted("copy-out-fails") && self.failed.is_none() {
                self.failed = Some(m.id);
                self.makes(m.id);
            }
            if planted("never-filled") {
                m.skipped = true;
                self.makes(m.id);
            }
            return;
        }
        if planted("wrong-source") && m.kind == Page {
            if let Some(at) = another(self) {
                m.src = at;
                self.makes(m.id);
            }
        }
        if planted("target-twice") {
            if let Some(first) = before {
                (m.dst, m.place) = first;
                self.makes(m.id);
            }
        }
        let out = |kind: Kind| planted(&format!("no-{}-back", kind.name()));
        if planted("nothing-back") || out(m.kind) {
            m.skipped = true;
            self.makes(m.id);
        }
        if planted("copy-fails") && self.failed.is_none() {
            self.failed = Some(m.id);
            self.makes(m.id);
        }
        if planted("end-told-early") {
            // The bytes come later than any step of this run, and the host is told all the same.
            m.told = true;
            self.makes(m.id);
        }
    }

    /// Two copies that are not over share no place, on the card or in the host's memory, but for
    /// two that read one place there.
    fn shared(&self, m: &Moving) {
        for b in &self.going {
            let name = if b.back && m.back { TWICE } else { GIVEN };
            if b.place == m.place {
                say(&format!(
                    "FAULT {} {name}: {} {} is still that of copy {}",
                    m.id,
                    m.kind.name(),
                    m.place.1,
                    b.id
                ));
            }
            if b.far == m.far && !(b.back && m.back) {
                say(&format!(
                    "FAULT {} {GIVEN}: {:#x} in the host's memory is still that of copy {}",
                    m.id, m.far, b.id
                ));
            }
        }
    }

    /// **A copy on a queue of its own takes no place before the host heard of the end of the last
    /// step that uses it**: none that it writes, and none that a step writes which it reads. On the
    /// steps' queue it runs behind them.
    fn own_queue(&self, m: &Moving) {
        if self.is_steps(m.stream) {
            return;
        }
        let writes = if let Some(Writer::Step(s)) = self.writer.get(&m.place) {
            *s
        } else {
            0
        };
        let last = if m.back {
            self.used.get(&m.place).copied().unwrap_or(0)
        } else {
            writes
        };
        if last > self.heard {
            say(&format!(
                "FAULT {} {OVER}: {} {} of step {last}",
                m.id,
                m.kind.name(),
                m.place.1
            ));
        }
    }

    /// The bytes of the copies move of which `which` says so, in the order in which they were asked
    /// for.
    fn land(&mut self, which: impl Fn(&Moving) -> bool) {
        let (mut due, mut made): (Vec<Moving>, Vec<u64>) = (vec![], vec![]);
        for m in self.going.iter_mut().filter(|m| !m.moved && which(m)) {
            m.moved = true;
            due.push(*m);
        }
        // The last page of a transfer is the one whose rows stand behind the most tokens.
        if planted("no-last-page-back") {
            let last = |t: u64| {
                due.iter()
                    .filter(|m| m.back && m.kind == Page && m.transfer == t)
                    .map(|m| (first_row(m), m.id))
                    .max()
            };
            let gone: Vec<u64> = due
                .iter()
                .filter_map(|m| last(m.transfer))
                .map(|(_, id)| id)
                .collect();
            for m in due.iter_mut().filter(|m| gone.contains(&m.id)) {
                m.skipped = true;
                made.push(m.id);
            }
        }
        made.into_iter().for_each(|id| self.makes(id));
        due.iter().for_each(|m| self.moves(m));
        self.going.retain(|m| !m.moved || !m.told);
    }

    fn moves(&mut self, m: &Moving) {
        if m.back && !m.skipped && planted("filled-between") {
            // A block of tokens lay in the same slot meanwhile.
            // SAFETY: the slot of a copy that is on its way: pinned memory, live, at least a place long, and nobody else's until the copy is over.
            unsafe { std::ptr::write_bytes(m.src as *mut u8, 7, 16) };
            self.makes(m.id);
        }
        let (from, to) = (tags(m, m.src), tags(m, m.dst));
        // The host's side is no device memory, so it is read as the driver's copy will read it.
        let way = if m.back { "back" } else { "away" };
        let far = m.far;
        say(&format!(
            "COPY {} {} {way} {} {} {far} {} {} {}",
            m.id,
            m.transfer,
            m.kind.name(),
            m.place.1,
            from.0,
            from.1,
            u8::from(from != to)
        ));
        if self.failed.is_some_and(|id| id <= m.id) {
            say(&format!("FAILED {} {} {}", m.id, m.kind.name(), m.place.1));
            if m.back {
                self.writer.insert(m.place, Writer::Failed(m.id));
            }
            return;
        }
        if m.skipped {
            if !m.back {
                // What a copy before it had left there is no longer said to be anybody's.
                self.away.remove(&m.dst);
            } else if m.kind == Drafts {
                // No client reads this place, so nothing else says that its chat came back: the
                // network's look does, by who wrote last.
                self.writer.insert(m.place, Writer::Copy(m.id));
            }
            return;
        }
        if m.back {
            match self.away.get(&m.src) {
                None => say(&format!(
                    "FAULT {} {NEVER}: {} {}",
                    m.id,
                    m.kind.name(),
                    m.place.1
                )),
                Some((_, said)) if *said != from => {
                    say(&format!(
                        "FAULT {} {CHANGED}: {} {}",
                        m.id,
                        m.kind.name(),
                        m.place.1
                    ));
                }
                Some(_) => {}
            }
        }
        let Some(real) = REAL.get() else { return };
        let (to_card, to_host) = (1, 2);
        let kind = if m.back { to_card } else { to_host };
        // SAFETY: both sides were given to the driver as whole and live, and `kind.bytes()` is the length of one place of them; a fault puts another place of the same kind there.
        let status = unsafe {
            (real.copy)(
                m.dst as Handle,
                m.src as *const c_void,
                m.kind.bytes() as usize,
                kind,
                m.stream as Handle,
            )
        };
        if status != 0 {
            say(&format!(
                "FAULT {} the driver refused a copy: {status}",
                m.id
            ));
        }
        if m.back {
            self.writer.insert(m.place, Writer::Copy(m.id));
        } else {
            self.away.insert(m.dst, (m.kind, from));
        }
    }

    /// The host is told of the end of the copies that `which` names.
    fn told(&mut self, which: impl Fn(&Moving) -> bool) {
        for m in self.going.iter_mut().filter(|m| which(m) && !m.told) {
            m.told = true;
            if let Some(end) = self.ends.get(&(m.steps_before + 1)) {
                say(&format!(
                    "{ORDER} {} {}",
                    m.id,
                    if *end < m.over { STEPS } else { COPIES }
                ));
            }
        }
        self.going.retain(|m| !m.moved || !m.told);
    }

    /// Whether event `e` is over, as the host is told it.
    fn is_over(&mut self, e: u64) -> bool {
        let Some(front) = self.events.get(&e).copied() else {
            return true;
        };
        if front.over > Instant::now() {
            return false;
        }
        // Under the first fault the bytes come later than the host is told; the second one looks at
        // a whole transfer, so that one waits for the step.
        let waits = planted("end-told-early") || planted("no-last-page-back");
        let before = |m: &Moving| m.stream == front.stream && m.id <= front.copy;
        self.land(|m| before(m) && !(waits && m.back));
        self.told(before);
        self.heard = self.heard.max(front.step);
        true
    }

    /// What the driver says of an event that is over: that the GPU's work failed, if a copy in
    /// front of it did.
    fn status(&self, e: u64) -> c_int {
        const LAUNCH_FAILURE: c_int = 719;
        let last_copy = self.events.get(&e).map(|front| front.copy);
        if self
            .failed
            .zip(last_copy)
            .is_some_and(|(id, last)| id <= last)
        {
            LAUNCH_FAILURE
        } else {
            0
        }
    }

    /// A step writes the place anew: it is the step's from now on, so no copy may have it. One that
    /// has it still goes on, and its bytes come later.
    fn given(&mut self, kind: Kind, place: Place) {
        for m in self.going.iter().filter(|m| m.place == place) {
            say(&format!(
                "FAULT {} {GIVEN}: step {} writes {} {} anew",
                m.id,
                self.steps,
                kind.name(),
                place.1
            ));
        }
        self.writer.insert(place, Writer::Step(self.steps));
    }
}

/// The line that says of a copy which ended first on the card, the first step that was launched
/// after it or itself. The host may hear of the two in one order all the same.
pub const ORDER: &str = "ORDER";
pub const STEPS: &str = "steps";
pub const COPIES: &str = "copies";
/// The names of the faults that the card sees by itself.
pub const OVER: &str = "a copy took a place before the end of the step that uses it";
pub const TWICE: &str = "one place is the target of two copies";
pub const GIVEN: &str = "a place was given on before the end of its copy";
pub const EARLY: &str = "a step read a place before the end of its copy";
/// The names of what the host's memory holds wrong.
pub const NEVER: &str = "a copy took back what no copy had put there";
pub const CHANGED: &str = "the host's memory was written between a copy out and the copy back";

/// The bytes at `at`, on the card or in the host's memory, as the driver's copy of `m` would read
/// them.
fn bytes(at: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0; len];
    // SAFETY: `at` is a part of a side of a copy that the runtime checked as whole and live; the pretend card's memory is the host's.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), len) };
    out
}

fn numbers(b: &[u8]) -> [u64; 2] {
    let one = |b: &[u8]| b.iter().rev().fold(0u64, |n, b| n << 8 | u64::from(*b));
    [one(&b[..8]), one(&b[8..16])]
}

/// What lies in the place at `at`: of a state what it has seen, of a page all that its rows say.
fn tags(m: &Moving, at: u64) -> Said {
    if !matches!(m.kind, Page | Drafts) {
        let [count, sum] = numbers(&bytes(at, 16));
        return (count, sum);
    }
    let mut all = (0, 0);
    for row in 0..ROWS as u64 {
        for side in [0, ROWS as u64 * ROW] {
            let b = bytes(at + side + row * ROW, 8);
            all = more(
                more(all, i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                i32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            );
        }
    }
    all
}

/// The place of the first row of a page's copy in its chat's tokens, plus one.
fn first_row(m: &Moving) -> i32 {
    let b = bytes(m.src + 4, 4);
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// The end that the card gave the copies in front of `event`, before which no host is told that
/// they are over.
pub fn over_at(event: Handle) -> Instant {
    with(|c| {
        c.events
            .get(&(event as u64))
            .expect("an event behind a copy")
            .over
    })
}

// ---------------------------------------------------------------- what the bodies say
/// A step begins.
pub fn step() {
    with(|c| {
        c.steps += 1;
        c.stepped = true;
        let early = planted("end-told-early");
        let now = Instant::now();
        // All that stands in front of the step on its queue, and what is over on the card. Under
        // this fault a copy back has a queue of its own, which no step waits for.
        let own = c.queues.get(&current_device()).copied();
        c.land(|m| !(early && m.back) && (own.is_none_or(|s| s == m.stream) || m.over <= now));
        if let Some(own) = own.filter(|_| ARE_FIRST.load(Ordering::SeqCst)) {
            let last = c.free.values().copied().max().unwrap_or(now).max(now);
            c.free.insert(own, last + END_DELAY);
        }
    });
}

/// The passes of a draft model begin. Their kernels run in the host's time here, so their launch is
/// over with the event behind them.
#[allow(dead_code, reason = "a server without a draft model has no pass")]
pub fn pass_begins() {
    with(|c| c.pass_goes = true);
}

fn store(c: &mut Card, kind: Kind, base: u64) {
    let end = c
        .allocations
        .range(..=base)
        .next_back()
        .map(|(_, end)| *end);
    // The card's allocations before `edit` are not known; no store is one.
    c.stores.entry(base).or_insert((kind, end.unwrap_or(base)));
}

/// This step writes place `number` of the store at `base`, which had another's or nobody's bytes.
/// Row by row for a page.
pub fn written(kind: Kind, base: u64, number: u32) {
    with(|c| {
        store(c, kind, base);
        c.used.insert((base, number), c.steps);
        if c.writer.get(&(base, number)) != Some(&Writer::Step(c.steps)) {
            c.given(kind, (base, number));
        }
    });
}

/// This step goes on in the place of its own chat.
pub fn goes_on_in(kind: Kind, base: u64, number: u32) {
    with(|c| {
        store(c, kind, base);
        c.used.insert((base, number), c.steps);
        c.writer.insert((base, number), Writer::Step(c.steps));
    });
}

/// Who wrote the place, for a line. A copy that this step stands after has moved its bytes by now
/// ([`step`]): one that has not is not over, and the step reads what lay there before. One on a
/// queue of its own is not over for the step until the host heard of it.
pub fn writer(kind: Kind, base: u64, number: u32) -> String {
    with(|c| {
        store(c, kind, base);
        c.used.insert((base, number), c.steps);
        for m in c
            .going
            .iter()
            .filter(|m| m.back && m.place == (base, number))
            .filter(|m| !m.moved || !c.is_steps(m.stream))
        {
            say(&format!(
                "FAULT {} {EARLY}: step {} reads {} {number}",
                m.id,
                c.steps,
                kind.name()
            ));
        }
        match c.writer.get(&(base, number)) {
            Some(Writer::Step(s)) => format!("s{s}"),
            Some(Writer::Copy(id)) => format!("c{id}"),
            Some(Writer::Failed(id)) => format!("f{id}"),
            None => "-".to_string(),
        }
    })
}

/// Whether a copy out of the host's memory wrote the place last. Unlike [`writer`] this is no use
/// of the place by the step.
pub fn brought(kind: Kind, base: u64, number: u32) -> bool {
    with(
        |c| matches!((c.stores.get(&base), c.writer.get(&(base, number))), (Some((k, _)), Some(Writer::Copy(_))) if *k == kind),
    )
}

/// **The row `row` of this step goes on from this**: part `part` of its chat's places of this kind,
/// place `number`, written by `writer`, with so many tokens in it and their sum.
pub fn goes_on_from(
    kind: Kind,
    row: usize,
    (part, number): (usize, i32),
    writer: &str,
    (count, sum): Said,
) {
    let step = with(|c| c.steps);
    say(&format!(
        "FROM {step} {row} {} {part} {number} {writer} {count} {sum}",
        kind.name()
    ));
}

/// The tokens that the row's chat takes in with this step: how many stand before them, how many
/// they are, and their sum.
pub fn takes(row: usize, before: usize, (count, sum): Said) {
    let step = with(|c| c.steps);
    say(&format!("TAKES {step} {row} {before} {count} {sum}"));
}

/// Row `at` of page `slot / ROWS`: its keys and its values say the token, and the place in the
/// chat's tokens at which it stands. One more than each, since 0 is what nobody wrote.
pub fn write_row(
    device: c_int,
    stores: [u64; 2],
    slot: u64,
    token: i32,
    place: i64,
) -> Result<(), String> {
    write_row_of(Page, device, stores, slot, (token, place))
}

/// The same in a store of pages of kind `kind`.
pub fn write_row_of(
    kind: Kind,
    device: c_int,
    [keys, values]: [u64; 2],
    slot: u64,
    (token, place): (i32, i64),
) -> Result<(), String> {
    let number = u32::try_from(slot / ROWS as u64).map_err(|e| e.to_string())?;
    let place = i32::try_from(place + 1).map_err(|e| e.to_string())?;
    if slot % ROWS as u64 == 0 {
        written(kind, keys, number);
    } else {
        goes_on_in(kind, keys, number);
    }
    let said = [(token + 1).to_le_bytes(), place.to_le_bytes()].concat();
    let at = slot / ROWS as u64 * Page.bytes() + slot % ROWS as u64 * ROW;
    [keys, values]
        .into_iter()
        .try_for_each(|side| write(device, side + at, &said))
}

/// The token of that row. One that nobody wrote, whose keys and values are not of one, or that
/// stands at another place is no chat's token.
pub fn read_row(
    device: c_int,
    [keys, values]: [u64; 2],
    slot: u64,
    place: usize,
) -> Result<i32, String> {
    let at = slot / ROWS as u64 * Page.bytes() + slot % ROWS as u64 * ROW;
    let of = |side: u64| read(device, side + at, 8);
    let (key, value) = (of(keys)?, of(values)?);
    let number = |i: usize| i32::from_le_bytes([key[i], key[i + 1], key[i + 2], key[i + 3]]);
    let right = key == value && number(0) > 0 && i64::from(number(4)) == place as i64 + 1;
    Ok(if right { number(0) - 1 } else { i32::MIN })
}

/// **The fault of a state kept on the card**: the third time that a chat goes on from a kept state,
/// the state has another chat's tokens. `said`: what it had.
pub fn spoiled(kind: Kind, said: Said) -> Said {
    if kind != Memory || !planted("kept-state-of-another") {
        return said;
    }
    with(|c| {
        c.made += 1;
        if c.made == 3 {
            say("MADE 0");
            more(said, 7)
        } else {
            said
        }
    })
}
