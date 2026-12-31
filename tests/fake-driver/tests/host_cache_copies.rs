//! **Pages go to the host's memory and come back, on the steps' own queue**
//! (`PathParts::send_copy`; compiled only with `--cfg coral_fake_driver`), by the engine's own path
//! on the pretend MI210. Its queue is this file's own: a copy moves its bytes when the queue comes
//! to it ([`run`]) and not when it is asked for, and an event is not done before. So a place that
//! is given on too early, or read too early, shows in the bytes. The pieces of one call for many
//! copies run from the last to the first.
//!
//! The plans are the small Llama's with those that copy (`small_that_copies`): one page or three
//! out, one page back. [`Pool`] is the caller's side by brute force: who has which place on the
//! card, and which record left what in which host cache place.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_runtime_execution::session::path::host_cache_slot_table::{
    HostCacheSlotRefusal, HostCacheSlot,
};
use coral_runtime_execution::session::path::open::host_cache::HostCacheRequest;
use coral_runtime_execution::session::path::PathFault;
use coral_fake_driver::all_without_loader_variables;
use coral_driver_ffi::{CopyAttributes, CoreSyms, Handle};
use coral_ffi_fakes::faults;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{MoveParams, PlanRole, TransferDirection};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use two_gpus::path::{fault_name, sizes, Driven};
use two_gpus::{small_that_copies, Small, GPUS};
use vstd::prelude::Ghost;

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

// ---------------------------------------------------------------- the card's queue
/// What was asked of the one stream and has not run.
enum Item {
    Copy {
        to: usize,
        from: usize,
        len: usize,
    },
    /// A kernel's stores.
    Store {
        to: usize,
        bytes: Vec<u8>,
    },
    Event(usize),
}

static QUEUE: Mutex<VecDeque<Item>> = Mutex::new(VecDeque::new());
/// The copies and the events that were ever asked for.
static ASKED: Mutex<(usize, usize)> = Mutex::new((0, 0));

/// The queue does everything as it is asked: while a path opens, loads its weights and ends. The
/// path asks for an end again and again, and nobody else would run the queue.
static AT_ONCE: AtomicBool = AtomicBool::new(true);

fn queue() -> MutexGuard<'static, VecDeque<Item>> {
    QUEUE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn asked() -> MutexGuard<'static, (usize, usize)> {
    ASKED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The card does the next `n` things of its queue.
fn run(n: usize) {
    for _ in 0..n {
        let Some(item) = queue().pop_front() else {
            return;
        };
        match item {
            // SAFETY: the runtime checked that both lie in live allocations and are apart; the fake card's memory is the host's.
            Item::Copy { to, from, len } => unsafe {
                std::ptr::copy(from as *const u8, to as *mut u8, len)
            },
            // SAFETY: `to` is a page on the card, of the bytes' length (`Card::pieces`).
            Item::Store { to, bytes } => unsafe {
                std::ptr::copy(bytes.as_ptr(), to as *mut u8, bytes.len())
            },
            Item::Event(_) => {}
        }
    }
}

unsafe extern "C" fn copy(
    to: Handle,
    from: *const c_void,
    len: usize,
    _: c_int,
    _: Handle,
) -> c_int {
    asked().0 += 1;
    queue().push_back(Item::Copy {
        to: to as usize,
        from: from as usize,
        len,
    });
    0
}

#[allow(clippy::too_many_arguments, reason = "the vendor's signature")]
unsafe extern "C" fn copy_batch(
    to: *mut Handle,
    from: *mut Handle,
    sizes: *mut usize,
    count: usize,
    _: *mut CopyAttributes,
    _: *mut usize,
    _: usize,
    _: *mut usize,
    stream: Handle,
) -> c_int {
    for i in (0..count).rev() {
        // SAFETY: three lists of `count` entries.
        unsafe {
            copy(
                *to.add(i),
                (*from.add(i)).cast_const(),
                *sizes.add(i),
                4,
                stream,
            )
        };
    }
    0
}

unsafe extern "C" fn record(e: Handle, _: Handle) -> c_int {
    asked().1 += 1;
    queue().push_back(Item::Event(e as usize));
    if AT_ONCE.load(Ordering::SeqCst) {
        run(usize::MAX);
    }
    0
}

unsafe extern "C" fn query(e: Handle) -> c_int {
    const NOT_READY: c_int = 600;
    let waits = queue()
        .iter()
        .any(|i| matches!(i, Item::Event(x) if *x == e as usize));
    if waits {
        NOT_READY
    } else {
        0
    }
}

unsafe extern "C" fn sync(e: Handle) -> c_int {
    // SAFETY: a plain call of this file's.
    while unsafe { query(e) } != 0 {
        run(1);
    }
    0
}

unsafe extern "C" fn sync_all(_: Handle) -> c_int {
    run(usize::MAX);
    0
}

fn own_queue(s: &mut CoreSyms) {
    s.memcpy = copy;
    s.memcpy_batch = Some(copy_batch);
    s.event_record = record;
    s.event_query = query;
    s.event_synchronize = sync;
    s.stream_synchronize = sync_all;
}

// ---------------------------------------------------------------- the card
/// The pages on the card that the tests use, the host cache places, the most steps on their way,
/// and the most copies.
const NEAR: u32 = 6;
const FAR: u32 = 12;
const DEPTH: usize = 2;
const COPIES: usize = 4;
/// The pages of a large copy out.
const MANY: usize = 3;

static SMALL: LazyLock<Small> =
    LazyLock::new(|| small_that_copies(1, &[1, MANY as u64]).unwrap_or_else(|e| panic!("{e}")));

/// A page on the card and a host cache place.
type Moved = (u32, u32);

/// A plan that copies: its number, its parameters, and the buffers in the host's memory of each of
/// its pages.
#[derive(Clone)]
struct Copies {
    plan: usize,
    params: MoveParams,
    in_host: Vec<Vec<u64>>,
}

struct Card {
    x: Driven<'static>,
    out: Vec<Copies>,
    back: Copies,
    /// Where page 0 has each of its pieces, and the piece's bytes.
    at: Vec<(usize, usize)>,
    pool: Pool,
    /// The ends that a step's look brought ([`Card::step_writes`]) and nobody has taken.
    early: Vec<Going>,
}

/// The path ends with nothing on the queue.
impl Drop for Card {
    fn drop(&mut self) {
        AT_ONCE.store(true, Ordering::SeqCst);
        run(usize::MAX);
    }
}

/// Which record left what in a host cache place: its number, its plan's buffers there, and the
/// value.
#[derive(Clone)]
struct Left {
    record: u64,
    buffers: Vec<u64>,
    name: u8,
}

/// **The caller's pool, by brute force.** A page on the card and a host cache place are a copy's
/// until its end.
#[derive(Default)]
struct Pool {
    on_device: BTreeSet<u32>,
    in_host: BTreeSet<u32>,
    left: BTreeMap<u32, Left>,
    going: VecDeque<Going>,
}

/// A copy on its way.
struct Going {
    record: u64,
    way: TransferDirection,
    moved: Vec<Moved>,
}

/// Runs `body`, the body of the test `name`, alone and without the loader's variables: a GPU is
/// claimed by one session at a time, and the queue is the process's.
fn alone(name: &str, body: impl FnOnce()) {
    static ONE: Mutex<()> = Mutex::new(());
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        body();
    }
}

fn plans_that(way: TransferDirection) -> Vec<Copies> {
    let one = |(plan, p): (usize, &coral_test_plans::read::ReadPlan)| {
        let PlanRole::MovesPages {
            store: 0,
            pages,
            direction: w,
            params,
        } = p.role
        else {
            return None;
        };
        let of = |page: u64| {
            let there = |(_, home, b): &(u64, Home, coral_plan_ir::ids::BufferIx)| {
                matches!(home, Home::HostCache { page: x, .. } if *x == page).then_some(b.0)
            };
            p.homes.iter().filter_map(there).collect()
        };
        (w == way).then(|| Copies {
            plan,
            params,
            in_host: (0..pages).map(of).collect(),
        })
    };
    SMALL
        .plans()
        .plans
        .iter()
        .enumerate()
        .filter_map(one)
        .collect()
}

fn card() -> Card {
    queue().clear();
    AT_ONCE.store(true, Ordering::SeqCst);
    let mut s = sizes(&SMALL, DEPTH).expect("the sizes");
    s.host_cache = Some(HostCacheRequest {
        pages: vec![FAR],
        windows: vec![false],
        recurrent_states: 0,
        max_pages_each_way: COPIES as u32,
    });
    let x = Driven::opened_edited(&SMALL, s, own_queue)
        .and_then(Driven::loaded)
        .unwrap_or_else(|e| panic!("{e}"));
    AT_ONCE.store(false, Ordering::SeqCst);
    let back = plans_that(TransferDirection::Restore)
        .pop()
        .expect("a plan back");
    let mut c = Card {
        x,
        out: plans_that(TransferDirection::Offload),
        back,
        at: vec![],
        pool: Pool::default(),
        early: vec![],
    };
    assert_eq!(
        c.out.iter().map(|p| p.in_host.len()).collect::<Vec<_>>(),
        [1, MANY],
        "the plans out"
    );
    // A copy of page 0 says where its pieces lie.
    went(c.away(&[(0, 0)], &[0]));
    c.looks();
    let from = |i: &Item| {
        if let Item::Copy { from, len, .. } = i {
            Some((*from, *len))
        } else {
            None
        }
    };
    c.at = queue().iter().filter_map(from).collect();
    assert_eq!(c.at.len(), c.back.in_host[0].len(), "one copy a piece");
    run(usize::MAX);
    assert_eq!(c.sees().len(), 1);
    *asked() = (0, 0);
    c
}

impl Card {
    /// Every number of plan `p`: those of a step at the lowest that they may be, and the pages and
    /// positions of `near`.
    fn numbers(p: &Copies, on_device: impl Iterator<Item = u32>) -> Vec<i64> {
        let at = |x: u64| usize::try_from(x).expect("a small number");
        let mut all: Vec<i64> = SMALL.data().plans[p.plan]
            .frame
            .params
            .iter()
            .map(|r| r.0)
            .collect();
        for (i, n) in on_device.enumerate() {
            all[at(p.params.first.0) + i] = 16 * i as i64;
            all[at(p.params.device_unit.0) + i] = i64::from(n);
        }
        all
    }

    /// The host cache slots of a copy, page by page: `from` says of page `i` who filled it.
    fn slots(
        &mut self,
        p: &Copies,
        in_host: &[u32],
        from: impl Fn(usize, usize) -> Option<(u64, u64)>,
    ) -> Vec<HostCacheSlot> {
        let order = self.x.path().host_cache_slot_order();
        let mut all = vec![];
        for (i, (place, buffers)) in in_host.iter().zip(&p.in_host).enumerate() {
            for (piece, buffer) in buffers.iter().enumerate() {
                let slot = order
                    .find_slot_index(0, *place, piece, 0)
                    .expect("a slot a piece");
                all.push(HostCacheSlot {
                    buffer: *buffer,
                    gpu: GPUS[0],
                    slot: slot as u32,
                    last_fill: from(i, piece),
                });
            }
        }
        all
    }

    /// The path's answer to a copy: the record's number.
    fn send(
        &mut self,
        p: &Copies,
        in_host: &[HostCacheSlot],
        on_device: impl Iterator<Item = u32>,
    ) -> Result<u64, PathFault> {
        let numbers = Self::numbers(p, on_device);
        let path = self.x.path();
        assert!(
            path.copy_submissions_in_flight() < path.copies_most(),
            "no room for a copy"
        );
        let record = path.next_record();
        path.send_copy(p.plan, in_host, &numbers, Ghost::assume_new())
            .map(|()| record)
    }

    /// Sends pages out, of the values `names`.
    fn away(&mut self, moved: &[Moved], names: &[u8]) -> Result<u64, PathFault> {
        let p = self
            .out
            .iter()
            .find(|p| p.in_host.len() == moved.len())
            .expect("a plan of so many pages")
            .clone();
        let in_host: Vec<u32> = moved.iter().map(|m| m.1).collect();
        let slots = self.slots(&p, &in_host, |_, _| None);
        let record = self.send(&p, &slots, moved.iter().map(|m| m.0))?;
        for (((_, in_host), buffers), name) in moved.iter().zip(p.in_host).zip(names) {
            self.pool.left.insert(
                *in_host,
                Left {
                    record,
                    buffers,
                    name: *name,
                },
            );
        }
        self.pool.goes(record, TransferDirection::Offload, moved);
        Ok(record)
    }

    /// Brings one page back from a host cache place, by what the pool knows of it.
    fn home(&mut self, (on_device, in_host): Moved) -> Result<u64, PathFault> {
        let left = self
            .pool
            .left
            .get(&in_host)
            .expect("something lies there")
            .clone();
        let p = self.back.clone();
        let slots = self.slots(&p, &[in_host], |_, piece| {
            Some((left.record, left.buffers[piece]))
        });
        let record = self.send(&p, &slots, [on_device].into_iter())?;
        self.pool
            .goes(record, TransferDirection::Restore, &[(on_device, in_host)]);
        Ok(record)
    }

    /// The addresses of the pieces of page `p`, with their lengths.
    fn pieces(&self, p: u32) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.at
            .iter()
            .map(move |(at, len)| (at + p as usize * len, *len))
    }

    /// **A step writes the value `name` on page `p`**: as a kernel's stores do, when the queue
    /// comes to them. The copies that were asked for before it stand in front of it, as they do of
    /// a launch: a look at a ticket hands them over too.
    fn step_writes(&mut self, p: u32, name: u8) {
        self.early = self.sees();
        for (i, (to, len)) in self.pieces(p).enumerate() {
            queue().push_back(Item::Store {
                to,
                bytes: value(name, i, len),
            });
        }
    }

    /// Whether page `p` has the value `name` now.
    fn is(&self, p: u32, name: u8) -> bool {
        // SAFETY: the fake card's memory is the host's, live as long as the path, and only this thread writes it.
        let lies = |(at, len)| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        self.pieces(p)
            .enumerate()
            .all(|(i, x)| lies(x) == value(name, i, x.1))
    }

    /// The host looks, and nothing is over: whatever was asked for is with the driver now.
    fn looks(&mut self) {
        assert!(self.sees().is_empty(), "nothing ran");
    }

    /// Takes every end that the host can see. The oldest copy ends first, once.
    fn sees(&mut self) -> Vec<Going> {
        let mut all = std::mem::take(&mut self.early);
        while self.x.path().submissions_in_flight() > 0 {
            let Some(record) = self
                .x
                .path()
                .wait_oldest(false)
                .unwrap_or_else(|e| panic!("the wait: {:?}", fault_name(&e)))
            else {
                break;
            };
            let g = self.pool.over();
            assert_eq!(record, g.record, "the oldest ends first");
            all.push(g);
        }
        all
    }
}

impl Pool {
    fn goes(&mut self, record: u64, way: TransferDirection, moved: &[Moved]) {
        for (on_device, in_host) in moved {
            assert!(
                self.on_device.insert(*on_device) && self.in_host.insert(*in_host),
                "the path took a place that a copy has"
            );
        }
        self.going.push_back(Going {
            record,
            way,
            moved: moved.to_vec(),
        });
    }

    fn over(&mut self) -> Going {
        let g = self.going.pop_front().expect("an end of no copy");
        for (on_device, in_host) in &g.moved {
            assert!(self.on_device.remove(on_device) && self.in_host.remove(in_host));
        }
        g
    }
}

/// The number of a copy that the path took.
fn went(r: Result<u64, PathFault>) -> u64 {
    r.unwrap_or_else(|e| match e {
        PathFault::HostCacheSlot { at, why } => {
            panic!("a copy was refused: its far slot {at}: {why:?}")
        }
        e => panic!("a copy was refused: {:?}", fault_name(&e)),
    })
}

/// Piece `i` of the value `name`.
fn value(name: u8, i: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|b| name ^ (b as u8).wrapping_mul(31) ^ (i as u8) << 6)
        .collect()
}

// ---------------------------------------------------------------- the runs
/// **A chat's three pages go out in one record, their places are given to another chat, and they
/// come back to other places**, byte for byte. Each piece is one copy.
#[test]
fn pages_go_out_and_come_back_to_other_places() {
    alone("pages_go_out_and_come_back_to_other_places", || {
        let mut c = card();
        let out = [(0, 7), (1, 3), (2, 11)];
        (1..)
            .zip(&out)
            .for_each(|(name, m)| c.step_writes(m.0, name));
        went(c.away(&out, &[1, 2, 3]));
        c.looks();
        assert_eq!(asked().0, MANY * c.at.len(), "one copy a piece");
        // All but the last event: the bytes are there, and the host does not know it.
        let all = queue().len();
        run(all - 1);
        assert!(c.sees().is_empty(), "the last piece's end was not seen");
        run(1);
        assert_eq!(c.sees().len(), 1);

        // Another chat's steps write over the old places.
        out.iter().for_each(|m| c.step_writes(m.0, 0xEE));
        let home = [(5, 7), (0, 3), (4, 11)];
        home.iter().for_each(|m| _ = went(c.home(*m)));
        assert!(c.sees().is_empty(), "nothing ran");
        run(usize::MAX);
        assert!(c
            .sees()
            .iter()
            .map(|g| g.way)
            .eq([TransferDirection::Restore; 3]));
        for (name, m) in (1..).zip(&home) {
            assert!(c.is(m.0, name), "value {name} is not on page {}", m.0);
        }
        assert!(c.is(1, 0xEE) && c.is(2, 0xEE), "the other chat's own");

        // The copy in the host cache stays: it comes back once more, to one page more.
        went(c.home((3, 3)));
        c.looks();
        run(usize::MAX);
        assert!(c.sees().len() == 1 && c.is(3, 2) && c.is(0, 2));
    });
}

/// **What no copy may have is refused by its name, nothing goes, and the path has ended**. Each on
/// a path of its own.
#[test]
fn a_host_cache_slot_that_a_copy_may_not_have_is_refused_and_nothing_goes() {
    type Asks = fn(&mut Card) -> Result<u64, PathFault>;
    /// A copy back out of host cache place 0 with one word of its first slot changed.
    fn changed(c: &mut Card, change: impl Fn(&mut Vec<HostCacheSlot>)) -> Result<u64, PathFault> {
        let left = c.pool.left[&0].clone();
        let p = c.back.clone();
        let mut slots = c.slots(&p, &[0], |_, piece| {
            Some((left.record, left.buffers[piece]))
        });
        change(&mut slots);
        c.send(&p, &slots, [1].into_iter())
    }
    let asks: [(&str, HostCacheSlotRefusal, Asks); 11] = [
        (
            "a copy back before the end of the copy that fills it",
            HostCacheSlotRefusal::Busy,
            |c| {
                c.away(&[(1, 5)], &[1])?;
                c.looks();
                c.home((2, 5))
            },
        ),
        (
            "filled again while a copy out of it runs",
            HostCacheSlotRefusal::Busy,
            |c| {
                c.home((1, 0))?;
                c.looks();
                c.away(&[(2, 0)], &[1])
            },
        ),
        (
            "two copies out of it at once",
            HostCacheSlotRefusal::Busy,
            |c| {
                c.home((1, 0))?;
                c.looks();
                c.home((2, 0))
            },
        ),
        (
            "two copies into it at once",
            HostCacheSlotRefusal::Busy,
            |c| {
                c.away(&[(1, 5)], &[1])?;
                c.looks();
                c.away(&[(2, 5)], &[2])
            },
        ),
        ("one slot for two pages", HostCacheSlotRefusal::Busy, |c| {
            c.away(&[(1, 5), (2, 6), (3, 5)], &[1, 2, 3])
        }),
        (
            "another record filled it last",
            HostCacheSlotRefusal::From,
            |c| {
                let old = c.pool.left[&0].clone();
                c.away(&[(1, 0)], &[1])?;
                c.looks();
                run(usize::MAX);
                assert_eq!(c.sees().len(), 1);
                c.pool.left.insert(0, old);
                c.home((2, 0))
            },
        ),
        ("nothing filled it", HostCacheSlotRefusal::From, |c| {
            let left = c.pool.left[&0].clone();
            c.pool.left.insert(9, left);
            c.home((1, 9))
        }),
        (
            "a copy back that names no record",
            HostCacheSlotRefusal::DirectionMismatch,
            |c| changed(c, |s| s[0].last_fill = None),
        ),
        ("a slot too few", HostCacheSlotRefusal::Count, |c| {
            changed(c, |s| _ = s.pop())
        }),
        ("another GPU", HostCacheSlotRefusal::Buffer, |c| {
            changed(c, |s| s[0].gpu += 1)
        }),
        ("a slot past the last", HostCacheSlotRefusal::Slot, |c| {
            changed(c, |s| s[0].slot = u32::MAX)
        }),
    ];
    alone(
        "a_host_cache_slot_that_a_copy_may_not_have_is_refused_and_nothing_goes",
        || {
            for (what, wanted, ask) in asks {
                let mut c = card();
                let refused = ask(&mut c);
                let why = match refused {
                    Err(PathFault::HostCacheSlot { why, .. }) => why,
                    Err(e) => panic!(
                        "{what}: refused, and not as a far slot: {:?}",
                        fault_name(&e)
                    ),
                    Ok(_) => panic!("{what}: taken"),
                };
                assert_eq!(why, wanted, "{what}");
                let pieces = c.at.len();
                let went = c.pool.going.len() + usize::from(what.starts_with("another record"));
                assert_eq!(
                    asked().0,
                    went * pieces,
                    "{what}: something of the refused copy went"
                );
                assert!(
                    matches!(c.home((3, 0)), Err(PathFault::Ended)),
                    "{what}: the path goes on"
                );
            }
        },
    );
}

/// **5,000 random turns against the brute-force pool**: steps write, pages go away and come back,
/// and the queue runs in bits. Every value that came back is the one that went, from a host cache
/// place that was filled once and read many times too, and the ends come in order, once each.
#[test]
fn random_copies_bring_back_what_went() {
    alone("random_copies_bring_back_what_went", || {
        let mut c = card();
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut dice = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        c.pool.left.clear();
        let (mut name, mut right, mut again, mut full) = (0u8, 0, 0, 0);
        let mut reads: BTreeMap<u32, usize> = BTreeMap::new();
        for _ in 0..5_000 {
            let m = (dice(NEAR as usize) as u32, dice(FAR as usize) as u32);
            let room = c.x.path().copy_submissions_in_flight() < COPIES;
            let free = room && !c.pool.on_device.contains(&m.0) && !c.pool.in_host.contains(&m.1);
            full += usize::from(!room);
            match dice(4) {
                0 if free => {
                    name = name.wrapping_add(1);
                    c.step_writes(m.0, name);
                    went(c.away(&[m], &[name]));
                    reads.insert(m.1, 0);
                }
                1 if free && c.pool.left.contains_key(&m.1) => {
                    went(c.home(m));
                    let n = reads.entry(m.1).or_default();
                    *n += 1;
                    again += usize::from(*n > 1);
                }
                _ => run(dice(3 * c.at.len())),
            }
            for g in c.sees() {
                for (on_device, in_host) in g.moved {
                    // Nobody fills a host cache place while it is read, so what lies there is what
                    // came.
                    if g.way == TransferDirection::Restore {
                        let n = c.pool.left[&in_host].name;
                        assert!(c.is(on_device, n), "value {n} is not what went");
                        right += 1;
                    }
                }
            }
        }
        assert!(
            right > 200 && again > 50 && full > 50,
            "{right} came back, {again} not for the first time, {full} turns had no room: too few to say anything"
        );
    });
}

/// **The planted fault: a page is given on while the copy into it runs**, by a caller that does not
/// wait. A step on another queue writes there, and the late copy writes over it. So the runs above
/// would show it.
#[test]
fn a_page_given_on_before_the_end_shows_in_the_bytes() {
    alone("a_page_given_on_before_the_end_shows_in_the_bytes", || {
        let mut c = card();
        c.step_writes(0, 1);
        went(c.away(&[(0, 2)], &[1]));
        c.looks();
        run(usize::MAX);
        assert_eq!(c.sees().len(), 1);
        went(c.home((4, 2)));
        for (i, (to, len)) in c.pieces(4).enumerate() {
            // SAFETY: live fake device memory; nothing else writes it now.
            unsafe { std::ptr::copy(value(7, i, len).as_ptr(), to as *mut u8, len) };
        }
        assert!(c.is(4, 7));
        c.looks();
        run(usize::MAX);
        assert!(
            !c.is(4, 7) && c.is(4, 1),
            "the late copy was to write over the new owner's words"
        );
    });
}
