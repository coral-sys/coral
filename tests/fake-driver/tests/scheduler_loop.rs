//! **The server's own loop over the scheduler over request slots**, on its thread, over the whole
//! session on one fake GPU: who comes while a record runs, and the last ones who leave while one
//! runs. No clock: the session's spy holds the wait for a record until the test is through.
//! Compiled only with `--cfg coral_fake_driver`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

extern crate coral_kernel_host as real_host;

use coral_frontend_traits::{EngineClient, OutputStream};
use coral_server_worker::{
    standard_engine, Clients, NextIteration, Scheduler, BatchExecutor, BatchScheduler, ServedEngine,
};
use coral_runtime_requests::{ReqIdWire, StepIdWire, StoreIdWire, StreamItemWire};
use random_runs::{Asked, Faults};
use scheduler_run::{alone, scheduler_of, Pages, Serves, ONE, REQUEST_SLOTS};
use served_session::{open, request, Settings, Spied, While};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, PoisonError};
use std::time::Duration;
use two_gpus::{story, PAGES};

#[path = "support/fill.rs"]
mod fill;
#[path = "support/random_runs.rs"]
mod random_runs;
#[path = "support/scheduler_run.rs"]
mod scheduler_run;
#[path = "support/served_session.rs"]
mod served_session;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The prompt of client `c`.
fn prompt(c: u32) -> Vec<u32> {
    (0..5 + 20 * c).map(|i| 300 * (c + 1) + i).collect()
}

/// The scheduler, which notes behind itself how many pages somebody has.
struct Notes {
    scheduler: BatchScheduler<Spied>,
    held: Arc<AtomicUsize>,
    /// Whose rows each record had.
    records: Arc<Mutex<Vec<Vec<u64>>>>,
}

impl Scheduler<Spied> for Notes {
    fn schedule(
        &mut self,
        s: &mut Spied,
        clients: &Clients,
        new: Vec<StepIdWire>,
        gone: &[ReqIdWire],
    ) -> Result<NextIteration, String> {
        let next = self.scheduler.schedule(s, clients, new, gone);
        let all = usize::try_from(PAGES).expect("a pool");
        self.held.store(
            all - BatchExecutor::free_page_count(s, StoreIdWire(0))
                .expect("the request slots have the pages"),
            Ordering::SeqCst,
        );
        let mut records = self.records.lock().unwrap_or_else(PoisonError::into_inner);
        let new = records.len();
        records.extend(
            s.submitted_batches[new..]
                .iter()
                .map(|r| r.rows.iter().map(|x| x.1.number).collect()),
        );
        next
    }

    fn may_have_in_flight_work(&self) -> bool {
        Scheduler::<Spied>::may_have_in_flight_work(&self.scheduler)
    }

    fn begun(&mut self) -> Option<Vec<ReqIdWire>> {
        Scheduler::<Spied>::begun(&mut self.scheduler)
    }
}

/// Records that run for as long as a test wants: the server's thread stands right after the launch
/// of one, and where it waits for the next, by turns.
struct Holds {
    /// A record is held once at least this many records have gone to the GPU.
    from: Arc<AtomicUsize>,
    /// Says that a record is held: how many records had gone by then.
    runs: mpsc::Receiver<usize>,
}

impl Holds {
    /// Over `s`. A held record is over once `done` says so, or after half a minute. `every`: the
    /// next one is held when so many more went; else none is until it is asked for.
    fn over(
        s: &mut Spied,
        every: Option<usize>,
        mut done: impl FnMut() -> bool + Send + 'static,
    ) -> Self {
        let (tells, runs) = mpsc::channel();
        let from = Arc::new(AtomicUsize::new(every.unwrap_or(usize::MAX)));
        let next = Arc::clone(&from);
        let mut stands = While::Launched;
        s.held = Some(Box::new(move |at, went| {
            if at != stands || went < next.load(Ordering::SeqCst) {
                return;
            }
            stands = if at == While::Launched {
                While::Waited
            } else {
                While::Launched
            };
            next.store(every.map_or(usize::MAX, |n| went + n), Ordering::SeqCst);
            if tells.send(went).is_ok() {
                let _done = (0..30_000).any(|_| {
                    std::thread::sleep(Duration::from_millis(1));
                    done()
                });
            }
        }));
        Holds { from, runs }
    }
}

/// Serves over the server's own loop ([`standard_engine`]) on its thread. The last clients leave in
/// the middle of their answers, while a record of theirs runs, before the loop has looked who is
/// there and after that: one alone, two together, and one beside another that never read, so it
/// sits out and is in no record. Then the loop sleeps, and after the last turn that it took nobody
/// may have a page.
fn the_loop_sleeps() {
    let mut s = open(
        &ONE.0,
        ONE.1.clone(),
        &Settings {
            queue: 4,
            live: 64,
            request_slots: REQUEST_SLOTS.into(),
        },
    );
    story::install();
    let us = Duration::from_micros;
    let (held, left) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let they_left = Arc::clone(&left);
    let holds = Holds::over(&mut s, None, move || {
        they_left.swap(false, Ordering::SeqCst)
    });
    let notes = Notes {
        scheduler: scheduler_of::<Spied>(&ONE.0, &s),
        held: Arc::clone(&held),
        records: Arc::default(),
    };
    let engine =
        ServedEngine::start(8, |handle| standard_engine(s, notes, handle)).expect("a server");
    for round in 0..15 {
        let (clients, silent) = [(1, 0), (2, 0), (2, 1)][round % 3];
        let ask = |c| {
            engine
                .submit(request(&prompt(c), 400, None))
                .expect("it is let in")
        };
        let mut streams: Vec<_> = (0..).take(clients).map(ask).collect();
        // Beside one that never reads long enough for its room to be full.
        let tokens = 1 + round % 5 + 8 * silent;
        let (mut heard, mut wants) = (vec![0; clients], false);
        while holds.runs.try_recv().is_err() {
            for (s, heard) in streams.iter_mut().zip(&mut heard).skip(silent) {
                match s.try_next() {
                    Some(StreamItemWire::Chunk(_)) => *heard += 1,
                    Some(StreamItemWire::End(e)) => panic!("an end behind {heard} tokens: {e:?}"),
                    None => std::thread::sleep(us(50)),
                }
            }
            if !wants && heard[silent..].iter().all(|n| *n >= tokens) {
                wants = true;
                holds.from.store(0, Ordering::SeqCst);
            }
        }
        assert!(held.load(Ordering::SeqCst) > 0, "somebody has pages");
        drop(streams);
        left.store(true, Ordering::SeqCst);
        // It looks a number of times, five seconds of sleep in all.
        let gone = (0..25_000).any(|_| {
            std::thread::sleep(us(200));
            held.load(Ordering::SeqCst) == 0
        });
        assert!(
            gone,
            "round {round}: {} pages are somebody's still",
            held.load(Ordering::SeqCst)
        );
    }
    drop(engine);
}

/// **The server's loop sleeps with every page free.**
#[test]
fn the_servers_loop_sleeps_with_every_request_slots_page_free() {
    alone(
        "the_servers_loop_sleeps_with_every_request_slots_page_free",
        the_loop_sleeps,
    );
}

/// Ends the client that reads all the time, however the test ends.
struct Ends<'a>(&'a AtomicBool);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// **Who comes while a step runs is in the very next record**, over the server's own loop: one
/// request runs all the time, and twelve others ask one after the other, each while a record runs,
/// before the loop looks who came and after that. That record is over once the one that asked lies
/// where the loop looks. `full`: before that the prefix cache has filled the pool with the texts of
/// others, so none of the twelve finds pages enough free: the few that the loop keeps free ahead
/// are fewer than each needs.
fn newcomers_are_in_the_next_record(full: bool) {
    let mut serves = Serves::open_unread(
        &ONE,
        if full {
            Pages::Cached
        } else {
            Pages::OwnedByRequests
        },
        |k| k,
        40,
    );
    // Each text has a first token of its own, so nobody finds anything.
    let text = |c: u32, n: u32| -> Vec<u32> { [c].into_iter().chain(200..199 + n).collect() };
    let others: Vec<_> = (0..if full { 40 } else { 0 })
        .map(|c| Asked {
            at: 4 * c as usize,
            prompt: text(c, 85),
            most: 2,
            stop: None,
            leaves: None,
            every: 1,
        })
        .collect();
    let _heard = serves.all_served(&others, &Faults::new(), false);
    let Serves {
        mut s, scheduler, ..
    } = serves;
    let free = BatchExecutor::free_page_count(&s, StoreIdWire(0))
        .expect("the request slots have the pages");
    let tokens = 85;
    assert_eq!(
        free < (tokens as usize).div_ceil(16),
        full,
        "{free} pages are free"
    );
    let before = others.len() as u64;
    let records: Arc<Mutex<Vec<Vec<u64>>>> = Arc::default();
    let mut holds = None;
    let engine = ServedEngine::start(8, |handle| {
        // The first one asked before any record ran, and one more for each that is held.
        let (asked, mut want) = (Arc::clone(&s.asked), s.asked.load(Ordering::SeqCst) + 2);
        let one_more = move || {
            let there = asked.load(Ordering::SeqCst) >= want;
            want += usize::from(there);
            there
        };
        let held = Holds::over(&mut s, Some(8), one_more);
        // None before the first one knows that it was let in: with nothing on its way the loop says
        // so after the launch, and a launch that is held would wait for the second one, who asks
        // after the first.
        held.from.store(usize::MAX, Ordering::SeqCst);
        holds = Some(held);
        let notes = Notes {
            scheduler,
            held: Arc::default(),
            records: Arc::clone(&records),
        };
        standard_engine(s, notes, handle)
    })
    .expect("a server");
    let Holds { from, runs } = holds.expect("a server");
    let done = AtomicBool::new(false);
    let mut came = vec![];
    std::thread::scope(|t| {
        let _end = Ends(&done);
        let mut stream = engine
            .submit(request(&prompt(0), 900, None))
            .expect("it is let in");
        from.store(0, Ordering::SeqCst);
        let done = &done;
        t.spawn(move || {
            while !done.load(Ordering::SeqCst) {
                if stream.try_next().is_none() {
                    std::thread::sleep(Duration::from_micros(500));
                }
            }
        });
        for n in 1..=12u32 {
            let went = runs
                .recv_timeout(Duration::from_secs(60))
                .expect("a record that runs");
            let mut stream = engine
                .submit(request(&text(100 + n, tokens), 2, None))
                .expect("it is let in");
            while !matches!(stream.try_next(), Some(StreamItemWire::End(_))) {
                std::thread::sleep(Duration::from_micros(200));
            }
            came.push((before + u64::from(n), went));
        }
    });
    drop(engine);
    let all = records.lock().unwrap_or_else(PoisonError::into_inner);
    let first = |n: &u64| {
        all.iter()
            .position(|r| r.contains(n))
            .expect("a record with it")
    };
    let between: Vec<usize> = came.iter().map(|(n, went)| first(n) - went).collect();
    println!("records between the one that ran and the newcomer's first: {between:?}");
    assert_eq!(between, vec![0; 12]);
}

#[test]
fn who_comes_during_a_step_is_in_the_next_batch() {
    alone("who_comes_during_a_step_is_in_the_next_batch", || {
        newcomers_are_in_the_next_record(false);
    });
}

/// **A pool that the prefix cache has filled keeps nobody out**: the cache lets the pages go in
/// front of the very launch.
#[test]
fn who_comes_to_a_full_pool_is_in_the_next_batch() {
    alone("who_comes_to_a_full_pool_is_in_the_next_batch", || {
        newcomers_are_in_the_next_record(true);
    });
}

/// How many leave.
const LEAVE: usize = 5;

/// **Who comes as another one hangs up is in the very next record, also where every request slot is
/// taken**, over the server's own loop: as many write as there are request slots, and [`LEAVE`]
/// times one of them leaves and a new one asks, both while a record runs and after the loop's look
/// at who is there. So the record that is ready has a row for the one who left, and it must not go.
/// `spare`: so many request slots are free all the time, the control.
fn a_slot_that_is_left_is_the_newcomers(spare: u32) {
    let serves = Serves::open_unread(&ONE, Pages::OwnedByRequests, |k| k, 40);
    let Serves {
        mut s, scheduler, ..
    } = serves;
    let sit = u32::from(REQUEST_SLOTS) - spare;
    let records: Arc<Mutex<Vec<Vec<u64>>>> = Arc::default();
    let (tells, runs) = mpsc::channel();
    let asked = Arc::clone(&s.asked);
    // The first record is held until all have asked, then every fourth one, till all have left who
    // are to.
    let (mut next, mut held) = (0, 0);
    s.held = Some(Box::new(move |at, went| {
        if at != While::Waited || went < next || held > LEAVE {
            return;
        }
        next = went + 4;
        // Who leaves does so before the new one asks.
        let want = if held == 0 {
            sit as usize
        } else {
            asked.load(Ordering::SeqCst) + 1
        };
        let tells = held == 0 || tells.send(went).is_ok();
        held += 1;
        if tells {
            let _there = (0..30_000).any(|_| {
                std::thread::sleep(Duration::from_millis(1));
                asked.load(Ordering::SeqCst) >= want
            });
        }
    }));
    let notes = Notes {
        scheduler,
        held: Arc::default(),
        records: Arc::clone(&records),
    };
    let engine =
        ServedEngine::start(64, |handle| standard_engine(s, notes, handle)).expect("a server");
    let ask = |c: u32| {
        engine
            .submit(request(&[c, 7, 8], 40, None))
            .expect("it is let in")
    };
    // At once: each hears that it was let in from the loop, which stands in the first record.
    let ask = &ask;
    let streams = std::thread::scope(|t| {
        let all: Vec<_> = (0..sit)
            .map(|c| t.spawn(move || Some(ask(c + 1))))
            .collect();
        Mutex::new(
            all.into_iter()
                .map(|t| t.join().expect("it is let in"))
                .collect::<Vec<_>>(),
        )
    });
    let done = AtomicBool::new(false);
    let mut came = vec![];
    std::thread::scope(|t| {
        let _end = Ends(&done);
        t.spawn(|| {
            while !done.load(Ordering::SeqCst) {
                let mut all = streams.lock().unwrap_or_else(PoisonError::into_inner);
                let read = all
                    .iter_mut()
                    .flatten()
                    .filter_map(OutputStream::try_next)
                    .count();
                drop(all);
                if read == 0 {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        });
        for (n, id) in (0..LEAVE).zip(100u32..) {
            let went = runs
                .recv_timeout(Duration::from_secs(60))
                .expect("a record that runs");
            let mut all = streams.lock().unwrap_or_else(PoisonError::into_inner);
            let place = &mut all[n];
            drop(place.take());
            *place = Some(ask(id));
            came.push((u64::from(sit) + n as u64, went));
        }
        // The last one's first record goes before the server ends.
        let last = came.last().expect("one").0;
        let there = |r: &Vec<Vec<u64>>| r.iter().any(|r| r.contains(&last));
        let _there = (0..30_000).any(|_| {
            std::thread::sleep(Duration::from_millis(1));
            there(&records.lock().unwrap_or_else(PoisonError::into_inner))
        });
    });
    drop(streams);
    drop(engine);
    let all = records.lock().unwrap_or_else(PoisonError::into_inner);
    let first = |n: &u64| {
        all.iter()
            .position(|r| r.contains(n))
            .expect("a record with it")
    };
    let between: Vec<usize> = came.iter().map(|(n, went)| first(n) - went).collect();
    let most = all.iter().map(Vec::len).max();
    println!("{spare} request slots free, {most:?} rows at the most; records between the one that ran and the newcomer's first: {between:?}");
    assert_eq!((between, most), (vec![0; LEAVE], Some(sit as usize)));
}

#[test]
fn a_slot_that_is_left_is_the_newcomers_in_the_next_record() {
    alone(
        "a_slot_that_is_left_is_the_newcomers_in_the_next_record",
        || {
            a_slot_that_is_left_is_the_newcomers(0);
            a_slot_that_is_left_is_the_newcomers(4);
        },
    );
}
