//! The fake against what was measured on H100s, for 2 and 4 ranks: which ways to close a hung step
//! end, and which do not.
use super::*;
use crate::rccl::fused::{self, set_up, set_up_again, void};
use crate::rccl::{
    all_reduce, comm_abort, comm_init_rank, event_ready, get_unique_id, on_record, query_event, P,
};
use crate::recorder::recording_syms;
use crate::test_support::set_current_device;
use coral_driver_ffi::{Handle};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;

const NOT_READY: c_int = 600;
/// How long after an abort its events end.
const AFTER: Duration = Duration::from_millis(60);

/// `ranks` GPUs that share `comms` communicators, each with a graph of one all-reduce on each of
/// them, launched twice: at the second one GPU 1 stands still at its first collective, so that the
/// graph hangs in the first communicator.
struct Hung {
    /// By communicator, then by rank.
    comms: Vec<Vec<u64>>,
    graphs: Vec<u64>,
    /// The event after the second launch, by rank.
    events: Vec<u64>,
    buffers: Vec<u64>,
    streams: Vec<u64>,
}

/// One of these tests at a time: how an abort behaves is the process's.
static TURN: Mutex<()> = Mutex::new(());

fn hung(ranks: i32, comms: usize) -> Hung {
    static EVENTS: AtomicU64 = AtomicU64::new(0x5300_0000);
    let s = recording_syms();
    let null: Handle = std::ptr::null_mut();
    let join = |_| {
        let mut id = [0u8; 128];
        // SAFETY: 128 writable bytes.
        assert_eq!(unsafe { get_unique_id(id.as_mut_ptr()) }, 0);
        let one = |r| {
            set_current_device(r);
            let mut h: P = std::ptr::null_mut();
            // SAFETY: one writable handle, 128 readable bytes.
            assert_eq!(unsafe { comm_init_rank(&mut h, ranks, id.as_ptr(), r) }, 0);
            h as u64
        };
        (0..ranks).map(one).collect::<Vec<u64>>()
    };
    let mut x = Hung {
        comms: (0..comms).map(join).collect(),
        graphs: vec![],
        events: vec![],
        buffers: vec![],
        streams: vec![],
    };
    for (r, i) in (0..ranks).zip(0..) {
        set_current_device(r);
        let (mut buffer, mut stream, mut graph, mut exec) = (null, null, null, null);
        // SAFETY: every out-pointer is a live local; the fake checks the operands against the live allocations.
        unsafe {
            assert_eq!(
                (
                    (s.malloc)(&mut buffer, 1024),
                    (s.stream_create_with_flags)(&mut stream, 1)
                ),
                (0, 0)
            );
            assert_eq!((s.stream_begin_capture)(stream, 0), 0);
            for c in &x.comms {
                let h = c[i] as P;
                assert_eq!(
                    all_reduce(buffer as *const c_void, buffer, 64, 9, 0, h, stream),
                    0
                );
            }
            assert_eq!((s.stream_end_capture)(stream, &mut graph), 0);
            assert_eq!(
                crate::graph::instantiate(&mut exec, graph, null.cast(), null.cast(), 0),
                0
            );
        }
        x.buffers.push(buffer as u64);
        x.graphs.push(exec as u64);
        x.streams.push(stream as u64);
    }
    let launch = |x: &Hung| -> Vec<u64> {
        let one = |((r, g), on): ((i32, &u64), &u64)| {
            set_current_device(r);
            // SAFETY: a live executable on a live stream.
            assert_eq!(unsafe { (s.graph_launch)(*g as Handle, *on as Handle) }, 0);
            let e = EVENTS.fetch_add(1, Ordering::Relaxed);
            on_record(e, *on);
            e
        };
        (0..ranks).zip(&x.graphs).zip(&x.streams).map(one).collect()
    };
    let before = launch(&x);
    if comms == 0 {
        return x;
    }
    // The GPU that stands still does so in this communicator alone, not in one of a test beside it.
    let group = super::super::comm_of(x.comms[0][1] as P)
        .expect("joined")
        .group;
    MADE.lock()
        .expect("the counts")
        .stands
        .insert((group, 1), 1);
    x.events = launch(&x);
    assert!(
        before.iter().all(|e| event_ready(*e)),
        "what was done before"
    );
    assert!(
        x.events
            .iter()
            .all(|e| query_event(*e, NOT_READY) == NOT_READY),
        "every rank waits"
    );
    x
}

/// Aborts that run, each on a thread of its own. What they do is read from what the fake writes
/// down, by no clock.
struct Aborting {
    /// Group and rank of each.
    of: Vec<(u64, u32)>,
    threads: Vec<JoinHandle<c_int>>,
}

/// Runs the aborts of `these` communicators, all begun before any is waited for.
fn abort_all(these: Vec<u64>) -> Aborting {
    let comm = |h: &u64| super::super::comm_of(*h as P).expect("joined");
    let of = these.iter().map(comm).map(|c| (c.group, c.rank)).collect();
    let abort = |h: u64| {
        // SAFETY: the handle is only compared.
        std::thread::spawn(move || unsafe { comm_abort(h as P) })
    };
    Aborting {
        of,
        threads: these.into_iter().map(abort).collect(),
    }
}

impl Aborting {
    fn done(&self) -> bool {
        self.threads.iter().all(JoinHandle::is_finished)
    }

    /// Waits until each of them has begun. Gives the time at which each lets go of its events.
    fn let_go(&self) -> Vec<((u64, u32), Instant)> {
        loop {
            let done = self.done();
            let m = MADE.lock().expect("the counts");
            if let Some(all) = self
                .of
                .iter()
                .map(|of| Some((*of, *m.aborted.get(of)?)))
                .collect()
            {
                return all;
            }
            drop(m);
            assert!(!done, "an abort came back and was not written down");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Whether they all come back. Once all have begun, only the test changes what one may wait
    /// for. So one that has looked twice since, and may still not come back, never does: the second
    /// look began after all of that.
    fn back(self) -> bool {
        let looks = || {
            let m = MADE.lock().expect("the counts");
            self.of
                .iter()
                .map(|of| m.looks.get(of).copied().unwrap_or(0))
                .collect::<Vec<_>>()
        };
        self.let_go();
        let before = looks();
        while !self.done() {
            if looks()
                .iter()
                .zip(&before)
                .any(|(now, then)| *now >= then + 2)
            {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.threads
            .into_iter()
            .all(|t| t.join().is_ok_and(|r| r == 0))
    }
}

impl Hung {
    fn end_graphs(&self) {
        for g in &self.graphs {
            // SAFETY: the fake only compares the handle.
            assert_eq!(
                unsafe { (recording_syms().graph_exec_destroy)(*g as Handle) },
                0
            );
        }
    }

    /// Whether every rank's event says success once all that has begun to abort let go.
    fn events_end(&self) -> bool {
        // Not one that a test put off by an hour.
        let near = Instant::now() + AFTER;
        let last = MADE
            .lock()
            .expect("the counts")
            .aborted
            .values()
            .filter(|at| **at <= near)
            .max()
            .copied();
        std::thread::sleep(last.map_or(Duration::ZERO, |at| {
            at.saturating_duration_since(Instant::now())
        }));
        self.events.iter().all(|e| event_ready(*e))
    }

    fn all(&self) -> Vec<u64> {
        self.comms.concat()
    }

    /// The communicators of one rank.
    fn of_rank(&self, r: usize) -> Vec<u64> {
        self.comms.iter().map(|c| c[r]).collect()
    }
}

/// Runs `f` for 2 and 4 ranks and 1 and 2 communicators, under NCCL's rules.
fn each(f: impl Fn(Hung, usize)) {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set_aborts(Aborts::Nccl(AFTER));
    for (ranks, comms) in [(2, 1), (2, 2), (4, 1), (4, 2)] {
        f(hung(ranks, comms), comms);
    }
    set_aborts(Aborts::AtOnce);
}

/// **The order that ends**: every abort begun before any wait, the events awaited, the graphs
/// destroyed, the aborts joined. The events do not end at once, and memory freed or a graph
/// destroyed before that is named.
///
/// No clock is raced: that they end only [`AFTER`] later is read from what the aborts wrote down,
/// and that end is held off while the test frees things before it.
#[test]
fn all_aborts_at_once_and_the_graphs_before_the_join_end() {
    let set = |ends: &[((u64, u32), Instant)], later: Duration| {
        let mut m = MADE.lock().expect("the counts");
        m.aborted
            .extend(ends.iter().map(|(of, at)| (*of, *at + later)));
    };
    each(|x, _| {
        let begin = Instant::now();
        let aborts = abort_all(x.all());
        let ends = aborts.let_go();
        assert!(
            ends.iter().all(|(_, at)| *at >= begin + AFTER),
            "the events end only {AFTER:?} after the aborts"
        );
        set(&ends, Duration::from_secs(3600));
        assert!(
            !x.events.iter().any(|e| event_ready(*e)),
            "before their end"
        );
        on_gone(x.buffers[1], 1);
        on_gone(x.graphs[1], 1);
        let gone = gone_at_work();
        assert!(gone.contains(&x.buffers[1]) && gone.contains(&x.graphs[1]));
        set(&ends, Duration::ZERO);
        assert!(x.events_end());
        x.end_graphs();
        assert!(aborts.back());
    });
}

/// Joined before the graphs are gone, the last abort does not come back.
#[test]
fn a_join_before_the_graphs_are_destroyed_hangs() {
    each(|x, _| {
        assert!(!abort_all(x.all()).back());
        x.end_graphs();
    });
}

/// Rank by rank, each rank's aborts joined before the next rank's: ends, with the graphs gone.
#[test]
fn rank_by_rank_ends() {
    each(|x, _| {
        x.end_graphs();
        assert!((0..x.graphs.len()).all(|r| abort_all(x.of_rank(r)).back()));
        assert!(x.events_end());
    });
}

/// Communicator by communicator, in either order: with two of them the first one's last abort does
/// not come back.
#[test]
fn communicator_by_communicator_hangs_with_two() {
    for last_first in [false, true] {
        each(|x, comms| {
            x.end_graphs();
            let mut in_turn = x.comms.clone();
            if last_first {
                in_turn.reverse();
            }
            let ended = in_turn.into_iter().all(|c| abort_all(c).back());
            assert_eq!(ended, comms == 1);
            assert!(abort_all(x.all()).back(), "all at once frees them");
        });
    }
}

/// One communicator's abort alone leaves the events of a graph that hangs in another one.
#[test]
fn an_abort_of_the_wrong_communicator_ends_nothing() {
    each(|x, comms| {
        if comms == 2 {
            abort_all(x.comms[1].clone()).let_go();
            assert!(!x.events_end());
        }
        x.end_graphs();
        assert!(abort_all(x.all()).back());
    });
}

/// Copies `len` bytes of `byte` from the host over the memory at `to`.
fn stroke(to: u64, len: usize, byte: u8) {
    let host = vec![byte; len];
    let null: Handle = std::ptr::null_mut();
    let copy = recording_syms().memcpy;
    // SAFETY: `len` readable bytes, and a live fake allocation of `len` bytes.
    assert_eq!(
        unsafe { copy(to as Handle, host.as_ptr().cast(), len, 1, null) },
        0
    );
}

/// **FlashInfer's call ends by zeros and by nothing else**, for 2 and 4 ranks: each rank's by those
/// over its own whole workspace. What it gave is void until the workspace is set up again; then a
/// call is right again.
#[test]
fn a_fused_call_that_hangs_ends_by_zeros_alone() {
    let _turn = TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for ranks in [2, 4] {
        let x = hung(ranks, 0);
        let places: Vec<_> = (0..ranks)
            .zip(&x.buffers)
            .map(|(d, b)| (d, (*b, 1024)))
            .collect();
        let group = set_up(&places);
        let of = |r: u32| 0x5400_0000 + group * 64 + u64::from(r);
        let all = 0..u32::try_from(ranks).expect("few ranks");
        let calls = || {
            for r in all.clone() {
                assert!(fused::call(group, r, of(r)));
                on_record(of(r), of(r));
            }
        };
        let ready = || all.clone().filter(|r| event_ready(of(*r))).count();
        calls();
        assert_eq!((ready(), void(group)), (places.len(), false));
        MADE.lock()
            .expect("the counts")
            .stands
            .insert((group, 1), 1);
        calls();
        assert_eq!(ready(), 0);
        for b in &x.buffers {
            stroke(*b, 512, 0);
            stroke(*b, 1024, 1);
        }
        std::thread::sleep(2 * fused::ENDS_AFTER);
        assert_eq!(
            (ready(), void(group)),
            (0, false),
            "half of it, and other words, end nothing"
        );
        stroke(x.buffers[0], 1024, 0);
        std::thread::sleep(2 * fused::ENDS_AFTER);
        assert_eq!((ready(), void(group)), (1, true), "each rank's own");
        x.buffers.iter().for_each(|b| stroke(*b, 1024, 0));
        std::thread::sleep(2 * fused::ENDS_AFTER);
        assert_eq!((ready(), void(group)), (places.len(), true));
        set_up_again(group);
        calls();
        assert_eq!((ready(), void(group)), (places.len(), false));
    }
}

/// **A stream with both kinds**: aborts alone do not end it, and the last ones do not come back;
/// zeros alone do not end it. Both do.
#[test]
fn a_graph_of_both_kinds_needs_zeros_and_aborts() {
    let mixed = |x: &Hung| {
        let places: Vec<_> = (0..)
            .zip(&x.buffers)
            .map(|(d, b)| (d, (*b, 1024)))
            .collect();
        let group = set_up(&places);
        // GPU 1 stands still, so it does not come to this call either.
        MADE.lock()
            .expect("the counts")
            .stands
            .insert((group, 1), 0);
        for ((r, e), on) in (0..).zip(&x.events).zip(&x.streams) {
            assert!(fused::call(group, r, *on));
            on_record(*e, *on);
        }
        x.end_graphs();
    };
    let zeros = |x: &Hung| x.buffers.iter().for_each(|b| stroke(*b, 1024, 0));
    each(|x, _| {
        mixed(&x);
        let aborts = abort_all(x.all());
        aborts.let_go();
        assert!(!x.events_end() && !aborts.back(), "aborts alone");
        zeros(&x);
        assert!(x.events_end() && abort_all(x.all()).back(), "and zeros");
    });
    each(|x, _| {
        mixed(&x);
        zeros(&x);
        assert!(!x.events_end(), "zeros alone");
        assert!(abort_all(x.all()).back() && x.events_end(), "and aborts");
    });
}
