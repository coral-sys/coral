//! **The one teardown of a session's devices (`sides::teardown::teardown`), with a fault at every
//! vendor call it makes**, on two fake GPUs joined to one communicator, each with captured graphs
//! of its half of an all-reduce, a replay of each and an upload on the way (compiled only with
//! `--cfg coral_fake_driver`). What a close did is read from the fake driver's own list of calls.
//!
//! - A close asks both communicators to abort, waits for both GPUs, destroys every graph once,
//!   waits for the aborts, and frees all memory. Each abort runs on a thread of its own from the
//!   start, so where its call stands in the list says nothing. That both have begun before the
//!   first wait is seen by a driver whose streams end nothing before
//!   ([`both_aborts_begin_before_the_first_wait`]).
//! - Every wait and destroy of that close fails once, each in a run of its own
//!   ([`every_call_of_a_close_fails_once`]). The close gives that fault. Both GPUs stay given up,
//!   and nothing is waited for, destroyed or freed from then on. An abort that fails ends the close
//!   with a fault too, and nothing is freed ([`a_failed_abort_frees_nothing`]). The last four of
//!   those calls are each GPU's two waits of its own close (`Backend::close`), made once every
//!   communicator has ended: when one of them fails, that GPU alone is given up, and the other is
//!   closed and freed all the same ([`one_given_up`]).
//! - Half a collective is missing: once the session is over (`Sides::end`) the close ends all the
//!   same, and so it does where no half is missing and a GPU stands still. `drain_limit.rs` asks a
//!   close without `Sides::end`.
//! - Closes in a wrong order are the controls of what reads the list.
//!
//! The fake's grace is an hour, so a wait for a missing half does not end by itself, as on a GPU;
//! each run has [`LIMIT`]. A run has a thread of its own, and so fake GPUs of its own: the ones it
//! gives up stay claimed.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_int;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use coral_backend_hip::HipBackend;
use coral_backend_gpu::backend::{REFUSED_ABORT_UNFINISHED, REFUSED_COMM, REFUSED_DRAIN_UNFINISHED};
use coral_collections::nested_lists::NestedLists;
use coral_runtime_runner::runner::sides::Sides;
use coral_driver_ffi::{CoreSyms, Handle, ERR_NOT_READY};
use coral_ffi_fakes::faults::{self, Call as Fault, FAILED};
use coral_ffi_fakes::graph::live_graphs;
use coral_ffi_fakes::rccl::{set_failing_aborts, set_grace, ABORT_FAILED};
use coral_ffi_fakes::recorder::{calls_so_far, recording_syms, take_calls, Call};
use coral_fake_driver::{says, told, without_loader_variables, Says};
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use two_gpus::run::{How, Part, Run, Work};
use two_gpus::small;
use two_ranks::{
    a_hung_collective_on, alone, clean, ends, memory, session, session_on, the_teardown,
    the_teardown_at, within, Closed, Parts, GRAPHS, LIMIT,
};

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;
#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The one teardown with no graph on its list: it waits, then ends the communicators, whatever
/// graphs there are.
fn no_graph_listed(
    sides: Sides<HipBackend>,
    comms: SealedCommunicators<HipBackend>,
) -> Result<(), Says> {
    the_teardown((sides, NestedLists::with_lists(2), comms))
}

/// A vendor call that a close makes and that can fail: the GPU, and the call.
type Step = (i32, Fault);

/// The steps among `calls`, in order.
fn steps(calls: &[Call]) -> Vec<Step> {
    let step = |c: &Call| match c {
        Call::EventQuery { device, .. } => Some((*device, Fault::EventWait)),
        Call::StreamSync { device, .. } => Some((*device, Fault::StreamWait)),
        Call::GraphDestroy { device, .. } => Some((*device, Fault::GraphDestroy)),
        Call::CommEnd(c) => Some((c.device, Fault::CommEnd)),
        _ => None,
    };
    calls.iter().filter_map(step).collect()
}

/// **Whether `c` was given up at the last of the steps `until`**, whose call failed: the calls are
/// those of a clean close up to it, and after it nothing else was called: no wait, no destroy, no
/// free. Both GPUs were given up ([`given_up`]).
fn given_up_after(c: &Closed, until: &[Step]) -> Result<(), String> {
    let rest = |s: &[Step]| {
        s.iter()
            .filter(|x| x.1 != Fault::CommEnd)
            .copied()
            .collect::<Vec<_>>()
    };
    let (did, want) = (rest(&steps(&c.calls)), rest(until));
    if did != want {
        return Err(format!(
            "the close made the calls {did:?} beside its aborts, not {want:?}"
        ));
    }
    given_up(c)
}

/// **Whether `c` gave both GPUs up**: no memory was freed, and each communicator was asked to abort
/// once.
fn given_up(c: &Closed) -> Result<(), String> {
    let frees = c
        .calls
        .iter()
        .filter(|c| matches!(c, Call::Free(_) | Call::HostFree(_)))
        .count();
    if frees > 0 {
        return Err(format!("{frees} pieces of memory were freed"));
    }
    let mut aborted = ends(&c.calls);
    aborted.sort_unstable();
    if aborted != [0, 1] {
        return Err(format!(
            "the communicators of the GPUs {aborted:?} were asked to end, not each once"
        ));
    }
    if c.given_up != [true, true] {
        return Err(format!("whether each GPU was given up: {:?}", c.given_up));
    }
    Ok(())
}

/// **Whether `c` closed the other GPU and gave up `gpu` alone**, one of whose last waits failed:
/// every wait of a clean close was made, and the memory of the other GPU alone was freed.
fn one_given_up(c: &Closed, gpu: i32, all: &[Step]) -> Result<(), String> {
    let did: Vec<Step> = steps(&c.calls)
        .into_iter()
        .filter(|s| s.1 != Fault::CommEnd)
        .collect();
    if did != all {
        return Err(format!(
            "the close made the calls {did:?} beside its aborts, not {all:?}"
        ));
    }
    if c.given_up != [gpu == 0, gpu == 1] {
        return Err(format!("whether each GPU was given up: {:?}", c.given_up));
    }
    let frees = c
        .calls
        .iter()
        .filter(|c| matches!(c, Call::Free(_)))
        .count();
    if frees == 0 || frees >= c.memory.len() {
        return Err(format!(
            "{frees} of {} pieces of memory were freed, not those of one GPU",
            c.memory.len()
        ));
    }
    Ok(())
}

/// A clean close of a session with `graphs` graphs on each GPU and work on the way.
fn a_clean_close(graphs: [usize; 2]) -> Closed {
    let c = within("a clean close", move || {
        session(graphs).work().closed(the_teardown)
    });
    assert_eq!(
        (c.got, &c.given_up[..]),
        (Ok(()), &[false, false][..]),
        "{graphs:?} graphs"
    );
    assert_eq!(
        clean(2, &c.calls, &c.graphs, &c.memory),
        Ok(()),
        "{graphs:?} graphs"
    );
    c
}

/// The GPUs have as many graphs as each other or not, and one or both have none.
#[test]
fn a_close_with_work_on_the_way_waits_then_destroys_then_ends_then_frees() {
    let _alone = alone();
    for graphs in [[GRAPHS, GRAPHS], [1, 0], [0, 1], [2, 1], [0, 0]] {
        a_clean_close(graphs);
    }
}

/// The same of a small Llama's run through the engine runner, with every plan captured on both GPUs
/// and two records on the way.
#[test]
fn a_run_of_a_small_model_closes_the_same_way() {
    if !without_loader_variables("a_run_of_a_small_model_closes_the_same_way")
        .unwrap_or_else(|e| panic!("{e}"))
    {
        return;
    }
    let _alone = alone();
    // The run is on this thread, so a wait that never ends would be the test's.
    set_grace(LIMIT);
    let small = small().expect("the small model");
    let (others, _) = (live_graphs(), take_calls());
    let mut run = Run::open(&small, How::Replay).expect("a run");
    for start in [3, 4] {
        run.submit(&Work::Serve {
            parts: &[Part {
                pages: &[1],
                start,
                tokens: &[7],
            }],
        })
        .expect("a record");
    }
    let graphs: BTreeSet<u64> = live_graphs().difference(&others).copied().collect();
    let memory = memory(&take_calls());
    println!(
        "{} records on the way, {} graphs, {} pieces of memory",
        run.in_flight(),
        graphs.len(),
        memory.len()
    );
    assert!(
        run.in_flight() == 2 && graphs.len() > 2,
        "work on the way, and graphs"
    );
    assert_eq!(run.close().map_err(|f| told(&f)), Ok(()));
    assert_eq!(clean(2, &take_calls(), &graphs, &memory), Ok(()));
}

/// Each GPU's calls fail in turn, those of its own close too, and the close says whose call it was.
#[test]
fn every_call_of_a_close_fails_once() {
    let _alone = alone();
    let all: Vec<Step> = steps(&a_clean_close([GRAPHS; 2]).calls)
        .into_iter()
        .filter(|s| s.1 != Fault::CommEnd)
        .collect();
    let last = all.len() - 4;
    assert_eq!(
        all[last..],
        [0, 0, 1, 1].map(|gpu| (gpu, Fault::StreamWait)),
        "the last calls are each GPU's own close"
    );
    let mut told = BTreeMap::new();
    for at in 0..all.len() {
        let (gpu, call) = all[at];
        let good = all[..at].iter().filter(|s| **s == all[at]).count();
        let what = format!("call {at}, {call:?} {good} of GPU {gpu}");
        faults::fail(gpu, call, u32::try_from(good).expect("a few"));
        let (c, place) = within(&what, || {
            let mut place = None;
            let close = |parts| the_teardown_at(parts).map_err(|(at, f)| (place = Some(at), f).1);
            let c = session([GRAPHS; 2]).work().closed(close);
            (c, place)
        });
        assert_eq!(faults::left(), [], "{what}: no call met it");
        assert_eq!(c.got, Err(says(FAILED)), "{what}");
        assert_eq!(
            place.map(i32::try_from),
            Some(Ok(gpu)),
            "{what}: the close says which GPU it was"
        );
        let end = if at < last {
            given_up_after(&c, &all[..=at])
        } else {
            one_given_up(&c, gpu, &all)
        };
        assert_eq!(end, Ok(()), "{what}");
        *told.entry((call, gpu, format!("{:?}", c.got))).or_insert(0) += 1;
    }
    println!("the runs, by the call that failed, its GPU and what the close gave: {told:?}");
    let met: BTreeSet<Step> = told.keys().map(|(call, gpu, _)| (*gpu, *call)).collect();
    for step in [Fault::EventWait, Fault::StreamWait, Fault::GraphDestroy]
        .into_iter()
        .flat_map(|c| [(0, c), (1, c)])
    {
        assert!(met.contains(&step), "no run failed at {step:?}");
    }
}

/// Whether nothing on a stream ends until both ranks were asked to abort, as after a half whose
/// other half never comes.
static HELD: AtomicBool = AtomicBool::new(false);

fn stands() -> bool {
    HELD.load(Ordering::SeqCst) && ends(&calls_so_far()).len() < 2
}

unsafe extern "C" fn held_query(event: Handle) -> c_int {
    if stands() {
        return c_int::try_from(ERR_NOT_READY).expect("a small code");
    }
    // SAFETY: the runtime's own event, handed on.
    unsafe { (recording_syms().event_query)(event) }
}

unsafe extern "C" fn held_sync(stream: Handle) -> c_int {
    while stands() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // SAFETY: the runtime's own stream, handed on.
    unsafe { (recording_syms().stream_synchronize)(stream) }
}

/// **Both aborts have begun before the teardown waits for either GPU**: until then nothing on a
/// stream ends. Planted: a close that destroys the graphs first, which waits for each GPU, so it
/// stands at the drain's limit (short here) with no abort begun.
#[test]
fn both_aborts_begin_before_the_first_wait() {
    const SHORT: Duration = Duration::from_millis(300);
    let _alone = alone();
    let run = |what: &'static str, close: fn(Parts) -> Result<(), Says>| {
        let c = within(what, move || {
            let edit =
                |s: &mut CoreSyms| (s.event_query, s.stream_synchronize) = (held_query, held_sync);
            let s = session_on([GRAPHS; 2], edit, |gpu| gpu.set_drain_limit(SHORT)).work();
            HELD.store(true, Ordering::SeqCst);
            s.closed(close)
        });
        HELD.store(false, Ordering::SeqCst);
        c
    };
    let c = run("the teardown", the_teardown);
    assert_eq!(
        (c.got, clean(2, &c.calls, &c.graphs, &c.memory)),
        (Ok(()), Ok(()))
    );
    let c = run("a close that waits first", |(sides, graphs, comms)| {
        no_graph_listed(sides.end_graphs(graphs).map_err(|x| told(&x.fault))?, comms)
    });
    assert_eq!(
        (c.got, &c.given_up[..]),
        (Err(says(REFUSED_DRAIN_UNFINISHED)), &[true, true][..])
    );
}

/// An abort that fails, on one GPU or on both, alone or with a wait or a graph's end that fails
/// too, on either GPU: the close gives the fault that was heard first, both GPUs stay given up,
/// each communicator was asked once, and no memory is freed. Which one is first is chance, since
/// each abort has a thread of its own: the driver's code of the abort when a wait or the end heard
/// it, else that the abort did not end, or the planted one.
#[test]
fn a_failed_abort_frees_nothing() {
    let _alone = alone();
    let beside = [Fault::StreamWait, Fault::GraphDestroy]
        .into_iter()
        .flat_map(|call| [(0, call), (1, call)]);
    let beside: Vec<Option<Step>> = std::iter::once(None).chain(beside.map(Some)).collect();
    for ranks in [&[0][..], &[1], &[0, 1]] {
        for planted in &beside {
            let what =
                format!("the aborts of the ranks {ranks:?} fail, and beside them {planted:?}");
            set_failing_aborts(ranks);
            let mut may = vec![says(ABORT_FAILED), says(REFUSED_ABORT_UNFINISHED)];
            if let Some((gpu, call)) = *planted {
                faults::fail(gpu, call, 0);
                may.push(says(FAILED));
            }
            let c = within(&what, || session([GRAPHS; 2]).work().closed(the_teardown));
            faults::clear();
            assert!(
                c.got.is_err_and(|f| may.contains(&f)),
                "{what}: {:?}, not one of {may:?}",
                c.got
            );
            assert_eq!(given_up(&c), Ok(()), "{what}");
        }
    }
    set_failing_aborts(&[]);
}

/// GPU 0 took its half and GPU 1 refused its own, so the session is over: the aborts end the lone
/// half, and the close ends well.
#[test]
fn half_a_collective_then_the_end_of_the_session_closes() {
    let _alone = alone();
    let c = within("a close after half a collective", move || {
        let mut s = session([1, 1]);
        faults::fail(1, Fault::GraphLaunch, 0);
        assert_eq!((s.half(0), s.half(1)), (Ok(()), Err(says(FAILED))));
        s.sides.end();
        s.closed(the_teardown)
    });
    assert_eq!((c.got, &c.given_up[..]), (Ok(()), &[false, false][..]));
    let mut ended = ends(&c.calls);
    ended.sort_unstable();
    assert_eq!(ended, [0, 1], "both ranks aborted, once each");
    let first = steps(&c.calls).into_iter().find(|s| s.1 != Fault::CommEnd);
    let why = "the drain asks again and again: a wait inside the driver has no limit";
    assert_eq!(first, Some((0, Fault::EventWait)), "{why}");
}

/// **A collective that hangs though every GPU was given its half**: GPU 1 stands still in it. The
/// teardown ends, destroys and frees everything, and frees no memory before the work on it is over.
/// The same holds where an abort's events come late and the abort call waits for the graphs, as
/// NCCL's does.
#[test]
fn a_hung_collective_ends_and_its_memory_goes_after_it() {
    let _alone = alone();
    a_hung_collective_on::<2>();
}

/// **The controls**: closes in a wrong order, which the driver's list shows or the backend refuses.
#[test]
fn a_close_in_another_order_is_seen() {
    let _alone = alone();
    let run = |close: fn(Parts) -> Result<(), Says>| {
        let c = within("a close in another order", move || {
            session([GRAPHS; 2]).work().closed(close)
        });
        let said = clean(2, &c.calls, &c.graphs, &c.memory).expect_err("not a clean close");
        println!("{:?}: {said}", c.got);
        (c.got, said)
    };
    let (got, said) = run(|(sides, graphs, comms)| {
        no_graph_listed(sides.end_graphs(graphs).map_err(|x| told(&x.fault))?, comms)
    });
    assert_eq!(
        got,
        Ok(()),
        "a GPU waits for itself before it destroys a graph, so nothing refuses this order"
    );
    assert_eq!(
        said,
        "a graph of GPU 1 was destroyed when only {1} had been waited for"
    );

    let (got, said) = run(|(sides, graphs, comms)| {
        let ended = no_graph_listed(sides, comms);
        drop(graphs);
        ended
    });
    assert_eq!(
        got,
        Err(says(REFUSED_COMM)),
        "the backend refuses to end a communicator that a graph uses"
    );
    assert!(said.contains("and 0 slots were freed"), "{said}");

    let (got, said) = run(|(sides, mut graphs, comms)| {
        assert!(graphs.pop(0).is_some(), "a graph left off the list");
        the_teardown((sides, graphs, comms))
    });
    assert_eq!(
        got,
        Err(says(REFUSED_COMM)),
        "the graph left off still uses its communicator"
    );
    assert!(said.contains("and 0 slots were freed"), "{said}");
}
