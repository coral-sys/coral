//! **The engine's path on fake GPUs, one and two** (`coral_runtime_execution::session::path`):
//! opened, loaded, stepped, waited for, read and closed as a checked execution does it, with
//! updates of the block table of several runs. The fake sampler leaves a token of its own for each
//! rank, step and row, so the host's tokens say where each came from. Compiled only with
//! `--cfg coral_fake_driver`.
//!
//! What it shows: which calls the path makes, that every row of the host has rank 0's token of that
//! step and row, and that a fault ends the path without a hang. It shows nothing about a kernel, a
//! weight or a token, and it proves nothing.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::{all_without_loader_variables, says};
use coral_backend_gpu::backend::{fault, REFUSED_COMM};
use coral_runtime_execution::session::path::open::PathSizes;
use coral_plan_ir::data::{
    AllocData, ArgData, AssertData, BindingData, BufferData, ContractData, DeploymentData,
    EventFactSourcesData, SrcData, UnitData, ViewData,
};
use coral_runtime_plugin::plugin::backend::{FaultAt, FaultKind};
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx, UnitIx};
use two_gpus::path::{fault_name, sizes, Driven};
use two_gpus::pick::check_tokens;
use two_gpus::run::Part;
use two_gpus::{small_on, Small, GPUS, HOST};
use coral_ffi_fakes::faults::{self, Call as Fault};
use coral_ffi_fakes::graph::live_graphs;
use coral_ffi_fakes::rccl::Coll;
use coral_ffi_fakes::recorder::{event_flags, new_event, take_calls, Call, Matmul};
use std::collections::BTreeSet;
use std::sync::{LazyLock, Mutex, PoisonError};
use vstd::prelude::Ghost;

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static ONE: LazyLock<Small> =
    LazyLock::new(|| small_on(1).unwrap_or_else(|e| panic!("one GPU: {e}")));
static TWO: LazyLock<Small> =
    LazyLock::new(|| small_on(2).unwrap_or_else(|e| panic!("two GPUs: {e}")));

/// The fake's records, its faults and the sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, alone and without the loader's variables.
fn alone(name: &str, body: impl FnOnce()) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        faults::clear();
        body();
        assert_eq!(faults::left(), [], "a planted fault that no call met");
    }
}

/// Runs `body` on a thread of its own, which has fake GPUs of its own: a teardown that fails keeps
/// its GPUs claimed.
fn on_other_gpus(body: impl FnOnce() + Send) {
    std::thread::scope(|s| {
        s.spawn(body)
            .join()
            .unwrap_or_else(|why| std::panic::resume_unwind(why))
    });
}

fn open(small: &'static Small, depth: usize) -> Driven<'static> {
    let x =
        Driven::open(small, depth).unwrap_or_else(|e| panic!("{} GPUs: {e}", small.gpus().len()));
    let _startup_calls = take_calls();
    x
}

/// A step of one row for each request of `on`, at place `at`: request `r` on page `on[r]`. Gives
/// the number of runs by which the step updated the block table.
fn decode(x: &mut Driven<'_>, on: &[u32], at: u32) -> usize {
    let pages: Vec<[u32; 1]> = on.iter().map(|p| [*p]).collect();
    let parts: Vec<Part<'_>> = pages
        .iter()
        .map(|p| Part {
            pages: p,
            start: at,
            tokens: &[7],
        })
        .collect();
    x.step(&parts)
        .unwrap_or_else(|e| panic!("place {at}: {e:?}"))
}

fn tokens(x: &mut Driven<'_>) -> Vec<i64> {
    x.tokens()
        .unwrap_or_else(|e| panic!("{e:?}"))
        .expect("a step was on its way")
}

/// **Every GPU of `calls` had all its work on one stream, and none was asked to wait for an event.** Trust assumption `simt-launch` says so of
/// the engine: it is why nothing served rests on the device waits. An engine that takes a second stream makes that sentence false.
fn one_stream_a_gpu(calls: &[Call], gpus: usize) -> Result<(), String> {
    let work = calls.iter().filter_map(|c| match c {
        Call::Launch { stream, .. } | Call::Copy { stream, .. } | Call::GraphLaunch(_, stream) => {
            Some(*stream)
        }
        Call::Matmul(m) => Some(m.stream),
        Call::Coll(x) => Some(x.stream),
        _ => None,
    });
    let streams: BTreeSet<u64> = work.collect();
    let waits = calls
        .iter()
        .filter(|c| matches!(c, Call::StreamWait(..)))
        .count();
    if (streams.len(), waits) == (gpus, 0) {
        return Ok(());
    }
    Err(format!(
        "{gpus} GPUs worked on {} streams, with {waits} waits for an event",
        streams.len()
    ))
}

/// **Nothing but more uploads stands on its stream between an upload of `calls` and the record of
/// an event with flags 0** (`Gpu::copy`), which is what empties a GPU's caches after it. Gives the
/// number of uploads.
fn uploads_are_fenced(calls: &[Call]) -> Result<usize, String> {
    let on = |c: &Call| match c {
        Call::Launch { stream, .. } | Call::Copy { stream, .. } => Some(*stream),
        Call::CopyBatch(_, stream) | Call::CopyRows(_, stream) => Some(*stream),
        Call::GraphLaunch(_, stream)
        | Call::EventRecord(_, stream)
        | Call::StreamWait(_, stream) => Some(*stream),
        Call::Matmul(m) => Some(m.stream),
        Call::Coll(x) => Some(x.stream),
        _ => None,
    };
    let mut uploads = 0;
    for (i, c) in calls
        .iter()
        .enumerate()
        .filter(|(_, c)| matches!(c, Call::Upload { .. }))
    {
        let Some(copy @ Call::Copy { stream, .. }) = calls.get(i + 1) else {
            return Err(format!("an upload that is no copy: {c:?}"));
        };
        // The next call on its stream that is no part of the uploads: not a batched copy, and not
        // another upload's copy.
        let of_uploads = |at: &usize| {
            matches!(calls[*at], Call::CopyBatch(..) | Call::CopyRows(..))
                || (matches!(calls[*at], Call::Copy { .. })
                    && matches!(calls[*at - 1], Call::Upload { .. }))
        };
        let next =
            (i + 2..calls.len()).find(|at| on(&calls[*at]) == Some(*stream) && !of_uploads(at));
        match next.map(|at| &calls[at]) {
            Some(Call::EventRecord(e, _)) if event_flags(*e) == Some(0) => uploads += 1,
            next => return Err(format!("behind {copy:?} comes {next:?}")),
        }
    }
    Ok(uploads)
}

/// **The last thing that a wait asks of the driver is the end of the step's copy to the host.**
/// `step` are the calls that sent a step, `wait` those that waited for it. The uploads' events are
/// asked for before that: a call after the end of a step keeps the GPU idle. Gives the number of
/// uploads asked for.
fn the_end_is_asked_last(step: &[Call], wait: &[Call]) -> Result<usize, String> {
    let on = |c: &Call| match c {
        Call::Copy { stream, .. } | Call::EventRecord(_, stream) => Some(*stream),
        _ => None,
    };
    let event_after = |i: usize| {
        step[i + 1..].iter().find_map(|c| match c {
            Call::EventRecord(e, s) if on(&step[i]) == Some(*s) => Some(*e),
            _ => None,
        })
    };
    let copies: Vec<usize> = (0..step.len())
        .filter(|i| matches!(step[*i], Call::Copy { .. }))
        .collect();
    let (up, home): (Vec<usize>, Vec<usize>) = copies
        .into_iter()
        .partition(|i| *i > 0 && matches!(step[*i - 1], Call::Upload { .. }));
    let ups: BTreeSet<u64> = up.into_iter().filter_map(event_after).collect();
    let end = home
        .last()
        .and_then(|i| event_after(*i))
        .ok_or("no copy to the host with an event")?;
    let asked: Vec<u64> = wait
        .iter()
        .filter_map(|c| {
            if let Call::EventSync(e) = c {
                Some(*e)
            } else {
                None
            }
        })
        .collect();
    // Uploads that went together have one event, which is asked for once for each. Behind them
    // stand the ends alone, one a GPU.
    let of_ups = asked.iter().take_while(|e| ups.contains(e)).count();
    let (first, ends) = asked.split_at(of_ups);
    let all = first.iter().copied().collect::<BTreeSet<_>>() == ups;
    if all && ends.last() == Some(&end) && !ends.iter().any(|e| ups.contains(e)) {
        return Ok(of_ups);
    }
    Err(format!(
        "asked for {asked:?}; the uploads' events are {ups:?}, the end's is {end}"
    ))
}

/// `hipEventDisableSystemFence` (hip_runtime_api.h): the flag that leaves the barrier out.
const DISABLE_SYSTEM_FENCE: u32 = 0x2000_0000;

/// The stream of a recorded event.
fn stream_of(c: &Call) -> u64 {
    match c {
        Call::EventRecord(_, stream) => *stream,
        other => panic!("no event: {other:?}"),
    }
}

/// The first step sends the whole table; a step on the same pages none of it; one that changes rows
/// 0, 2 and 5 of eight sends three runs. All of it is on one stream a GPU, and no stream waits for
/// an event ([`one_stream_a_gpu`]).
fn steps_and_updates(small: &'static Small) {
    let mut x = open(small, 2);
    let first = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(decode(&mut x, &first, 0), 1, "the whole table, in one run");
    assert_eq!(check_tokens(0, &tokens(&mut x)), Ok(()));
    assert_eq!(decode(&mut x, &first, 1), 0, "no page changed");
    assert_eq!(check_tokens(1, &tokens(&mut x)), Ok(()));
    let other = [11, 2, 13, 4, 5, 16, 7, 8];
    assert_eq!(
        decode(&mut x, &other, 0),
        3,
        "a run for each row that changed"
    );
    assert_eq!(check_tokens(2, &tokens(&mut x)), Ok(()));
    let mut calls = take_calls();
    let graphs = calls
        .iter()
        .filter(|c| matches!(c, Call::GraphLaunch(..)))
        .count();
    assert!(graphs > 0, "no step was replayed");
    let gpus = small.gpus().len();
    assert_eq!(one_stream_a_gpu(&calls, gpus), Ok(()));
    let uploads = uploads_are_fenced(&calls).unwrap_or_else(|why| panic!("{why}"));
    assert!(uploads >= 3 * gpus, "only {uploads} uploads in three steps");
    // Controls: the event after one upload left out, and one that was made with another flag.
    let up = calls
        .iter()
        .position(|c| matches!(c, Call::Upload { .. }))
        .expect("an upload");
    let at = up
        + calls[up..]
            .iter()
            .position(|c| matches!(c, Call::EventRecord(..)))
            .expect("its event");
    let event = calls.remove(at);
    assert!(
        uploads_are_fenced(&calls).is_err(),
        "an upload without its event is not seen"
    );
    let unfenced = new_event(DISABLE_SYSTEM_FENCE);
    assert_eq!(
        event_flags(unfenced),
        Some(DISABLE_SYSTEM_FENCE),
        "the fake keeps an event's flags"
    );
    calls.insert(at, Call::EventRecord(unfenced, stream_of(&event)));
    assert!(
        uploads_are_fenced(&calls).is_err(),
        "an event without the fence is not seen"
    );
    calls[at] = event;
    // Controls: one replay on another stream, and one wait.
    calls.push(Call::GraphLaunch(1, u64::MAX));
    assert!(
        one_stream_a_gpu(&calls, gpus).is_err(),
        "a second stream is not seen"
    );
    calls.pop();
    calls.push(Call::StreamWait(1, 1));
    assert!(
        one_stream_a_gpu(&calls, gpus).is_err(),
        "a wait is not seen"
    );
    assert_eq!(
        x.tokens().map_err(|e| e.0),
        Ok(None),
        "nothing is on its way"
    );
    x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}

#[test]
fn one_gpu_steps_updates_reads_and_closes() {
    alone("one_gpu_steps_updates_reads_and_closes", || {
        steps_and_updates(&ONE)
    });
}

#[test]
fn two_gpus_step_update_read_and_close() {
    alone("two_gpus_step_update_read_and_close", || {
        steps_and_updates(&TWO)
    });
}

/// At depth 2 a second step goes out before the first is waited for, again and again, each with an
/// update of all 32 rows of the block table: the staging slots never run out, and each step's
/// tokens are its own.
fn bursts_at_depth_two(small: &'static Small) {
    let mut x = open(small, 2);
    let on = |k: u32| {
        (0..32)
            .map(|r| 1 + (r + 32 * (k % 3)) % 127)
            .collect::<Vec<u32>>()
    };
    decode(&mut x, &on(0), 0);
    for k in 1..8 {
        assert!(decode(&mut x, &on(k), 0) > 0, "step {k} changes the table");
        assert_eq!(x.path().submissions_in_flight(), 2);
        assert_eq!(
            check_tokens(u64::from(k) - 1, &tokens(&mut x)),
            Ok(()),
            "step {}",
            k - 1
        );
    }
    assert_eq!(check_tokens(7, &tokens(&mut x)), Ok(()));
    x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}

#[test]
fn one_gpu_whole_table_bursts_keep_their_slots() {
    alone("one_gpu_whole_table_bursts_keep_their_slots", || {
        bursts_at_depth_two(&ONE)
    });
}

#[test]
fn two_gpus_whole_table_bursts_keep_their_slots() {
    alone("two_gpus_whole_table_bursts_keep_their_slots", || {
        bursts_at_depth_two(&TWO)
    });
}

/// GPU 1 refuses its half of a step after GPU 0 took its own: the submission says so, and from then
/// on every call is refused before any GPU is asked, since GPU 0's half waits for a peer that never
/// comes. The close aborts and ends.
#[test]
fn a_refusal_on_gpu_1_ends_the_path_and_no_wait_is_asked() {
    alone(
        "a_refusal_on_gpu_1_ends_the_path_and_no_wait_is_asked",
        || {
            let mut x = open(&TWO, 2);
            decode(&mut x, &[1, 2, 3, 4], 0);
            assert_eq!(check_tokens(0, &tokens(&mut x)), Ok(()));
            faults::fail(1, Fault::GraphLaunch, 0);
            let pages: Vec<[u32; 1]> = (1..5).map(|p| [p]).collect();
            let parts: Vec<Part<'_>> = pages
                .iter()
                .map(|p| Part {
                    pages: p,
                    start: 1,
                    tokens: &[7],
                })
                .collect();
            assert_eq!(x.step(&parts), Err(("submit", Some(says(faults::FAILED)))));
            let _the_half = take_calls();
            let p = x.path();
            assert!(p.table_state().is_none(), "no step can be built any more");
            assert_eq!(
                p.wait_oldest(true).map_err(|e| fault_name(&e)),
                Err(("ended", None))
            );
            assert_eq!(
                p.read_outbox(0, Ghost::assume_new())
                    .err()
                    .map(|e| fault_name(&e)),
                Some(("ended", None))
            );
            assert_eq!(
                p.load_weights(&[], Ghost::assume_new())
                    .map_err(|e| fault_name(&e)),
                Err(("ended", None))
            );
            assert!(take_calls().is_empty(), "a path that has ended asks no GPU");
            x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        },
    );
}

/// A failed wait ends the path, on whichever GPU it failed.
#[test]
fn a_failed_wait_ends_the_path() {
    alone("a_failed_wait_ends_the_path", || {
        for gpu in [0, 1] {
            let mut x = open(&TWO, 1);
            decode(&mut x, &[1, 2], 0);
            faults::fail(gpu, Fault::EventWait, 0);
            assert_eq!(
                x.tokens(),
                Err(("observe", Some(says(faults::FAILED)))),
                "GPU {gpu}"
            );
            assert_eq!(
                x.path().wait_oldest(false).map_err(|e| fault_name(&e)),
                Err(("ended", None))
            );
            x.close()
                .unwrap_or_else(|f| panic!("GPU {gpu}, the close: {f:?}"));
        }
    });
}

/// A home that is too small is found once the devices are up: startup says so, and its teardown
/// ends both GPUs' communicators. The same sizes with that home as it was open.
#[test]
fn a_startup_that_fails_with_its_devices_up_is_torn_down() {
    alone(
        "a_startup_that_fails_with_its_devices_up_is_torn_down",
        || {
            let mut small_home = sizes(&TWO, 1).expect("the sizes");
            let largest = small_home
                .homes
                .iter_mut()
                .max_by_key(|h| h.size)
                .expect("a home");
            largest.size = 256;
            let why = Driven::opened_with(&TWO, small_home)
                .err()
                .expect("the home is too small");
            assert!(
                why.contains("Homes(") && why.ends_with("its teardown: Ok(())"),
                "{why}"
            );
            let good = Driven::opened_with(&TWO, sizes(&TWO, 1).expect("the sizes"))
                .unwrap_or_else(|e| panic!("{e}"));
            good.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        },
    );
}

/// A capture that fails half way: GPU 1 fails at its first graph or at its second, after GPU 0 made
/// its own. The vendor refuses to start the capture, to say the graph's edges, or to make the
/// graph. The edges are asked for three times, before RCCL's needless ones are taken out, after
/// that, and once the graph is made, each time their number and then the edges, so the seventh
/// query is the second graph's. Startup says so and launched nothing, and its teardown ends every
/// graph of both GPUs once, as many on GPU 1 as were made there. The communicators end too, except
/// where the capture failed before its graph was made: nobody can say whether half a graph holds
/// the communicator, so the GPU refuses to end that one (`REFUSED_COMM`). A startup without a fault
/// has graphs, and its close ends them.
#[test]
fn a_capture_that_fails_half_way_leaves_no_graph() {
    alone("a_capture_that_fails_half_way_leaves_no_graph", || {
        let before = live_graphs();
        let refused = FaultAt {
            device: 1,
            fault: fault(FaultKind::Device, REFUSED_COMM),
        };
        let refused = format!("Err({refused:?})");
        // The call that fails, how the teardown then ends, and for each number of good ones before
        // it the graphs that GPU 1 made.
        let (well, ill) = ("Ok(())", refused.as_str());
        let cases = [
            (Fault::Capture, &[(0, well, 0), (1, well, 1)][..]),
            (
                Fault::GraphEdges,
                &[
                    (0, ill, 0),
                    (2, ill, 0),
                    (4, well, 1),
                    (5, well, 1),
                    (6, ill, 1),
                    (10, well, 2),
                ],
            ),
            (Fault::GraphMake, &[(0, ill, 0), (1, ill, 1)]),
        ];
        for (call, faults) in cases {
            for (after, teardown, made) in faults {
                on_other_gpus(|| {
                    let _the_last = take_calls();
                    faults::fail(1, call, *after);
                    let why = Driven::opened_with(&TWO, sizes(&TWO, 1).expect("the sizes"))
                        .err()
                        .expect("the capture failed");
                    assert!(
                        why.contains("Capture(Graph("),
                        "{call:?} after {after}: {why}"
                    );
                    assert_eq!(
                        live_graphs(),
                        before,
                        "{call:?} after {after}: a graph is left: {why}"
                    );
                    assert!(
                        why.ends_with(&format!("its teardown: {teardown}")),
                        "{call:?} after {after}: {why}"
                    );
                    let calls = take_calls();
                    let ran = calls
                        .iter()
                        .any(|c| matches!(c, Call::GraphLaunch(..) | Call::Launch { .. }));
                    assert!(!ran, "{call:?} after {after}: a launch at startup");
                    let of = |c: &Call| match c {
                        Call::GraphDestroy { device, exec } => Some((*device, *exec)),
                        _ => None,
                    };
                    let ended: Vec<(i32, u64)> = calls.iter().filter_map(of).collect();
                    let graphs: BTreeSet<u64> = ended.iter().map(|x| x.1).collect();
                    assert_eq!(
                        graphs.len(),
                        ended.len(),
                        "{call:?} after {after}: a graph ended twice: {ended:x?}"
                    );
                    let on = |gpu| ended.iter().filter(|x| x.0 == gpu).count();
                    assert_eq!(on(1), *made, "{call:?} after {after}: GPU 1's");
                    assert!(on(0) > 0, "{call:?} after {after}: GPU 0 has graphs too");
                });
            }
        }
        let good = open(&TWO, 1);
        assert!(
            live_graphs().len() > before.len() + 2,
            "both GPUs have graphs"
        );
        good.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        assert_eq!(live_graphs(), before);
    });
}

/// Sizes that no path can have are refused by name before a device is asked: no depth, and a home
/// without a byte.
#[test]
fn sizes_that_fit_no_path_are_refused_first() {
    alone("sizes_that_fit_no_path_are_refused_first", || {
        let _the_last = take_calls();
        let refused = |change: fn(&mut PathSizes)| {
            let mut s = sizes(&ONE, 1).expect("the sizes");
            change(&mut s);
            Driven::opened_with(&ONE, s).err().expect("refused")
        };
        assert_eq!(refused(|s| s.depth = 0), "the path's check: Depth");
        assert_eq!(
            refused(|s| s.homes[0].size = 0),
            "the path's check: EmptyRange { home: 0 }"
        );
        // The store that every cache names is given no table, or a table that does not exist, or
        // has one page fewer than its table's pool.
        assert_eq!(
            refused(|s| s.stores.0[0].table = None),
            "the path's check: TablePool { cache: 0 }"
        );
        assert_eq!(
            refused(|s| s.stores.0[0].table = Some(1)),
            "the path's check: TablePool { cache: 0 }"
        );
        assert_eq!(
            refused(|s| s.stores.0[0].units -= 1),
            "the path's check: TablePool { cache: 0 }"
        );
        // A table of one page more than its update plan's own facts let through is refused by
        // itself, before any store is asked.
        let why = refused(|s| s.tables[0].page_count += 1);
        assert!(why.starts_with("the path's check: Table(States {"), "{why}");
        assert_eq!(take_calls(), [], "no device was asked");
    });
}

/// The load plan with two units more: the copy of its first upload turned around, from the GPU's
/// buffer into a host buffer of its own, after that upload; and the read of that buffer on the host
/// row where every other plan reads its output. The plan's exit states what was read.
fn reads_back(d: &mut DeploymentData, load: usize) {
    let at = |n: u64| usize::try_from(n).expect("a number of this machine");
    let one = |c: &ContractData, row: u64, peer: Option<u64>| matches!(&c.events[..], [e] if matches!(&e.launches[..], [l] if l.device == row && l.peer == peer));
    let of = |u: &UnitData| &d.contracts[at(u.contract.0)];
    let is_up = |u: &UnitData| one(of(u), GPUS[0], Some(HOST));
    let (n, up) = (0..)
        .zip(&d.plans[load].units)
        .find(|(_, u)| is_up(u))
        .expect("the load plan uploads");
    let (mut unit, mut c) = (up.clone(), of(up).clone());
    // The host row that reads: the last of the device table.
    let reader = d.devices.len() as u64 - 1;
    let mut read = d
        .contracts
        .iter()
        .find(|c| one(c, reader, None))
        .expect("a plan's output is read")
        .clone();

    let e = &mut c.events[0];
    let args = &mut e.launches[0].args;
    args.swap(0, 1);
    let Some(ArgData::Ptr { buffer, .. }) = args.get_mut(1) else {
        panic!("a copy names its two buffers first")
    };
    // The host buffer that it fills: as long as the slot that the upload read.
    let slot = *buffer;
    let p = &mut d.plans[load];
    let b = &p.frame.buffers[at(slot.0)];
    let (first, count) = (at(b.first), at(b.count));
    let tiles = p.frame.allocs[at(b.alloc)].tiles[first..first + count].to_vec();
    let back = BufferIx(p.frame.buffers.len() as u64);
    p.frame.buffers.push(BufferData {
        alloc: p.frame.allocs.len() as u64,
        first: 0,
        count: count as u64,
    });
    p.frame.allocs.push(AllocData {
        device: reader,
        tiles,
    });
    *buffer = back;
    e.launches[0].peer = Some(reader);

    let onto = |v: &mut ViewData, write: bool| {
        v.cells
            .iter_mut()
            .filter(|c| c.buffer == slot)
            .for_each(|c| c.buffer = back);
        v.write_units = if write { v.cells.clone() } else { vec![] };
    };
    std::mem::swap(&mut e.reads, &mut e.writes);
    e.reads.iter_mut().for_each(|v| onto(v, false));
    read.events[0].reads = e.writes.clone();
    read.events[0].reads.iter_mut().for_each(|v| onto(v, false));
    e.writes.iter_mut().for_each(|v| onto(v, true));
    for (i, o) in c.inputs.iter_mut().zip(&mut c.outputs) {
        std::mem::swap(&mut i.view, &mut o.view);
        onto(&mut o.view, false);
    }
    p.exit.push(AssertData::Stores {
        view: c.outputs[0].view.clone(),
        target: unit.binding.outputs[0].clone(),
    });
    p.exit_srcs.push(SrcData::Entry(0));

    let copied = UnitIx(p.units.len() as u64);
    (unit.contract, unit.waits) = (ContractIx(d.contracts.len() as u64), vec![UnitIx(n)]);
    let reads = UnitData {
        contract: ContractIx(d.contracts.len() as u64 + 1),
        // It computes nothing, so it binds nothing.
        binding: BindingData {
            inputs: vec![],
            outputs: vec![],
            ..unit.binding.clone()
        },
        stream: StreamIx(p.streams),
        waits: vec![copied],
        int_srcs: vec![EventFactSourcesData { srcs: vec![] }],
    };
    p.streams += 1;
    p.units.extend([unit, reads]);
    d.contracts.extend([c, read]);
}

/// A load plan that brings something back opens no path: a session reads outputs, and a load has
/// none. The plan verifier and startup take this one, whose host reads what comes back; the path
/// refuses it by name, and no device was asked for anything. The plan as it was opens.
#[test]
fn a_load_plan_that_reads_back_is_refused_first() {
    alone("a_load_plan_that_reads_back_is_refused_first", || {
        let small = small_on(1)
            .and_then(|s| s.changed(reads_back))
            .unwrap_or_else(|e| panic!("{e}"));
        let sizes = sizes(&small, 1).expect("the sizes");
        let _before = take_calls();
        let why = Driven::opened_with(&small, sizes).err().expect("refused");
        assert_eq!(why, "the path's check: LoadReads");
        assert!(take_calls().is_empty(), "a device was asked");
        open(&ONE, 1)
            .close()
            .unwrap_or_else(|f| panic!("the close: {f:?}"));
    });
}

/// A call out of its turn ends the path: a second load, and a wait while an outbox is not read.
#[test]
fn a_call_out_of_turn_ends_the_path() {
    alone("a_call_out_of_turn_ends_the_path", || {
        let mut x = open(&ONE, 2);
        assert_eq!(
            x.path()
                .load_weights(&[], Ghost::assume_new())
                .map_err(|e| fault_name(&e)),
            Err(("out of turn", None))
        );
        assert_eq!(
            x.path().wait_oldest(true).map_err(|e| fault_name(&e)),
            Err(("ended", None))
        );
        x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));

        let mut x = open(&ONE, 2);
        decode(&mut x, &[1], 0);
        assert!(matches!(x.path().wait_oldest(true), Ok(Some(_))));
        assert_eq!(
            x.path().wait_oldest(true).map_err(|e| fault_name(&e)),
            Err(("out of turn", None))
        );
        assert_eq!(
            x.path().wait_oldest(true).map_err(|e| fault_name(&e)),
            Err(("ended", None))
        );
        x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
    });
}

/// The control of the check that the good runs pass: it takes the first step's tokens as step 0's
/// and refuses them as step 1's.
#[test]
fn another_steps_tokens_are_refused() {
    alone("another_steps_tokens_are_refused", || {
        let mut x = open(&TWO, 2);
        decode(&mut x, &[1, 2], 0);
        let got = tokens(&mut x);
        assert_eq!(check_tokens(0, &got), Ok(()));
        assert!(check_tokens(1, &got).is_err());
        x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
    });
}

/// What each GPU's stream was asked, the first GPU's first.
#[derive(Debug, Default, PartialEq, Eq)]
struct Asked {
    /// The graphs launched.
    graphs: usize,
    /// The kernels and the collectives that ran after the first graph began: those of the graphs,
    /// or by themselves.
    after: (usize, usize),
    /// The kernels and the collectives before any graph.
    before: usize,
    /// The copies.
    copies: usize,
}

fn by_stream(calls: &[Call]) -> Vec<Asked> {
    let mut at: std::collections::BTreeMap<u64, Asked> = std::collections::BTreeMap::new();
    for c in calls {
        match c {
            Call::GraphLaunch(_, s) => at.entry(*s).or_default().graphs += 1,
            Call::Copy { stream, .. } => at.entry(*stream).or_default().copies += 1,
            Call::Launch { stream, .. }
            | Call::Matmul(Matmul { stream, .. })
            | Call::Coll(Coll { stream, .. }) => {
                let x = at.entry(*stream).or_default();
                match (x.graphs, matches!(c, Call::Coll(_))) {
                    (0, _) => x.before += 1,
                    (_, false) => x.after.0 += 1,
                    (_, true) => x.after.1 += 1,
                }
            }
            _ => {}
        }
    }
    at.into_values().collect()
}

/// **A step goes out as one replay a GPU, and the replay holds every launch that the plan's list
/// has there**: none goes out by itself, before the graph or after it. The first and the last step
/// have an update of the block table before them: one copy a GPU and no launch. The wait for each
/// asks for its end last ([`the_end_is_asked_last`]).
fn one_replay_a_gpu(small: &'static Small) {
    let mut x = open(small, 2);
    for (step, (on, at, updates)) in (0..).zip([
        (&[1, 2, 3, 4, 5, 6, 7, 8][..], 0, 1),
        (&[1, 2, 3, 4, 5, 6, 7, 8][..], 1, 0),
        (&[1, 2][..], 2, 0),
        (&[9][..], 0, 1),
    ]) {
        assert_eq!(decode(&mut x, on, at), updates, "{} rows at {at}", on.len());
        let sent = take_calls();
        let asked = by_stream(&sent);
        let of_plan = |g: &u64| {
            let (kernels, sums, copies) = x.newest_on(*g).expect("a step is on its way");
            assert!(
                kernels > 0 && (sums > 0) == (small.gpus().len() > 1),
                "GPU {g}: {kernels} kernels, {sums} collectives"
            );
            Asked {
                graphs: 1,
                after: (kernels, sums),
                before: 0,
                copies: copies + updates,
            }
        };
        assert_eq!(
            asked,
            small.gpus().iter().map(of_plan).collect::<Vec<_>>(),
            "{} rows at {at}",
            on.len()
        );
        assert_eq!(
            check_tokens(step, &tokens(&mut x)),
            Ok(()),
            "{} rows at {at}",
            on.len()
        );
        let mut wait = take_calls();
        let uploads = the_end_is_asked_last(&sent, &wait).unwrap_or_else(|why| panic!("{why}"));
        assert!(uploads >= small.gpus().len(), "{uploads} uploads asked for");
        // Control: one upload asked for after the end.
        let first = wait
            .iter()
            .position(|c| matches!(c, Call::EventSync(_)))
            .expect("a wait");
        let late = wait.remove(first);
        wait.push(late);
        assert!(
            the_end_is_asked_last(&sent, &wait).is_err(),
            "a wait behind the end is not seen"
        );
    }
    x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
}

#[test]
fn one_gpu_step_is_one_replay() {
    alone("one_gpu_step_is_one_replay", || one_replay_a_gpu(&ONE));
}

#[test]
fn two_gpus_step_is_one_replay_each() {
    alone("two_gpus_step_is_one_replay_each", || {
        one_replay_a_gpu(&TWO)
    });
}
