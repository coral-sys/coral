//! **A replay gives a ticket exactly when it is asked for one** (compiled only with
//! `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL). Two fake GPUs each
//! captured an all-reduce.
//!
//! - Asked for none, a replay gives none, and a later ticket on the same stream stands behind it:
//!   that ticket's work is not reported done while the replay before it misses GPU 1's half. (On a
//!   GPU the same wait would hang.)
//! - Asked for none, a replay records no event: a vendor whose event record fails is not even
//!   asked, and the replay is no fault. Control: a replay asked for a ticket records one event a
//!   GPU, after its work, and there the same failure is a fault with the replay in flight.
//! - No event is recorded again before it was seen complete: over replays with and without tickets,
//!   given back or kept, each record of an event used before comes after a query of it that
//!   answered done. Planted: a ticket given back after a query that answered not done, whose event
//!   the next replay records again.
//! - A failed record's event is not used again: the next ticket has another. Control: with no
//!   failure it has the same one.
//! - A drain waits for work that has no ticket: both the wait for the streams and, once an abort
//!   began, the wait that asks two events of its own. Planted for each: a vendor whose wait (or
//!   query) answers at once, where the same drain comes back Ok while GPU 1's half is missing.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::collections::BTreeSet;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::HipBackend;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::{SimtGraph, SimtTicket, REFUSED_ABORT_UNFINISHED};
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::{fake_collectives, fake_device_beside, says, told, Says};
use coral_driver_ffi::CoreSyms;
use coral_ffi_fakes::rccl::hang::{set_aborts, Aborts};
use coral_ffi_fakes::rccl::set_grace;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{
    DeviceStream, DeviceGraph, DeviceCollective, Drained, FaultKind, PackIn, InvocationFrame, Waits,
};
use support::device_table::{all, given};
use support::opened_pair;
use vstd::prelude::{Ghost, Tracked};

mod support;

const BF16: i32 = 9;
const HOST: u64 = 9;
/// The tests share the fake's process.
static ALONE: Mutex<()> = Mutex::new(());

fn constant(n: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: n,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn none<'t>() -> Waits<'t, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// The two handles, each with its graph of one all-reduce on both.
fn ranks() -> [(HipBackend, SimtGraph); 2] {
    ranks_with(|_| {})
}

/// [`ranks`], GPU 0's vendor calls changed by `edit`.
fn ranks_with(edit: fn(&mut CoreSyms)) -> [(HipBackend, SimtGraph); 2] {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let gpus = [(0, edit), (1, (|_| {}) as fn(&mut CoreSyms))].map(|(d, edit)| {
        let mut dev = fake_device_beside(d, edit).expect("a fake device");
        dev.set_abort_limit(Duration::from_millis(300));
        dev
    });
    let p = opened_pair(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &[],
    )
    .expect("given");
    let [x0, x1] = all(g.buffers).map(|x| x.base_addr());
    let mut devs: [HipBackend; 2] = all(g.devs);
    let halves = [0, 1].map(|r| LaunchData {
        kernel: 0,
        rank: r,
        device: r,
        digest: digest.to_vec(),
        grid: vec![constant(1); 3],
        block: vec![constant(1); 3],
        peer: None,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(r),
                offset: constant(0),
            },
            ArgData::Scalar {
                value: constant(256),
                width: 8,
            },
        ],
        comm: Some(JOINED_COMM),
    });
    let frame = InvocationFrame {
        bases: vec![(0, 0, x0), (1, 1, x1)],
        params: vec![],
    };
    let graphs = devs.each_mut().map(|b| {
        let p = b
            .pack(&PackIn {
                launches: &halves,
                frame: &frame,
            })
            .expect("packed");
        b.capture(&[&p], coral_fake_driver::one_after_the_other(1).as_ref())
            .expect("captured")
            .0
    });
    let ([b0, b1], [g0, g1]) = (devs, graphs);
    [(b0, g0), (b1, g1)]
}

/// One replay of the handle's graph.
fn replay((b, g): &mut (HipBackend, SimtGraph), record: bool) -> Option<SimtTicket> {
    b.replay(0, g, Ghost::assume_new(), &none(), record)
        .expect("replayed")
}

#[test]
fn a_later_ticket_waits_for_a_replay_without_one() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(Duration::from_secs(3600));
    let [mut r0, mut r1] = ranks();
    assert!(replay(&mut r0, false).is_none(), "no ticket was asked for");
    let later = replay(&mut r0, true).expect("the ticket asked for");
    assert!(
        matches!(r0.0.host_query(&later), Ok(None)),
        "neither replay has GPU 1's half"
    );
    assert!(replay(&mut r1, false).is_none());
    assert!(
        matches!(r0.0.host_query(&later), Ok(None)),
        "the first replay has its half, the ticket's own has not"
    );
    assert!(replay(&mut r1, false).is_none());
    assert!(
        matches!(r0.0.host_query(&later), Ok(Some(_))),
        "control: both have, and the ticket is done"
    );
}

/// Whether each vendor call was the record of an event, in order.
fn event_records() -> Vec<bool> {
    let work = |c: Call| match c {
        Call::EventRecord(..) => Some(true),
        Call::Coll(_) => Some(false),
        _ => None,
    };
    take_calls().into_iter().filter_map(work).collect()
}

#[test]
fn an_event_is_recorded_exactly_when_a_ticket_is_asked_for() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut ranks = ranks();
    event_records();
    let none = ranks.each_mut().map(|r| replay(r, false));
    assert!(none.iter().all(Option::is_none));
    assert_eq!(event_records(), [false, false], "two halves and no event");
    let some = ranks.each_mut().map(|r| replay(r, true));
    assert!(some.iter().all(Option::is_some));
    assert_eq!(
        event_records(),
        [false, true, false, true],
        "control: an event after each half"
    );
}

/// The vendor's code of the planted failure.
const NO_EVENT: i32 = 700;

extern "C" fn record_fails(_: *mut c_void, _: *mut c_void) -> c_int {
    NO_EVENT
}

#[test]
fn a_failed_event_record_is_a_fault_only_of_a_replay_with_a_ticket() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(Duration::from_secs(5));
    let [mut r0, mut r1] = ranks_with(|s| s.event_record = record_fails);
    assert!(
        replay(&mut r0, false).is_none(),
        "no event is asked of the vendor"
    );
    assert!(replay(&mut r1, false).is_none());
    let f =
        r0.0.replay(0, &r0.1, Ghost::assume_new(), &none(), true)
            .err()
            .expect("control: the ticket asked for");
    assert!(
        matches!(f.kind, FaultKind::MaybeEnqueued) && told(&f) == says(NO_EVENT),
        "{f:?}"
    );
    assert!(
        replay(&mut r1, false).is_none(),
        "the failed call's half was queued: GPU 1's meets it"
    );
}

/// The fake's own event record.
static RECORD: OnceLock<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int> = OnceLock::new();
/// Whether the next event record fails.
static FAIL_NEXT: AtomicBool = AtomicBool::new(false);
/// The events the vendor was asked to record, failed records included.
static ASKED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The fake's event record, which fails once when [`FAIL_NEXT`] says so.
extern "C" fn record_or_fail(e: *mut c_void, s: *mut c_void) -> c_int {
    ASKED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(e as u64);
    if FAIL_NEXT.swap(false, Ordering::SeqCst) {
        return NO_EVENT;
    }
    // SAFETY: the runtime's own arguments, passed on to the call it would have made.
    RECORD
        .get()
        .map_or(NO_EVENT, |record| unsafe { record(e, s) })
}

/// Three replays with a ticket on GPU 0, each met by GPU 1's: the event each asked the vendor to
/// record. The first's ticket is given back once done; the second's record fails when `fails`, else
/// its ticket is given back too.
fn events_of_three(fails: bool) -> [u64; 3] {
    let [mut r0, mut r1] = ranks_with(|s| {
        RECORD.get_or_init(|| s.event_record);
        s.event_record = record_or_fail;
    });
    ASKED.lock().unwrap_or_else(PoisonError::into_inner).clear();
    for fail in [false, fails, false] {
        FAIL_NEXT.store(fail, Ordering::SeqCst);
        let t = r0.0.replay(0, &r0.1, Ghost::assume_new(), &none(), true);
        assert!(replay(&mut r1, false).is_none());
        match t {
            Ok(t) => {
                let t = t.expect("the ticket asked for");
                assert!(
                    !fail && matches!(r0.0.host_query(&t), Ok(Some(_))),
                    "both halves are there"
                );
                r0.0.recycle_event(t, Tracked::assume_new());
            }
            Err(f) => assert!(fail && told(&f) == says(NO_EVENT), "{f:?}"),
        }
    }
    let asked = ASKED.lock().unwrap_or_else(PoisonError::into_inner).clone();
    asked.try_into().expect("one event record a ticket")
}

#[test]
fn a_failed_records_event_is_not_used_again() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let [first, failed, later] = events_of_three(true);
    assert_eq!(
        first, failed,
        "the event given back is the one whose next record fails"
    );
    assert_ne!(failed, later, "the next ticket has another event");
    let [first, second, later] = events_of_three(false);
    assert!(
        first == second && second == later,
        "control: with no failure the one event serves all three"
    );
}

/// The events recorded a second time with no query since the first that answered done.
fn recorded_while_pending(calls: &[Call]) -> usize {
    let mut unseen = BTreeSet::new();
    let mut found = 0;
    for c in calls {
        match c {
            Call::EventRecord(e, _) => found += usize::from(!unseen.insert(*e)),
            Call::EventQuery {
                event: e,
                done: true,
                ..
            } => {
                unseen.remove(e);
            }
            _ => {}
        }
    }
    found
}

#[test]
fn no_event_is_recorded_again_before_it_was_seen_complete() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let mut ranks = ranks();
    take_calls();
    for i in 0..6 {
        let tickets = ranks
            .each_mut()
            .map(|r| (replay(r, true), replay(r, false)).0.expect("a ticket"));
        for ((b, _), t) in ranks.iter_mut().zip(tickets) {
            assert!(
                matches!(b.host_query(&t), Ok(Some(_))),
                "both halves are there"
            );
            // Every other round the ticket is dropped: its event never comes back.
            if i % 2 == 0 {
                b.recycle_event(t, Tracked::assume_new());
            }
        }
    }
    let calls = take_calls();
    let records: Vec<_> = calls
        .iter()
        .filter_map(|c| {
            if let Call::EventRecord(e, _) = c {
                Some(*e)
            } else {
                None
            }
        })
        .collect();
    assert!(
        records.iter().collect::<BTreeSet<_>>().len() < records.len(),
        "control: some event is recorded again"
    );
    assert_eq!(recorded_while_pending(&calls), 0);
}

/// **Planted: a ticket given back though its event was not done.** GPU 0's replay misses its other
/// half, its query says so, and the ticket goes back all the same (only the `Done` that
/// `recycle_event` requires refuses this, in Verus).
#[test]
fn a_ticket_given_back_while_pending_is_found() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(Duration::from_secs(3600));
    let [mut r0, mut r1] = ranks();
    take_calls();
    let t = replay(&mut r0, true).expect("a ticket");
    assert!(
        matches!(r0.0.host_query(&t), Ok(None)),
        "GPU 1's half is missing"
    );
    r0.0.recycle_event(t, Tracked::assume_new());
    let t = replay(&mut r0, true).expect("a ticket");
    let calls = take_calls();
    // The missing halves come before the check: a handle that closes without them waits for the
    // whole grace.
    let others = [replay(&mut r1, false), replay(&mut r1, false)];
    assert!(
        others.iter().all(Option::is_none) && matches!(r0.0.host_query(&t), Ok(Some(_))),
        "both halves are there"
    );
    assert_eq!(
        recorded_while_pending(&calls),
        1,
        "its event is recorded again while pending"
    );
}

extern "C" fn at_once(_: *mut c_void) -> c_int {
    0
}

/// GPU 0 replays its half without a ticket and drains, with GPU 1's half missing; after GPU 1's
/// half it drains again.
fn lone_drain(edit: fn(&mut CoreSyms)) -> [Result<Drained, FaultKind>; 2] {
    let [mut r0, mut r1] = ranks_with(edit);
    event_records();
    assert!(replay(&mut r0, false).is_none());
    assert_eq!(event_records(), [false], "no event stands behind it");
    let lone = r0.0.drain().map_err(|f| f.kind);
    assert!(replay(&mut r1, false).is_none());
    [lone, r0.0.drain().map_err(|f| f.kind)]
}

#[test]
fn a_drain_waits_for_a_replay_without_a_ticket() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(Duration::from_millis(300));
    let [lone, met] = lone_drain(|_| {});
    assert!(
        matches!(lone, Err(FaultKind::Device)),
        "the replay still misses GPU 1's half: {lone:?}"
    );
    assert!(
        matches!(met, Ok(Drained::Clean)),
        "control: it has it: {met:?}"
    );
    let [lone, _] = lone_drain(|s| (s.event_query, s.stream_synchronize) = (at_once, at_once));
    assert!(
        matches!(lone, Ok(Drained::Clean)),
        "planted: waits that wait for nothing show here: {lone:?}"
    );
    // The drain asks the vendor twice, so one false answer alone does not make it `Clean`.
    for edit in [(|s| s.event_query = at_once) as fn(&mut CoreSyms), |s| {
        s.stream_synchronize = at_once
    }] {
        let [lone, _] = lone_drain(edit);
        assert!(
            matches!(lone, Err(FaultKind::Device)),
            "one of the two waits for nothing: {lone:?}"
        );
    }
}

/// GPU 0 replays its half without a ticket, the session's aborts begin, which end it as `how` says,
/// and GPU 0 drains: its code, or how it ended.
fn drain_after_abort(how: Aborts, edit: fn(&mut CoreSyms)) -> Result<Drained, Says> {
    set_aborts(how);
    let [mut r0, mut r1] = ranks_with(edit);
    event_records();
    assert!(replay(&mut r0, false).is_none());
    r1.0.abort_comm().expect("both GPUs' aborts begin");
    let got = r0.0.drain().map_err(|f| told(&f));
    assert_eq!(
        event_records(),
        [false, true, true],
        "the drain's own two events, behind the replay"
    );
    set_aborts(Aborts::AtOnce);
    // The half that nothing ended stands after the GPUs' own close too: from here on a wait for it
    // gives up at once.
    set_grace(Duration::ZERO);
    drop([r0, r1]);
    set_grace(Duration::from_secs(3600));
    got
}

#[test]
fn a_drain_after_an_abort_waits_for_a_replay_without_a_ticket() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(Duration::from_secs(3600));
    let late = Aborts::Nccl(Duration::from_secs(3600));
    assert_eq!(
        drain_after_abort(late, |_| {}),
        Err(says(REFUSED_ABORT_UNFINISHED)),
        "the lone half still runs"
    );
    assert_eq!(
        drain_after_abort(Aborts::AtOnce, |_| {}),
        Ok(Drained::Aborted),
        "control: an abort that ends it"
    );
    // Both waits of the drain, as the vendor's own follows the poll.
    let planted = drain_after_abort(late, |s| {
        (s.event_query, s.stream_synchronize) = (at_once, at_once)
    });
    assert_eq!(
        planted,
        Ok(Drained::Aborted),
        "planted: waits that wait for nothing show here"
    );
}
