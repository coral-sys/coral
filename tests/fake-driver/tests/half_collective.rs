//! **A fault between the two halves of a collective** (compiled only with
//! `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL). The engine runner's
//! `submit_record` over two SIMT handles on fake GPUs, joined to one communicator: an entry on GPU
//! 0 whose ticket holds a pinned slot (an upload, or a readback), then an all-reduce, GPU 0's half
//! and GPU 1's. GPU 1's operand lies in no allocation, so its half is refused after GPU 0's was
//! queued.
//!
//! What must hold: the call returns the fault by name within `LIMIT`, though it drops the slot
//! after work that never completes: a dropped slot waits for nothing. And the session's close after
//! it ends: every handle's abort, then each step of `Backend`'s teardown on every handle. On a GPU
//! a wait for GPU 0's stream does not end by itself there (its collective has no partner), so the
//! fake's grace is set far past the limit: with the default grace the fake ends such a wait by an
//! error of its own, which no GPU does.
//!
//! A teardown says that it ended: it gives `Closed` when both halves ran, and the fault of a wait
//! or of a communicator's end that failed on one GPU, with both GPUs given up.
//!
//! Each case runs on a thread of its own that is given `LIMIT`; a thread still waiting then ends
//! with this test's process.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::sync::{mpsc, Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::HipBackend;
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::REFUSED_ABORT_UNFINISHED;
use coral_backend_gpu::table::coll_digest;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_runner::runner::record::{
    Doing, EventWork, LogOwner, Outbox, InvocationToSubmit, InvocationRefused, InvocationTickets,
    TransferSlots, StagingSlot,
};
use coral_runtime_runner::runner::sides::replay::RunGraph;
use coral_runtime_runner::runner::sides::teardown::teardown;
use coral_runtime_runner::runner::sides::Sides;
use coral_fake_driver::{fake_collectives, fake_device_with, says, told, Says};
use coral_runtime_runner::runner::record::runs_at::ReplaySlices;
use coral_runtime_runner::runner::record::work_list::WorkList;
use coral_ffi_fakes::faults::{self, Call, FAILED};
use coral_ffi_fakes::rccl::set_grace;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::joined::SealedCommunicators;
use coral_runtime_plugin::plugin::arena::{Frozen, StartupArena};
use coral_runtime_plugin::plugin::backend::{
    Device, DeviceMemory, DeviceStream, DevRange, FaultAt, PackIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::close::Closed;
use vstd::prelude::{Ghost, Tracked};
use support::opened_pair;

mod support;

/// How long a call may take.
const LIMIT: Duration = Duration::from_secs(10);
/// A grace no test reaches: a wait for a missing half does not end, as on a GPU.
const NEVER: Duration = Duration::from_secs(3600);
/// RCCL's code for a bf16, and the host's row.
const BF16: i32 = 9;
const HOST: u64 = 9;
/// The bytes of the upload and of the readback.
const LEN: u64 = 256;

/// One test at a time: the fake's grace is the process's.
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

/// Two handles joined to one communicator, a buffer of 512 bytes on each, one slot on GPU 0, and
/// the all-reduce over them (buffer `r` is rank `r`'s operand).
struct Rig {
    sides: Sides<HipBackend>,
    slot: Option<<HipBackend as Device>::Slot>,
    bases: [u64; 2],
    halves: Vec<LaunchData>,
    /// Each handle's communicator, and each GPU's graphs: one, which GPU 0 captured of its half.
    comms: SealedCommunicators<HipBackend>,
    graphs: NestedLists<RunGraph<HipBackend>>,
}

/// Rank `r`'s half of the all-reduce of 256 bf16, in place on buffer `r`.
fn half(r: u64, digest: &[u8; 32]) -> LaunchData {
    LaunchData {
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
    }
}

fn rig() -> Rig {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
    let gpus = [0, 1].map(|d| fake_device_with(d, |_| {}).expect("a fake device"));
    let p = opened_pair(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    let arena = StartupArena::new(
        p.session,
        (p.devs, p.comms),
        p.hosts,
        LEN,
        Ghost::assume_new(),
    )
    .expect("a device");
    let (arena, b0) = arena.buffer(0, 512, 0).expect("a buffer");
    let (arena, b1) = arena.buffer(1, 512, 0).expect("a buffer");
    let (arena, slot) = arena.slot(0, HOST, LEN, false).expect("a slot");
    let Frozen {
        mut devs,
        comms,
        hosts,
        sealed,
        ..
    } = arena.freeze(false).expect("names");
    let bases = [b0.base_addr(), b1.base_addr()];
    let halves: Vec<LaunchData> = (0..2).map(|r| half(r, &digest)).collect();
    let half = devs[0]
        .pack(&PackIn {
            launches: &halves,
            frame: &frame(bases),
        })
        .expect("packed");
    let mut sides = Sides::new(devs, hosts, sealed);
    let (graph, _) = sides
        .capture(
            0,
            &[&half],
            coral_fake_driver::one_after_the_other(1).as_ref(),
            Ghost::assume_new(),
        )
        .expect("captured");
    let mut graphs = NestedLists::with_lists(2);
    assert!(graphs.push(0, graph).is_ok(), "GPU 0 has a row");
    Rig {
        sides,
        slot: Some(slot),
        bases,
        halves,
        comms,
        graphs,
    }
}

fn frame(bases: [u64; 2]) -> InvocationFrame {
    InvocationFrame {
        bases: vec![(0, 0, bases[0]), (1, 1, bases[1])],
        params: vec![],
    }
}

/// The entry before the collective on GPU 0, whose ticket holds a pinned slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum First {
    Upload,
    Readback,
}

/// `submit_record` of `first` on GPU 0 and the all-reduce's two halves, with the operands at
/// `bases`. The upload's slot is not filled by a host unit first: the call reads the fill in its
/// specification only.
fn submit(
    r: &mut Rig,
    first: First,
    bases: [u64; 2],
) -> Result<InvocationTickets<HipBackend>, InvocationRefused> {
    let slot = r.slot.take().expect("one record a rig");
    let on_host = <HipBackend as DeviceMemory>::slot_range(&slot);
    let on_gpu = DevRange::new(0, r.bases[0], LEN);
    let mut slots: Vec<TransferSlots<HipBackend>> = (0..2)
        .map(|_| TransferSlots {
            stage: vec![],
            reads: vec![],
            kept: vec![],
        })
        .collect();
    let work = match first {
        First::Upload => {
            slots[0].stage.push(StagingSlot {
                slot,
                last: Tracked::assume_new(),
            });
            Doing::Upload {
                dst: on_gpu,
                fill: 0,
            }
        }
        First::Readback => {
            slots[0].reads.push(Outbox {
                slot,
                last: Tracked::assume_new(),
            });
            Doing::Read {
                src: on_gpu,
                dst: on_host,
            }
        }
    };
    let part = |d| EventWork {
        after: Ghost::assume_new(),
        unit: 1,
        local: 0,
        owner: LogOwner::Device(d),
        work: Doing::Launch(&r.halves),
    };
    let events = [
        EventWork {
            after: Ghost::assume_new(),
            unit: 0,
            local: 0,
            owner: LogOwner::Device(0),
            work,
        },
        part(0),
        part(1),
    ];
    let mut list = WorkList::new(3);
    events
        .into_iter()
        .for_each(|w| list.push(w, Ghost::assume_new()));
    let rec = InvocationToSubmit {
        k: 0,
        events: &list,
        frame: frame(bases),
    };
    let graphs = NestedLists::new();
    let one_by_one = ReplaySlices {
        at: &[],
        graphs: &graphs,
    };
    r.sides.submit_record(
        &rec,
        (&FillKernel, &[]),
        &one_by_one,
        &mut slots,
        Tracked::assume_new(),
    )
}

/// The refusal in words, or what else came.
fn said(r: &Result<InvocationTickets<HipBackend>, InvocationRefused>) -> String {
    match r {
        Ok(_) => "accepted".into(),
        Err(InvocationRefused::Faulted(x)) => format!("Faulted({x:?})"),
        Err(InvocationRefused::NothingQueued(x)) => format!("NothingQueued({x:?})"),
        Err(_) => "another refusal".into(),
    }
}

/// Runs `f` on its own thread: what it gave and how long it took, or `None` when it still runs
/// after `LIMIT`.
fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<(T, Duration)> {
    let (tx, rx) = mpsc::channel();
    let start = Instant::now();
    std::thread::spawn(move || tx.send(f()).is_ok());
    rx.recv_timeout(LIMIT).ok().map(|x| (x, start.elapsed()))
}

/// GPU 1's operand moved where no allocation is, so its half is refused.
fn off_the_map(bases: [u64; 2]) -> [u64; 2] {
    [bases[0], 0x10]
}

/// The session's close after a fault: the engine runner's one teardown, which asks every handle to
/// abort before it waits for any, then does each later step on every handle before the next.
fn close(r: Rig) -> Result<Closed, FaultAt> {
    teardown(r.sides, r.graphs, r.comms)
}

/// What a close said: `Closed`, or the vendor's code of its fault.
fn ended(r: Result<Closed, FaultAt>) -> Result<(), Says> {
    r.map(|_closed| ()).map_err(|x| told(&x.fault))
}

/// Both halves queued, then `call` fails once on GPU `gpu` (`None`: nothing fails) in the close:
/// what the record gave, what the close gave, and which GPUs stay given up, so that they do not
/// open again.
fn closed_with(first: First, fault: Option<(i32, Call)>) -> (String, Result<(), Says>, [bool; 2]) {
    let r = within(move || {
        let mut r = rig();
        let bases = r.bases;
        let call = said(&submit(&mut r, first, bases));
        if let Some((gpu, what)) = fault {
            faults::fail(gpu, what, 0);
        }
        let close = ended(close(r));
        (
            call,
            close,
            [0, 1].map(|d| fake_device_with(d, |_| {}).is_err()),
        )
    });
    assert_eq!(faults::left(), [], "the planted fault was not met");
    r.expect("the record and the close end").0
}

/// `submit_record` with GPU 1's half refused after GPU 0's was queued, given `LIMIT` for that one
/// call.
fn faulted_call(first: First) -> Option<(String, Duration)> {
    within(move || {
        let mut r = rig();
        let bases = off_the_map(r.bases);
        let s = said(&submit(&mut r, first, bases));
        // The call alone is timed: the handles' own teardown still waits for the streams, so it is
        // not run here.
        std::mem::forget(r);
        s
    })
}

#[test]
fn control_a_record_whose_halves_are_both_queued_is_accepted_and_torn_down() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(NEVER);
    for first in [First::Upload, First::Readback] {
        let r = within(move || {
            let mut r = rig();
            let bases = r.bases;
            said(&submit(&mut r, first, bases))
        });
        let (s, t) = r.expect("the call and the teardown end");
        println!("{first:?}, both halves: {s}, call and teardown in {t:?}");
        assert_eq!(s, "accepted");
    }
}

#[test]
fn a_teardown_after_both_halves_gives_closed() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(NEVER);
    for first in [First::Upload, First::Readback] {
        assert_eq!(
            closed_with(first, None),
            ("accepted".into(), Ok(()), [false; 2]),
            "{first:?}"
        );
    }
}

/// No proof would notice a teardown that drops such a fault, so this test asks for it: a handle's
/// view is the same after an end that failed.
#[test]
fn a_wait_or_an_end_that_fails_on_one_gpu_is_the_teardowns_fault() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(NEVER);
    for gpu in [0, 1] {
        for call in [Call::StreamWait, Call::CommEnd] {
            let (said, got, given_up) = closed_with(First::Upload, Some((gpu, call)));
            // An abort runs on a thread of its own. Whichever is heard first: that it failed, or
            // that it has not ended.
            let right = got == Err(says(FAILED))
                || (call == Call::CommEnd && got == Err(says(REFUSED_ABORT_UNFINISHED)));
            assert!(
                said == "accepted" && right && given_up == [true; 2],
                "{call:?} on GPU {gpu}: {said}, {got:?}, {given_up:?}"
            );
        }
    }
}

#[test]
fn a_fault_between_the_two_halves_returns_by_name() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(NEVER);
    let got = [First::Upload, First::Readback].map(|first| {
        let r = faulted_call(first);
        println!(
            "{first:?}, GPU 1's half refused: {r:?} (None: still in the call after {LIMIT:?})"
        );
        r
    });
    for r in &got {
        assert!(
            r.as_ref().is_some_and(|(s, _)| s.starts_with("Faulted")),
            "the fault did not come back: {got:?}"
        );
    }
}

/// Without the aborts, GPU 0's drain would wait for a half that never comes.
#[test]
fn the_teardown_after_such_a_fault_ends() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(NEVER);
    for first in [First::Upload, First::Readback] {
        let r = within(move || {
            let mut r = rig();
            let bases = off_the_map(r.bases);
            (said(&submit(&mut r, first, bases)), ended(close(r)))
        });
        println!("{first:?}: the call and the close: {r:?} (None: still waiting after {LIMIT:?})");
        let ((call, close), _) = r.expect("the call and the close end");
        assert!(
            call.starts_with("Faulted"),
            "the call itself did not give the fault: {call}"
        );
        assert_eq!(close, Ok(()));
    }
}
