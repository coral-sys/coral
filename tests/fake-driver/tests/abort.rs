//! **After an abort began in a group, no handle of it gives evidence or submits** (compiled only
//! with `--cfg coral_fake_driver`, on the recording fake vendor and the fake RCCL). An aborted
//! collective's event completes though the collective did not run, so a wait or a query that
//! trusted the event alone would report work that did not happen.
//!
//! - The flag is read after the event completed: the vendor's own wait (or query) on GPU 1 is where
//!   GPU 0's abort begins, and then says the event is done. A handle that read the flag only before
//!   the wait would give evidence.
//! - On the peer handle, whose own calls all succeeded and which drained Ok before the abort, every
//!   submit is refused with nothing handed over and every wait and query is refused, while evidence
//!   it took before stays good and still ends its ticket.
//! - An abort that begins and then fails: the drain gives a fault, not a hang, and the handles
//!   given up free nothing, also for a slot dropped later. When only one GPU's abort fails, both
//!   handles are given up: the lone half may still touch the other GPU's memory.
//! - A peer that asked for no abort: one handle's abort is its session's, so its drain ends as
//!   `Aborted`, also after a half whose other never comes.
//! - Half a replay: GPU 0 replays its captured half and GPU 1 does not. After the aborts the drains
//!   end, the replay gives no evidence, and the graphs and the communicators end in the teardown's
//!   order.
//! - An abort of another handle's communicator is refused and leaves the group as it was.
//!
//! What the view keeps (`retired` and `settled` unchanged by an `Err`) is proved, not tested.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use coral_backend_gpu::backend::comms::JOINED_COMM;
use coral_backend_hip::{HipBackend, HipComm, HipGpu};
use coral_driver_ffi::gpu::CollOp;
use coral_backend_gpu::backend::{
    SimtComm, SimtPacked, SimtSlot, SimtTicket, REFUSED_ABORTED, REFUSED_COMM,
};
use coral_backend_gpu::device::comm::{CollCall, RankOf};
use coral_backend_gpu::pack::{kernel_args, Slot};
use coral_backend_gpu::table::coll_digest;
use coral_fake_driver::{fake_collectives, fake_device_beside, says, told, Says};
use coral_driver_ffi::{CoreSyms, Handle, RawAddr};
use coral_ffi_fakes::rccl::{set_failing_aborts, set_grace, ABORT_FAILED};
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_device_mi210::pins::TUNED_WORLDS;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{
    DeviceStream, DeviceGraph, DeviceCollective, DevRange, Drained, Fault, FaultKind, PackIn,
    InvocationFrame, Waits,
};
use vstd::prelude::{Ghost, Tracked};
use support::device_table::{all, given, unsealed};
use support::{opened_alone, opened_pair};

mod support;

/// RCCL's code for a bf16, and the host's row.
const BF16: i32 = 9;
const HOST: u64 = 9;
/// How long a case may take; a grace no case reaches, so a wait for a missing half does not end, as
/// on a GPU.
const LIMIT: Duration = Duration::from_secs(8);
const NEVER: Duration = Duration::from_secs(3600);
/// The backend's limit after an abort, in these tests.
const SHORT: Duration = Duration::from_secs(1);

/// One test at a time: the fake's grace, its call list, its planted failure and the hooks below are
/// the process's.
static ALONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    let one = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    set_grace(NEVER);
    set_failing_aborts(&[]);
    one
}

/// The handle whose abort the vendor's wait on the other GPU begins ([`abort_peer`]).
static PEER: Mutex<Option<HipBackend>> = Mutex::new(None);

fn peer() -> MutexGuard<'static, Option<HipBackend>> {
    PEER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A vendor event wait or query during which the peer's abort begins; the event is done.
extern "C" fn abort_peer(_: *mut c_void) -> c_int {
    if let Some(b) = peer().as_mut() {
        b.abort_comm().expect("the peer's abort begins");
    }
    0
}

/// A handle of a session of its own, with its communicator: the vendor's wait on the group's other
/// GPU begins that one's abort ([`abort_stranger`]).
static STRANGER: Mutex<Option<(HipGpu, HipComm)>> = Mutex::new(None);

fn stranger() -> MutexGuard<'static, Option<(HipGpu, HipComm)>> {
    STRANGER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A vendor event wait during which the abort of [`STRANGER`] begins; the event is done.
extern "C" fn abort_stranger(_: *mut c_void) -> c_int {
    if let Some((gpu, comm)) = stranger().as_mut() {
        gpu.abort_comm(comm)
            .expect("the other session's abort begins");
    }
    0
}

/// The vendor frees made, device and host.
static FREES: AtomicUsize = AtomicUsize::new(0);

extern "C" fn count_free(_: *mut c_void) -> c_int {
    FREES.fetch_add(1, Ordering::SeqCst);
    0
}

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

fn none() -> Waits<'static, HipBackend> {
    Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    }
}

/// One rank: its handle, its communicator, its buffer, its packed half of an all-reduce and two
/// slots of 256 bytes.
struct Rank {
    b: HipBackend,
    comm: SimtComm,
    base: u64,
    half: SimtPacked,
    slots: Vec<SimtSlot>,
}

impl Rank {
    /// Submits its half, with a ticket.
    fn reduce(&mut self) -> Result<SimtTicket, Fault> {
        self.b
            .launch(0, Ghost::assume_new(), &self.half, &none(), true)
            .map(|t| t.expect("a ticket"))
    }
}

/// Two handles joined to one group; `edit` changes GPU 1's vendor calls.
fn ranks(edit: fn(&mut CoreSyms)) -> (Rank, Rank) {
    ranks_with([|_| {}, edit])
}

/// Two handles joined to one group, each GPU's vendor calls changed by its edit.
fn ranks_with(edits: [fn(&mut CoreSyms); 2]) -> (Rank, Rank) {
    let c = Arc::new(fake_collectives().expect("the fake RCCL"));
    let digest = coll_digest(
        c.library_set_digest(),
        CollOp::AllReduceSum,
        BF16,
        c.settings(),
    )
    .expect("a digest");
    let id = c.unique_id().expect("an id");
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
    let gpus = [(0, edits[0]), (1, edits[1])].map(|(d, edit)| {
        let mut dev = fake_device_beside(d, edit).expect("a fake device");
        dev.set_abort_limit(SHORT);
        dev
    });
    let p = opened_pair(gpus, (&c, &id), &[(0, BF16)], HOST).expect("opened");
    let slots = [0, 0, 1, 1].map(|d| (d, HOST, 256));
    let g = given(
        p.session,
        (p.devs, p.comms, p.hosts),
        &[(0, 512), (1, 512)],
        &slots,
    )
    .expect("given");
    let [x0, x1] = all(g.buffers).map(|x| x.base_addr());
    let [s0, t0, s1, t1] = all(g.slots);
    let [c0, c1] = all(unsealed(g.comms)).map(|c| all::<_, 1>(c)).map(|[c]| c);
    let mut devs: [HipBackend; 2] = all(g.devs);
    let bases = vec![(0, 0, x0), (1, 1, x1)];
    let frame = InvocationFrame {
        bases,
        params: vec![],
    };
    let packed = [0, 1].map(|r: usize| {
        devs[r]
            .pack(&PackIn {
                launches: &halves,
                frame: &frame,
            })
            .expect("packed")
    });
    let ([b0, b1], [p0, p1]) = (devs, packed);
    (
        Rank {
            b: b0,
            comm: c0,
            base: x0,
            half: p0,
            slots: vec![s0, t0],
        },
        Rank {
            b: b1,
            comm: c1,
            base: x1,
            half: p1,
            slots: vec![s1, t1],
        },
    )
}

/// Runs `f` on a thread of its own, given [`LIMIT`].
fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(f()).is_ok());
    rx.recv_timeout(LIMIT)
        .unwrap_or_else(|_| panic!("{what}: failed or still waiting after {LIMIT:?}"))
}

/// What GPU 1's wait (or query) on its finished half gives, when the vendor call `edit` plants
/// begins GPU 0's abort (`abort`) or nothing (the control).
fn evidence(edit: fn(&mut CoreSyms), query: bool, abort: bool) -> Result<bool, Says> {
    within("a wait on a finished event", move || {
        let (mut r0, mut r1) = ranks(edit);
        r0.reduce().expect("GPU 0's half");
        let t = r1.reduce().expect("GPU 1's half");
        *peer() = abort.then_some(r0.b);
        let got = if query {
            r1.b.host_query(&t).map(|d| d.is_some())
        } else {
            r1.b.host_wait(&t).map(|_| true)
        };
        *peer() = None;
        got.map_err(|f| told(&f))
    })
}

#[test]
fn a_wait_reads_the_groups_flag_after_the_event_completed() {
    let _alone = alone();
    let edit: fn(&mut CoreSyms) = |s| s.event_synchronize = abort_peer;
    assert_eq!(
        evidence(edit, false, false),
        Ok(true),
        "control: no abort, evidence"
    );
    assert_eq!(evidence(edit, false, true), Err(says(REFUSED_ABORTED)));
}

#[test]
fn a_query_reads_the_groups_flag_after_the_event_completed() {
    let _alone = alone();
    let edit: fn(&mut CoreSyms) = |s| s.event_query = abort_peer;
    assert_eq!(
        evidence(edit, true, false),
        Ok(true),
        "control: no abort, evidence"
    );
    assert_eq!(evidence(edit, true, true), Err(says(REFUSED_ABORTED)));
}

/// Whether a drain found nothing running after an abort.
fn aborted(r: &Result<Drained, Fault>) -> bool {
    matches!(r, Ok(Drained::Aborted))
}

/// `f` is the refusal after an abort, with nothing handed over.
fn nothing_queued(f: &Fault) {
    assert!(
        matches!(f.kind, FaultKind::NotEnqueued) && told(f) == says(REFUSED_ABORTED),
        "{f:?}"
    );
}

#[test]
fn the_peer_of_an_aborted_handle_submits_nothing_and_gives_no_evidence() {
    let _alone = alone();
    within("the peer after an abort", || {
        let (mut r0, mut r1) = ranks(|_| {});
        r0.reduce().expect("GPU 0's half");
        let seen = r1.reduce().expect("GPU 1's half");
        let _done = r1.b.host_wait(&seen).expect("evidence before the abort");
        let unseen = {
            r0.reduce().expect("GPU 0's second half");
            r1.reduce().expect("GPU 1's second half")
        };
        let [up, down] = all(std::mem::take(&mut r1.slots));
        let on_gpu = DevRange::new(1, r1.base, 256);

        // The peer drained Ok before the abort: that gives it no `Done` and no submit after it,
        // local copies included.
        assert!(
            matches!(r1.b.drain(), Ok(Drained::Clean)),
            "GPU 1 drains before the abort"
        );

        r0.b.abort_comm().expect("GPU 0's abort begins");
        r0.b.abort_comm()
            .expect("a second abort begins nothing and says so");
        take_calls();
        nothing_queued(&r1.reduce().err().expect("a collective"));
        let (f, slot) =
            r1.b.upload(0, Ghost::assume_new(), up, &on_gpu, &none())
                .err()
                .expect("an upload");
        nothing_queued(&f);
        assert!(slot.is_some(), "the refused upload hands its slot back");
        let (f, slot) =
            r1.b.read_into(0, Ghost::assume_new(), &on_gpu, down, &none())
                .err()
                .expect("a readback");
        nothing_queued(&f);
        assert!(slot.is_some(), "the refused readback hands its slot back");
        assert_eq!(
            r1.b.host_query(&unseen).err().map(|f| told(&f)),
            Some(says(REFUSED_ABORTED)),
            "a finished event's query"
        );
        assert_eq!(
            r1.b.host_wait(&unseen).err().map(|f| told(&f)),
            Some(says(REFUSED_ABORTED)),
            "a finished event's wait"
        );
        assert!(
            r1.b.capture(
                &[&r1.half],
                coral_fake_driver::one_after_the_other(1).as_ref()
            )
            .is_err(),
            "a capture"
        );
        let queued = |c: &Call| {
            matches!(
                c,
                Call::Coll(_) | Call::Copy { .. } | Call::Launch { .. } | Call::EventRecord(..)
            )
        };
        assert!(
            !take_calls().iter().any(queued),
            "nothing reached the vendor"
        );

        assert!(
            r1.b.recycle_event(seen, Tracked::assume_new()).is_none(),
            "the earlier evidence still ends its ticket"
        );
        r1.b.abort_comm().expect("GPU 1's abort begins");
        assert!(
            aborted(&r0.b.drain()) && aborted(&r1.b.drain()),
            "both drains end, and say why"
        );
    });
}

/// **A list of copies that waits as an abort begins never goes**: no ticket of it is answered with
/// an end, the drain ends, and the driver got nothing of it, before the drain or in it. The
/// control: without the abort it goes at the first question.
#[test]
fn copies_that_wait_as_an_abort_begins_never_go() {
    let _alone = alone();
    let copied = || {
        take_calls()
            .iter()
            .filter(|c| matches!(c, Call::Copy { .. } | Call::CopyBatch(..)))
            .count()
    };
    for abort in [false, true] {
        within("copies that wait", move || {
            let (mut r0, mut r1) = ranks(|_| {});
            let on_gpu = DevRange::new(1, r1.base, 256);
            take_calls();
            let list = std::mem::take(&mut r1.slots).into_iter().map(|slot| {
                r1.b.upload(0, Ghost::assume_new(), slot, &on_gpu, &none())
                    .ok()
                    .expect("an upload waits")
            });
            let list: Vec<SimtTicket> = list.collect();
            assert_eq!(copied(), 0, "nothing goes before somebody asks");
            if !abort {
                assert!(
                    r1.b.host_wait(&list[0]).is_ok() && copied() > 0,
                    "control: a wait sends them"
                );
                return;
            }
            r0.b.abort_comm().expect("GPU 0's abort begins");
            for t in &list {
                assert_eq!(
                    r1.b.host_query(t).err().map(|f| told(&f)),
                    Some(says(REFUSED_ABORTED)),
                    "a question"
                );
                assert_eq!(
                    r1.b.host_wait(t).err().map(|f| told(&f)),
                    Some(says(REFUSED_ABORTED)),
                    "a wait"
                );
            }
            assert!(
                aborted(&r1.b.drain()) && aborted(&r0.b.drain()),
                "both drains end"
            );
            assert!(
                list.iter().all(|t| r1.b.host_query(t).is_err()),
                "an end was told behind the drain"
            );
            assert_eq!(copied(), 0, "a copy went after the abort");
        });
    }
}

/// A handle and its two slots.
type GivenUp = (HipBackend, [SimtSlot; 2]);

/// GPU 1's half without GPU 0's, both handles told to abort, and what each drain gives; GPU 1
/// first. Every free on either GPU is counted.
fn half_then_drain() -> [(Result<Drained, Says>, GivenUp); 2] {
    let count: fn(&mut CoreSyms) = |s| (s.free, s.host_free) = (count_free, count_free);
    let (mut r0, mut r1) = ranks_with([count, count]);
    r1.reduce().expect("GPU 1's half");
    // Either may already know that its abort failed.
    let _begun = [r0.b.abort_comm().is_ok(), r1.b.abort_comm().is_ok()];
    FREES.store(0, Ordering::SeqCst);
    [(r1.b, all(r1.slots)), (r0.b, all(r0.slots))]
        .map(|(mut b, slots)| (b.drain().map_err(|f| told(&f)), (b, slots)))
}

/// Gives both handles up, each with a slot dropped before and one after; the frees made.
fn give_up(handles: [GivenUp; 2]) -> usize {
    for (b, [before, after]) in handles {
        drop(before);
        b.abandon();
        drop(after);
    }
    FREES.load(Ordering::SeqCst)
}

#[test]
fn an_abort_that_fails_ends_the_drain_with_a_fault_and_the_handles_given_up_free_nothing() {
    let _alone = alone();
    let freed = within("a clean teardown after an abort", || {
        let [(one, (b1, s1)), (zero, (b0, s0))] = half_then_drain();
        assert_eq!(
            (one, zero),
            (Ok(Drained::Aborted), Ok(Drained::Aborted)),
            "control: the aborts work, so both drains end"
        );
        drop((s1, s0));
        drop((b1, b0));
        FREES.load(Ordering::SeqCst)
    });
    assert_eq!(
        freed, 4,
        "control: a clean teardown frees both buffers, and on each GPU the block of its two slots"
    );

    set_failing_aborts(&[0, 1]);
    let freed = within("giving up after two failed aborts", || {
        let [(one, mut b1), (zero, b0)] = half_then_drain();
        assert_eq!(one, Err(says(ABORT_FAILED)), "the lone half's abort failed");
        // Nothing runs on GPU 0, so its drain may end before the thread of its abort has said that
        // it failed.
        assert!(
            zero == Err(says(ABORT_FAILED)) || zero == Ok(Drained::Aborted),
            "GPU 0, which has no work: {zero:?}"
        );
        assert_eq!(
            b1.0.drain().map_err(|f| told(&f)),
            Err(says(ABORT_FAILED)),
            "and stay failed"
        );
        give_up([b1, b0])
    });
    assert_eq!(freed, 0, "nothing freed");

    // Only the lone half's abort fails. The other GPU's drain says that nothing runs there, but the
    // lone half may still touch its buffer, so both handles are given up.
    set_failing_aborts(&[1]);
    let freed = within("giving up after one failed abort", || {
        let [(one, b1), (zero, b0)] = half_then_drain();
        assert_eq!(
            (one, zero),
            (Err(says(ABORT_FAILED)), Ok(Drained::Aborted)),
            "one abort failed, the other GPU drained"
        );
        give_up([b1, b0])
    });
    set_failing_aborts(&[]);
    assert_eq!(freed, 0, "nothing freed on either GPU");
}

/// **One handle's abort is its whole session's**: a peer that asked for none drains at once, also
/// after a half whose other never comes.
#[test]
fn one_handles_abort_begins_every_abort_of_its_session() {
    let _alone = alone();
    within("the peer's drains", || {
        let (mut r0, mut r1) = ranks(|_| {});
        r0.reduce().expect("GPU 0's half");
        r1.reduce().expect("GPU 1's half");
        r0.b.abort_comm().expect("GPU 0's abort begins");
        assert!(
            aborted(&r1.b.drain()),
            "both halves were queued: nothing runs"
        );

        let (mut r0, mut r1) = ranks(|_| {});
        let (graph, _) =
            r1.b.capture(
                &[&r1.half],
                coral_fake_driver::one_after_the_other(1).as_ref(),
            )
            .expect("captured");
        r1.reduce().expect("GPU 1's half, alone");
        r0.b.abort_comm()
            .expect("GPU 0's abort begins, and GPU 1's with it");
        assert!(aborted(&r1.b.drain()), "GPU 1's abort ends its lone half");
        r1.b.destroy_graph(graph).expect("nothing runs behind it");
        r1.b.abort_comm().expect("a second call begins nothing");
    });
}

#[test]
fn half_a_replay_is_aborted_drained_and_torn_down() {
    let _alone = alone();
    within("the teardown after half a replay", || {
        let (r0, r1) = ranks(|_| {});
        let mut ranks = [r0, r1];
        let graphs = ranks.each_mut().map(|r| {
            r.b.capture(
                &[&r.half],
                coral_fake_driver::one_after_the_other(1).as_ref(),
            )
            .expect("captured")
            .0
        });
        let lone = ranks[0]
            .b
            .replay(0, &graphs[0], Ghost::assume_new(), &none(), true)
            .expect("GPU 0's replay");
        let lone = lone.expect("the ticket asked for");
        assert!(
            matches!(ranks[0].b.host_query(&lone), Ok(None)),
            "control: the replay waits for GPU 1's half"
        );
        for r in &mut ranks {
            r.b.abort_comm().expect("the abort begins");
        }
        for r in &mut ranks {
            assert!(aborted(&r.b.drain()), "the drain ends");
        }
        assert_eq!(
            ranks[0].b.host_wait(&lone).err().map(|f| told(&f)),
            Some(says(REFUSED_ABORTED)),
            "no evidence"
        );
        for (r, g) in ranks.iter_mut().zip(graphs) {
            r.b.destroy_graph(g).expect("destroyed");
        }
        for Rank { mut b, comm, .. } in ranks {
            b.end_comms(vec![comm]).expect("ended");
        }
    });
}

#[test]
fn an_abort_names_only_its_own_communicator() {
    let _alone = alone();
    let open = || fake_device_beside(0, |_| {}).expect("a fake device");
    let (mut a, mut b) = (open(), open());
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let mut comm = a
        .join_comm(
            &c,
            &id,
            RankOf {
                rank: 0,
                nranks: TUNED_WORLDS[0],
            },
        )
        .expect("a joined");
    let buffer = a.alloc(512).expect("a's buffer");
    let sum = CollCall {
        op: CollOp::AllReduceSum,
        send: buffer,
        recv: buffer,
        count: 256,
        dtype: BF16,
    };
    let refused = b
        .abort_comm(&mut comm)
        .expect_err("b aborted a's communicator");
    assert_eq!(refused.code().cast_signed(), REFUSED_COMM);
    assert!(
        a.collective(0, &c, &comm, sum, false).is_ok(),
        "control: the group is as it was"
    );
    a.abort_comm(&mut comm).expect("control: a aborts its own");
    let f = a
        .collective(0, &c, &comm, sum, false)
        .expect_err("a collective after the abort");
    assert_eq!(
        (f.err.code().cast_signed(), f.in_flight),
        (REFUSED_ABORTED, false)
    );
    assert_eq!(a.drain(), Ok(Drained::Aborted), "the lone half ended");
    assert!(a.end_comm(comm).is_ok(), "the aborted communicator ends");

    // A handle that joined no group has nothing to abort.
    let mut alone = opened_alone(b, 0, HOST).expect("opened");
    alone.abort_comm().expect("no communicator");
    alone.drain().expect("and its drain ends");
}

/// A kernel of one 8-byte parameter: HIP says nothing of a kernel's parameters, so the fake's
/// runtime takes them from here.
unsafe extern "C" fn one_word(_: Handle, i: usize, off: *mut usize, size: *mut usize) -> c_int {
    if i > 0 {
        return 1;
    }
    // SAFETY: the runtime passes two writable sizes.
    unsafe { (*off, *size) = (0, 8) };
    0
}

/// **Once an abort began, no call hands work to the driver**: a launch, the launches of one op, a
/// copy and a collective are each refused by that name, with no call of the vendor's. Control:
/// before the abort each goes.
#[test]
fn no_call_hands_work_to_the_driver_once_an_abort_began() {
    let _alone = alone();
    let mut dev =
        fake_device_beside(0, |s| s.func_get_param_info = Some(one_word)).expect("a fake device");
    let c = fake_collectives().expect("the fake RCCL");
    let id = c.unique_id().expect("an id");
    let at = RankOf {
        rank: 0,
        nranks: TUNED_WORLDS[0],
    };
    let mut comm = dev.join_comm(&c, &id, at).expect("joined");
    let code = b"ptx\0";
    let kernel = dev
        .load(code, &coral_tcb::digest::sha256(code), c"k", [1, 1, 1], 0)
        .expect("the fake kernel");
    let args = kernel_args(&[Slot::Null], &[8]).expect("one null word");
    let [x, y] = [0, 1].map(|_| dev.alloc(512).expect("a buffer"));
    let sum = CollCall {
        op: CollOp::AllReduceSum,
        send: x,
        recv: x,
        count: 256,
        dtype: BF16,
    };
    let each = |dev: &mut HipGpu, comm: &HipComm| {
        let grid = [1, 1, 1];
        [
            dev.launch(0, kernel, &args, grid)
                .map(drop)
                .map_err(|f| (f.err, f.in_flight)),
            dev.launch_op(0, &[(kernel, &args, grid)], false)
                .map(drop)
                .map_err(|f| (f.err, f.in_flight)),
            dev.copy(0, &[(RawAddr::Device(y), RawAddr::Device(x), 512)], false)
                .map(drop)
                .map_err(|f| (f.err, f.enqueued > 0)),
            dev.collective(0, &c, comm, sum, false)
                .map(drop)
                .map_err(|f| (f.err, f.in_flight)),
        ]
        .map(|r| r.map_err(|(e, runs)| (e.code().cast_signed(), runs)))
    };
    assert_eq!(
        each(&mut dev, &comm),
        [Ok(()); 4],
        "control: no abort began"
    );
    dev.abort_comm(&mut comm).expect("the abort begins");
    assert_eq!(dev.drain(), Ok(Drained::Aborted));
    take_calls();
    assert_eq!(each(&mut dev, &comm), [Err((REFUSED_ABORTED, false)); 4]);
    assert_eq!(take_calls().len(), 0, "a call of the vendor's");
    assert!(dev.end_comm(comm).is_ok(), "the aborted communicator ends");
}

/// **An abort is its whole group's, also across sessions**: two handles, each in a session of its
/// own, joined one group, and one begins its abort. The other hands no more work to the driver, and
/// takes no finished event for evidence: not when the abort began before the question, nor when it
/// began while the driver was asked. Control: before the abort the same event is evidence.
#[test]
fn a_groups_abort_stops_its_handle_in_another_session() {
    let _alone = alone();
    let c = fake_collectives().expect("the fake RCCL");
    let refused = REFUSED_ABORTED;
    for while_asked in [false, true] {
        let id = c.unique_id().expect("an id");
        let edit: fn(&mut CoreSyms) = |s| s.event_synchronize = abort_stranger;
        let [mut a, mut b] = [(0, (|_| {}) as fn(&mut CoreSyms)), (1, edit)]
            .map(|(d, edit)| fake_device_beside(d, edit).expect("a fake device"));
        let join = |gpu: &mut HipGpu, rank| {
            let at = RankOf {
                rank,
                nranks: TUNED_WORLDS[0],
            };
            gpu.join_comm(&c, &id, at).expect("joined")
        };
        let (mut ours, theirs) = (join(&mut a, 0), join(&mut b, 1));
        let [x, y] = [0, 1].map(|_| RawAddr::Device(b.alloc(256).expect("a buffer")));
        let copied = |gpu: &mut HipGpu| {
            gpu.copy(0, &[(x, y, 256)], true)
                .map_err(|f| (f.err.code().cast_signed(), f.enqueued))
        };
        let done = copied(&mut b).expect("a copy").expect("a ticket");
        assert_eq!(b.wait(&done), Ok(()), "control: no abort began");
        if while_asked {
            *stranger() = Some((a, ours));
            let told = b.wait(&done).map_err(|e| e.code().cast_signed());
            assert_eq!(
                told,
                Err(refused),
                "an abort that began while the driver was asked"
            );
            (a, ours) = stranger().take().expect("the handle put there");
        } else {
            a.abort_comm(&mut ours).expect("the abort begins");
            assert_eq!(copied(&mut b).map(drop), Err((refused, 0)), "a copy");
            let told = b.wait(&done).map_err(|e| e.code().cast_signed());
            assert_eq!(told, Err(refused), "an abort that began before");
        }
        assert!(
            a.end_comm(ours).is_ok() && b.end_comm(theirs).is_ok(),
            "both end"
        );
    }
}
