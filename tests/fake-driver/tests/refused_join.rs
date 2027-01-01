//! **One rank's join fails and startup still ends** (compiled only with `--cfg coral_fake_driver`,
//! on two recording fake GPUs and the fake RCCL, whose join waits here for every rank of its group
//! with no end, as RCCL's does).
//!
//! For each rank as the one refused: a refusal before the vendor's call (its GPU cannot be made
//! current: no rank makes the call) and one inside it. Startup returns the refused rank's own code
//! and place, never the word of the rank that waited for it. And when no rank is refused but the
//! vendor's call does not end, startup returns at the named limit; control: with that limit out of
//! reach it does not return.
//!
//! The cause wins over a wait in vain: a refusal so late that the limit ends the other rank's wait,
//! and a rank that panics before it said anything to its group.
//!
//! A rank whose call has not returned is given up: its GPU's streams are never ended, also not once
//! the call returns, and the communicator that such a late call gives is not aborted, also when the
//! check of later loads then fails.
//!
//! **A rank refused after the vendor's call gave its communicator** leaves none open: the
//! communicator of the rank that had joined is asked to abort before its GPU is waited for, then
//! ends, and all streams end. So for a refused check of later loads and for a panic. A collective
//! that does not load is refused before any rank joins. A panicking rank's own communicator is lost
//! with its thread.
//!
//! Each case runs on a thread of its own that is given `LIMIT`.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use coral_backend_hip::{HipBackend, HipCollectives, HipGpu, HipGroupJoinRequest, HipOpener};
use coral_backend_gpu::backend::{
    refusal, REFUSED_ABORT_UNFINISHED, REFUSED_GIVEN_UP, REFUSED_JOIN_UNFINISHED, REFUSED_UNTUNED,
    UNFIT,
};
use coral_backend_gpu::device::comm::{CommunicatorEndRefusal, RankOf, JOIN_LIMIT, JOIN_SETTLE};
use coral_fake_driver::{
    fake_collectives, fake_device_beside, says, told as fault_told, Says, FAKE_TARGET,
};
use coral_driver_ffi::{CoreSyms, VendorError};
use coral_ffi_fakes::rccl::{
    aborts, release_joins, set_failing_aborts, set_joins, waiting_joins, Join, ABORT_FAILED,
    JOIN_RELEASED, REFUSED_ALONE,
};
use coral_ffi_fakes::faults;
use coral_ffi_fakes::recorder::{calls_so_far, take_calls, Call};
use coral_ffi_fakes::test_support::{current_device, set_current_device};
use coral_runtime_plugin::plugin::backend::{Drained, Fault};
use coral_runtime_plugin::plugin::joined::JoinedCommunicators;
use coral_runtime_plugin::plugin::open::{
    AtDevice, BackendOpener, RegisteredDevice, DevicesRefused, JoinAnswer, OpenedParts,
    DeviceInitError, DeviceOpenRefused, HeldWhy,
};
use support::device_table::{devices_at, open_table_with_refusal, unsealed};
use support::ready;

mod support;

/// How long a startup may take.
const LIMIT: Duration = Duration::from_secs(10);
/// A limit that a test reaches.
const SHORT: Duration = Duration::from_millis(500);
/// A join's limit, and what a waiting rank has left after a refusal: as served but for a short
/// rest; ended by the limit; and ended by neither.
const USUAL: [Duration; 2] = [JOIN_LIMIT, SHORT];
const CUT: [Duration; 2] = [SHORT, JOIN_SETTLE];
const NEVER: [Duration; 2] = [Duration::from_secs(3600), JOIN_SETTLE];
/// As served.
const SERVED: [Duration; 2] = [JOIN_LIMIT, JOIN_SETTLE];
/// How long a rank's refusal inside the call waits for the other rank to be there.
const PEER: Duration = Duration::from_secs(5);
/// The host's row.
const HOST: u64 = 2;

/// One test at a time: the fake's joins and the counts below are the process's.
static ALONE: Mutex<()> = Mutex::new(());

/// The GPU that cannot be made current, or -1.
static LOST: AtomicI32 = AtomicI32::new(-1);
/// What making it current then returns (`hipErrorNoDevice`).
const NO_DEVICE: c_int = 100;

/// Whether an abort stands: its thread waits as it makes its GPU current, before the library is
/// asked to end anything.
static STANDS: AtomicBool = AtomicBool::new(false);

/// Makes `d` current, but not the lost GPU. An abort's thread waits here ([`STANDS`]).
extern "C" fn set_device(d: c_int) -> c_int {
    while STANDS.load(Ordering::SeqCst) && std::thread::current().name() == Some("comm-abort") {
        std::thread::sleep(Duration::from_millis(1));
    }
    if d == LOST.load(Ordering::SeqCst) {
        return NO_DEVICE;
    }
    set_current_device(d);
    0
}

/// The GPU current on this thread, but no GPU (-1) for the lost one: a bind skips the call for a
/// GPU already current.
extern "C" fn get_device(d: *mut c_int) -> c_int {
    let now = current_device();
    // SAFETY: the runtime gives one writable int.
    unsafe {
        *d = if now == LOST.load(Ordering::SeqCst) {
            -1
        } else {
            now
        }
    };
    0
}

/// The streams ended.
static ENDED: AtomicUsize = AtomicUsize::new(0);

extern "C" fn end_stream(_: *mut c_void) -> c_int {
    ENDED.fetch_add(1, Ordering::SeqCst);
    0
}

/// Whether the vendor's wait for a stream of a GPU that joined stands until its communicator was
/// asked to end.
static HELD: AtomicBool = AtomicBool::new(false);

/// The vendor's wait for a stream. After half a collective it would never end before the abort, so
/// a driver that waits first stands here for ever.
extern "C" fn sync(_: *mut c_void) -> c_int {
    let on = current_device();
    let stands = || {
        let calls = calls_so_far();
        calls.iter().filter_map(joined).any(|(_, gpu)| gpu == on) && !ended(&calls).contains(&on)
    };
    while HELD.load(Ordering::SeqCst) && stands() {
        std::thread::sleep(Duration::from_millis(1));
    }
    0
}

fn alone() -> MutexGuard<'static, ()> {
    let one = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    LOST.store(-1, Ordering::SeqCst);
    HELD.store(false, Ordering::SeqCst);
    STANDS.store(false, Ordering::SeqCst);
    let_go();
    set_failing_aborts(&[]);
    ENDED.store(0, Ordering::SeqCst);
    take_calls();
    one
}

/// Runs `f` on a thread of its own, given [`LIMIT`].
fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(f()).is_ok());
    rx.recv_timeout(LIMIT)
        .unwrap_or_else(|_| panic!("{what}: still waiting after {LIMIT:?}"))
}

/// Lets the vendor's calls that still wait return.
fn let_go() {
    release_joins();
    until("every join returned", || waiting_joins() == 0);
}

/// The rank and the GPU of a join.
fn joined(c: &Call) -> Option<(u32, c_int)> {
    match c {
        Call::CommInit(c) => Some((c.rank, c.device)),
        _ => None,
    }
}

/// The communicators that late calls gave.
static LATE: AtomicUsize = AtomicUsize::new(0);

/// Opens two GPUs, each joining the group as its rank, the joins going as `joins` says; GPU `lost`
/// cannot be made current from the join on.
fn open(
    joins: [Join; 2],
    lost: Option<usize>,
    limits: [Duration; 2],
) -> Result<OpenedParts<HipBackend>, DeviceInitError> {
    let (c, id) = group(limits);
    let gpus = gpus();
    set_joins(&joins);
    LOST.store(lost.map_or(-1, |r| i32::from(r == 1)), Ordering::SeqCst);
    open_ranks(gpus, (&c, &id), |_| Rank {
        loads: vec![],
        panics: None,
    })
}

/// Rank `r` is refused inside the call once the other rank is there too, given `limit`; the other's
/// join goes as `other`. Without that order the refusal can come first, and the other rank then
/// never makes the call.
fn refused(r: usize, limit: Duration, other: Join) -> [Join; 2] {
    let mut joins = [other; 2];
    joins[r] = Join::Refused(limit);
    joins
}

/// A group of two whose joins have the limits `limits`: its library and its id.
fn group([limit, settle]: [Duration; 2]) -> (Arc<HipCollectives>, Vec<u8>) {
    let mut c = fake_collectives().expect("the fake RCCL");
    c.set_join_limits(limit, settle);
    let id = c.unique_id().expect("an id").to_vec();
    (Arc::new(c), id)
}

/// Two GPUs whose vendor calls this test sees.
fn gpus() -> [HipGpu; 2] {
    let edit: fn(&mut CoreSyms) = |s| {
        (s.set_device, s.get_device, s.stream_destroy) = (set_device, get_device, end_stream);
        s.stream_synchronize = sync;
    };
    [0, 1].map(|d| fake_device_beside(d, edit).expect("a fake device"))
}

/// Startup named rank `at` and its code.
fn names(
    r: Result<OpenedParts<HipBackend>, DeviceInitError>,
    at: usize,
    code: i32,
) -> DeviceInitError {
    let x = r.err().expect("refused");
    assert_eq!(x.why, DevicesRefused::Vendor { at, code });
    x
}

/// Startup ended at the limit; which rank's wait ended first is chance.
fn unfinished(r: Result<OpenedParts<HipBackend>, DeviceInitError>) {
    let x = r.err().expect("refused");
    assert!(
        matches!(
            x.why,
            DevicesRefused::Vendor {
                code: REFUSED_JOIN_UNFINISHED,
                ..
            }
        ),
        "{x:?}"
    );
    let (joined, refused, closed) = told(&x);
    assert_eq!(
        (joined, refused.len(), closed),
        (vec![], 2, Ok(())),
        "no GPU is told as closed"
    );
    assert!(
        x.held.len() == 2 && x.held.iter().all(|h| h.why == HeldWhy::Failed(None)),
        "both were given up, so nobody tries to close them: {:?}",
        x.held
    );
}

/// What a refused start tells: the places that had joined, the other places, and the close's own
/// code if it failed.
fn told(x: &DeviceInitError) -> (Vec<usize>, Vec<usize>, Result<(), Says>) {
    let s = x.start.as_ref().expect("the group had begun to start");
    let place = |why: &DevicesRefused| match why {
        DevicesRefused::Vendor { at, .. } | DevicesRefused::Panicked { at } => *at,
        _ => panic!("no device's refusal: {why:?}"),
    };
    let closed = s.closed.as_ref().map(|_closed| ()).map_err(fault_told);
    (
        s.joined.clone(),
        s.refused.iter().map(place).collect(),
        closed,
    )
}

/// Waits for `what` to hold, given [`LIMIT`].
fn until(what: &'static str, holds: impl Fn() -> bool + Send + 'static) {
    within(what, move || {
        while !holds() {
            std::thread::sleep(Duration::from_millis(1));
        }
    });
}

#[test]
fn both_ranks_join() {
    let _alone = alone();
    let start = Instant::now();
    let p = within("control", || open([Join::Waits; 2], None, USUAL)).expect("control: both join");
    println!("a good startup of two: {:?}", start.elapsed());
    assert_eq!((p.devs.len(), waiting_joins()), (2, 0));
    assert!(unsealed(p.comms).iter().all(|all| all.len() == 1));
    // The vendor joins the GPU current on the calling thread, which is a thread of the call's own.
    let mut on: Vec<_> = take_calls().iter().filter_map(joined).collect();
    on.sort_unstable();
    assert_eq!(on, [(0, 0), (1, 1)], "each rank joined on its own GPU");
}

#[test]
fn a_rank_refused_before_the_vendors_call_is_named() {
    let _alone = alone();
    for r in [0, 1] {
        let got = within("refused before the call", move || {
            open([Join::Waits; 2], Some(r), USUAL)
        });
        LOST.store(-1, Ordering::SeqCst);
        assert_eq!(
            told(&names(got, r, NO_DEVICE)),
            (vec![], vec![0, 1], Ok(()))
        );
        assert_eq!(waiting_joins(), 0, "no rank went into the vendor's call");
        assert_eq!(
            ENDED.swap(0, Ordering::SeqCst),
            2,
            "the other GPU closed; the lost one cannot be made current"
        );
    }
}

#[test]
fn a_rank_refused_inside_the_vendors_call_is_named() {
    let _alone = alone();
    for r in [0, 1] {
        let joins = refused(r, PEER, Join::Waits);
        let x = names(
            within("refused inside the call", move || open(joins, None, USUAL)),
            r,
            faults::FAILED,
        );
        assert_eq!(
            told(&x),
            (vec![], vec![0, 1], Ok(())),
            "the GPU given up is not told as closed"
        );
        assert_eq!(
            waiting_joins(),
            1,
            "the other rank is still in the vendor's call"
        );
        assert_eq!(
            ENDED.load(Ordering::SeqCst),
            2,
            "the refused rank's GPU closed, the waiting rank's did not"
        );
        let_go();
        assert_eq!(
            ENDED.load(Ordering::SeqCst),
            2,
            "a GPU given up stays as it is"
        );
        ENDED.store(0, Ordering::SeqCst);
    }
}

/// The other rank's call returns by itself, with a communicator: then no GPU is given up.
#[test]
fn every_gpu_closes_when_the_other_ranks_call_returns() {
    let _alone = alone();
    HELD.store(true, Ordering::SeqCst);
    for r in [0, 1] {
        let joins = refused(r, PEER, Join::AtOnce);
        let x = names(
            within("one rank refused", move || open(joins, None, SERVED)),
            r,
            faults::FAILED,
        );
        assert_eq!(told(&x), (vec![1 - r], vec![r], Ok(())));
        assert_eq!(waiting_joins(), 0, "no rank is in the vendor's call");
        assert_eq!(
            ENDED.swap(0, Ordering::SeqCst),
            4,
            "both streams of both GPUs ended"
        );
        closed(&take_calls(), 1 - r);
    }
}

/// GPU `gpu` alone joined, and its communicator ended once. That it was asked to before the driver
/// waited for a GPU shows in the wait that returned ([`HELD`]).
fn closed(calls: &[Call], gpu: usize) {
    let gpu = i32::from(gpu == 1);
    let joined: Vec<_> = calls.iter().filter_map(joined).map(|(_, on)| on).collect();
    assert_eq!(
        (joined, ended(calls)),
        (vec![gpu], vec![gpu]),
        "the GPUs that joined, and those whose communicator ended"
    );
}

/// The GPUs whose communicator ended, in order.
fn ended(calls: &[Call]) -> Vec<c_int> {
    let end = |c: &Call| match c {
        Call::CommEnd(c) => Some(c.device),
        _ => None,
    };
    calls.iter().filter_map(end).collect()
}

/// A collective that no library has.
const NO_COLLECTIVE: (u8, i32) = (99, 0);

#[test]
fn a_rank_whose_collectives_do_not_load_is_refused_before_any_join() {
    let _alone = alone();
    for bad in [&[0][..], &[1], &[0, 1]] {
        let got = within("a collective that does not load", move || {
            let (c, id) = group(USUAL);
            set_joins(&[Join::Waits; 2]);
            open_ranks(gpus(), (&c, &id), |rank| Rank {
                loads: if bad.contains(&rank) {
                    vec![NO_COLLECTIVE]
                } else {
                    vec![]
                },
                panics: None,
            })
            .err()
            .map(|x| (x.why, x.start.is_none()))
        });
        assert_eq!(
            got,
            Some((
                DevicesRefused::Vendor {
                    at: bad[0],
                    code: UNFIT
                },
                true
            )),
            "{bad:?}: the first refused rank"
        );
        let calls = take_calls();
        assert_eq!(
            (calls.iter().filter_map(joined).count(), ended(&calls)),
            (0, vec![]),
            "{bad:?}: no rank joined"
        );
        assert_eq!(
            ENDED.swap(0, Ordering::SeqCst),
            4,
            "{bad:?}: both streams of both GPUs ended"
        );
    }
}

/// Control of the tests whose join is refused inside the call: when the other rank does not join,
/// the refusal does not pass for one that came after it.
#[test]
fn a_refusal_that_waits_in_vain_for_the_other_rank_has_a_code_of_its_own() {
    let _alone = alone();
    for r in [0, 1] {
        let joins = refused(r, SHORT, Join::Hangs);
        names(
            within("the other rank never joins", move || {
                open(joins, None, USUAL)
            }),
            r,
            REFUSED_ALONE,
        );
        let_go();
    }
}

#[test]
fn a_call_that_does_not_end_is_given_up_at_the_limit() {
    let _alone = alone();
    for r in [0, 1] {
        let mut joins = [Join::Waits; 2];
        joins[r] = Join::Hangs;
        unfinished(within("no rank refused", move || open(joins, None, CUT)));
        assert_eq!(
            waiting_joins(),
            2,
            "both ranks are still in the vendor's call"
        );
        let_go();
        assert_eq!(
            ENDED.load(Ordering::SeqCst),
            0,
            "a GPU given up stays as it is"
        );
    }
}

/// Two calls that end after their ranks gave up; `before` runs in between. Nothing is ended and
/// nothing freed.
fn late_calls(before: impl FnOnce()) {
    let aborted = aborts();
    unfinished(within("two late calls", || {
        open([Join::Late; 2], None, CUT)
    }));
    before();
    take_calls();
    LATE.store(0, Ordering::SeqCst);
    let_go();
    until("both calls gave a communicator", || {
        LATE.fetch_add(
            take_calls().iter().filter_map(joined).count(),
            Ordering::SeqCst,
        );
        LATE.load(Ordering::SeqCst) == 2
    });
    // The calls' threads end right after; a drop of what they got would abort it there.
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(
        (aborts() - aborted, ENDED.load(Ordering::SeqCst)),
        (0, 0),
        "communicators aborted, streams ended"
    );
}

#[test]
fn a_communicator_that_comes_after_its_rank_gave_up_is_leaked() {
    let _alone = alone();
    late_calls(|| ());
}

/// In a process of its own: a failed check of later loads refuses every communicator of its process
/// for good.
#[test]
fn a_late_communicator_is_leaked_also_when_the_check_of_later_loads_fails() {
    in_a_child(
        "a_late_communicator_is_leaked_also_when_the_check_of_later_loads_fails",
        &[0],
        |_| late_calls(break_the_check),
    );
}

/// A variable of RCCL's that was not there at its open: the check of later loads refuses it.
fn break_the_check() {
    std::env::set_var("NCCL_CORAL_TEST", "1");
}

/// Runs `f`, the body of the test `name`, on each of `cases`, each in a process of its own.
fn in_a_child(name: &str, cases: &[usize], f: impl FnOnce(usize)) {
    const CHILD: &str = "CORAL_TEST_JOIN_CHILD";
    if let Ok(case) = std::env::var(CHILD) {
        let _alone = alone();
        return f(case.parse().expect("a case"));
    }
    let this = std::env::current_exe().expect("this binary");
    for case in cases {
        let mut child = std::process::Command::new(&this);
        let out = child
            .args([name, "--exact", "--nocapture"])
            .env(CHILD, case.to_string())
            .output();
        let out = out.expect("the child");
        let said = [out.stdout, out.stderr]
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .concat();
        assert!(
            out.status.success() && said.contains("1 passed"),
            "case {case}: {said}"
        );
    }
}

/// Rank `r`'s call ends after the other rank has joined, and its check of later loads then fails.
/// The check ends its communicator.
#[test]
fn a_rank_refused_by_the_check_after_its_join_closes_the_other() {
    in_a_child(
        "a_rank_refused_by_the_check_after_its_join_closes_the_other",
        &[0, 1],
        |r| {
            let x = within("a refused check", move || {
                let (c, id) = group(USUAL);
                let mut joins = [Join::AtOnce; 2];
                joins[r] = Join::Late;
                set_joins(&joins);
                let theirs = Arc::clone(&c);
                let checks = std::thread::spawn(move || {
                    until(
                        "the other rank passed its check, this one waits",
                        move || waiting_joins() == 1 && theirs.tuner_live().is_ok_and(|n| n == 1),
                    );
                    break_the_check();
                    release_joins();
                });
                let got = open_ranks(gpus(), (&c, &id), |_| Rank {
                    loads: vec![],
                    panics: None,
                })
                .err();
                assert!(checks.join().is_ok());
                got.expect("refused")
            });
            assert!(
                matches!(x.why, DevicesRefused::Vendor { at, .. } if at == r),
                "{x:?}"
            );
            assert_eq!(told(&x), (vec![1 - r], vec![r], Ok(())));
            let mut gone = ended(&take_calls());
            gone.sort_unstable();
            assert_eq!(gone, [0, 1], "each communicator ended once");
            assert_eq!(
                ENDED.load(Ordering::SeqCst),
                4,
                "both streams of both GPUs ended"
            );
        },
    );
}

#[test]
fn a_refusal_shortly_before_the_limit_is_named() {
    let _alone = alone();
    // The limit comes before the time a waiting rank has left after a refusal, so it is what ends
    // the wait.
    assert!(CUT[0] < CUT[1]);
    faults::fail(1, faults::Call::Join, 0);
    let x = names(
        within("a late refusal", || open([Join::Waits; 2], None, CUT)),
        1,
        faults::FAILED,
    );
    assert_eq!(told(&x), (vec![], vec![0, 1], Ok(())));
}

/// When a rank's join panics.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Panics {
    /// Before it reaches the backend's.
    Before,
    /// Once the backend's gave the communicator.
    After,
}

/// How one rank of [`open_ranks`] goes.
struct Rank {
    loads: Vec<(u8, i32)>,
    panics: Option<Panics>,
}

/// A GPU whose join panics as `panics` says.
struct Breaks {
    gpu: HipOpener,
    panics: Option<Panics>,
}

impl BackendOpener for Breaks {
    type B = HipBackend;
    type Join = (<HipOpener as BackendOpener>::Join, Option<Panics>);

    fn target(&self) -> String {
        self.gpu.target()
    }

    fn asks(&self) -> JoinedCommunicators {
        self.gpu.asks()
    }

    fn close(self) -> Result<(), Fault> {
        self.gpu.close()
    }

    fn open(
        self,
        registered: RegisteredDevice<HipBackend>,
    ) -> Result<(HipBackend, Self::Join), DeviceOpenRefused> {
        let (b, j) = self.gpu.open(registered)?;
        Ok((b, (j, self.panics)))
    }

    fn join(b: HipBackend, (j, panics): Self::Join) -> JoinAnswer<HipBackend> {
        assert!(
            panics != Some(Panics::Before),
            "planted: this rank's join panics"
        );
        let joined = HipOpener::join(b, j);
        assert!(
            panics != Some(Panics::After),
            "planted: this rank panics once it joined"
        );
        joined
    }
}

/// Opens two GPUs that join the group of `id`, each as `how` says of its rank.
fn open_ranks(
    gpus: [HipGpu; 2],
    (c, id): (&Arc<HipCollectives>, &[u8]),
    how: impl Fn(usize) -> Rank,
) -> Result<OpenedParts<HipBackend>, DeviceInitError> {
    let opener = |(rank, dev): (u32, HipGpu)| {
        let Rank { loads, panics } = how(rank as usize);
        let ask = HipGroupJoinRequest {
            library: Arc::clone(c),
            id: id.to_vec(),
            at: RankOf { rank, nranks: 2 },
            loads,
        };
        AtDevice {
            device_id: rank.into(),
            home: HOST,
            opener: Breaks {
                gpu: ready(dev, Some(ask)),
                panics,
            },
        }
    };
    let openers = (0..).zip(gpus).map(opener).collect();
    open_table_with_refusal::<HipBackend, _>(&devices_at(FAKE_TARGET, &[0, 1], HOST + 1), openers)
}

/// The refusal of a startup whose rank `r` panics.
fn panicking(r: usize, limits: [Duration; 2], when: Panics) -> DeviceInitError {
    let x = within("a rank that panics", move || {
        let (c, id) = group(limits);
        set_joins(&[Join::Waits; 2]);
        let how = |rank| Rank {
            loads: vec![],
            panics: (rank == r).then_some(when),
        };
        open_ranks(gpus(), (&c, &id), how).err().expect("refused")
    });
    assert_eq!(x.why, DevicesRefused::Panicked { at: r });
    x
}

#[test]
fn a_rank_that_panics_before_it_joins_is_named() {
    let _alone = alone();
    for r in [0, 1] {
        assert_eq!(
            told(&panicking(r, CUT, Panics::Before)),
            (vec![], vec![0, 1], Ok(()))
        );
        assert_eq!(
            waiting_joins(),
            0,
            "the other rank was refused at the gate, before the vendor's call"
        );
        assert_eq!(
            ENDED.swap(0, Ordering::SeqCst),
            4,
            "both streams of both GPUs ended"
        );
    }
}

#[test]
fn a_rank_that_panics_once_it_joined_closes_the_other() {
    let _alone = alone();
    for r in [0, 1] {
        assert_eq!(
            told(&panicking(r, USUAL, Panics::After)),
            (vec![1 - r], vec![r], Ok(()))
        );
        assert_eq!(
            ended(&take_calls()),
            [i32::from(r == 0)],
            "the other rank's communicator ended"
        );
    }
}

/// The refusal still has the first cause, and the close's own fault stands beside it. The GPU whose
/// abort failed is given up.
#[test]
fn a_close_that_fails_is_told_beside_the_first_cause() {
    let _alone = alone();
    for r in [0, 1] {
        set_failing_aborts(&[1 - u32::from(r == 1)]);
        let (joined, refused, closed) = told(&panicking(r, USUAL, Panics::After));
        set_failing_aborts(&[]);
        assert_eq!((joined, refused), (vec![1 - r], vec![r]));
        assert!(
            closed == Err(says(ABORT_FAILED)) || closed == Err(says(REFUSED_ABORT_UNFINISHED)),
            "{closed:?}"
        );
        assert_eq!(
            ENDED.swap(0, Ordering::SeqCst),
            2,
            "the panicking rank's GPU alone ended its streams"
        );
    }
}

/// **A library that does not run the pinned tuner is refused by that name**, at a rank that saw it:
/// the refusal's words say the tuner, both GPUs close, and no communicator is left. Control: with a
/// count for each rank the same startup is good.
#[test]
fn a_communicator_that_the_tuner_does_not_count_is_refused_by_name() {
    let _alone = alone();
    let opens = |counts: u64| {
        within("a startup under a tuner's count", move || {
            let mut c = fake_collectives().expect("the fake RCCL");
            c.set_join_limits(USUAL[0], USUAL[1]);
            c.set_tuner_counts(counts);
            let id = c.unique_id().expect("an id").to_vec();
            set_joins(&[Join::Waits; 2]);
            open_ranks(gpus(), (&Arc::new(c), &id), |_| Rank {
                loads: vec![],
                panics: None,
            })
        })
    };
    let x = opens(0).err().expect("no communicator is counted");
    let DevicesRefused::Vendor { code, .. } = x.why else {
        panic!("{x:?}")
    };
    let (_, words, _) = refusal(code).expect("a refusal of the backend's own");
    assert!(
        code == REFUSED_UNTUNED && words.contains("tuner plugin"),
        "{code}: {words}"
    );
    assert_eq!(
        (told(&x), x.held.len()),
        ((vec![], vec![0, 1], Ok(())), 0),
        "each GPU came to rest"
    );
    assert_eq!(
        ENDED.swap(0, Ordering::SeqCst),
        4,
        "both streams of both GPUs ended"
    );
    assert_eq!(
        opens(2).expect("control: each rank is counted").devs.len(),
        2
    );
}

/// **A GPU whose refused communicator does not end is given up**: it answers nothing more, its
/// streams are never ended, and nothing asks the communicator to end a second time. Control: when
/// the abort works, the GPU of the same refused join comes to rest and closes.
#[test]
fn a_refused_join_whose_abort_fails_gives_its_gpu_up() {
    let _alone = alone();
    let refused = |failing: &'static [u32]| {
        within("a refused join of one GPU", move || {
            let mut c = fake_collectives().expect("the fake RCCL");
            c.set_tuner_counts(0);
            let id = c.unique_id().expect("an id");
            set_joins(&[Join::AtOnce; 2]);
            set_failing_aborts(failing);
            let [mut gpu, other] = gpus();
            drop(other);
            ENDED.store(0, Ordering::SeqCst);
            take_calls();
            let at = RankOf { rank: 0, nranks: 2 };
            let why = gpu.join_comm(&c, &id, at).err().map(own_code);
            assert_eq!(why, Some(REFUSED_UNTUNED));
            let drained = gpu.drain().map_err(own_code);
            drop(gpu);
            let asked = ended(&take_calls());
            set_failing_aborts(&[]);
            (drained, asked, ENDED.swap(0, Ordering::SeqCst))
        })
    };
    assert_eq!(
        refused(&[]),
        (Ok(Drained::Aborted), vec![0], 2),
        "control: the communicator ended"
    );
    assert_eq!(refused(&[0]), (Err(REFUSED_GIVEN_UP), vec![0], 0));
}

/// **An abort that still runs at its limit is no end**: the end is refused in time and hands the
/// communicator back, which ends once its abort did. When it is a refused join that waits for the
/// abort, the GPU is given up instead.
#[test]
fn an_abort_that_stands_at_its_limit_is_no_end() {
    let _alone = alone();
    let start = |tuned: bool| {
        let mut c = fake_collectives().expect("the fake RCCL");
        if !tuned {
            c.set_tuner_counts(0);
        }
        let id = c.unique_id().expect("an id");
        set_joins(&[Join::AtOnce; 2]);
        let [mut gpu, other] = gpus();
        drop(other);
        gpu.set_abort_limit(SHORT);
        STANDS.store(true, Ordering::SeqCst);
        let got = gpu.join_comm(&c, &id, RankOf { rank: 0, nranks: 2 });
        (gpu, got.map_err(own_code))
    };
    within("the end of a communicator whose abort stands", move || {
        let (mut gpu, comm) = start(true);
        let (why, comm) = gpu
            .end_comm(comm.expect("joined"))
            .expect_err("its abort runs");
        assert!(
            matches!(why, CommunicatorEndRefusal::AbortUnfinished),
            "{why:?}"
        );
        STANDS.store(false, Ordering::SeqCst);
        assert!(
            gpu.end_comm(comm).is_ok(),
            "control: it ends once its abort did"
        );
    });
    within("a refused join whose abort stands", move || {
        take_calls();
        let (mut gpu, got) = start(false);
        assert_eq!(got.err(), Some(REFUSED_UNTUNED));
        assert_eq!(gpu.drain().map_err(own_code), Err(REFUSED_GIVEN_UP));
        STANDS.store(false, Ordering::SeqCst);
    });
    // Nobody waits for the abort of a GPU that was given up. Its call would stand among those of
    // the next test.
    until("the abort that stood ended", || {
        ended(&calls_so_far()) == [0]
    });
}

/// The code of a refusal.
fn own_code(e: VendorError) -> i32 {
    e.code().cast_signed()
}

/// Control: the limit is what ends that startup.
#[test]
fn without_the_limit_startup_waits_for_the_call() {
    let _alone = alone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        tx.send(open([Join::Waits, Join::Hangs], None, NEVER))
            .is_ok()
    });
    assert!(
        rx.recv_timeout(3 * SHORT).is_err(),
        "it returned before the vendor's call did"
    );
    let_go();
    names(
        rx.recv_timeout(LIMIT).expect("it returns after the call"),
        0,
        JOIN_RELEASED,
    );
}
