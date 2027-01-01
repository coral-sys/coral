//! **A host wait for a step has a limit** (`device::comm::STEP_LIMIT`), which a watch thread holds
//! beside the vendor's own blocking wait (compiled only with `--cfg coral_fake_driver`, on the
//! recording fake vendor and the fake RCCL).
//!
//! - Half a collective on two GPUs: the wait gives the named fault at the limit, every communicator
//!   is asked to abort once, and the one teardown then frees everything.
//! - A failed abort that the watch began is the teardown's own fault: both GPUs are given up and no
//!   memory is freed.
//! - A step within the limit is right, and so are many in a row that take longer than the limit
//!   together.
//! - A wait that comes back as the limit passes gives a good answer or the named fault, and no
//!   communicator aborts twice.
//! - The watch gives no good answer: a vendor's wait that fails is a fault, before the limit and
//!   after it.
//! - One GPU has no communicator: a step a little over the limit is still right, and one that never
//!   ends ends the process with exit code 4, and no loaded library's exit code runs.
//! - A launch that stands still has the same limit: the aborts let it come back and nothing is
//!   right after it, or the process ends so.
//! - A wait makes one vendor call, as without a limit. The watch of a device that was given up
//!   ends.
//!
//! That an abort ends the vendor's wait or launch is the fake's rule here, not shown for a GPU.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::collections::BTreeSet;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use coral_backend_hip::{HipBackend, HipGpu};
use coral_backend_gpu::backend::{REFUSED_ABORTED, REFUSED_ABORT_UNFINISHED};
use coral_fake_driver::{fake_device_beside, says, told, Says};
use coral_driver_ffi::CoreSyms;
use coral_ffi_fakes::faults::FAILED;
use coral_ffi_fakes::rccl::{set_failing_aborts, ABORT_FAILED};
use coral_ffi_fakes::recorder::{calls_so_far, take_calls, Call};
use coral_runtime_plugin::plugin::backend::{DeviceStream, DevRange};
use two_ranks::{
    alone, ends, none, session_on, the_teardown, threads_named, within, Closed, Session, LEN, LIMIT,
};
use vstd::prelude::{Ghost, Tracked};

mod support;
#[path = "support/two_ranks.rs"]
mod two_ranks;

/// A step's limit in these tests, and how long the watch then waits for the aborts.
const SHORT: Duration = Duration::from_millis(300);
const ABORTS: Duration = Duration::from_millis(500);

/// The limit of a step on the GPUs that a test opens, in milliseconds.
static STEP_MS: AtomicU64 = AtomicU64::new(0);

fn set_step_limit(limit: Duration) {
    STEP_MS.store(
        u64::try_from(limit.as_millis()).expect("a short limit"),
        Ordering::SeqCst,
    );
}

fn aborts(dev: &mut HipGpu) {
    dev.set_step_limit(Duration::from_millis(STEP_MS.load(Ordering::SeqCst)));
    dev.set_abort_limit(ABORTS);
}

/// How long the planted vendor wait takes, in microseconds.
static TAKES: AtomicU64 = AtomicU64::new(0);
/// Whether it then fails.
static FAILS: AtomicBool = AtomicBool::new(false);

/// A vendor's event wait that ends after [`TAKES`].
extern "C" fn timed_sync(_: *mut c_void) -> c_int {
    std::thread::sleep(Duration::from_micros(TAKES.load(Ordering::SeqCst)));
    if FAILS.load(Ordering::SeqCst) {
        FAILED
    } else {
        0
    }
}

fn timed(s: &mut CoreSyms) {
    s.event_synchronize = timed_sync;
}

fn set_step_duration(d: Duration) {
    TAKES.store(
        u64::try_from(d.as_micros()).expect("a short time"),
        Ordering::SeqCst,
    );
}

/// The wait for ticket `i` of the session, on GPU `d`: the vendor's code of a refusal.
fn wait(s: &mut Session, d: usize, i: usize) -> Result<(), Says> {
    s.sides
        .observe(d, &s.tickets[i], true)
        .map(|done| assert!(done.is_some()))
        .map_err(|f| told(&f))
}

/// The calls that end or free something.
fn freed(c: &Closed) -> usize {
    c.calls
        .iter()
        .filter(|c| {
            matches!(
                c,
                Call::GraphDestroy { .. } | Call::Free(_) | Call::HostFree(_)
            )
        })
        .count()
}

/// The GPUs whose communicator was asked to abort, in the order of their numbers.
fn asked(calls: &[Call]) -> Vec<i32> {
    let mut gpus = ends(calls);
    gpus.sort_unstable();
    gpus
}

/// GPU `gpu`'s half alone, waited for: what the wait gave and how long it took, and the close,
/// which began once both aborts were asked for.
fn a_hung_step(gpu: usize) -> (Result<(), Says>, Duration, Closed) {
    within("a wait for half a collective", move || {
        let mut s = session_on([1, 1], |_| {}, aborts);
        assert_eq!(s.half(gpu), Ok(()));
        let start = Instant::now();
        let got = wait(&mut s, gpu, 0);
        let took = start.elapsed();
        // The other rank's abort runs on a thread of its own.
        while ends(&calls_so_far()).len() < 2 && start.elapsed() < took + ABORTS {
            std::thread::sleep(Duration::from_millis(1));
        }
        (got, took, s.closed(the_teardown))
    })
}

#[test]
fn a_step_that_hangs_gives_the_named_fault_at_the_limit_and_the_teardown_frees() {
    let _alone = alone();
    set_step_limit(SHORT);
    for gpu in [0, 1] {
        let (got, took, c) = a_hung_step(gpu);
        assert_eq!(got, Err(says(REFUSED_ABORTED)), "GPU {gpu}'s half alone");
        assert!(took >= SHORT && took < SHORT * 3, "it waited {took:?}");
        assert_eq!(
            asked(&c.before),
            [0, 1],
            "both ranks were asked to abort, each once"
        );
        assert_eq!(
            (c.got, &c.given_up[..]),
            (Ok(()), &[false, false][..]),
            "the teardown behind it is a clean one"
        );
        assert_eq!(
            asked(&c.calls),
            Vec::<i32>::new(),
            "no second abort after the watch's"
        );
        assert!(
            freed(&c) > c.memory.len(),
            "the graphs, the memory and the slots are gone"
        );
    }
}

#[test]
fn an_abort_of_the_watch_that_fails_is_the_teardowns_fault_and_no_memory_is_freed() {
    let _alone = alone();
    set_step_limit(SHORT);
    // Rank 1's: rank 0 waits, and the fake ends its wait by its own abort.
    set_failing_aborts(&[1]);
    let (got, _, c) = a_hung_step(0);
    set_failing_aborts(&[]);
    assert_eq!(
        (got, asked(&c.before)),
        (Err(says(REFUSED_ABORTED)), vec![0, 1])
    );
    // GPU 1 has no work, so its drain may end before the abort's thread has said that it failed:
    // then the communicator's end says so.
    assert!(
        c.got == Err(says(ABORT_FAILED)) || c.got == Err(says(REFUSED_ABORT_UNFINISHED)),
        "a failed abort read as a good one: {:?}",
        c.got
    );
    assert_eq!(c.given_up, [true, true]);
    // Its graph may go: a drain that ended Ok before the failure was known says that nothing runs
    // there.
    let memory = c
        .calls
        .iter()
        .filter(|c| matches!(c, Call::Free(_) | Call::HostFree(_)))
        .count();
    assert_eq!(memory, 0, "no memory is freed");
}

#[test]
fn steps_within_the_limit_are_right_and_no_time_adds_up() {
    let _alone = alone();
    set_step_limit(SHORT);
    set_step_duration(SHORT * 2 / 3);
    let (got, took) = within("four slow steps", || {
        let mut s = session_on([1, 1], timed, aborts).work();
        let start = Instant::now();
        let got: Vec<_> = [(0, 0), (1, 1), (0, 2), (1, 3)]
            .map(|(d, i)| wait(&mut s, d, i))
            .into();
        let took = start.elapsed();
        let c = s.closed(the_teardown);
        assert_eq!(asked(&c.before), Vec::<i32>::new(), "no step was late");
        assert_eq!(
            (c.got, asked(&c.calls)),
            (Ok(()), vec![0, 1]),
            "a clean close"
        );
        (got, took)
    });
    assert_eq!(got, [Ok(()); 4]);
    assert!(took > SHORT * 2, "together they took {took:?}");
}

/// The limit in the next test, which waits often.
const BRIEF: Duration = Duration::from_millis(60);

/// A session with its work, or `None` where the machine was so busy that a call of its opening
/// passed the limit: the watch then ended the session, as it should, and there is no wait to judge.
/// Any other failure of the opening is the test's.
fn opened_within_the_limit(edit: fn(&mut CoreSyms)) -> Option<Session> {
    let opened = std::panic::catch_unwind(|| session_on([1, 1], edit, aborts).work());
    let why = match opened {
        Ok(s) => return Some(s),
        Err(why) => why,
    };
    let refused = why
        .downcast_ref::<String>()
        .is_some_and(|w| w.contains(says(REFUSED_ABORTED).1));
    let start = Instant::now();
    while refused && ends(&calls_so_far()).len() < 2 && start.elapsed() < ABORTS {
        std::thread::sleep(Duration::from_millis(1));
    }
    if !refused || asked(&take_calls()) != [0, 1] {
        std::panic::resume_unwind(why);
    }
    None
}

/// The fake's own launch of a graph, behind [`late_launch`].
static LAUNCH: OnceLock<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int> = OnceLock::new();

/// A launch of a graph that takes longer than the limit, as on a machine that is busy with others.
extern "C" fn late_launch(graph: *mut c_void, stream: *mut c_void) -> c_int {
    std::thread::sleep(BRIEF * 3);
    let launch = LAUNCH.get().expect("the fake's own");
    // SAFETY: the arguments are the caller's, given on as they came.
    unsafe { launch(graph, stream) }
}

/// **An opening that passes the limit is no wait to judge**, one that fails otherwise is a failure,
/// and what either did is not seen by the next test.
#[test]
fn a_late_opening_is_told_from_a_failed_one() {
    let _alone = alone();
    set_step_limit(BRIEF);
    let late = |c: &mut CoreSyms| {
        let _set_before = LAUNCH.set(c.graph_launch);
        c.graph_launch = late_launch;
    };
    let opened = within("a late opening", move || {
        opened_within_the_limit(late).is_some()
    });
    assert!(!opened, "it passed the limit");
    assert_eq!(calls_so_far().len(), 0, "its calls are taken");
    extern "C" fn no_capture(_: *mut c_void, _: *mut *mut c_void) -> c_int {
        FAILED
    }
    set_step_limit(LIMIT); // no launch is late here, so only the capture fails
    let failed = std::panic::catch_unwind(|| {
        within("an opening that fails", || {
            opened_within_the_limit(|c| c.stream_end_capture = no_capture).is_some()
        })
    });
    assert!(failed.is_err(), "a failed capture is no late one");
}

/// Waits that end from a little before the limit to well after it, until both answers were met: the
/// watch is up to two of its looks late, and more on a full machine, where a wait also takes longer
/// than it is told: until one is right, each is told to end earlier than the one before.
#[test]
fn a_wait_that_comes_back_as_the_limit_passes_is_right_or_refused() {
    let _alone = alone();
    set_step_limit(BRIEF);
    let (mut right, mut refused, mut late_openings) = (0, 0, 0);
    let mut takes = BRIEF - Duration::from_millis(4);
    for sample in 0..200 {
        set_step_duration(takes);
        let run = within("a wait at the limit", || {
            let mut s = opened_within_the_limit(timed)?;
            let got = wait(&mut s, 0, 0);
            set_step_duration(Duration::ZERO);
            let next = wait(&mut s, 1, 1);
            Some((got, next, s.closed(the_teardown)))
        });
        let Some((got, next, c)) = run else {
            late_openings += 1;
            continue;
        };
        for r in [got, next] {
            assert!(r == Ok(()) || r == Err(says(REFUSED_ABORTED)), "{r:?}");
        }
        assert!(
            got.is_ok() || next.is_err(),
            "after the refused wait no other is right"
        );
        assert_eq!(c.got, Ok(()), "the close");
        let mut both = [asked(&c.before), asked(&c.calls)].concat();
        both.sort_unstable();
        assert_eq!(
            both,
            [0, 1],
            "each communicator aborts once: {:?} before the close",
            asked(&c.before)
        );
        if got.is_ok() {
            right += 1;
        } else {
            refused += 1;
        }
        takes = if right > 0 {
            takes + Duration::from_millis(1)
        } else {
            takes.saturating_sub(Duration::from_millis(1))
        };
        if sample >= 24 && right > 0 && refused > 0 {
            break;
        }
    }
    println!("{right} waits were right, {refused} refused, {late_openings} openings were late");
    assert!(
        right > 0 && refused > 0,
        "both sides of the limit were met: {right} right, {refused} refused"
    );
}

/// One GPU with an upload on its way: the wait for it, whose vendor call takes `for_` (`None`: for
/// ever).
fn one_gpu(for_: Option<Duration>) -> Result<(), Says> {
    set_step_limit(SHORT);
    set_step_duration(for_.unwrap_or(Duration::from_secs(3600)));
    let mut dev = fake_device_beside(0, timed).expect("a fake device");
    aborts(&mut dev);
    let mut g = support::given_alone(dev, (0, 9), &[LEN], &[LEN]).expect("given");
    let (mut b, slot): (HipBackend, _) = (g.devs.remove(0), g.slots.remove(0));
    let to = DevRange::new(0, g.buffers[0].base_addr(), LEN);
    let t = b
        .upload(0, Ghost::assume_new(), slot, &to, &none())
        .map_err(|(f, _)| f)
        .expect("an upload");
    take_calls();
    let got = b
        .host_wait(&t)
        .map(|_: Tracked<_>| ())
        .map_err(|f| told(&f));
    let waits = calls_so_far();
    assert!(
        !waits.iter().any(|c| matches!(c, Call::EventQuery { .. })),
        "the wait asks nothing: {waits:?}"
    );
    got
}

#[test]
fn a_slow_step_on_one_gpu_is_right_until_the_process_ends() {
    let _alone = alone();
    set_step_limit(SHORT);
    assert_eq!(
        within("one GPU", || one_gpu(Some(SHORT + ABORTS / 3))),
        Ok(())
    );
}

#[test]
fn a_vendors_wait_that_fails_is_a_fault_before_the_limit_and_after_it() {
    let _alone = alone();
    FAILS.store(true, Ordering::SeqCst);
    let got =
        [Duration::ZERO, SHORT + ABORTS / 3].map(|d| within("one GPU", move || one_gpu(Some(d))));
    FAILS.store(false, Ordering::SeqCst);
    assert_eq!(got, [Err(says(FAILED)); 2]);
    assert_eq!(
        within("one GPU", || one_gpu(Some(Duration::ZERO))),
        Ok(()),
        "control: the same wait, not failing"
    );
}

/// Set in the process that a test starts for itself.
const CHILD: &str = "CORAL_TEST_STEP_LIMIT";

/// From here on a loaded library's exit code would never return: what the test's own process stands
/// for ends all the same.
fn exit_never_returns() {
    extern "C" {
        fn atexit(at_exit: extern "C" fn()) -> c_int;
    }
    extern "C" fn never() {
        loop {
            std::thread::park();
        }
    }
    // SAFETY: a function of the C signature, which lives as long as the program.
    assert_eq!(unsafe { atexit(never) }, 0);
}

/// Runs test `name` once more in a process of its own, where [`CHILD`] is set, and asks that it
/// ends with exit code 4 once both limits have passed, after one line that says so.
fn ends_the_process(name: &str) {
    let start = Instant::now();
    let mut child = std::process::Command::new(std::env::current_exe().expect("this program"))
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, "1")
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("a process");
    while child.try_wait().expect("its state").is_none() {
        if start.elapsed() > LIMIT {
            child.kill().expect("ended");
            child.wait().expect("ended");
            panic!("the process still waits after {LIMIT:?}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let took = start.elapsed();
    let out = child.wait_with_output().expect("its output");
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(coral_driver_ffi::process_end::NOT_AT_REST),
        "{:?}: {said}",
        out.status
    );
    assert!(took >= SHORT + ABORTS, "it ended after {took:?}");
    assert!(
        said.contains("GPU 0") && said.contains("no answer"),
        "its last line: {said}"
    );
}

/// **One GPU whose step never ends ends the process**: no abort brings that wait back.
#[test]
fn a_step_that_never_ends_on_one_gpu_ends_the_process() {
    if std::env::var_os(CHILD).is_some() {
        exit_never_returns();
        // It does not come back; if it does, this process never ends.
        let _never = one_gpu(None);
        std::process::exit(0);
    }
    ends_the_process("a_step_that_never_ends_on_one_gpu_ends_the_process");
}

/// A vendor's launch of a graph that stands still until both communicators were asked to abort, as
/// behind a full queue.
extern "C" fn held_launch(_: *mut c_void, _: *mut c_void) -> c_int {
    while ends(&calls_so_far()).len() < 2 {
        std::thread::sleep(Duration::from_millis(1));
    }
    0
}

/// One that never comes back.
extern "C" fn stuck_launch(_: *mut c_void, _: *mut c_void) -> c_int {
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// **A launch that stands still has the limit of a wait**: the aborts let it come back, and nothing
/// is sent or right after it.
#[test]
fn a_launch_that_stands_still_ends_by_the_aborts() {
    let _alone = alone();
    set_step_limit(SHORT);
    let (launched, took, next, waited, c) = within("a launch that stands still", || {
        let mut s = session_on([1, 1], |c| c.graph_launch = held_launch, aborts);
        let start = Instant::now();
        let launched = s.half(0);
        let took = start.elapsed();
        (
            launched,
            took,
            s.half(1),
            wait(&mut s, 0, 0),
            s.closed(the_teardown),
        )
    });
    assert_eq!(launched, Ok(()), "the vendor's own answer");
    assert!(took >= SHORT, "it came back after {took:?}");
    assert_eq!(
        (next, waited),
        (Err(says(REFUSED_ABORTED)), Err(says(REFUSED_ABORTED))),
        "nothing more is sent, and its work is not right"
    );
    assert_eq!(
        asked(&c.before),
        [0, 1],
        "each communicator was asked to abort once"
    );
    assert_eq!(c.got, Ok(()), "the close");
}

/// **A launch that never comes back ends the process**, as such a wait does.
#[test]
fn a_launch_that_never_comes_back_ends_the_process() {
    if std::env::var_os(CHILD).is_some() {
        exit_never_returns();
        set_step_limit(SHORT);
        let _never = session_on([1, 1], |c| c.graph_launch = stuck_launch, aborts).half(0);
        std::process::exit(0);
    }
    ends_the_process("a_launch_that_never_comes_back_ends_the_process");
}

/// The watch threads of this process, by their numbers.
fn watches() -> BTreeSet<std::ffi::OsString> {
    threads_named(&["step-watch"])
}

/// **A session has one watch, and a session whose GPUs were given up keeps none**: its thread is
/// there with startup, and gone soon after the close that gave the GPUs up.
#[test]
fn the_watch_of_a_device_that_was_given_up_ends() {
    let _alone = alone();
    set_step_limit(SHORT);
    let (began, c) = within("a close that gives up", || {
        let before = watches();
        let mut s = session_on([1, 1], |_| {}, aborts).work();
        assert_eq!((wait(&mut s, 0, 0), wait(&mut s, 1, 1)), (Ok(()), Ok(())));
        // A thread names itself once it runs. [`within`] has the limit.
        let mut began = BTreeSet::new();
        while began.is_empty() {
            began = watches().difference(&before).cloned().collect();
            std::thread::sleep(Duration::from_millis(1));
        }
        set_failing_aborts(&[0, 1]);
        s.sides.end();
        (began, s.closed(the_teardown))
    });
    assert_eq!(began.len(), 1, "one watch for both GPUs");
    // Whichever is heard first: that an abort failed, or that it has not ended.
    let ended_as = |code| c.got == Err(says(code));
    assert!(
        ended_as(ABORT_FAILED) || ended_as(REFUSED_ABORT_UNFINISHED),
        "a close that fails: {:?}",
        c.got
    );
    assert!(
        c.given_up.iter().all(|g| *g),
        "both GPUs are given up: {:?}",
        c.given_up
    );
    let since = Instant::now();
    while !watches().is_disjoint(&began) && since.elapsed() < LIMIT {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        watches().is_disjoint(&began),
        "a watch is still there after {LIMIT:?}"
    );
}

/// **A wait makes one vendor call**: the watch adds none to it.
#[test]
fn a_wait_is_one_vendor_call() {
    let _alone = alone();
    set_step_limit(SHORT);
    let calls = within("a wait", || {
        let mut s = session_on([1, 1], |_| {}, aborts).work();
        take_calls();
        assert_eq!(wait(&mut s, 0, 0), Ok(()));
        let calls = take_calls();
        assert_eq!(s.closed(the_teardown).got, Ok(()));
        calls
    });
    println!("the vendor's calls of one wait: {calls:?}");
    assert!(
        matches!(calls.as_slice(), [Call::EventSync(_)]),
        "{calls:?}"
    );
}
