//! **An abort is its whole session's, by whichever way it begins** (`SessionAbort::abort_all`,
//! `device/watch.rs`; compiled only with `--cfg coral_fake_driver`, on the recording fake vendor
//! and the fake RCCL). An abort lets an event complete whose work did not run. So from its begin on
//! no wait and no query gives a good answer: on the GPU it was asked for, on the other of its
//! group, and on one of the session that joined no group. The ways: `abort_comm`, `end_comm`, a GPU
//! given up by its caller, one given up by a join that does not end, a join that is refused after
//! the library gave its communicator, and the watch, once a step passed its limit.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use coral_backend_hip::{HipCollectives, HipGpu};
use coral_backend_gpu::backend::vendor::one_session;
use coral_backend_gpu::backend::{REFUSED_ABORTED, REFUSED_UNTUNED};
use coral_backend_gpu::device::comm::RankOf;
use coral_backend_gpu::device::Ticket;
use coral_fake_driver::{fake_collectives, fake_device_beside};
use coral_driver_ffi::{CoreSyms, RawAddr};
use coral_ffi_fakes::rccl::{release_joins, set_joins, Join};
use coral_ffi_fakes::recorder::{calls_so_far, take_calls, Call};
use coral_runtime_plugin::plugin::backend::{DeviceCollective, DeviceStream, Waits};
use support::device_table::all;
use support::given_alone;
use vstd::prelude::{Ghost, Tracked};

mod support;

/// The watch's limit in the case that reaches it, and that of the join which does not end.
const SHORT: Duration = Duration::from_millis(200);

/// Whether the event waits of GPUs 0 and 2 stand still until a communicator of its own group was
/// asked to end.
static STANDS: AtomicBool = AtomicBool::new(false);
/// Whether a wait that stands still is inside the driver's call.
static INSIDE: AtomicBool = AtomicBool::new(false);
/// The group of GPUs 0 and 1 in the case that runs. An abort of the case before may still be on its
/// thread.
static GROUP: AtomicU64 = AtomicU64::new(0);

extern "C" fn held(_: *mut c_void) -> c_int {
    let ours = |c: &Call| matches!(c, Call::CommEnd(m) if m.group == GROUP.load(Ordering::SeqCst));
    INSIDE.store(STANDS.load(Ordering::SeqCst), Ordering::SeqCst);
    while STANDS.load(Ordering::SeqCst) && !calls_so_far().iter().any(ours) {
        std::thread::sleep(Duration::from_millis(1));
    }
    0
}

fn hold_waits(s: &mut CoreSyms) {
    s.event_synchronize = held;
}

/// A library for groups of two, whose joins end within [`SHORT`], and an id for one.
fn group() -> (Arc<HipCollectives>, Vec<u8>) {
    let mut c = fake_collectives().expect("the fake RCCL");
    c.set_join_limits(SHORT, SHORT);
    let id = c.unique_id().expect("an id").to_vec();
    (Arc::new(c), id)
}

/// The code of an answer.
fn code<T>(r: Result<T, coral_driver_ffi::VendorError>) -> Result<T, i32> {
    r.map_err(|e| e.code().cast_signed())
}

/// Five GPUs of one session: 0 and 1 in a group, 2, 3 and 4 in none, each with a copy that is done.
/// After `way`, given all of them and the communicators of 0 and 1, no GPU of the session that is
/// left takes its copy for done.
fn no_evidence_after(
    what: &str,
    way: impl FnOnce(&mut Vec<HipGpu>, Vec<coral_backend_hip::HipComm>, &[Ticket]),
) {
    let devs = (0..5)
        .map(|d| {
            fake_device_beside(d, if d == 0 || d == 2 { hold_waits } else { |_| {} })
                .expect("a fake device")
        })
        .map(|mut dev| {
            dev.set_step_limit(SHORT);
            dev
        });
    let (mut devs, watched) = one_session(devs.collect(), 60);
    watched.expect("the session's watch");
    let (c, id) = group();
    let comms: Vec<_> = (0..2)
        .map(|rank| {
            let at = RankOf { rank, nranks: 2 };
            devs[rank as usize]
                .join_comm(&c, id.as_slice().try_into().expect("an id"), at)
                .expect("joined")
        })
        .collect();
    let done: Vec<Ticket> = devs
        .iter_mut()
        .map(|dev| {
            let [to, from] = [0, 1].map(|_| RawAddr::Device(dev.alloc(256).expect("memory")));
            dev.copy(0, &[(to, from, 256)], true)
                .expect("a copy")
                .expect("a ticket")
        })
        .collect();
    for (dev, t) in devs.iter_mut().zip(&done) {
        assert_eq!(
            (code(dev.wait(t)), code(dev.query(t))),
            (Ok(()), Ok(true)),
            "control: {what} not yet"
        );
    }
    let joined = take_calls().iter().rev().find_map(|c| {
        if let Call::CommInit(m) = c {
            Some(m.group)
        } else {
            None
        }
    });
    GROUP.store(joined.expect("GPUs 0 and 1 joined"), Ordering::SeqCst);
    way(&mut devs, comms, &done);
    assert!(devs.len() >= 3, "GPUs 1 and 2 are left to ask");
    for dev in &mut devs {
        let gpu = dev.ordinal();
        let t = &done[usize::try_from(gpu).expect("a GPU")];
        let got = (code(dev.wait(t)), code(dev.query(t)));
        assert_eq!(
            got,
            (Err(REFUSED_ABORTED), Err(REFUSED_ABORTED)),
            "GPU {gpu} after {what}"
        );
    }
}

/// **Asked of a handle that joined no communicator, the abort begins nothing**: another handle of
/// the session still gives evidence. The backend's own handles, two GPUs of one session, each
/// opened with no group.
fn nothing_begins_without_a_communicator() {
    let devs = [0, 1].map(|d| fake_device_beside(d, |_| {}).expect("a fake device"));
    let (devs, watched) = one_session(devs.into(), 60);
    watched.expect("the session's watch");
    let mut given = (0..)
        .zip(devs)
        .map(|(row, dev)| given_alone(dev, (row, 9), &[256], &[256]).expect("given"));
    let (mut asked, other) = (given.next().expect("GPU 0"), given.next().expect("GPU 1"));
    asked.devs[0].abort_comm().expect("nothing to begin");
    let (mut b, x) = (all::<_, 1>(other.devs), all::<_, 1>(other.buffers));
    let [slot] = all(other.slots);
    let none = Waits {
        device: &[],
        host: Tracked::assume_new(),
        sid: Ghost::assume_new(),
    };
    let t = b[0]
        .upload(0, Ghost::assume_new(), slot, &x[0], &none)
        .map_err(|(f, _)| f)
        .expect("an upload");
    assert!(
        matches!(b[0].host_query(&t), Ok(Some(_))) && b[0].host_wait(&t).is_ok(),
        "GPU 1 still gives evidence"
    );
}

/// The recorder and the joins are the process's, so the ways run as one test.
#[test]
fn no_gpu_of_a_session_gives_evidence_once_an_abort_began_by_any_way() {
    nothing_begins_without_a_communicator();
    no_evidence_after("abort_comm", |devs, mut comms, _| {
        devs[0].abort_comm(&mut comms[0]).expect("the aborts begin");
    });
    no_evidence_after("end_comm", |devs, mut comms, _| {
        assert!(devs[0].end_comm(comms.remove(0)).is_ok(), "ended");
    });
    no_evidence_after(
        "an abort while GPU 2, of no group, waits",
        |devs, mut comms, done| {
            let (group, others) = devs.split_at_mut(2);
            INSIDE.store(false, Ordering::SeqCst);
            STANDS.store(true, Ordering::SeqCst);
            std::thread::scope(|s| {
                let waits = s.spawn(|| code(others[0].wait(&done[2])));
                while !INSIDE.load(Ordering::SeqCst) {
                    std::thread::yield_now();
                }
                group[0]
                    .abort_comm(&mut comms[0])
                    .expect("the aborts begin");
                assert_eq!(
                    waits.join().expect("no panic"),
                    Err(REFUSED_ABORTED),
                    "the flag was down before the wait and up behind it"
                );
            });
            STANDS.store(false, Ordering::SeqCst);
        },
    );
    no_evidence_after("a GPU given up", |devs, _, _| devs.remove(0).abandon());
    no_evidence_after("a join that does not end", |devs, _, _| {
        // GPUs 3 and 4 join a group of their own; both calls wait inside the library and are given
        // up.
        let (c, id) = group();
        set_joins(&[Join::Hangs; 2]);
        std::thread::scope(|s| {
            for (rank, dev) in (0..).zip(&mut devs[3..]) {
                let (c, id) = (&c, &id);
                s.spawn(move || {
                    assert!(
                        dev.join_group(c, id, RankOf { rank, nranks: 2 }).is_err(),
                        "it never ends"
                    )
                });
            }
        });
        release_joins();
        set_joins(&[]);
    });
    no_evidence_after(
        "a join refused after the library gave its communicator",
        |devs, _, _| {
            // GPU 3's group: the tuner counts no communicator, so the join ends the one it was
            // given.
            let mut c = fake_collectives().expect("the fake RCCL");
            c.set_tuner_counts(0);
            let id = c.unique_id().expect("an id");
            let got = devs[3].join_comm(&c, &id, RankOf { rank: 0, nranks: 2 });
            assert_eq!(
                got.err().map(|e| e.code().cast_signed()),
                Some(REFUSED_UNTUNED),
                "the join"
            );
        },
    );
    no_evidence_after("the watch", |devs, _, done| {
        STANDS.store(true, Ordering::SeqCst);
        assert_eq!(
            code(devs[0].wait(&done[0])),
            Err(REFUSED_ABORTED),
            "the step that passed its limit"
        );
        STANDS.store(false, Ordering::SeqCst);
    });
}
