//! **The fake NCCL under NCCL's binding, on two fake H100s** (compiled only with
//! `--cfg coral_fake_driver`): the binding's own checks run, a call reaches the fake, and the fake
//! does what two H100s were seen to do with a first call inside a capture. Nothing here says
//! anything of NCCL.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_driver_cuda::nccl::env::{CAPTURED, IB_DISABLE, NO_CONF, NO_PLUGINS, TUNER};
use coral_driver_cuda::LiveCudaFfi;
use coral_fake_driver::fake_nccl;
use coral_driver_ffi::coll_lib::{CollComm, CollLibrary};
use coral_driver_ffi::gpu::{CollCall, CollOp, RankOf};
use coral_driver_ffi::{DeviceBuffer, LoadedLibrary, VendorError};
use coral_ffi_fakes::nccl::{CAPTURE_INVALIDATED, INTERNAL_ERROR};
use coral_ffi_fakes::rccl::{mismatches, set_grace, unpaired_waits, Op};
use coral_ffi_fakes::recorder::{take_calls, Call};
use std::collections::BTreeSet;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

const WORDS: usize = 64;
/// `ncclInt32`.
const INT32: i32 = 2;
const DIGEST: [u8; 32] = [7; 32];

/// The list that NCCL opens with; the tuner's line names no file, as a dry run's does.
fn list() -> Vec<(&'static str, &'static str)> {
    let mut l = vec![
        IB_DISABLE,
        NO_CONF,
        (TUNER, "no tuner plug-in: a fake NCCL"),
    ];
    l.extend(NO_PLUGINS);
    l.extend(CAPTURED);
    l
}

/// NCCL, opened once in this process, under its list.
static NCCL: LazyLock<CollLibrary> = LazyLock::new(|| {
    for (name, value) in list() {
        std::env::set_var(name, value);
    }
    fake_nccl(DIGEST, &list()).expect("the fake NCCL")
});

/// The fake's records are the process's, and so are its GPUs: the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Two GPUs, a buffer on each, and the turn of the test that has them.
struct Two {
    gpus: [LiveCudaFfi; 2],
    at: [DeviceBuffer; 2],
    _turn: MutexGuard<'static, ()>,
}

/// The two ranks' communicators of one group.
type Comms = [CollComm; 2];

fn two() -> Two {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    LazyLock::force(&NCCL);
    let gpus = [0, 1].map(|d| {
        let hold = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
        let syms = coral_ffi_fakes::cuda::recording_syms();
        // SAFETY: the fake's entry points have the CUDA signatures and write only their out-pointers.
        unsafe { LiveCudaFfi::with_syms(hold, syms, coral_ffi_fakes::cuda::instantiate, d) }
            .expect("a fake GPU")
    });
    let at = [0, 1].map(|r: usize| gpus[r].malloc(4 * WORDS * 2).expect("memory"));
    take_calls();
    Two {
        gpus,
        at,
        _turn: turn,
    }
}

impl Two {
    fn join(&self) -> Comms {
        let id = NCCL.unique_id().expect("an id");
        [0u32, 1].map(|r| {
            NCCL.join(
                self.gpus[r as usize].device_bind(),
                &id,
                RankOf { rank: r, nranks: 2 },
            )
            .and_then(|c| c.checked(&NCCL))
            .expect("a join")
        })
    }

    /// `op` by rank `r`, over its own buffer: in place, but for what reads one half and writes the
    /// other.
    fn call(&self, c: &Comms, r: usize, op: CollOp, captured: bool) -> Result<(), VendorError> {
        let a = self.at[r].addr();
        let (send, recv) = match op {
            CollOp::AllReduceSum | CollOp::Broadcast { .. } => (a, a),
            CollOp::AllGather => (a + 4 * (WORDS / 2 * r) as u64, a),
            CollOp::ReduceScatterSum => (a, a + 4 * (WORDS / 2 * r) as u64),
            CollOp::SendRecv { .. } => (a, a + 4 * WORDS as u64),
        };
        let count = if op == CollOp::AllGather {
            WORDS / 2
        } else {
            WORDS
        };
        let a = CollCall {
            op,
            send,
            recv,
            count,
            dtype: INT32,
        };
        NCCL.run_coll(&c[r], captured, &a, &self.gpus[r])
    }

    /// `op` by both ranks outside a capture, and waited for.
    fn plain(&mut self, c: &Comms, op: CollOp) {
        for r in 0..2 {
            self.call(c, r, op, false)
                .unwrap_or_else(|e| panic!("{op:?}, rank {r}: {e:?}"));
        }
        for g in &mut self.gpus {
            g.stream_sync().expect("both halves were issued");
        }
    }

    /// `op` alone in a capture on rank `r`: what the call and the capture's end said.
    fn first_in_capture(&mut self, c: &Comms, r: usize, op: CollOp) -> (Option<u32>, Option<u32>) {
        self.gpus[r].begin_capture().expect("a capture begins");
        let called = self.call(c, r, op, true).err().map(|e| e.code());
        (called, self.gpus[r].end_capture().err().map(|e| e.code()))
    }
}

/// **Every collective refuses another runtime's memory**, as its source and as its destination:
/// that runtime frees it without waiting for this stream. Control: the same calls on the rank's own
/// two buffers are taken.
#[test]
fn a_collective_on_another_runtimes_memory_is_refused() {
    let two = two();
    let c = two.join();
    let second = two.gpus[0].malloc(4 * WORDS * 2).expect("memory");
    let at = |b: &DeviceBuffer| b.addr();
    let (mine, own, theirs) = (at(&two.at[0]), at(&second), at(&two.at[1]));
    let refused = Err(VendorError::INVALID_VALUE);
    let pair = |src, dst| CollOp::SendRecv { src, dst };
    // Of a pair a rank touches one operand alone: rank 0 the source of the one, the destination of
    // the other.
    for (op, reads, writes) in [
        (CollOp::AllReduceSum, true, true),
        (CollOp::AllGather, true, true),
        (CollOp::Broadcast { root: 0 }, true, true),
        (CollOp::ReduceScatterSum, true, true),
        (pair(0, 1), true, false),
        (pair(1, 0), false, true),
    ] {
        let call = |send: u64, recv: u64| {
            let (i32s, on) = (INT32, &two.gpus[0]);
            NCCL.run_coll(
                &c[0],
                false,
                &CollCall {
                    op,
                    send,
                    recv,
                    count: WORDS,
                    dtype: i32s,
                },
                on,
            )
        };
        assert_eq!(call(mine, own), Ok(()), "{op:?}: control");
        let source = if reads { refused } else { Ok(()) };
        assert_eq!(call(theirs, own), source, "{op:?}: the source");
        let destination = if writes { refused } else { Ok(()) };
        assert_eq!(call(mine, theirs), destination, "{op:?}: the destination");
    }
}

/// **An all-gather by address needs live memory for every rank's part**, on each rank: a receive
/// buffer of one part is refused, one of two parts is taken. The size of the group is what decides,
/// never the rank's own number.
#[test]
fn an_all_gather_into_one_part_is_refused() {
    let two = two();
    let c = two.join();
    let part = 4 * WORDS;
    let gather = |r: usize, recv: &DeviceBuffer| {
        let (send, recv) = (two.at[r].addr(), recv.addr());
        let a = CollCall {
            op: CollOp::AllGather,
            send: send,
            recv: recv,
            count: WORDS,
            dtype: INT32,
        };
        NCCL.run_coll(&c[r], false, &a, &two.gpus[r])
    };
    let [short, whole] =
        [part, 2 * part].map(|len| [0, 1].map(|r: usize| two.gpus[r].malloc(len).expect("memory")));
    for r in 0..2 {
        assert_eq!(
            gather(r, &short[r]),
            Err(VendorError::INVALID_VALUE),
            "rank {r}: one part"
        );
    }
    for r in 0..2 {
        assert_eq!(gather(r, &whole[r]), Ok(()), "rank {r}: two parts");
    }
}

const ALL: [CollOp; 4] = [
    CollOp::AllReduceSum,
    CollOp::AllGather,
    CollOp::Broadcast { root: 0 },
    CollOp::ReduceScatterSum,
];
const PAIR: CollOp = CollOp::SendRecv { src: 0, dst: 1 };
const GOOD: (Option<u32>, Option<u32>) = (None, None);

fn void() -> (Option<u32>, Option<u32>) {
    (
        Some(INTERNAL_ERROR.cast_unsigned()),
        Some(CAPTURE_INVALIDATED.cast_unsigned()),
    )
}

/// The collectives that were recorded since the last look, by rank and kind.
fn collectives(calls: &[Call]) -> Vec<(u32, Op)> {
    calls
        .iter()
        .filter_map(|c| {
            if let Call::Coll(x) = c {
                Some((x.comm.rank, x.op))
            } else {
                None
            }
        })
        .collect()
}

/// The communicators of each group call, `(group, rank)` each once: of a run in which one thread
/// made every call.
fn grouped(calls: &[Call]) -> Vec<BTreeSet<(u64, u32)>> {
    let (mut all, mut open) = (vec![], None::<BTreeSet<_>>);
    for c in calls {
        match c {
            Call::Group(true) => assert!(
                open.replace(BTreeSet::new()).is_none(),
                "a group inside a group"
            ),
            Call::Group(false) => all.push(open.take().expect("a group's end without its start")),
            Call::Coll(x) => {
                if let Some(g) = &mut open {
                    g.insert((x.comm.group, x.comm.rank));
                }
            }
            _ => {}
        }
    }
    assert!(open.is_none(), "a group was left open");
    all
}

/// **No group call holds two communicators.** By its source NCCL 2.30.7 raises its own abort flag
/// for every communicator of a group call when one of several fails (`group.cc`, `asyncJobLaunch`);
/// assumption `std/drivers/cuda` rests on the binding never giving it several.
#[test]
fn a_group_call_holds_one_communicator() {
    let mut t = two();
    let (c, other) = (t.join(), t.join());
    take_calls();
    for op in ALL.into_iter().chain([PAIR]) {
        t.plain(&c, op);
        t.plain(&other, op);
    }
    let mut calls = take_calls();
    let groups = grouped(&calls);
    assert_eq!(groups.len(), 4, "one group for each half of the two pairs");
    assert!(groups.iter().all(|g| g.len() == 1), "{groups:?}");

    // Control: with the end of the first group and the start of the second left out, two
    // communicators stand in one.
    let end = calls
        .iter()
        .position(|c| matches!(c, Call::Group(false)))
        .expect("a group's end");
    calls.remove(end);
    let start = calls
        .iter()
        .skip(end)
        .position(|c| matches!(c, Call::Group(true)))
        .expect("the next one's start");
    calls.remove(end + start);
    assert_eq!(
        grouped(&calls).first().map(BTreeSet::len),
        Some(2),
        "control"
    );
}

#[test]
fn a_plain_call_of_each_kind_reaches_the_fake_on_both_ranks() {
    let mut t = two();
    assert_eq!(NCCL.digest(), DIGEST);
    let c = t.join();
    for (op, kind) in ALL.into_iter().zip([
        Op::AllReduce,
        Op::AllGather,
        Op::Broadcast,
        Op::ReduceScatter,
    ]) {
        take_calls();
        t.plain(&c, op);
        let calls = take_calls();
        assert_eq!(collectives(&calls), [(0, kind), (1, kind)]);
        assert_eq!(mismatches(&calls), Vec::<String>::new(), "{op:?}");
    }
    t.plain(&c, PAIR);
}

/// **As on two H100s**: the call returns 3, the capture ends with 901 and there is no graph. The
/// GPU can capture afterwards.
#[test]
fn a_first_call_inside_a_capture_voids_it() {
    let mut t = two();
    for op in ALL.into_iter().chain([PAIR]) {
        let c = t.join();
        take_calls();
        for r in 0..2 {
            assert_eq!(t.first_in_capture(&c, r, op), void(), "{op:?}, rank {r}");
        }
        assert_eq!(
            collectives(&take_calls()),
            [],
            "{op:?}: a void capture ran something"
        );
        t.plain(&c, op);
        for r in 0..2 {
            assert_eq!(
                t.first_in_capture(&c, r, op),
                GOOD,
                "control, {op:?} after a plain one, rank {r}"
            );
        }
    }
}

/// One all-reduce opens the way for the other three, and not for a send; a send opens it for no
/// all-reduce; and another communicator's calls open nothing here.
#[test]
fn what_a_plain_call_opens_is_what_two_h100s_showed() {
    let mut t = two();
    let (c, other) = (t.join(), t.join());
    t.plain(&c, CollOp::AllReduceSum);
    for op in ALL {
        assert_eq!(
            t.first_in_capture(&c, 0, op),
            GOOD,
            "{op:?} after an all-reduce"
        );
        assert_eq!(
            t.first_in_capture(&other, 0, op),
            void(),
            "{op:?} on another communicator"
        );
    }
    assert_eq!(
        t.first_in_capture(&c, 0, PAIR),
        void(),
        "a send after an all-reduce"
    );
    let pair = t.join();
    t.plain(&pair, PAIR);
    assert_eq!(
        t.first_in_capture(&pair, 0, CollOp::AllReduceSum),
        void(),
        "an all-reduce after a send"
    );
}

/// **A captured collective runs at each replay, on both ranks**, and a wait for one whose peer did
/// not replay is named and not passed.
#[test]
fn a_captured_call_runs_at_each_replay() {
    let mut t = two();
    let c = t.join();
    t.plain(&c, CollOp::AllReduceSum);
    let graphs = [0, 1].map(|r| {
        t.gpus[r].begin_capture().expect("a capture begins");
        t.call(&c, r, CollOp::AllReduceSum, true).expect("captured");
        t.gpus[r].end_capture().expect("a graph")
    });
    for (r, g) in graphs.into_iter().enumerate() {
        assert_eq!(
            t.gpus[r].graph_nodes(g).expect("its nodes").len(),
            1,
            "one kernel a call"
        );
    }
    take_calls();
    for _ in 0..3 {
        for (r, g) in graphs.into_iter().enumerate() {
            t.gpus[r].graph_launch(g).expect("replayed");
        }
        for g in &mut t.gpus {
            g.stream_sync().expect("both ranks replayed");
        }
    }
    let calls = take_calls();
    assert_eq!(
        collectives(&calls),
        [(0, Op::AllReduce), (1, Op::AllReduce)].repeat(3)
    );
    assert_eq!(mismatches(&calls), Vec::<String>::new());

    set_grace(Duration::from_millis(50));
    t.gpus[0].graph_launch(graphs[0]).expect("rank 0 alone");
    assert!(
        t.gpus[0].stream_sync().is_err(),
        "a wait that would not end on a GPU passed"
    );
    assert_eq!(unpaired_waits().len(), 1);
    set_grace(Duration::from_secs(5));
}

/// The fake opens under NCCL's own list and no other, and the process has to run under it.
#[test]
fn the_list_is_asked_for_as_for_a_real_open() {
    let _turn = two();
    for left_out in list().into_iter().filter(|(name, _)| *name != TUNER) {
        let short: Vec<_> = list().into_iter().filter(|l| *l != left_out).collect();
        let why = fake_nccl(DIGEST, &short)
            .err()
            .expect("refused")
            .to_string();
        assert!(why.contains(left_out.0), "{}: {why}", left_out.0);
    }
    let more: Vec<_> = list().into_iter().chain([("NCCL_ALGO", "ring")]).collect();
    assert!(
        fake_nccl(DIGEST, &more).is_err(),
        "the process does not run under NCCL_ALGO=ring"
    );
    assert!(fake_nccl(DIGEST, &list()).is_ok(), "control");
}
