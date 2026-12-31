//! **NCCL's first calls, from the served band table to a captured graph** (compiled only with
//! `--cfg coral_fake_driver`, on two fake H100s of one session and the fake NCCL, which voids a
//! capture that holds a communicator's first call of a kind, as two H100s did). NCCL is opened by
//! startup of a dry run, so what a join calls here is what the table gives a served group. Nothing
//! here says anything of NCCL itself: which calls open the way for which was seen on two H100s, not
//! here.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_device_h100::pins::{BANDS, TABLES};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use coral_backend_cuda::nccl::{first_calls, open_fake_nccl};
use coral_backend_cuda::{CudaCollectives, CudaGpu};
use coral_backend_gpu::backend::vendor::one_session;
use coral_backend_gpu::backend::REFUSED_COLD_COMM;
use coral_backend_gpu::device::comm::{CollCall, Comm, FirstCalls, RankOf};
use coral_backend_gpu::device::{CaptureCall, CaptureRefusal};
use coral_driver_cuda::LiveCudaFfi;
use coral_fake_driver::{fake_cuda_device_edited, fake_nccl};
use coral_driver_ffi::gpu::CollOp;
use coral_ffi_fakes::nccl::CAPTURE_INVALIDATED;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_ffi_fakes::test_support::another_gpu;
use coral_contract_scaffold::launch_table::call_of;
use coral_kernel_h100::binaries::coll::ALL;
use coral_plan_schema::binary::Binary;

const LIMIT: Duration = Duration::from_secs(20);
const BF16: i32 = 9;
const I32: i32 = 2;
const F32: i32 = 7;
type Joined = Comm<LiveCudaFfi>;

/// Two new GPUs of one session join a group of `c` at the same time.
fn join(c: &Arc<CudaCollectives>) -> (Vec<CudaGpu>, Vec<Joined>) {
    let devs = [
        fake_cuda_device_edited(0, None, |_| {}),
        fake_cuda_device_edited(1, None, |s| s.pci_bus_id = another_gpu),
    ];
    let (devs, watched) = one_session(devs.map(|d| d.expect("a fake H100")).into(), 60);
    watched.expect("the session's watch");
    take_calls();
    let id = c.unique_id().expect("an id").to_vec();
    let (tx, rx) = mpsc::channel();
    for (rank, mut dev) in (0..).zip(devs) {
        let (tx, c, id) = (tx.clone(), Arc::clone(c), id.clone());
        std::thread::spawn(move || {
            let got = dev.join_group(&c, &id, RankOf { rank, nranks: 2 });
            tx.send((rank, dev, got)).is_ok()
        });
    }
    let mut out: Vec<_> = (0..2)
        .map(|_| rx.recv_timeout(LIMIT).expect("a join that does not return"))
        .collect();
    out.sort_by_key(|(rank, ..)| *rank);
    out.into_iter()
        .map(|(_, dev, got)| (dev, got.expect("joined")))
        .unzip()
}

fn buffers(devs: &mut [CudaGpu]) -> Vec<u64> {
    devs.iter_mut()
        .map(|d| d.alloc(1 << 16).expect("a buffer"))
        .collect()
}

/// 512 elements in place on rank `rank`'s buffer at `at`; of an all-gather, its own part of them.
fn call(at: u64, rank: usize, op: CollOp, dtype: i32) -> CollCall {
    let part = 512 * if dtype == BF16 { 2 } else { 4 };
    let send = if op == CollOp::AllGather {
        at + part * rank as u64
    } else {
        at
    };
    CollCall {
        op,
        send,
        recv: at,
        count: 512,
        dtype,
    }
}

/// The collective of `b` and the type of its elements, as its manifest says them; `None` if it is a
/// call of a group of another size.
fn kind(b: &Binary) -> Option<(CollOp, i32)> {
    let (op, dtype, ranks) = call_of(b.entry).expect("a call");
    (ranks == 2).then_some((op, dtype))
}

fn end(devs: &mut [CudaGpu], comms: Vec<Joined>) {
    for (dev, comm) in devs.iter_mut().zip(comms) {
        assert!(dev.end_comm(comm).is_ok(), "ended");
    }
}

/// The bytes that NCCL counts of each collective that rank `rank` made.
fn made(calls: &[Call], rank: u32) -> Vec<u64> {
    let of = |c: &Call| match c {
        Call::Coll(x) if x.comm.rank == rank => {
            let parts = if x.op == coral_ffi_fakes::rccl::Op::AllGather {
                2
            } else {
                1
            };
            Some(x.count as u64 * parts * if x.dtype == BF16 { 2 } else { 4 })
        }
        _ => None,
    };
    calls.iter().filter_map(of).collect()
}

/// One test, since NCCL opens once in a process.
///
/// 1. A join makes one plain call for each of the table's nine lines, and for a gather's line one
///    of each of its three types, on both ranks, each of a size that its line covers.
/// 2. Then a capture takes every collective of NCCL's that the H100's catalog has for two GPUs, the
///    broadcast of the sampled tokens, and the gathers of `i32` and of `f32`, which the table opens
///    and only kernels of four GPUs make, and the fake does not void it. So the next type that a
///    kernel gathers has its first call, or this test fails.
/// 3. A kind that no line names is refused by our own code, before any vendor call: the first half
///    of a sum, which the plug-in of four GPUs alone makes.
/// 4. **Control**: the same library with its first calls taken out, and none asked for, gives the
///    first capture to the fake, which voids it.
#[test]
fn a_group_on_two_h100s_captures_its_collectives_because_the_join_called_them_first() {
    let c = open_fake_nccl(
        2,
        &TABLES,
        BANDS,
        "no tuner plug-in: a fake NCCL",
        None,
        |list| fake_nccl([7; 32], list),
    )
    .expect("the fake NCCL");
    let c = Arc::new(c);
    let (mut devs, comms) = join(&c);
    let calls = take_calls();
    let table = first_calls(BANDS).expect("the served table");
    for rank in 0..2 {
        let got = made(&calls, rank);
        let lines: Vec<_> = table
            .iter()
            .flat_map(|l| vec![l; if l.op == "ag" { 3 } else { 1 }])
            .collect();
        assert_eq!((got.len(), lines.len()), (15, 15), "rank {rank}: {got:?}");
        for (bytes, line) in got.iter().zip(lines) {
            assert!(
                line.from <= *bytes && line.to.is_none_or(|to| *bytes <= to),
                "rank {rank}: {bytes} bytes for {line:?}"
            );
        }
    }

    let bufs = buffers(&mut devs);
    let named = |r: usize, op, dtype| call(bufs[r], r, op, dtype);
    let mut kinds: Vec<_> = ALL
        .iter()
        .filter(|b| b.entry.starts_with("nccl_"))
        .filter_map(|b| kind(b))
        .collect();
    assert!(
        kinds.contains(&(CollOp::AllGather, BF16)),
        "the catalog gathers bf16"
    );
    assert!(kinds.contains(&(CollOp::AllReduceSum, BF16)));
    kinds.push((CollOp::Broadcast { root: 0 }, I32));
    kinds.extend([I32, F32].map(|dtype| (CollOp::AllGather, dtype)));
    for (op, dtype) in kinds {
        for (r, dev) in devs.iter_mut().enumerate() {
            let (exec, _) = dev
                .capture(&[CaptureCall::Coll(&c, &comms[r], named(r, op, dtype))])
                .unwrap_or_else(|e| panic!("{op:?}, rank {r}: {e:?}"));
            dev.destroy_graph(exec).expect("destroyed");
        }
    }
    take_calls();
    match devs[0].capture(&[CaptureCall::Coll(
        &c,
        &comms[0],
        named(0, CollOp::ReduceScatterSum, BF16),
    )]) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(e.code().cast_signed(), REFUSED_COLD_COMM * 1000)
        }
        other => panic!("a kind that no line names: {other:?}"),
    }
    assert_eq!(take_calls().len(), 0, "refused before any vendor call");
    end(&mut devs, comms);
    drop(devs);

    // The threads that joined let go of the library a moment after they answered.
    let until = Instant::now() + LIMIT;
    while Arc::strong_count(&c) > 1 && Instant::now() < until {
        std::thread::yield_now();
    }
    let mut c = Arc::into_inner(c).expect("no join holds it");
    c.set_first_calls(FirstCalls::none());
    let c = Arc::new(c);
    let (mut devs, comms) = join(&c);
    assert_eq!(
        made(&take_calls(), 0),
        Vec::<u64>::new(),
        "control: no first call"
    );
    // On a buffer of these GPUs: on another's our own binding would refuse the call, and the fake
    // would never see it.
    let at = buffers(&mut devs)[0];
    match devs[0].capture(&[CaptureCall::Coll(
        &c,
        &comms[0],
        call(at, 0, CollOp::AllReduceSum, BF16),
    )]) {
        Err(CaptureRefusal::Vendor(e)) => {
            assert_eq!(
                e.code().cast_signed(),
                CAPTURE_INVALIDATED,
                "control: the fake voids it"
            )
        }
        other => panic!("control: a cold capture was good: {other:?}"),
    }
}
