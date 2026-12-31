//! **The fake-driver constructor on a real build** (compiled only with `--cfg coral_fake_driver`):
//! `LiveHipFfi::with_syms` over the recording fake makes a runtime whose device calls reach the
//! recorder. tests/ffi-fakes/served_guard_check.sh builds this test with and without the cfg and
//! runs `tools/served_build_guard.sh binary` on each: the cfg build holds the marker, the other
//! does not.
#![cfg(coral_fake_driver)]

use coral_driver_hip::LiveHipFfi;
use coral_driver_ffi::coll::CollEntries;
use coral_driver_ffi::coll_lib::{CollSymbols, UniqueId};
use coral_driver_ffi::gpu::{CollCall, CollOp};
use std::ffi::{c_int, c_void};
use coral_driver_ffi::gpu::RankOf;
use coral_driver_ffi::LoadedLibrary;
use coral_ffi_fakes::recorder::{instantiate, recording_syms, remove_edges, take_calls, Call};

#[test]
fn a_fake_runtime_reaches_the_recorder() {
    let lib = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
    // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
    let rt = unsafe { LiveHipFfi::with_syms(lib, recording_syms(), instantiate, remove_edges, 0) }
        .expect("the fake runtime");
    take_calls();
    let b = rt.malloc(4096).expect("a device allocation");
    let calls = take_calls();
    assert!(
        calls.iter().any(|c| matches!(c, Call::Malloc(_, 4096))),
        "{calls:?}"
    );
    drop(b);
}

/// `ncclGetUniqueId` of the fake, which takes the id by pointer.
unsafe extern "C" fn an_id(id: *mut UniqueId) -> c_int {
    // SAFETY: the binding passes one writable id of 128 bytes.
    unsafe { coral_ffi_fakes::rccl::get_unique_id(id.cast()) }
}
/// `ncclCommInitRank` of the fake, which takes the id by pointer.
unsafe extern "C" fn join(comm: *mut *mut c_void, n: c_int, id: UniqueId, rank: c_int) -> c_int {
    // SAFETY: the binding passes one writable handle; the id is 128 bytes of this call.
    unsafe { coral_ffi_fakes::rccl::comm_init_rank(comm, n, id.internal.as_ptr(), rank) }
}

/// The fake RCCL's functions.
fn rccl_entries() -> CollSymbols {
    use coral_ffi_fakes::rccl as f;
    CollSymbols {
        get_unique_id: an_id,
        comm_init_rank: join,
        comm_abort: f::comm_abort,
        calls: CollEntries {
            all_reduce: f::all_reduce,
            all_gather: f::all_gather,
            broadcast: f::broadcast,
            reduce_scatter: f::reduce_scatter,
            send: f::send,
            recv: f::recv,
            group_start: f::group_start,
            group_end: f::group_end,
        },
        by_library: None,
    }
}

/// **Whether this process runs under `NCCL_IB_DISABLE=1`**, which RCCL's open needs from the
/// process's start. If it does not, test `name` is run again in a process that does. It must pass
/// there and print `ends_with`, the line that it prints last, so a test can neither skip its body
/// nor stop halfway unseen.
fn under_ib_disable(name: &str, ends_with: &str) -> Result<bool, String> {
    let (var, value) = coral_driver_hip::rccl::IB_DISABLE;
    if std::env::var(var).as_deref() == Ok(value) {
        return Ok(true);
    }
    let me = std::env::current_exe().map_err(|e| format!("this test binary: {e}"))?;
    let out = std::process::Command::new(me)
        .args(["--exact", name, "--nocapture"])
        .env(var, value)
        .output();
    let out = out.map_err(|e| format!("the child: {e}"))?;
    let said = String::from_utf8_lossy(&out.stdout);
    if out.status.success() && said.contains(ends_with) {
        Ok(false)
    } else {
        Err(format!("{name} under {var}={value}: {said}\n{out:?}"))
    }
}

/// **Two fake devices and the fake RCCL through the real RCCL wrapper.** The environment check of a
/// real open runs first: the open is refused unless the process runs under `NCCL_IB_DISABLE=1`, as
/// a job script must set it. Then, in a process that does ([`under_ib_disable`]), two communicators
/// on devices 0 and 1 are made and an all-reduce runs on each rank (recorded, and the ranks agree).
/// The wrapper itself refuses a stream of the other device before any vendor call.
#[test]
fn two_fake_devices_run_an_all_reduce_through_the_rccl_wrapper() {
    use coral_driver_hip::rccl::{with_entries, IB_DISABLE, RCCL_BFLOAT16};
    // SAFETY: the fake RCCL's entry points have rccl.h's signatures and write only their
    // out-pointers.
    let opened = unsafe { with_entries(rccl_entries(), [0; 32], &[IB_DISABLE]) };
    if !under_ib_disable(
        "two_fake_devices_run_an_all_reduce_through_the_rccl_wrapper",
        "two halves issued",
    )
    .expect("the child passes")
    {
        assert!(
            opened.is_err(),
            "the fake open checks the environment as a real one does"
        );
        return;
    }
    let rccl = opened.expect("the fake RCCL under NCCL_IB_DISABLE=1");
    // SAFETY: as above; a list without NCCL_IB_DISABLE=1 is refused before anything is called.
    assert!(unsafe { with_entries(rccl_entries(), [0; 32], &[]) }.is_err());
    let lib = || LoadedLibrary::open("libm.so.6").expect("a system library to hold");
    // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
    let dev: Vec<LiveHipFfi> = (0..2)
        .map(|d| {
            unsafe { LiveHipFfi::with_syms(lib(), recording_syms(), instantiate, remove_edges, d) }
                .expect("a fake runtime")
        })
        .collect();
    let id = rccl.unique_id().expect("an id");
    let comms: Vec<_> = (0..2u32)
        .map(|r| {
            rccl.join(
                dev[r as usize].device_bind(),
                &id,
                RankOf { rank: r, nranks: 2 },
            )
            .and_then(|c| c.checked(&rccl))
            .expect("a communicator")
        })
        .collect();
    let bufs: Vec<_> = dev
        .iter()
        .map(|d| d.malloc(1024).expect("a device allocation"))
        .collect();
    // An all-reduce in place on rank `r`'s buffer, on the stream of device `d`.
    let reduce = |r: usize, d: usize| {
        let (at, t) = (bufs[r].addr(), RCCL_BFLOAT16);
        let op = CollOp::AllReduceSum;
        let a = CollCall {
            op,
            send: at,
            recv: at,
            count: 512,
            dtype: t,
        };
        rccl.run_coll(&comms[r], false, &a, &dev[d])
    };
    for r in 0..2 {
        reduce(r, r).expect("an all-reduce");
    }
    assert!(reduce(0, 1).is_err(), "a stream of the other device");
    let mine: Vec<Call> = coral_ffi_fakes::recorder::calls_so_far()
        .into_iter()
        .filter(|c| matches!(c, Call::CommInit(m) if m.group == u64::from_le_bytes(id[..8].try_into().expect("8 bytes")))
            || matches!(c, Call::Coll(x) if x.comm.group == u64::from_le_bytes(id[..8].try_into().expect("8 bytes"))))
        .collect();
    assert_eq!(
        mine.iter().filter(|c| matches!(c, Call::Coll(_))).count(),
        2,
        "{mine:?}"
    );
    let m = coral_ffi_fakes::rccl::mismatches(&mine);
    assert!(m.is_empty(), "{m:?}");
    println!("two halves issued");
}

/// **Every collective refuses another runtime's memory on the same device**, as its source and as
/// its destination, because that runtime frees it without waiting for this stream. Positive
/// control: the same five calls on both ranks with each runtime's own buffers are accepted. The
/// test runs under `NCCL_IB_DISABLE=1` ([`under_ib_disable`]).
#[test]
fn rccl_calls_refuse_another_runtimes_memory_on_the_same_device() {
    use coral_driver_hip::rccl::{with_entries, IB_DISABLE, RCCL_BFLOAT16};
    use coral_driver_ffi::VendorError;
    let name = "rccl_calls_refuse_another_runtimes_memory_on_the_same_device";
    if !under_ib_disable(name, "nine foreign operands refused").expect("the child passes") {
        return;
    }
    // SAFETY: the fake RCCL's entry points have rccl.h's signatures and write only their
    // out-pointers.
    let rccl =
        unsafe { with_entries(rccl_entries(), [0; 32], &[IB_DISABLE]) }.expect("the fake RCCL");
    let open = |d| {
        let lib = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
        // Each has a fake GPU of its own, since one GPU has one runtime and two of these have one
        // device index.
        let another_gpu = coral_ffi_fakes::test_support::another_gpu;
        let sym = coral_driver_ffi::CoreSyms {
            pci_bus_id: another_gpu,
            ..recording_syms()
        };
        // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
        unsafe { LiveHipFfi::with_syms(lib, sym, instantiate, remove_edges, d) }
            .expect("a fake runtime")
    };
    let (dev, twin) = ([open(0), open(1)], open(0));
    let id = rccl.unique_id().expect("an id");
    let comms = [0u32, 1].map(|r| {
        rccl.join(
            dev[r as usize].device_bind(),
            &id,
            RankOf { rank: r, nranks: 2 },
        )
        .and_then(|c| c.checked(&rccl))
        .expect("a communicator")
    });
    let own =
        [0, 1].map(|r: usize| [(); 2].map(|()| dev[r].malloc(1024).expect("a device allocation")));
    let foreign = twin.malloc(1024).expect("a device allocation");
    let pair = CollOp::SendRecv { src: 0, dst: 1 };
    let ops = [
        (CollOp::AllReduceSum, 512),
        (CollOp::AllGather, 256),
        (CollOp::Broadcast { root: 0 }, 512),
        (CollOp::ReduceScatterSum, 512),
        (pair, 512),
    ];
    let call = |r: usize, (op, count): (CollOp, usize), x: u64, y: u64| {
        let a = CollCall {
            op,
            send: x,
            recv: y,
            count,
            dtype: RCCL_BFLOAT16,
        };
        rccl.run_coll(&comms[r], false, &a, &dev[r])
    };
    let at = |b: &coral_driver_ffi::DeviceBuffer| b.addr();
    for (r, [x, y]) in own.iter().enumerate() {
        for op in ops {
            assert_eq!(
                call(r, op, at(x), at(y)),
                Ok(()),
                "rank {r}, {op:?}: control"
            );
        }
    }
    let refused = Err(VendorError::INVALID_VALUE);
    let (mine, theirs) = (at(&own[0][0]), at(&foreign));
    for op in ops {
        assert_eq!(call(0, op, theirs, mine), refused, "{op:?}: the source");
        // A pair's sender touches no destination.
        let destination = if op.0 == pair { Ok(()) } else { refused };
        assert_eq!(
            call(0, op, mine, theirs),
            destination,
            "{op:?}: the destination"
        );
    }
    let destination = call(1, (pair, 512), at(&own[1][0]), theirs);
    assert_eq!(destination, refused, "the pair's receiver");
    println!("nine foreign operands refused");
}

/// **An all-gather by address needs live memory for every rank's part**, on each rank: a receive
/// buffer of one part is refused, one of two parts is taken. The size of the group is what decides,
/// never the rank's own number. It runs under `NCCL_IB_DISABLE=1` ([`under_ib_disable`]).
#[test]
fn an_all_gather_into_one_part_is_refused() {
    use coral_driver_hip::rccl::{with_entries, IB_DISABLE, RCCL_BFLOAT16};
    use coral_driver_ffi::VendorError;
    if !under_ib_disable(
        "an_all_gather_into_one_part_is_refused",
        "two short buffers refused",
    )
    .expect("the child passes")
    {
        return;
    }
    // SAFETY: the fake RCCL's entry points have rccl.h's signatures and write only their
    // out-pointers.
    let rccl =
        unsafe { with_entries(rccl_entries(), [0; 32], &[IB_DISABLE]) }.expect("the fake RCCL");
    let dev = [0, 1].map(|d| {
        let lib = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
        // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
        unsafe { LiveHipFfi::with_syms(lib, recording_syms(), instantiate, remove_edges, d) }
            .expect("a fake runtime")
    });
    let id = rccl.unique_id().expect("an id");
    let comms = [0u32, 1].map(|r| {
        rccl.join(
            dev[r as usize].device_bind(),
            &id,
            RankOf { rank: r, nranks: 2 },
        )
        .and_then(|c| c.checked(&rccl))
        .expect("a communicator")
    });
    let of = |len| [0, 1].map(|r: usize| dev[r].malloc(len).expect("a device allocation"));
    let [send, short, whole] = [512, 512, 1024].map(of);
    let gather = |r: usize, recv: &coral_driver_ffi::DeviceBuffer| {
        let (from, to) = (send[r].addr(), recv.addr());
        let a = CollCall {
            op: CollOp::AllGather,
            send: from,
            recv: to,
            count: 256,
            dtype: RCCL_BFLOAT16,
        };
        rccl.run_coll(&comms[r], false, &a, &dev[r])
    };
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
    println!("two short buffers refused");
}
