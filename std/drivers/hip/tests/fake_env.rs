//! **A variable that changes how ROCm works is refused on the fakes as on a real GPU** (compiled
//! only with `--cfg coral_fake_driver`): when a fake runtime opens, and after RCCL's first
//! collective, since RCCL puts the settings of its configuration file into the environment at its
//! first call. The one test is in a binary of its own because it sets variables.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

use coral_driver_hip::rccl::{with_entries, IB_DISABLE, RCCL_BFLOAT16};
use coral_driver_hip::{FfiErr, LiveHipFfi};
use coral_driver_ffi::coll::CollEntries;
use coral_driver_ffi::coll_lib::{CollSymbols, UniqueId};
use coral_driver_ffi::gpu::{CollCall, CollOp, RankOf};
use coral_driver_ffi::{LoadedLibrary, VendorError};
use coral_ffi_fakes::rccl as f;
use coral_ffi_fakes::recorder::{instantiate, recording_syms, remove_edges};
use std::ffi::{c_int, c_void};

/// `ncclGetUniqueId` of the fake, which takes the id by pointer.
unsafe extern "C" fn an_id(id: *mut UniqueId) -> c_int {
    // SAFETY: the binding passes one writable id of 128 bytes.
    unsafe { f::get_unique_id(id.cast()) }
}
/// `ncclCommInitRank` of the fake, which takes the id by pointer.
unsafe extern "C" fn join(comm: *mut *mut c_void, n: c_int, id: UniqueId, rank: c_int) -> c_int {
    // SAFETY: the binding passes one writable handle; the id is 128 bytes of this call.
    unsafe { f::comm_init_rank(comm, n, id.internal.as_ptr(), rank) }
}

const GRAPH: &str = "DEBUG_HIP_GRAPH_CLASSIC_PATH";

fn open(device: i32) -> Result<LiveHipFfi, FfiErr> {
    let lib = LoadedLibrary::open("libm.so.6").expect("a system library to hold");
    // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
    unsafe { LiveHipFfi::with_syms(lib, recording_syms(), instantiate, remove_edges, device) }
}

#[test]
fn a_runtime_variable_is_refused_at_the_open_and_after_the_first_collective() {
    std::env::set_var(GRAPH, "1");
    assert!(matches!(open(0).err(), Some(FfiErr::EnvRefused(n)) if n == GRAPH));
    std::env::remove_var(GRAPH);

    std::env::set_var(IB_DISABLE.0, IB_DISABLE.1);
    assert!(
        std::env::var_os("AMD_COMGR_CACHE").is_none(),
        "a refused opening sets nothing"
    );
    let dev = [0, 1].map(|d| open(d).expect("with nothing set, both GPUs open"));
    assert_eq!(
        std::env::var("AMD_COMGR_CACHE").as_deref(),
        Ok("0"),
        "the opening turns comgr's cache off"
    );
    let e = CollSymbols {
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
    };
    // SAFETY: the fake RCCL's entry points have rccl.h's signatures and write only their
    // out-pointers.
    let rccl = unsafe { with_entries(e, [0; 32], &[IB_DISABLE]) }.expect("the fake RCCL");
    let id = rccl.unique_id().expect("an id");
    let comms = [0u32, 1].map(|r| {
        let started = rccl
            .join(
                dev[r as usize].device_bind(),
                &id,
                RankOf { rank: r, nranks: 2 },
            )
            .expect("a join");
        started.checked(&rccl).expect("nothing is set yet")
    });
    let bufs = [0, 1].map(|r: usize| dev[r].malloc(1024).expect("a device allocation"));
    let reduce = |r: usize| {
        let (at, t) = (bufs[r].addr(), RCCL_BFLOAT16);
        let op = CollOp::AllReduceSum;
        let a = CollCall {
            op,
            send: at,
            recv: at,
            count: 512,
            dtype: t,
        };
        rccl.run_coll(&comms[r], false, &a, &dev[r])
    };
    reduce(0).expect("rank 0's first collective, with nothing set");
    std::env::set_var(GRAPH, "1");
    assert_eq!(
        reduce(1),
        Err(VendorError::NOT_SUPPORTED),
        "the look after rank 1's first collective"
    );
    std::env::remove_var(GRAPH);
    assert!(
        reduce(0).is_err(),
        "every later call of the process is refused"
    );
}
