//! **The SIMT backend on the recording fake vendor** (tests/ffi-fakes), compiled only under
//! `--cfg coral_fake_driver`, which no served build sets (`tools/served_build_guard.sh`). The
//! library makes the devices and collective libraries that a test binary opens instead of the real
//! ones (such a binary's crate forbids the unsafe constructor calls), and the small models,
//! stand-in files and startups for CPU dry runs of the servers. The tests in `tests/` run the
//! backend and the servers on them. No crate reaches this one through a normal edge (strata.toml
//! `deny_reach`); what runs here shows the calls our code makes, never a kernel or the vendor's
//! runtime.
//!
//! Run: `bash tests/fake-driver/run.sh` (from the workspace).
#![cfg(coral_fake_driver)]

use coral_backend_cuda::{CudaCollectives, CudaGpu};
use coral_driver_cuda::cublaslt::{CublasLt, CublasLtEntries};
use coral_driver_cuda::{LiveCudaFfi, TensorMapEncoder};
use coral_driver_hip::hipblaslt::{HipblasLt, HipblasLtEntries};
use coral_driver_hip::LiveHipFfi;
use coral_backend_hip::rccl::BandTable;
use coral_backend_hip::{HipCollectives, HipGpu};
use coral_backend_gpu::backend::fault;
use coral_backend_gpu::device::comm::FirstCalls;
use coral_backend_gpu::files::KernelFile;
use coral_driver_ffi::blaslt::{LtEntries, LtHandle};
use coral_driver_ffi::coll::CollEntries;
use coral_driver_ffi::coll_lib::{CollLibrary, CollSymbols, UniqueId};
pub use coral_test_plans::one_after_the_other;
use coral_driver_ffi::{CoreSyms, FfiErr, LoadedLibrary, TargetQuery};
use coral_ffi_fakes::cuda;
use coral_ffi_fakes::graph::{
    forget_params_on, register_clustered, register_params, register_params_on, Cluster,
};
use coral_ffi_fakes::nccl;
use coral_ffi_fakes::rccl as fake;
use coral_ffi_fakes::recorder::{instantiate, lt, recording_syms, remove_edges};
use coral_ffi_fakes::test_support::another_gpu;
use coral_device_h100::pins as h100_pins;
use coral_device_mi210::pins::MI210;
use coral_runtime_plugin::plugin::backend::{Fault, FaultKind, FaultOrigin};
use std::ffi::{c_int, c_void};
use std::sync::Arc;

pub mod ckpt;
pub mod h100;
pub mod h100_boot;
pub mod loads;
pub mod maps;
pub mod pinned_once;
pub mod startup;
pub mod small;
pub mod stand_in;
pub mod tokens;

/// The target the fake device reports for itself, as a deployment's device table spells it: the
/// MI210's, since the plans of a dry run are the MI210's.
pub const FAKE_TARGET: &str = "hip:gfx90a";

/// What a fault says beside how the call failed: whose word it is, the cause, its place in the call
/// and the driver's code.
pub type Says = (FaultOrigin, &'static str, Option<u32>, i32);

/// What `f` says.
#[must_use]
pub fn told(f: &Fault) -> Says {
    (f.origin, f.reason, f.index, f.driver_code)
}

/// What a fault of code `code` says: the backend's own refusal of that number, else the driver's
/// code.
#[must_use]
pub fn says(code: i32) -> Says {
    told(&fault(FaultKind::Device, code))
}

/// The fake's device properties: 24 bytes, the architecture name at 0 and an empty model name
/// at 16.
unsafe extern "C" fn props(p: *mut c_void, _: c_int) -> c_int {
    let text: *mut [u8; 24] = p.cast();
    // SAFETY: the runtime passes a buffer of the 24 bytes `syms` states.
    unsafe { text.write(*b"gfx90a:xnack-\0\0\0\0\0\0\0\0\0\0\0") };
    0
}

/// The recorder's entry points, on a device that reports [`FAKE_TARGET`].
fn syms() -> CoreSyms {
    let target_query = TargetQuery::GcnArchName {
        get_properties: props,
        size: 24,
        name_offset: 0,
        name_len: 16,
        model: (16, 8),
    };
    CoreSyms {
        target_query,
        ..recording_syms()
    }
}

/// **Device `ordinal` on the recording fake vendor, with hipBLASLt**: the recorder's HIP entry
/// points (`LiveHipFfi::with_syms`) and its nine hipBLASLt entry points over the pinned tree of
/// `lt_files` (relative path, bytes, pin; each checked against its pin, the tree never loaded:
/// `HipblasLt::with_entries`), opened with `HipGpu::open_fake`. A backend over it admits the picks
/// of that tree.
pub fn fake_device(
    ordinal: i32,
    lt_files: &[(String, Vec<u8>, [u8; 32])],
) -> Result<HipGpu, String> {
    fake_device_edited(ordinal, lt_files, |_| {})
}

/// [`fake_device`] with the recorder's HIP entry points as `edit` leaves them (a planted failure,
/// for one).
pub fn fake_device_edited(
    ordinal: i32,
    lt_files: &[(String, Vec<u8>, [u8; 32])],
    edit: fn(&mut CoreSyms),
) -> Result<HipGpu, String> {
    let mut syms = syms();
    edit(&mut syms);
    let hold =
        || LoadedLibrary::open("libm.so.6").map_err(|e| format!("a system library to hold: {e:?}"));
    // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
    let rt = unsafe { LiveHipFfi::with_syms(hold()?, syms, instantiate, remove_edges, ordinal) }
        .map_err(|e| format!("the fake runtime: {e:?}"))?;
    let shared = LtEntries {
        create: lt::create,
        destroy: lt::destroy,
        matmul: lt::matmul,
        desc_create: lt::desc_create,
        desc_set: lt::desc_set,
        desc_destroy: lt::destroy,
        layout_create: lt::layout_create,
        layout_destroy: lt::destroy,
    };
    let e = HipblasLtEntries {
        shared,
        algo_check: lt::algo_check,
    };
    let files: Vec<(&str, &[u8], [u8; 32])> = lt_files
        .iter()
        .map(|(p, b, pin)| (p.as_str(), b.as_slice(), *pin))
        .collect();
    // SAFETY: the recorder's nine hipBLASLt entry points have the signatures `HipblasLtEntries` names and write only their
    // out-pointers.
    let blaslt = unsafe { HipblasLt::with_entries(e, &files, hold()?) }
        .and_then(|lib| LtHandle::blas_on(Arc::new(lib), rt.device_bind()))
        .map_err(|e| format!("the fake hipBLASLt: {e:?}"))?;
    Ok(HipGpu::open_fake(ordinal, rt, Some(blaslt)))
}

/// **Device `ordinal` on the fake NVIDIA driver** (`coral_ffi_fakes::cuda`): it says that it is
/// `cuda:sm_90`. `matrix` is cuBLASLt's one file and its pin: the file is checked against it and
/// never loaded, and the library's entry points are the fake's. A kernel is loaded only once its
/// parameters are registered ([`register_kernels`]), and a pick is admitted only once a test
/// accepted its algorithm (`cuda::accept`), which says what a captured product of it is.
pub fn fake_cuda_device(
    ordinal: i32,
    matrix: Option<(&[u8], [u8; 32])>,
) -> Result<CudaGpu, String> {
    fake_cuda_device_edited(ordinal, matrix, |_| {})
}

/// [`fake_cuda_device`] with the driver's entry points as `edit` leaves them (a planted failure,
/// for one).
pub fn fake_cuda_device_edited(
    ordinal: i32,
    matrix: Option<(&[u8], [u8; 32])>,
    edit: fn(&mut CoreSyms),
) -> Result<CudaGpu, String> {
    let mut syms = cuda::recording_syms();
    edit(&mut syms);
    loads::noted(&mut syms);
    let hold =
        || LoadedLibrary::open("libm.so.6").map_err(|e| format!("a system library to hold: {e:?}"));
    // SAFETY: the fake's entry points have the signatures of cuda.h and cuda_runtime_api.h and write only their out-pointers.
    let rt = unsafe { LiveCudaFfi::with_syms(hold()?, syms, cuda::instantiate, ordinal) }
        .map_err(|e| format!("the fake CUDA runtime: {e:?}"))?;
    let cublaslt = |(code, pin): (&[u8], [u8; 32])| {
        let shared = LtEntries {
            create: cuda::lt::create,
            destroy: cuda::lt::destroy,
            matmul: cuda::lt::matmul,
            desc_create: cuda::lt::desc_create,
            desc_set: cuda::lt::desc_set,
            desc_destroy: cuda::lt::destroy,
            layout_create: cuda::lt::layout_create,
            layout_destroy: cuda::lt::destroy,
        };
        let e = CublasLtEntries {
            shared,
            layout_set: cuda::lt::layout_set,
            algo_check: cuda::lt::algo_check,
        };
        // SAFETY: the fake's ten entry points have the signatures of cublasLt.h and write only their out-pointers.
        unsafe { CublasLt::with_entries(e, code, &pin, hold()?) }
            .and_then(|lib| LtHandle::blas_on(Arc::new(lib), rt.device_bind()))
            .map_err(|e| format!("the fake cuBLASLt: {e:?}"))
    };
    let lt = matrix.map(cublaslt).transpose()?;
    let mut gpu = CudaGpu::open_fake(ordinal, rt, lt);
    // SAFETY: `maps::encode` has the signature of `cuTensorMapEncodeTiled` and writes only the map it is handed.
    gpu.fake_maps(unsafe { TensorMapEncoder::with_entry(maps::encode, hold()?) });
    Ok(gpu)
}

/// The first of each entry of `kernels` that a GPU loads: it loads one object once
/// (`coral_backend_gpu`'s `Gpu::load_in`), so a second name for it is no load. The experts' kernels
/// of a half of Qwen3.6 are DeepSeek-V2's objects. The fake takes the sizes of a symbol's loads in
/// their order.
fn loaded_once(kernels: &[KernelFile]) -> impl Iterator<Item = &KernelFile> {
    let mut seen = std::collections::BTreeSet::new();
    kernels
        .iter()
        .filter(move |k| seen.insert((k.code_sha256, k.symbol.clone(), k.block, k.smem, k.cluster)))
}

/// Tells the fake each kernel's argument sizes, by which its graph model keeps a captured launch's
/// arguments, and the cluster of blocks that its manifest says: the fake NVIDIA driver takes a
/// launch of such a kernel in that cluster alone.
pub fn register_kernels(kernels: &[KernelFile]) {
    loaded_once(kernels).for_each(|k| register(None, k));
}

/// Kernel `k`, for the loads on GPU `on` or on every one. The binary has no cluster of its own, as
/// those of our libraries: the launch gives it.
fn register(on: Option<i32>, k: &KernelFile) {
    let symbol = String::from_utf8_lossy(&k.symbol);
    if k.cluster != [1; 3] {
        let cluster = Cluster {
            shape: k.cluster,
            compiled: false,
        };
        return register_clustered(on, &symbol, &k.abi_sizes, cluster);
    }
    match on {
        Some(gpu) => register_params_on(gpu, &symbol, &k.abi_sizes),
        None => register_params(&symbol, &k.abi_sizes),
    }
}

/// [`register_kernels`] for GPU `ordinal` alone: two GPUs that load at the same time keep their
/// loads apart. `kernels` are all that one startup loads there: what an earlier startup registered
/// and never loaded, since it was refused, is forgotten.
pub fn register_kernels_on(ordinal: i32, kernels: &[KernelFile]) {
    forget_params_on(ordinal);
    loaded_once(kernels).for_each(|k| register(Some(ordinal), k));
}

/// **Device `ordinal` on the recording fake vendor, with no BLASLt**: the recorder's entry points
/// as `edit` leaves them (a test's own parameter callback, for one).
pub fn fake_device_with(ordinal: i32, edit: fn(&mut CoreSyms)) -> Result<HipGpu, String> {
    let mut syms = syms();
    edit(&mut syms);
    fake_device_on(ordinal, syms)
}

/// Device `ordinal` over the fake entry points `syms`.
fn fake_device_on(ordinal: i32, syms: CoreSyms) -> Result<HipGpu, String> {
    let hold =
        LoadedLibrary::open("libm.so.6").map_err(|e| format!("a system library to hold: {e:?}"))?;
    // SAFETY: the recorder's entry points have the HIP signatures and write only their out-pointers.
    let rt = unsafe { LiveHipFfi::with_syms(hold, syms, instantiate, remove_edges, ordinal) }
        .map_err(|e| format!("the fake runtime: {e:?}"))?;
    Ok(HipGpu::open_fake(ordinal, rt, None))
}

/// **One more runtime on device index `ordinal`**, as [`fake_device_with`] but over a GPU of its
/// own (`another_gpu`), so that the claim of a GPU by one session (common-ffi's `gpu_claim`) does
/// not refuse it. No real process has two runtimes on one index; a test uses it to check that a
/// handle is told from another by its runtime, not by the index of its device, or to open a fresh
/// device while an earlier one's slots, tickets or communicators, which keep its GPU claimed, still
/// live.
pub fn fake_device_beside(ordinal: i32, edit: fn(&mut CoreSyms)) -> Result<HipGpu, String> {
    let mut syms = syms();
    edit(&mut syms);
    syms.pci_bus_id = another_gpu;
    fake_device_on(ordinal, syms)
}

/// **The fake RCCL for two ranks**, under the environment list and the band table that the MI210s'
/// own pins name ([`MI210`]): it records every call and moves no bytes; its library digest is zero,
/// so its collectives' launch digests are its own.
pub fn fake_collectives() -> Result<HipCollectives, String> {
    fake_collectives_as([0; 32])
}

/// **The fake RCCL for two ranks, under the pinned RCCL's digest `rccl_pin`**: as
/// [`fake_collectives`], but its library set digest is the pinned set's, so a GPU that joins it has
/// the launch digests the serving plans name (a CPU dry run of the two-GPU server). A fake that
/// claims a digest: never in a served build (this crate is reached by no served one).
pub fn fake_collectives_as(rccl_pin: [u8; 32]) -> Result<HipCollectives, String> {
    fake_collectives_edited(rccl_pin, |_| {})
}

/// **A band table for four ranks that nobody measured**, so that a test can run a group of four
/// fake GPUs. No device's pins hold it, so a served build refuses it.
pub const BANDS_MADE_UP: &str = "world=4;ar:0:max:tree:ll;ag:0:max:ring:simple;bc:0:max:ring:ll";

/// The made-up table ([`BANDS_MADE_UP`]) with the channels of the MI210's own.
pub const TABLE_MADE_UP: BandTable<u32> = BandTable {
    bands: BANDS_MADE_UP,
    with: coral_device_mi210::pins::CHANNELS,
};

/// [`fake_collectives`] for `world` ranks: 2, or 4 under the made-up band table
/// ([`BANDS_MADE_UP`]).
pub fn fake_collectives_of(world: u32) -> Result<HipCollectives, String> {
    let made_for = format!("world={world};");
    let bands = [bands_of_the_card()?, BANDS_MADE_UP]
        .into_iter()
        .find(|table| table.starts_with(&made_for));
    fake_world(
        world,
        bands.ok_or("no band table for so many ranks")?,
        [0; 32],
        |_| {},
    )
}

/// [`fake_collectives_as`] with the fake RCCL's entry points as `edit` leaves them (a planted
/// failure, for one).
pub fn fake_collectives_edited(
    rccl_pin: [u8; 32],
    edit: fn(&mut CollSymbols),
) -> Result<HipCollectives, String> {
    fake_world(2, bands_of_the_card()?, rccl_pin, edit)
}

/// The band table of the MI210s' own pins. A process holds one table, so a test that opens this
/// library beside a served plan's needs the same one.
fn bands_of_the_card() -> Result<&'static str, String> {
    MI210
        .bands
        .ok_or_else(|| "the pins name no band table".into())
}

/// [`fake_collectives_as`] for `world` ranks, 2 or 4, under the band table `bands`: its launch
/// digests are those that plans for so many GPUs name.
///
/// # Errors
/// Another number of ranks, a table that nobody reviewed, or as [`fake_collectives_as`].
pub fn fake_collectives_for(
    world: u32,
    bands: &str,
    rccl_pin: [u8; 32],
) -> Result<HipCollectives, String> {
    fake_world(world, bands, rccl_pin, |_| {})
}

fn fake_world(
    world: u32,
    bands: &str,
    rccl_pin: [u8; 32],
    edit: fn(&mut CollSymbols),
) -> Result<HipCollectives, String> {
    let [ring, tree] = coral_device_mi210::pins::TABLES;
    let tables = [ring, tree, TABLE_MADE_UP];
    coral_backend_hip::rccl::open_fake_rccl(
        world,
        &tables,
        bands,
        "no tuner plugin: a fake RCCL",
        |list| {
            let mut e = CollSymbols {
                get_unique_id: an_id,
                comm_init_rank: rccl_join,
                comm_abort: fake::comm_abort,
                calls: CollEntries {
                    all_reduce: fake::all_reduce,
                    all_gather: fake::all_gather,
                    broadcast: fake::broadcast,
                    reduce_scatter: fake::reduce_scatter,
                    send: fake::send,
                    recv: fake::recv,
                    group_start: fake::group_start,
                    group_end: fake::group_end,
                },
                by_library: None,
            };
            edit(&mut e);
            // SAFETY: the fake RCCL's functions have rccl.h's signatures and write only their
            // out-pointers.
            unsafe { coral_driver_hip::rccl::with_entries(e, rccl_pin, list) }
        },
    )
    .map_err(|e| format!("the fake collectives did not open: {e:?}"))
}

/// `ncclGetUniqueId` of both fakes.
unsafe extern "C" fn an_id(id: *mut UniqueId) -> c_int {
    // SAFETY: the binding passes one writable id of 128 bytes.
    unsafe { fake::get_unique_id(id.cast()) }
}

/// `ncclCommInitRank` of the fake RCCL, which takes the id by pointer.
unsafe extern "C" fn rccl_join(
    comm: *mut *mut c_void,
    nranks: c_int,
    id: UniqueId,
    rank: c_int,
) -> c_int {
    // SAFETY: the binding passes one writable handle; the id is 128 bytes of this call.
    unsafe { fake::comm_init_rank(comm, nranks, id.internal.as_ptr(), rank) }
}

/// `ncclCommInitRank` of the fake NCCL, which takes the id by pointer.
unsafe extern "C" fn nccl_join(
    comm: *mut *mut c_void,
    nranks: c_int,
    id: UniqueId,
    rank: c_int,
) -> c_int {
    // SAFETY: the binding passes one writable handle; the id is 128 bytes of this call.
    unsafe { nccl::comm_init_rank(comm, nranks, id.internal.as_ptr(), rank) }
}

/// **The fake NCCL** (`coral_ffi_fakes::nccl`) under the list `applied`, which the process has to
/// run under already; it says that its file's digest is `digest`. What `coral_backend_cuda::nccl`'s
/// startup for a dry run takes.
///
/// # Errors
/// What `nccl::fake::with_entries` refuses of the list and of the process's environment.
pub fn fake_nccl(digest: [u8; 32], applied: &[(&str, &str)]) -> Result<CollLibrary, FfiErr> {
    fake_nccl_edited(digest, applied, |_| {})
}

/// [`fake_nccl`] with the entry points as `edit` leaves them (a planted failure, for one).
///
/// # Errors
/// As [`fake_nccl`].
pub fn fake_nccl_edited(
    digest: [u8; 32],
    applied: &[(&str, &str)],
    edit: fn(&mut CollSymbols),
) -> Result<CollLibrary, FfiErr> {
    let mut e = CollSymbols {
        get_unique_id: an_id,
        comm_init_rank: nccl_join,
        comm_abort: fake::comm_abort,
        calls: CollEntries {
            all_reduce: nccl::all_reduce,
            all_gather: nccl::all_gather,
            broadcast: nccl::broadcast,
            reduce_scatter: nccl::reduce_scatter,
            send: nccl::send,
            recv: nccl::recv,
            group_start: fake::group_start,
            group_end: fake::group_end,
        },
        by_library: None,
    };
    edit(&mut e);
    // SAFETY: the fake NCCL's entry points have nccl.h's signatures and write only their out-pointers.
    unsafe { coral_driver_cuda::nccl::fake::with_entries(e, digest, applied) }
}

/// **NCCL for a group of two fake H100s**, under the served list, with the fake NCCL that says its
/// file is `digest`'s. `counts`: how many communicators its tuner says that it serves; `None`: no
/// join asks. **Its joins make no first call**, which a served group's do (`device/comm/warm.rs`):
/// such a call waits for the other rank, and the tests that take this join both ranks on one
/// thread.
///
/// # Errors
/// What `open_fake_nccl` refuses.
pub fn fake_nccl_collectives(
    digest: [u8; 32],
    counts: Option<u64>,
) -> Result<CudaCollectives, String> {
    let mut c = fake_nccl_for(2, digest, counts)?;
    c.set_first_calls(FirstCalls::none());
    Ok(c)
}

/// **NCCL for a group of `world` fake H100s**, as [`fake_nccl_collectives`], but its joins make the
/// first calls of a served group: each waits for every rank, so the ranks join at the same time.
///
/// # Errors
/// What `open_fake_nccl` refuses: a size without a band table by its number.
pub fn fake_nccl_for(
    world: u32,
    digest: [u8; 32],
    counts: Option<u64>,
) -> Result<CudaCollectives, String> {
    let nccl = |list: &[(&str, &str)]| fake_nccl(digest, list);
    let bands = if world == 4 {
        h100_pins::BANDS_FOUR
    } else {
        h100_pins::BANDS
    };
    coral_backend_cuda::nccl::open_fake_nccl(
        world,
        &h100_pins::TABLES,
        bands,
        "no tuner plug-in: a fake NCCL",
        counts,
        nccl,
    )
    .map_err(|e| format!("{e:?}"))
}

/// The dynamic loader's variables, under any of which a pinned library is refused. `cargo test`
/// sets the first.
const LOADER: [&str; 3] = ["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"];

/// **Whether this test process runs without the loader's variables**, as a pinned library's open
/// needs. If it does not, test `name` runs again without them as a child process, and must pass
/// there: it never skips its body.
///
/// # Errors
/// The child did not start, or test `name` did not run and pass in it: what it printed.
pub fn without_loader_variables(name: &str) -> Result<bool, String> {
    if !LOADER
        .iter()
        .any(|v| std::env::var_os(v).is_some_and(|x| !x.is_empty()))
    {
        return Ok(true);
    }
    let mut child = std::process::Command::new(
        std::env::current_exe().map_err(|e| format!("this binary: {e}"))?,
    );
    child.args([name, "--exact", "--nocapture"]);
    for v in LOADER {
        child.env_remove(v);
    }
    let out = child.output().map_err(|e| format!("the child: {e}"))?;
    let said = [out.stdout, out.stderr]
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .concat();
    if out.status.success() && said.contains("1 passed") {
        Ok(false)
    } else {
        Err(format!("{name} without the loader's variables:\n{said}"))
    }
}

/// [`without_loader_variables`] for a test binary whose tests share what is slow to make: the child
/// runs the whole binary once, and each test here asks for its own verdict in it.
///
/// # Errors
/// The child did not start, or test `name` did not pass in it: what it printed.
pub fn all_without_loader_variables(name: &str) -> Result<bool, String> {
    static CHILD: std::sync::LazyLock<Result<String, String>> = std::sync::LazyLock::new(|| {
        let mut child = std::process::Command::new(
            std::env::current_exe().map_err(|e| format!("this binary: {e}"))?,
        );
        for v in LOADER {
            child.env_remove(v);
        }
        let out = child.output().map_err(|e| format!("the child: {e}"))?;
        Ok([out.stdout, out.stderr]
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .concat())
    });
    if !LOADER
        .iter()
        .any(|v| std::env::var_os(v).is_some_and(|x| !x.is_empty()))
    {
        return Ok(true);
    }
    let said = CHILD.as_ref().map_err(Clone::clone)?;
    if said.lines().any(|l| l == format!("test {name} ... ok")) {
        Ok(false)
    } else {
        // Its own part of what the child printed, when there is one.
        let part = said
            .split(&format!("---- {name} stdout ----"))
            .nth(1)
            .and_then(|s| s.split("\n---- ").next());
        Err(format!(
            "{name} without the loader's variables:\n{}",
            part.unwrap_or(said)
        ))
    }
}
