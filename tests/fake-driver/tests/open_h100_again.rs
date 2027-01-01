//! **A second open of the same H100 in one process**, on the fake NVIDIA driver (compiled only with
//! `--cfg coral_fake_driver`): the small Llama that `coral serve h100` opens there
//! (`coral_fake_driver::h100_boot`), its weights loaded, its graphs captured, closed with no step
//! taken.
//!
//! After a clean close the GPU opens, loads and captures again, and every buffer was freed. After a
//! close in which one kind of vendor call failed, the process holds the GPU to its end: a second
//! open is refused by that name before it allocates anything. Not all of those closes say that they
//! failed: a buffer that the driver does not free, and a stream that it does not destroy, are told
//! by the claim alone.
//!
//! It shows our calls and their order. It says nothing about what a real driver leaves on a GPU
//! after such a failure.
#![cfg(coral_fake_driver)]
use coral_backend_cuda::CudaGpu;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::stand_in::declare;
use coral_backend_gpu_init::Pins;
use coral_fake_driver::h100_boot::{ready_in, H100Start};
use coral_fake_driver::startup::{open_as_root, NoCollectives, SessionOn};
use coral_fake_driver::{fake_cuda_device_edited, register_kernels};
use coral_driver_ffi::CoreSyms;
use coral_ffi_fakes::cuda;
use coral_device_h100::{H100Target, H100Vendor};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, OpenedWith, SessionConfig};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_server_worker::wire::{FaultWire, ServerEndReason};
use coral_runtime_serving::{page_sizes, MultiGpuLimits, TargetNotOpened, TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_server_startup::{LoadedSession, NoSession};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering::SeqCst};
use std::sync::{LazyLock, Mutex, PoisonError};

/// The planted code: cudaErrorLaunchFailure.
const LOST: c_int = 719;

/// What a kind of vendor call gives from now on; 0: what the fake gives.
struct Planted(AtomicI32);

impl Planted {
    fn or(&self, real: impl FnOnce() -> c_int) -> c_int {
        match self.0.load(SeqCst) {
            0 => real(),
            code => code,
        }
    }
}
static WAITS: Planted = Planted(AtomicI32::new(0));
static FREES: Planted = Planted(AtomicI32::new(0));
static GRAPHS: Planted = Planted(AtomicI32::new(0));
static STREAMS: Planted = Planted(AtomicI32::new(0));
/// The GPU's buffers that were made, and those that were freed.
static MADE: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);

extern "C" fn stream_wait(s: *mut c_void) -> c_int {
    // SAFETY: the fake's own function, with the argument it was called with.
    WAITS.or(|| unsafe { (cuda::recording_syms().stream_synchronize)(s) })
}
extern "C" fn event_wait(e: *mut c_void) -> c_int {
    // SAFETY: as above.
    WAITS.or(|| unsafe { (cuda::recording_syms().event_synchronize)(e) })
}
extern "C" fn event_query(e: *mut c_void) -> c_int {
    // SAFETY: as above.
    WAITS.or(|| unsafe { (cuda::recording_syms().event_query)(e) })
}
extern "C" fn stream_destroy(s: *mut c_void) -> c_int {
    // SAFETY: as above.
    STREAMS.or(|| unsafe { (cuda::recording_syms().stream_destroy)(s) })
}
extern "C" fn graph_exec_destroy(g: *mut c_void) -> c_int {
    // SAFETY: as above.
    GRAPHS.or(|| unsafe { (cuda::recording_syms().graph_exec_destroy)(g) })
}
extern "C" fn malloc(p: *mut *mut c_void, n: usize) -> c_int {
    MADE.fetch_add(1, SeqCst);
    // SAFETY: as above.
    unsafe { (cuda::recording_syms().malloc)(p, n) }
}
extern "C" fn free(p: *mut c_void) -> c_int {
    FREES.or(|| {
        FREED.fetch_add(1, SeqCst);
        // SAFETY: as above.
        unsafe { (cuda::recording_syms().free)(p) }
    })
}

fn edit(s: &mut CoreSyms) {
    (s.stream_synchronize, s.event_synchronize, s.event_query) =
        (stream_wait, event_wait, event_query);
    (s.stream_destroy, s.graph_exec_destroy, s.malloc, s.free) =
        (stream_destroy, graph_exec_destroy, malloc, free);
}

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<CudaGpu, String> {
    register_kernels(kernels);
    fake_cuda_device_edited(ordinal, matrix.first().map(|f| (f.1.as_slice(), f.2)), edit)
}
type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<CudaGpu, String>;

/// What the server's boot gives startup.
static GIVEN: Mutex<Option<(OpenConfig, SessionConfig)>> = Mutex::new(None);

#[allow(clippy::result_large_err, reason = "the boot's own type of a startup")]
fn keep(
    c: OpenConfig,
    s: SessionConfig,
    _: Option<u64>,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    *GIVEN.lock().unwrap_or_else(PoisonError::into_inner) = Some((c, s));
    Err(NoSession::Stopped)
}

/// What `coral serve h100` opens for the small Llama on the stand-in files, and their pins.
static RIGHT: LazyLock<Result<(OpenConfig, SessionConfig, Pins), String>> = LazyLock::new(|| {
    let dir = std::env::temp_dir().join(format!("coral-h100-again-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let booted =
        ready_in(&dir, "127.0.0.1:0", keep).and_then(|H100Start { made, target, args }| {
            let mut out = vec![];
            coral_server_command::run(&args, &[&target], &mut out).map_err(|e| e.to_string())?;
            let given = GIVEN.lock().unwrap_or_else(PoisonError::into_inner).take();
            let (mut c, s) = given.ok_or_else(|| String::from_utf8_lossy(&out).into_owned())?;
            made.accept();
            made.rename(&mut c.plan);
            declare(&mut c)?;
            Ok((c, s, made.pins()))
        });
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    booted
});

/// The planted codes and the counts are the process's: one test at a time.
static ALONE: Mutex<()> = Mutex::new(());

/// The H100's own target on the devices of this test.
type Fake = FakeTarget<H100Vendor, Make, NoCollectives>;

/// What startup refused, and whether the GPUs that it had opened came to rest.
type Refused = (OpenRefusedWire, Result<(), FaultWire>);

/// `Err`: startup's refusal.
fn open() -> Result<Result<SessionOn<Fake>, Refused>, String> {
    let (c, _, by) = RIGHT.as_ref().map_err(Clone::clone)?;
    let target = H100Target::pinned(Pins {
        collective_library: None,
        ..*by
    });
    let collectives: NoCollectives =
        |ranks, _| Err(format!("no collective library for {ranks} ranks"));
    Ok(open_as_root(
        c.clone(),
        FakeTarget {
            target,
            device: device as Make,
            collectives,
        },
    )
    .map_err(TargetNotOpened::into_parts))
}

/// What a session came to that was opened, loaded and closed.
struct Closed {
    /// Whether the close said that the devices came to rest.
    at_rest: bool,
    /// The GPU's buffers that it made, and those that were freed.
    made: usize,
    freed: usize,
}

/// Opens the GPU, starts the session and closes it, with `fails` failing from the start of the
/// close to its end.
fn cycle(fails: Option<&Planted>) -> Result<Closed, String> {
    let before = (MADE.load(SeqCst), FREED.load(SeqCst));
    let opened = open()?.map_err(|why| format!("{why:?}"))?;
    let session = RIGHT.as_ref().map_err(Clone::clone)?.1.clone();
    let size = |x: u64| usize::try_from(x).map_err(|e| e.to_string());
    let (_, page_rows) =
        page_sizes(&session).ok_or("a session has a store that keeps all pages")?;
    let cache = RadixConfig::try_new(size(page_rows)?, 4).ok();
    let running = opened.running::<RadixCache>(
        session,
        TensorCodec::Int(WordKindData::U32),
        cache,
        MultiGpuLimits {
            depth: 1,
            feed: false,
        },
    );
    let mut s =
        running.map_err(|n| format!("no session: {:?}; its close: {:?}", n.why, n.closed.err()))?;
    s.shutdown(ServerEndReason::Stopped);
    fails.iter().for_each(|p| p.0.store(LOST, SeqCst));
    let closed = s.close();
    fails.iter().for_each(|p| p.0.store(0, SeqCst));
    let at_rest = match closed {
        Ok(_) => true,
        Err(FaultWire::Device { .. }) => false,
        Err(other) => return Err(format!("the close: {other:?}")),
    };
    Ok(Closed {
        at_rest,
        made: MADE.load(SeqCst) - before.0,
        freed: FREED.load(SeqCst) - before.1,
    })
}

/// The GPU is refused as one that is held, and nothing is allocated on it.
fn held() -> Result<(), String> {
    let made = MADE.load(SeqCst);
    match open()?.err() {
        Some((OpenRefusedWire::Device { why }, Ok(())))
            if why.contains("GpuNotClaimed") && why.contains("Held") => {}
        other => return Err(format!("a second open is not refused as held: {other:?}")),
    }
    match MADE.load(SeqCst) - made {
        0 => Ok(()),
        n => Err(format!("a refused open allocated {n} buffers")),
    }
}

/// Control: while a session has the GPU, a second open is refused.
#[test]
fn after_a_clean_close_the_gpu_opens_again() -> Result<(), String> {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let first = open()?.map_err(|why| format!("{why:?}"))?;
    held()?;
    first
        .close()
        .map_err(|f| format!("the close of a session that never ran: {f:?}"))?;
    for nth in ["first", "second"] {
        let Closed {
            at_rest,
            made,
            freed,
        } = cycle(None).map_err(|why| format!("the {nth} session: {why}"))?;
        assert!(
            at_rest && made > 0 && made == freed,
            "the {nth} session: at rest {at_rest}, made {made}, freed {freed}"
        );
    }
    Ok(())
}

/// Each kind of failure on a thread of its own, as a thread has fake GPUs of its own: what one
/// keeps, no other asks for.
#[test]
fn after_a_close_that_failed_the_gpu_does_not_open_again() -> Result<(), String> {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    // Whether the close says that the devices rest, and whether the buffers are freed: with work or
    // a graph that may still be there, none is.
    let kinds = [
        ("a wait for the GPU", &WAITS, false, false),
        ("the end of a graph", &GRAPHS, false, false),
        ("the end of a stream", &STREAMS, true, true),
        ("the free of a buffer", &FREES, true, false),
    ];
    let mut wrong = vec![];
    for (what, fails, at_rest, frees) in kinds {
        let run = move || -> Result<(), String> {
            let c = cycle(Some(fails))?;
            if c.made == 0 || (c.at_rest, c.freed) != (at_rest, if frees { c.made } else { 0 }) {
                return Err(format!(
                    "at rest {}, made {}, freed {}",
                    c.at_rest, c.made, c.freed
                ));
            }
            // The driver is well again, and the GPU stays held.
            held()
        };
        match std::thread::spawn(run).join() {
            Ok(Ok(())) => {}
            Ok(Err(why)) => wrong.push(format!("{what}: {why}")),
            Err(_) => wrong.push(format!("{what}: it panicked")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
}
