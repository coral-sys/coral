//! **A server of the H100's on the fake NVIDIA driver**: the shared boot over the target itself,
//! with what `coral_fake_driver::h100_boot` puts in the place of the card and its files. So the
//! boot order, the files that it reads and the plans that it builds are the target's.
//!
//! **The root is its own source file**, compiled into this program (`crate::root`): its `open` and
//! every call of the session run here. Each program that takes this file in names its root and its
//! small model (`crate::small`). A root names its target and takes no other, so here the name
//! `coral_device_h100` is this program's stand-in: the H100's own checks of its files, with the
//! stand-in files' pins, the program's kernels (`crate::H100Kernels`) and the fake device
//! ([`H100Target`]). What does not run is the vendor's call that opens the GPU, and with it the
//! check of the driver's build and of the environment: that is `tests/open_cuda.rs`.
//!
//! `--plant <fault>` breaks one thing of a start that is right ([`FAULTS`]), so that a test sees
//! which step refuses it.
use crate::{root, small};
use coral_backend_cuda::{CudaBackend, CudaGpu, CudaOpener, CudaPendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::h100::llama_in_clusters;
use coral_fake_driver::h100_boot::{ready_with, H100Start};
use coral_fake_driver::startup::NoCollectives;
use coral_fake_driver::stand_in::{other_code, OverStandIns, StandIn};
use coral_backend_gpu_init::Pins;
use coral_driver_ffi::{CoreSyms, GetEdges};
use coral_ffi_fakes::graph::plant_lost_cluster;
use coral_ffi_fakes::test_support::{address as address_of, write_address};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_backend_gpu_init::target::CheckedDeviceFiles;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::data::{DeviceKindWire, LaunchWire};
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_server_command::{run, run_as_served};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_server_startup::policy::SchedulingPolicy;
use coral_server_startup::{LoadedSession, NoSession, UntestedDriver, UntestedDriverStart};
use real_h100::H100Vendor;
use std::ffi::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// The faults, each by what it breaks. `starts_h100.rs` has the words of the step that refuses it.
pub const FAULTS: [&str; 16] = [
    "config",
    "plans",
    "file",
    "manifest",
    "object",
    "table",
    "library",
    "contract",
    "undeclared",
    "plan",
    "access",
    "weight",
    "code",
    "algorithm",
    "memory",
    "edges",
];
/// Those of a server that listens: a step whose wait fails, and a GPU that does not come to rest.
pub const FAULTS_SERVING: [&str; 2] = ["step", "rest"];
/// That of a start on several GPUs: [`FULL`] has room for small buffers alone.
pub const FAULT_OF_ONE: &str = "room";

/// The fault of this start.
static PLANT: OnceLock<String> = OnceLock::new();

fn planted(fault: &str) -> bool {
    PLANT.get().is_some_and(|f| f == fault)
}

/// The stand-ins that this process opens.
static MADE: OnceLock<StandIn> = OnceLock::new();

/// What this start lacks that a served one has.
#[derive(Default)]
struct Lacks {
    /// The flag of a start for tests.
    flag: bool,
    /// The flag and what a build for tests knows of it: the start is made as a served build makes
    /// it.
    test_build: bool,
}
static LACKS: OnceLock<Lacks> = OnceLock::new();

type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<CudaGpu, String>;
type Fake = FakeTarget<H100Vendor, Make, NoCollectives>;

/// **The H100 as the root names it, on the fake GPU.** It is given the real pins, which no stand-in
/// file matches, and checks the files against theirs.
pub struct H100Target {
    _real: Pins,
}

impl H100Target {
    /// As `coral_device_h100::H100Target::pinned`.
    pub const fn pinned(pins: Pins) -> Self {
        H100Target { _real: pins }
    }

    /// As `coral_device_h100::H100Target::with_untested_driver`: no driver opens here in either
    /// case.
    pub const fn with_untested_driver(pins: Pins) -> Self {
        Self::pinned(pins)
    }

    fn fake() -> Result<Fake, TargetRefused> {
        let made = MADE.get().ok_or(TargetRefused::Device {
            why: "no stand-in was made".into(),
            held: None,
        })?;
        let target = real_h100::H100Target::pinned(made.pins());
        // For several GPUs: the pinned library by its digest, under the settings of so many ranks.
        // One GPU never asks.
        let collectives: NoCollectives =
            |ranks, _| coral_fake_driver::fake_nccl_for(ranks, real_h100::pins::NCCL, None);
        Ok(FakeTarget {
            target,
            device,
            collectives,
        })
    }
}

impl ServedTarget for H100Target {
    type B = CudaBackend;
    type Comm = SimtComm;
    type Opener = CudaOpener;
    type Join = CudaPendingGroupJoin;
    type Files = CheckedDeviceFiles;

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<(CheckedDeviceFiles, Vec<NamedDigest>), TargetRefused> {
        Self::fake()?.check(given, at)
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        secs: u32,
    ) -> Result<Vec<CudaOpener>, TargetRefused> {
        Self::fake()?.openers(f, d, at, secs)
    }

    fn has_code(b: &CudaBackend, l: &LaunchData) -> bool {
        Fake::has_code(b, l)
    }
}

/// cudaErrorLaunchFailure, and cudaErrorMemoryAllocation.
const LOST: c_int = 719;
const NO_MEMORY: c_int = 2;
/// cudaErrorNotReady.
const NOT_READY: c_int = 600;
/// What each later wait for a step gives, and each for a stream. 0: it ended well.
static STEP: AtomicI32 = AtomicI32::new(0);
static STREAM: AtomicI32 = AtomicI32::new(0);

/// While a file of this name is there, no step ends.
static HOLD: OnceLock<String> = OnceLock::new();

fn held() -> bool {
    HOLD.get().is_some_and(|file| Path::new(file).exists())
}

/// The wait for a step, which ends once nobody holds it.
extern "C" fn step(_: *mut c_void) -> c_int {
    while held() {
        std::thread::sleep(Duration::from_millis(2));
    }
    STEP.load(Ordering::SeqCst)
}

/// Whether a step has ended.
extern "C" fn ended(_: *mut c_void) -> c_int {
    if held() {
        return NOT_READY;
    }
    STEP.load(Ordering::SeqCst)
}

extern "C" fn stream(_: *mut c_void) -> c_int {
    STREAM.load(Ordering::SeqCst)
}

/// A GPU without free memory.
extern "C" fn no_memory(_: *mut *mut c_void, _: usize) -> c_int {
    NO_MEMORY
}

/// The GPU that is short of memory under [`FAULT_OF_ONE`], not the first, so that others have given
/// theirs by then, and the least buffer that it refuses: more than the first calls of a group ask
/// for, less than a layer's weights.
const FULL: i32 = 2;
const NO_ROOM_FOR: usize = 1 << 28;
type Malloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
static MALLOC: OnceLock<Malloc> = OnceLock::new();

/// A GPU whose memory another process has, but for some.
unsafe extern "C" fn little_memory(at: *mut *mut c_void, bytes: usize) -> c_int {
    match MALLOC.get() {
        // SAFETY: the runtime's own call, handed on as it came.
        Some(malloc) if bytes < NO_ROOM_FOR => unsafe { malloc(at, bytes) },
        _ => NO_MEMORY,
    }
}

/// A graph that lists no edge, so nothing in it orders its launches.
unsafe extern "C" fn no_edges(
    _: *mut c_void,
    _: *mut *mut c_void,
    _: *mut *mut c_void,
    _: *mut c_void,
    n: *mut usize,
) -> c_int {
    // SAFETY: the runtime passes one writable number.
    unsafe { *n = 0 };
    0
}

/// What a start with a kernel for a cluster of two blocks is: its launches are `whole` clusters, or
/// only `part` of one, or whole and one captured node has `lost` it.
pub const CLUSTERS: [&str; 3] = ["whole", "part", "lost"];
static CLUSTER: OnceLock<String> = OnceLock::new();

/// The most tokens of a step with a prompt while somebody writes, by [`AtMost`] in the target's
/// place. `None`: the target's own policy.
static MOST_BESIDE_ANSWERS: OnceLock<u32> = OnceLock::new();

/// By arrival, with the bound of this start.
struct AtMost;

impl SchedulingPolicy for AtMost {
    fn describe(&self) -> Vec<String> {
        vec![format!(
            "a step with prompt tokens while answers are being written: at most {:?} tokens",
            MOST_BESIDE_ANSWERS.get()
        )]
    }
    fn most_beside_answers(&self, _: usize) -> Option<u32> {
        MOST_BESIDE_ANSWERS.get().copied()
    }
}

/// The driver of this start's machine, for `--allow-untested-driver`: `tested`, `old`, or the
/// version of one that is on no list. `None`: the target's own look.
static DRIVER: OnceLock<String> = OnceLock::new();

/// The made-up machine that this process runs on, of eight GPUs. `None`: one of its own.
static MACHINE: OnceLock<u64> = OnceLock::new();

/// `cudaDeviceGetPCIBusId` on [`MACHINE`]: the same GPU has one address in every process that is on
/// it.
unsafe extern "C" fn address(text: *mut c_char, len: c_int, device: c_int) -> c_int {
    let machine = MACHINE.get().copied().unwrap_or_default();
    // SAFETY: the runtime passes `len` writable bytes.
    unsafe { write_address(text, len, &address_of(machine, device)) }
}

/// What stands in front of the driver's entry points in this start, after all else.
pub static IN_FRONT: OnceLock<fn(&mut CoreSyms)> = OnceLock::new();

/// The driver's entry points as this start's fault leaves them.
fn edited(s: &mut CoreSyms) {
    if MACHINE.get().is_some() {
        s.pci_bus_id = address;
    }
    // A GPU that takes time answers its waits itself.
    if !coral_ffi_fakes::host_time::on() {
        (s.event_synchronize, s.event_query, s.stream_synchronize) = (step, ended, stream);
    }
    if planted("memory") {
        s.malloc = no_memory;
    }
    if planted("edges") {
        s.graph_get_edges = GetEdges::WithData(no_edges);
    }
    if let Some(edit) = IN_FRONT.get() {
        edit(s);
    }
}

/// Those of [`FULL`].
fn edited_full(s: &mut CoreSyms) {
    edited(s);
    s.malloc = if MALLOC.set(s.malloc).is_ok() {
        little_memory
    } else {
        no_memory
    };
}

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<CudaGpu, String> {
    coral_fake_driver::register_kernels_on(ordinal, kernels);
    let edit = if ordinal == FULL && planted(FAULT_OF_ONE) {
        edited_full
    } else {
        edited
    };
    coral_fake_driver::fake_cuda_device_edited(
        ordinal,
        matrix.first().map(|f| (f.1.as_slice(), f.2)),
        edit,
    )
}

/// The root's startup and session as the target's own `session.rs` takes them, over the files that
/// the boot read: the launches are named after the stand-ins, with their contracts on the target's
/// list.
#[allow(
    clippy::result_large_err,
    reason = "the signature is the target's own (`OpenRoot`)"
)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "indices into lists in memory, on a 64-bit host"
)]
fn open(
    mut config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let made = MADE.get().ok_or(NoSession::Stopped)?;
    if !planted("algorithm") {
        made.accept();
    }
    made.rename(&mut config.plan);
    if planted("access") {
        // The first buffer that a kernel of the first plan writes has one byte, and the kernel
        // writes as much as ever.
        let (devices, contracts) = (&config.plan.devices, &config.plan.contracts);
        let on_gpu = |l: &LaunchWire| {
            l.peer.is_none()
                && matches!(
                    devices[l.device as usize].kind,
                    DeviceKindWire::Device { .. }
                )
        };
        let plan = &mut config.plan.plans[0];
        let run = plan.units.iter().map(|u| &contracts[u.contract.0 as usize]);
        let mut kernels = run
            .flat_map(|c| &c.events)
            .filter(|e| e.launches.iter().all(on_gpu));
        let cell = kernels
            .find_map(|e| e.writes.first()?.cells.first())
            .ok_or(NoSession::Stopped)?;
        let at = &plan.frame.buffers[cell.buffer.0 as usize];
        let tile = &mut plan.frame.allocs[at.alloc as usize].tiles[at.first as usize];
        (tile.constant, tile.terms) = (1, vec![]);
    }
    if planted("plan") {
        // The last unit of the first plan, which gives the step's words.
        config.plan.plans[0].units.pop();
    }
    if planted("undeclared") {
        // The first kernel of the plans by a name that is not in the card's table.
        if let Some(o) = config.declaration_origins.iter_mut().flatten().next() {
            o.name = "a_kernel_of_no_card".to_string();
        }
    }
    let right = crate::H100Kernels::declare(made, &mut config);
    let done = right.and_then(|()| {
        if planted("contract") {
            other_code(&mut config.plan, None)
        } else {
            Ok(())
        }
    });
    done.map_err(|why| {
        eprintln!("the server on the fake H100: the kernels: {why}");
        NoSession::Stopped
    })?;
    if planted("code") {
        // The code of one kernel that the plans launch.
        for g in config.files.iter_mut().filter(|g| g.name == "code objects") {
            g.files.retain(|f| f.name != format!("{WRITE}.cubin"));
        }
    }
    let mut opened = root::open(config).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::Refused { why, closed }
    })?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened.running(session).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::NotStarted {
            why,
            closed: closed.map(|_closed| ()),
        }
    })?;
    STEP.store(if planted("step") { LOST } else { 0 }, Ordering::SeqCst);
    STREAM.store(if planted("rest") { LOST } else { 0 }, Ordering::SeqCst);
    Ok(LoadedSession::new(running, root::a_step_is_late).holding(move || files.give_back_one()))
}

/// An open that does not take this machine's driver.
#[allow(
    clippy::result_large_err,
    reason = "the signature is the target's own (`OpenRoot`)"
)]
fn not_on_the_list(
    _: OpenConfig,
    _: SessionConfig,
    _: Option<u64>,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    Err(NoSession::Stopped)
}

/// The write into a page that the plans launch.
const WRITE: &str = "vllm_kv_write_flash_bf16_b512";

/// The first file of `dir`, by name.
fn first(dir: &Path) -> Result<std::path::PathBuf, String> {
    let files = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    files
        .filter_map(Result::ok)
        .map(|f| f.path())
        .min()
        .ok_or(format!("{}: no file", dir.display()))
}

/// Breaks the file on the disk that this start's fault names, once everything is pinned: a byte
/// more, or no file.
fn spoil(dir: &Path) -> Result<(), String> {
    let more = |path: &Path| -> Result<(), String> {
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut bytes = std::fs::read(path).map_err(at)?;
        bytes.push(b' ');
        std::fs::write(path, bytes).map_err(at)
    };
    match PLANT.get().map(String::as_str) {
        Some("config") => more(&dir.join("checkpoint/config.json")),
        Some("file") => {
            let gone = first(&dir.join("table/fake/structs"))?;
            std::fs::remove_file(&gone).map_err(|e| format!("{}: {e}", gone.display()))
        }
        Some("manifest") => more(&first(&dir.join("table/fake/kernels"))?),
        Some("object") => more(&first(&dir.join("objects"))?),
        Some("table") => more(&first(&dir.join("table/fake/structs"))?),
        Some("library") => more(&first(&dir.join("cublaslt"))?),
        Some("weight") => {
            // A bit of the last byte: the file keeps its size.
            let file = dir.join("checkpoint/000.safetensors");
            let at = |e: std::io::Error| format!("{}: {e}", file.display());
            let mut bytes = std::fs::read(&file).map_err(at)?;
            *bytes.last_mut().ok_or("an empty weight")? ^= 1;
            std::fs::write(&file, bytes).map_err(at)
        }
        _ => Ok(()),
    }
}

/// Makes the inputs in the empty directory `dir`, runs `coral pin h100` and `coral serve h100` on
/// them, and gives the exit code.
fn serve_in(dir: &Path, more: &[String]) -> Result<i32, String> {
    let of = match CLUSTER.get().map(String::as_str) {
        None => small()?,
        Some(how) => {
            if how == "lost" {
                plant_lost_cluster();
            }
            llama_in_clusters(how != "part")?
        }
    };
    let H100Start {
        made,
        mut target,
        mut args,
    } = ready_with(dir, "127.0.0.1:0", open, of)?;
    MADE.set(made)
        .map_err(|_| "the stand-ins were made before")?;
    if MOST_BESIDE_ANSWERS.get().is_some() {
        target.policy = || Box::new(AtMost);
    }
    spoil(dir)?;
    if planted("plans") {
        // The H100's catalog without its attention.
        target.catalog = || {
            let mut c = coral_fake_driver::h100::catalog();
            c.entries.retain(|e| !e.id.contains("fa3"));
            c
        };
    }
    if let Some(running) = DRIVER.get() {
        target.card.root.untested_driver = Some(UntestedDriverStart {
            unlisted: || match DRIVER.get().map(String::as_str) {
                Some("tested") | None => Ok(None),
                Some("old") => Err("driver 570.211.01 is below 580".to_string()),
                Some(version) => Ok(Some(version.to_string())),
            },
            open,
            opened: || {
                let version = DRIVER.get().filter(|d| *d != "tested")?.clone();
                let files = vec![("/driver/libcuda.so.1".to_string(), [0xab; 32])];
                Some(UntestedDriver {
                    version,
                    files,
                    unchecked: vec![],
                })
            },
        });
        if running != "tested" {
            // Without the word the driver's list refuses this machine, as its binding does.
            target.card.root.open = not_on_the_list;
        }
    }
    let lacks = LACKS.get_or_init(Lacks::default);
    target.stand_ins = &[
        "the fake NVIDIA driver, in the H100's place",
        <crate::H100Kernels as OverStandIns>::WHAT,
    ];
    if lacks.test_build {
        // What stands in for the card and the files is this program itself, and no part of what is
        // asked here.
        target.stand_ins = &[];
    }
    if lacks.flag || lacks.test_build {
        args.retain(|a| Some(a.as_str()) != coral_server_command::FLAG);
    }
    args.extend_from_slice(more);
    let run = if lacks.test_build { run_as_served } else { run };
    run(&args, &[&target], &mut std::io::stdout()).map_err(|e| e.to_string())
}

/// **The server's process**, of `[--plant <fault>] [--machine <n>] [--cluster whole|part|lost]
/// [--flag off] [--driver <version>] [--as-served yes] [--hold <file>] [--most-beside-answers <n>]
/// [option of coral serve]..`: the fault of this start, the made-up machine that it shares with
/// others, what it [`Lacks`], the bound of [`AtMost`], and the file that holds its steps while it
/// is there. Gives its exit code.
pub fn serve(words: &[String]) -> Result<i32, String> {
    let mut more = vec![];
    let mut lacks = Lacks::default();
    for pair in words.chunks(2) {
        match pair {
            [name, fault] if name == "--plant" => {
                if !FAULTS
                    .iter()
                    .chain(&FAULTS_SERVING)
                    .chain([&FAULT_OF_ONE])
                    .any(|f| f == fault)
                {
                    return Err(format!(
                        "--plant {fault}: one of {}, {}, {FAULT_OF_ONE}",
                        FAULTS.join(", "),
                        FAULTS_SERVING.join(", ")
                    ));
                }
                PLANT.set(fault.clone()).map_err(|_| "one fault a start")?;
            }
            [name, n] if name == "--machine" => {
                MACHINE
                    .set(n.parse().map_err(|_| "--machine: a number")?)
                    .map_err(|_| "one machine a start")?;
            }
            [name, n] if name == "--most-beside-answers" => {
                let n = n.parse().map_err(|_| "--most-beside-answers: a number")?;
                MOST_BESIDE_ANSWERS
                    .set(n)
                    .map_err(|_| "one bound a start")?;
            }
            [name, how] if name == "--cluster" && CLUSTERS.contains(&how.as_str()) => {
                CLUSTER
                    .set(how.clone())
                    .map_err(|_| "one kernel for a cluster a start")?;
            }
            [name, file] if name == "--hold" => {
                HOLD.set(file.clone()).map_err(|_| "one hold a start")?
            }
            [name, driver] if name == "--driver" => DRIVER
                .set(driver.clone())
                .map_err(|_| "one driver a start")?,
            [name, _] if name == "--flag" => lacks.flag = true,
            [name, _] if name == "--as-served" => lacks.test_build = true,
            _ => more.extend_from_slice(pair),
        }
    }
    LACKS.set(lacks).map_err(|_| "one start a process")?;
    let dir = std::env::temp_dir().join(format!("coral-fake-serve-h100-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let code = serve_in(&dir, &more);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    code
}
