//! Llama on the MI210 over the fake GPU, with one step of a request in each record
//! ([`A_STEP_EACH`]), and the command line that runs it.
use coral_backend_hip::HipGpu;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::startup::open_on_fake;
use coral_fake_driver::small::{self, SmallModel, A_STEP_EACH};
use coral_fake_driver::stand_in::{declare, list, StandIn};
use coral_driver_ffi::ERR_NOT_READY;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::open::{HostCopyQueue, NamedFile, OpenConfig};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_server_worker::live_for;
use coral_server_worker::wire::PlanLimits;
use coral_server_command::{
    run, HashOf, NotServed, ServeTarget, Options, Output, Pinned, OpenedServer, Say, TableFile,
};
use coral_runtime_serving::{MultiGpuLimits, TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_server_startup::{Application, Batching, Card, LoadedSession, NoSession, Setup};
use std::ffi::{c_int, c_void};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// The published settings, with every layer.
const CONFIG: &str = include_str!("../../../../../std/models/configs/llama31_8b.config.json");

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<HipGpu, String> {
    coral_fake_driver::register_kernels(kernels);
    let mut dev = coral_fake_driver::fake_device_edited(ordinal, matrix, |s| {
        (s.stream_synchronize, s.event_synchronize, s.event_query) = (wait, held, wait);
        if NO_KERNEL.load(Ordering::SeqCst) {
            s.module_load_data = no_kernel;
        }
    })?;
    if HOLD.get().is_some() {
        dev.set_step_limit(HELD_LIMIT);
    }
    if SHORT_DRAIN.load(Ordering::SeqCst) {
        dev.set_drain_limit(Duration::from_millis(200));
    }
    Ok(dev)
}

/// What every wait for the fake GPU gives from now on. 0: its work is done.
static WAITS: AtomicI32 = AtomicI32::new(0);

extern "C" fn wait(_: *mut c_void) -> c_int {
    WAITS.load(Ordering::SeqCst)
}

/// While a file of this name is there, no step ends.
static HOLD: OnceLock<String> = OnceLock::new();
/// The limit of a step then.
const HELD_LIMIT: Duration = Duration::from_millis(300);

/// The wait for a step, which ends once the file is gone.
extern "C" fn held(event: *mut c_void) -> c_int {
    while HOLD.get().is_some_and(|file| Path::new(file).exists()) {
        std::thread::sleep(Duration::from_millis(2));
    }
    wait(event)
}

/// Whether the GPU refuses every kernel, so that startup is refused once the GPU is open.
static NO_KERNEL: AtomicBool = AtomicBool::new(false);

unsafe extern "C" fn no_kernel(_: *mut *mut c_void, _: *const c_void) -> c_int {
    200
}

/// Whether a drain gives up after a short time.
static SHORT_DRAIN: AtomicBool = AtomicBool::new(false);

/// When the fake GPU gets stuck, and how: from there on it does not come to rest.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stuck {
    /// While startup is refused: every wait for it fails.
    Refused,
    /// While startup is refused: its work is never done, so the drain passes its limit.
    RefusedLate,
    /// Before the weights are loaded: every wait for it fails.
    Startup,
    /// When the server is about to listen: its work is never done, so the drain passes its limit.
    Serving,
    /// When the server is about to listen: every wait gives 700 from then on, as every call of the
    /// process does once a GPU touched memory that is not mapped.
    Lost,
}

impl Stuck {
    fn begin(self) {
        let status = match self {
            Stuck::Refused | Stuck::Startup => 999,
            Stuck::Lost => 700,
            Stuck::RefusedLate | Stuck::Serving => i32::try_from(ERR_NOT_READY).unwrap_or(999),
        };
        WAITS.store(status, Ordering::SeqCst);
    }
}

/// **A library whose exit code waits for a GPU that never comes to rest**: it says so on standard
/// output and does not return. A vendor's library may have such code; whether one does was not
/// tried on a card.
fn load_a_library_that_never_ends() -> Result<(), String> {
    extern "C" {
        fn atexit(at_exit: extern "C" fn()) -> c_int;
    }
    extern "C" fn never() {
        // The test that waits for the line finds out if it is not there.
        let _said = writeln!(
            std::io::stdout(),
            "stand-in: a library's exit code waits for the GPU"
        );
        loop {
            std::thread::park();
        }
    }
    // SAFETY: a function of the C signature, which lives as long as the program.
    match unsafe { atexit(never) } {
        0 => Ok(()),
        _ => Err("atexit refused".to_string()),
    }
}

/// The published configuration with one of its 32 layers. The target makes the served plans from it
/// before the small model is opened. They name the same kernels as those of all layers, and nothing
/// else here reads them.
fn one_layer() -> Result<String, String> {
    let all = r#""num_hidden_layers":32"#;
    if CONFIG.matches(all).count() != 1 {
        return Err(format!(
            "the published configuration does not say {all} once"
        ));
    }
    Ok(CONFIG.replace(all, r#""num_hidden_layers":1"#))
}

/// The small model's `config.json` as a frontend may read it: the end of a text is one of its own
/// tokens.
fn small_config() -> Result<Vec<u8>, String> {
    let text = small::text_of(1)?;
    let end = r#""eos_token_id":128001"#;
    if text.matches(end).count() != 1 {
        return Err(format!(
            "the published configuration does not say {end} once"
        ));
    }
    Ok(text
        .replace(end, &format!(r#""eos_token_id":{}"#, small::VOCAB - 1))
        .into_bytes())
}

/// Llama on the MI210 with one step of a request in each record, but that it has 1 TiB of host
/// memory whatever this machine has.
const ROOMY: Application = Application {
    card: Card {
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        ..A_STEP_EACH.card
    },
    ..A_STEP_EACH
};

/// Llama on the MI210, under the rule that keeps one step of a request in each record, with the
/// fake in the GPU's place. It reads its own config, whose files it opens, and in place of that
/// model, which has no weights here, it opens and serves the small one
/// (`coral_fake_driver::small`), through startup's fake entry.
struct Fake {
    made: StandIn,
    /// How long a request waits to be served; `None`: as long as at the target.
    wait: Option<Duration>,
    /// It serves only once this file is there: a test does something first, after every line of
    /// startup.
    after: Option<String>,
    /// When its GPU gets stuck; `None`: never.
    stuck: Option<Stuck>,
}

impl ServeTarget for Fake {
    fn name(&self) -> &'static str {
        A_STEP_EACH.name()
    }
    /// Its own, whatever the target has: so it is a test build always.
    fn stand_ins(&self) -> &'static [&'static str] {
        &[
            "the recording fake GPU, in the MI210's place",
            "kernels declared by the plans' own contracts, and weights of zeros",
        ]
    }
    fn rules(&self) -> Vec<&'static str> {
        A_STEP_EACH.rules()
    }
    fn options(&self) -> Vec<&'static str> {
        A_STEP_EACH.options()
    }
    fn switches(&self) -> Vec<String> {
        A_STEP_EACH.switches()
    }
    fn find_device(&self, _: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
        for line in [
            "checkpoint: Llama 3.1 8B's configuration, and no weights",
            "opened model: Llama 3.1 cut to one layer and small widths, its weights zeros, its plans at widths no kernel has",
            "code objects: every file holds a metadata note only, under a pin of its own",
            "ROCm closure: every file is a line of text, under a pin of its own",
            "hipBLASLt files: every file is a line of text, under a pin of its own",
            "plans: each launch names its stand-in's digest, and the kernels are declared from them",
        ] {
            say(&format!("stand-in input: {line}"));
        }
        say("stand-in device: the recording fake GPU; nothing here is evidence about a kernel");
        Ok(())
    }
    fn sha256(&self) -> HashOf {
        A_STEP_EACH.sha256()
    }
    fn file_digest(&self) -> HashOf {
        A_STEP_EACH.file_digest()
    }
    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String> {
        A_STEP_EACH.tables(dir)
    }
    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        let Setup {
            open: served,
            batching,
            host_cache_sizes,
            ..
        } = ROOMY.prepared(checkpoint, options, say)?;
        let SmallModel {
            mut open,
            mut session,
            classes,
            picks,
            ..
        } = small::all_of_one_layer(&self.made)?;
        session.request_slots = batching.slots;
        session.max_live_requests = live_for(REQUESTS) as u64;
        declare(&mut open)?;
        if let Some(s @ (Stuck::Refused | Stuck::RefusedLate)) = self.stuck {
            s.begin();
        }
        let gpus = open.devices.clone();
        let opened = open_on_fake(
            OpenConfig {
                files: served.files,
                ..open
            },
            self.made.pins(),
            device as fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>,
        );
        let mut opened = opened.map_err(|n| {
            let (why, closed) = n.into_parts();
            A_STEP_EACH.no_session(NoSession::Refused { why, closed }, &gpus, &host_cache_sizes)
        })?;
        let with = opened
            .opened_with()
            .ok_or("the MI210 stopped as it opened")?;
        let copies_have_own_queue = with.copies == HostCopyQueue::Own;
        A_STEP_EACH.opened_lines(with).iter().for_each(|l| say(l));
        let size = |n: u64| usize::try_from(n).map_err(|e| e.to_string());
        let pool = session.stores.first().ok_or("the session has no store")?;
        let cache = RadixConfig::try_new(size(pool.cells_per_unit)?, 4).ok();
        let pages = pool.units;
        if let Some(s @ Stuck::Startup) = self.stuck {
            s.begin();
        }
        let running = opened
            .running::<RadixCache>(
                session,
                TensorCodec::Int(WordKindData::U32),
                cache,
                MultiGpuLimits {
                    depth: 1,
                    feed: false,
                },
            )
            .map_err(|n| {
                match (
                    format!("the MI210's session did not start: {:?}", n.why),
                    n.closed,
                ) {
                    (why, Ok(_)) => NotServed::Refused(why),
                    (why, Err(fault)) => {
                        NotServed::NotAtRest(format!("{why}; its close: {fault:?}"))
                    }
                }
            })?;
        say("mi210: the weights are loaded");
        let size = |(c, picks): (&Option<BatchBucketWire>, _)| {
            c.map(|c| PlanLimits {
                max_requests: c.requests,
                max_steps: c.tokens,
                takes_silent_steps: picks,
                max_proposed_tokens: 0,
                takes_prompts: true,
                takes_answers: true,
            })
        };
        let sizes = classes.iter().zip(picks).map(size).collect();
        // No tokenizer: a client asks with token numbers.
        let late = coral_backend_gpu::device::a_step_is_late;
        let wait = self.wait.unwrap_or(batching.wait);
        let ready = LoadedSession::new(running, late).serve(
            Batching {
                sizes,
                width: 1,
                pages,
                requests: REQUESTS,
                wait,
                copies_have_own_queue,
                ..batching
            },
            &mut |name| match name {
                "config.json" => small_config().map(Some),
                _ => Ok(None),
            },
        )?;
        if let Some(file) = &self.after {
            say(&format!("stand-in: serves once {file} is there"));
            while !Path::new(file).exists() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if let Some(s @ (Stuck::Serving | Stuck::Lost)) = self.stuck {
            s.begin();
        }
        Ok(ready)
    }
}

const USAGE: &str = "usage: fake-serve [--listen 127.0.0.1:<port>] [--prefix-cache on|off] \
                     [--wait-s <seconds>] [--max-waiting <requests>] [--after <file>] [--hold <file>] \
                     [--stuck opening|serving|lost|refused|refused-late] [--refuse kernel] [--layers all] \
                     [--enable-prompt-tokens-details on|off] [--words own]";

/// The requests that this server serves at once: few, so that a test can ask more. The next one
/// waits.
const REQUESTS: usize = 9;

/// Makes the inputs in a new directory, runs `coral pin` and `coral serve` on them and removes the
/// directory.
pub fn serve(args: &[String]) -> Result<i32, String> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let (mut address, mut more) = ("127.0.0.1:0", vec![]);
    let (mut wait, mut after, mut stuck, mut layers) = (None, None, None, one_layer()?);
    for pair in words.chunks(2) {
        match pair {
            ["--listen", at] => address = at,
            ["--prefix-cache" | "--max-waiting" | "--enable-prompt-tokens-details", _] => {
                more.extend(pair.iter().map(|w| w.to_string()))
            }
            ["--wait-s", s] => wait = Some(Duration::from_secs(s.parse().map_err(|_| USAGE)?)),
            ["--after", file] => after = Some(file.to_string()),
            ["--hold", file] => {
                HOLD.set(file.to_string()).map_err(|_| USAGE)?;
            }
            ["--layers", "all"] => layers = CONFIG.to_string(),
            ["--words", "own"] => coral_fake_driver::tokens::install(),
            ["--refuse", "kernel"] => NO_KERNEL.store(true, Ordering::SeqCst),
            ["--stuck", "refused"] => stuck = Some(Stuck::Refused),
            ["--stuck", "refused-late"] => stuck = Some(Stuck::RefusedLate),
            ["--stuck", "opening"] => stuck = Some(Stuck::Startup),
            ["--stuck", "serving"] => stuck = Some(Stuck::Serving),
            ["--stuck", "lost"] => stuck = Some(Stuck::Lost),
            _ => return Err(USAGE.to_string()),
        }
    }
    if matches!(stuck, Some(Stuck::Refused | Stuck::RefusedLate)) {
        NO_KERNEL.store(true, Ordering::SeqCst);
    }
    if stuck.is_some() {
        SHORT_DRAIN.store(true, Ordering::SeqCst);
        load_a_library_that_never_ends()?;
    }
    let dir = std::env::temp_dir().join(format!("coral-fake-serve-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let code = serve_in(&dir, address, &layers, (wait, after, stuck), more);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    code
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    std::fs::create_dir_all(path.parent().ok_or("a path without a directory")?).map_err(at)?;
    std::fs::write(path, bytes).map_err(at)
}

fn serve_in(
    dir: &Path,
    address: &str,
    config: &str,
    (wait, after, stuck): (Option<Duration>, Option<String>, Option<Stuck>),
    more: Vec<String>,
) -> Result<i32, String> {
    let made = small::files()?;
    let set = |at: &str, files: &[NamedFile]| {
        files
            .iter()
            .try_for_each(|f| write(&dir.join(at).join(&f.name), &f.bytes))
    };
    set("kernels/gfx90a/manifests", &made.kernel_manifests)?;
    set("kernels/hipblaslt/manifests", &made.pick_manifests)?;
    set("objects", &made.objects)?;
    set("rocm", &made.runtime_files)?;
    set("hipblaslt", &made.matrix_files)?;
    write(
        &dir.join("kernels/rocm/closure-files"),
        list(&made.runtime_files).as_bytes(),
    )?;
    write(
        &dir.join("kernels/hipblaslt/library-files"),
        list(&made.matrix_files).as_bytes(),
    )?;
    write(&dir.join("checkpoint/config.json"), config.as_bytes())?;

    let target = Fake {
        made,
        wait,
        after,
        stuck,
    };
    let text = |p: &str| {
        dir.join(p)
            .to_str()
            .map(str::to_string)
            .ok_or(format!("{}: not text", dir.display()))
    };
    let checkpoint = text("checkpoint")?;
    let coral = |args: Vec<String>, out: &mut dyn Output| {
        run(&args, &[&target], out).map_err(|e| e.to_string())
    };
    let mut listed = Vec::new();
    if coral(
        ["pin", "mi210", &checkpoint].map(str::to_string).to_vec(),
        &mut listed,
    )? != coral_server_command::CLEAN
    {
        return Err(String::from_utf8_lossy(&listed).into_owned());
    }
    let mut args = [
        "serve",
        "mi210",
        &checkpoint,
        address,
        "--unverified-test-build",
    ]
    .map(str::to_string)
    .to_vec();
    for (name, path) in [
        ("--kernels", "kernels"),
        ("--objects", "objects"),
        ("--rocm", "rocm"),
        ("--lt-root", "hipblaslt"),
    ] {
        args.extend([name.to_string(), text(path)?]);
    }
    args.extend(more);
    coral(args, &mut std::io::stdout())
}
