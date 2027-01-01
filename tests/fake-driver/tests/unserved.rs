//! **The targets that `coral serve` does not list, started for tests**: the server's own command
//! line over [`TARGETS`]. It hands them to `coral_server_command::run` and does nothing else, so
//! what starts is the shared boot, the card's own root and its pins. Each of them lacks something,
//! which its stand-in rows name, so a start needs serve's flag `--unverified-test-build`, and the
//! server says first that nothing served is verified. A target that is served leaves this list.
//!
//! On a node with the card, with `CORAL_GPU_LEASE` and `SLURM_JOB_ID` set to the same value:
//! ```text
//! RUSTFLAGS="--cfg coral_graph_probe" cargo test --release --no-run -p coral-fake-driver --test unserved
//! unserved serve h100-two <checkpoint> <address> --unverified-test-build --gpus 0,1 <serve's own options>
//! ```
//! Under `--cfg coral_fake_driver` it is a rehearsal of a served target's start: Gemma 3's finds
//! two GPUs without looking and opens over stand-in files, with the MI210's own declarations of its
//! kernels. `unserved stand-ins <folder>` writes those files. Without an argument it runs four
//! starts itself, each refused by one cause: with the right plans it comes to the checkpoint, whose
//! stand-in holds no weight; one kernel without its origin, one origin that names no variant, and a
//! host with a byte too little memory. No device would open before that.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(any(coral_graph_probe, coral_fake_driver))]
use coral_deepseek4_h100::H100_DEEPSEEK4;

/// The targets.
#[cfg(any(coral_graph_probe, coral_fake_driver))]
const TARGETS: &[&dyn coral_server_command::ServeTarget] =
    &[&coral_llama31_h100::H100_TWO, &H100_DEEPSEEK4];
/// The same, as this build starts them. With both cfgs on, as run.sh checks what is for a card, it
/// is the build for a card.
#[cfg(coral_graph_probe)]
const STARTED: &[&dyn coral_server_command::ServeTarget] = TARGETS;
#[cfg(all(coral_fake_driver, not(coral_graph_probe)))]
const STARTED: &[&dyn coral_server_command::ServeTarget] = rehearsal::TARGETS;
/// A target that is served leaves the list: each of these still lacks something.
#[cfg(any(coral_graph_probe, coral_fake_driver))]
const _: () = assert!(!coral_llama31_h100::H100_TWO.stand_ins.is_empty());
#[cfg(any(coral_graph_probe, coral_fake_driver))]
const _: () = assert!(!H100_DEEPSEEK4.stand_ins.is_empty());
#[cfg(any(coral_graph_probe, coral_fake_driver))]
const _: () =
    assert!(coral_server_command::NOT_AT_REST == coral_driver_ffi::process_end::NOT_AT_REST);

#[cfg(any(coral_graph_probe, coral_fake_driver))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // A target that lacks nothing is one that `coral` serves, with its own binary and never by this
    // one.
    if let Some(t) = TARGETS
        .iter()
        .chain(STARTED)
        .find(|t| t.stand_ins().is_empty())
    {
        eprintln!(
            "unserved: {} has no stand-in: it is served, so `coral serve` starts it",
            t.name()
        );
        std::process::exit(coral_server_command::REFUSED);
    }
    #[cfg(all(coral_fake_driver, not(coral_graph_probe)))]
    if let Some(code) = rehearsal::other(&args) {
        std::process::exit(code);
    }
    let code = coral_server_command::run(&args, STARTED, &mut std::io::stdout());
    let code = code.unwrap_or_else(|e| {
        eprintln!("unserved: cannot write to standard output: {e}");
        coral_server_command::REFUSED
    });
    coral_server_command::end(code, |code| {
        coral_driver_ffi::process_end::end_at_once(code)
    })
}

#[cfg(not(any(coral_graph_probe, coral_fake_driver)))]
fn main() {
    println!(
        "unserved: build it with RUSTFLAGS=\"--cfg coral_graph_probe\" for a node with the card"
    );
}

#[cfg(all(coral_fake_driver, not(coral_graph_probe)))]
mod rehearsal {
    use coral_backend_hip::HipGpu;
    use coral_backend_gpu::files::KernelFile;
    use coral_fake_driver::startup::{open_as, pinned_collectives};
    use coral_device_mi210::pins::MI210 as MI210_PINS;
    use coral_device_mi210::{Mi210Kernels, Mi210Target};
    use coral_backend_gpu_init::Pins;
    use coral_backend_gpu_init::target::on_fake::FakeTarget;
    use coral_fake_driver::stand_in::{list, make, StandIn, KERNELS};
    use coral_plan_schema::open::{NamedFile, OpenConfig, OpenedWith, SessionConfig};
    use coral_runtime_plugin::plugin::pinned::PinnedFile;
    use coral_server_startup::{Application, Card, Listed, LoadedSession, NoSession, Root};
    use coral_gemma3_mi210::MI210_GEMMA3;
    use coral_server_device_mi210::CARD;
    use std::io::Error;
    use std::path::Path;

    pub const TARGETS: &[&dyn coral_server_command::ServeTarget] = &[&GEMMA3];
    /// The served target, except that it finds two GPUs without looking, has 1 TiB of host memory
    /// whatever this machine has, and opens over the stand-in files, which its stand-in row says.
    const GEMMA3: Application = Application {
        stand_ins: &["stand-in files, and no device to open"],
        card: Card {
            gpus: || Ok(Listed { own: 2, all: 2 }),
            host_memory: || Some(1 << 40),
            nodes_memory: || None,
            card_memory: || None,
            root: Root { open, ..CARD.root },
            ..CARD
        },
        ..MI210_GEMMA3
    };
    const CONFIG: &str = include_str!("../../../std/models/configs/gemma3_27b.config.json");
    /// The layers that the stand-in has, of the 27B's 62: five that see a window and one that sees
    /// all. No contract goes by the number of layers.
    const LAYERS: &str = r#""num_hidden_layers": 6,"#;

    /// What would open a GPU. No start here comes to it: the checkpoint is read before.
    fn none(_: i32, _: &[KernelFile], _: &[PinnedFile]) -> Result<HipGpu, String> {
        Err("the rehearsal has no device to open".into())
    }

    /// The host memory that the load takes: what the weights of [`LAYERS`] layers and their slots
    /// add up to, and the page tables that stay on a GPU, one for each store of pages. A table is
    /// 32 request slots of 8,192 pages, 1 MiB, and the load has it twice for each GPU, as zeros and
    /// in a slot: so the store with a sliding window adds 4 MiB.
    const NEEDS: u64 = 15_758_094_848;
    /// The starts: what each gets, and the one cause that refuses it, as the server prints it.
    const STARTS: [(&str, &str); 4] = [
        ("the right plans, and memory enough", "the MI210 did not open: Checkpoint { "),
        ("a kernel without its origin", "rule: \"KernelDeclared\""),
        ("an origin that names no variant", "rule: \"KernelDeclared\""),
        (
            "the right plans, and a byte too little memory",
            "the host has too little free memory to load the model: 15758094848 bytes needed, the checkpoint's own among them, and 15758094847 bytes were free",
        ),
    ];
    std::thread_local! {
        /// Which of [`STARTS`] this thread makes: startup is a plain function, so it cannot be told
        /// otherwise.
        static NOW: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// The root's startup over the stand-in files' pins, with the MI210's own declarations of its
    /// kernels.
    fn open(
        mut c: OpenConfig,
        _: SessionConfig,
        _: Option<u64>,
        _: &mut dyn FnMut(OpenedWith),
    ) -> Result<LoadedSession, NoSession> {
        let made = make(Path::new(KERNELS)).map_err(|_| NoSession::Stopped)?;
        c.host_memory_bytes = NEEDS;
        println!(
            "the plans: {} contracts, {} of them of kernels",
            c.declaration_origins.len(),
            c.declaration_origins.iter().flatten().count()
        );
        let mut kernels = c.declaration_origins.iter_mut().filter(|o| o.is_some());
        match NOW.get() {
            1 => *kernels.next().ok_or(NoSession::Stopped)? = None,
            2 => {
                kernels
                    .next()
                    .and_then(Option::as_mut)
                    .ok_or(NoSession::Stopped)?
                    .variant = u64::MAX
            }
            3 => c.host_memory_bytes = NEEDS - 1,
            _ => {}
        }
        let device = none as fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>;
        let target = FakeTarget {
            target: Mi210Target::pinned(Pins {
                bands: MI210_PINS.bands,
                ..made.pins()
            }),
            device,
            collectives: pinned_collectives,
        };
        open_as::<Mi210Kernels, _, _>(c, target).map_or_else(
            |n| {
                let (why, closed) = n.into_parts();
                Err(NoSession::Refused { why, closed })
            },
            |_| Err(NoSession::Stopped),
        )
    }

    /// Writes the files that a start names, as stand-ins, under `dir`: `kernels`, `objects`,
    /// `rocm`, `hipblaslt`, `several`, and a `checkpoint` with the published configuration, but for
    /// its layers, and one weight file that holds nothing.
    fn write(dir: &Path) -> Result<(), String> {
        let made: StandIn = make(Path::new(KERNELS))?;
        let one = |path: &Path, bytes: &[u8]| {
            let at = |e: Error| format!("{}: {e}", path.display());
            std::fs::create_dir_all(path.parent().unwrap_or(dir)).map_err(at)?;
            std::fs::write(path, bytes).map_err(at)
        };
        let set = |at: &str, files: &[NamedFile]| {
            files
                .iter()
                .try_for_each(|f| one(&dir.join(at).join(&f.name), &f.bytes))
        };
        set("kernels/gfx90a/manifests", &made.kernel_manifests)?;
        set("kernels/hipblaslt/manifests", &made.pick_manifests)?;
        set("objects", &made.objects)?;
        set("rocm", &made.runtime_files)?;
        set("hipblaslt", &made.matrix_files)?;
        set("several", &made.collective_files)?;
        one(
            &dir.join("kernels/rocm/closure-files"),
            list(&made.runtime_files).as_bytes(),
        )?;
        one(
            &dir.join("kernels/hipblaslt/library-files"),
            list(&made.matrix_files).as_bytes(),
        )?;
        let config = CONFIG.replacen(r#""num_hidden_layers": 62,"#, LAYERS, 1);
        if !config.contains(LAYERS) {
            return Err("the published configuration has no line for its 62 layers".into());
        }
        one(&dir.join("checkpoint/config.json"), config.as_bytes())?;
        one(
            &dir.join("checkpoint/model.safetensors"),
            b"\x08\0\0\0\0\0\0\0{}      ",
        )
    }

    /// What is no command of the server: `stand-ins <folder>`, and no word at all. Its exit code.
    pub fn other(args: &[String]) -> Option<i32> {
        let words: Vec<&str> = args.iter().map(String::as_str).collect();
        let done = match words[..] {
            ["stand-ins", dir] => write(Path::new(dir)),
            ["serve" | "pin", ..] => return None,
            // `cargo test` and run.sh give no word, or one of the common harness.
            _ => {
                println!("running 1 test");
                let done = whole();
                println!(
                    "test a_start_is_refused_by_the_one_thing_that_is_wrong ... {}",
                    if done.is_ok() { "ok" } else { "FAILED" }
                );
                println!(
                    "test result: {}",
                    if done.is_ok() {
                        "ok. 1 passed; 0 failed"
                    } else {
                        "FAILED. 0 passed; 1 failed"
                    }
                );
                done
            }
        };
        Some(done.map_or_else(
            |why| {
                eprintln!("unserved: {why}");
                1
            },
            |()| 0,
        ))
    }

    /// `coral pin`, then `coral serve` on the stand-ins, as a job starts them: it pins both tables,
    /// builds the plans of six of the 27B's layers for two GPUs, reads every file and is refused by
    /// startup, each time by the cause that [`STARTS`] names.
    fn whole() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("coral-unserved-{}", std::process::id()));
        let done = started(&dir);
        let removed = std::fs::remove_dir_all(&dir).map_err(|e| e.to_string());
        done.and(removed)
    }

    fn started(dir: &Path) -> Result<(), String> {
        write(dir)?;
        let at = |p: &str| dir.join(p).display().to_string();
        let run = |words: &[&str]| {
            let (args, mut out) = (
                words.iter().map(|w| w.to_string()).collect::<Vec<_>>(),
                vec![],
            );
            let code =
                coral_server_command::run(&args, TARGETS, &mut out).map_err(|e| e.to_string())?;
            Ok::<_, String>((code, String::from_utf8_lossy(&out).into_owned()))
        };
        let model = at("checkpoint");
        let (pinned, said) = run(&["pin", GEMMA3.name, &model])?;
        if pinned != coral_server_command::CLEAN {
            return Err(format!("pin: {said}"));
        }
        let files = [
            ("--kernels", "kernels"),
            ("--objects", "objects"),
            ("--rocm", "rocm"),
            ("--lt-root", "hipblaslt"),
        ];
        let files = files.map(|(option, p)| (option, at(p)));
        let (rccl, tuner) = (at("several/librccl.so.1"), at("several/coral_tuner.so"));
        let mut words = vec![
            "serve",
            GEMMA3.name,
            &model,
            "127.0.0.1:0",
            "--unverified-test-build",
            "--gpus",
            "0,1",
        ];
        files
            .iter()
            .for_each(|(option, path)| words.extend([*option, path]));
        // Without places for chats that rest: what the load alone takes is asked here.
        words.extend([
            "--rccl",
            &rccl,
            "--tuner",
            &tuner,
            "--host-cache-pages",
            "0",
        ]);
        // The served model's number of pages without such places. With one layer of ten that sees
        // all, more would fit into a card's memory than the 65,535 that AMD's attention reads.
        words.extend(["--pages", "38984"]);
        // Side by side: they only read the files, and each is most of its time a plan for two GPUs
        // that is built and checked.
        let one = |now: usize| {
            NOW.set(now);
            let from = std::time::Instant::now();
            run(&words).map(|(code, said)| (code, said, from.elapsed().as_secs_f64()))
        };
        let done: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = (0..STARTS.len())
                .map(|now| {
                    s.spawn({
                        let one = &one;
                        move || one(now)
                    })
                })
                .collect();
            all.into_iter()
                .map(|t| t.join().unwrap_or_else(|_| Err("a start panicked".into())))
                .collect()
        });
        for ((what, why), done) in STARTS.iter().zip(done) {
            let (code, said, seconds) = done?;
            println!("== {what}, {seconds:.1} s\n{said}");
            let last = said.lines().last().unwrap_or_default();
            if code != coral_server_command::REFUSED
                || !last.starts_with("coral serve mi210-gemma3: refused: ")
                || !last.contains(why)
            {
                return Err(format!("{what}: exit code {code}, and not `{why}`: {last}"));
            }
        }
        Ok(())
    }
}
