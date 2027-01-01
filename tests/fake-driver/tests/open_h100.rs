//! **The H100's startup on a card**: what the fake NVIDIA driver cannot show, since it enters
//! behind the vendor's own open of the GPU. No step runs and nothing here says anything of a
//! kernel's result. Each part is a process of its own, and gives one line, `PART <name>: ok` or
//! `PART <name>: RED: <the reason, word for word>`.
//!
//! - `vendor`: the shipped calls `H100Vendor::gpu` and `H100Vendor::matrix_library` on the pinned
//!   files, one kernel loaded, all of it dropped, and the same again in the same process.
//! - `environment`: the same open with `CUDA_INJECTION64_PATH` set, which has to be refused by that
//!   name.
//! - `driver`: the same with an empty list of driver builds, which has to be refused.
//! - `root`: the source of the root `coral-shared-h100` with the shipped pins, over the server's
//!   own boot order: Llama 3.1 at its own widths with one layer (`--layers <n>` for more), a
//!   checkpoint of zeros. It opens, loads, captures and closes, twice. The plans have to launch
//!   what the root's own kernels declare: this program declares none.
//!
//! A fifth part runs only when it is named: `--part serve --checkpoint <dir> --listen <address>`
//! opens the real checkpoint of `<dir>`, in the same way, and serves it until SIGTERM. **Nothing
//! that it answers is evidence**: the server says first that nothing served is verified. It pins
//! the directory first (`coral pin h100`) where nobody has.
//!
//! With `--nccl <libnccl.so.2>` and `--tuner <coral_tuner.so>` the parts `root` and `serve` start
//! [`H100_TWO`] on GPUs 0 and 1, and a part `nccl`, which runs only when it is named, opens the
//! group's library as startup does and asks it for a group's id; it opens no GPU.
//!
//! On a card (one GPU; `CORAL_GPU_LEASE` and `SLURM_JOB_ID` have to be equal, startup looks at
//! both):
//! ```text
//! RUSTFLAGS="--cfg coral_graph_probe" cargo test --release -p coral-fake-driver --test open_h100 -- \
//!     --kernels std/kernels/h100 --objects <folder of .cubin> --cuda <root of closure-files> --lt-root <root of library-files> [--gpu 0] [--layers 1] [--part <name>]
//! ```
//! Under `--cfg coral_fake_driver` alone the first three parts run by themselves over small C
//! libraries in the vendor's place, on a made-up machine (as `open_cuda.rs`): a rehearsal of this
//! program, not of an H100. `root` has no rehearsal there: `fake_serve_h100.rs` runs the root on
//! the fake.
#![allow(clippy::print_stdout, reason = "a program that is read by its lines")]

#[cfg(any(coral_graph_probe, coral_fake_driver))]
mod parts {
    use coral_backend_cuda::vendor::{open_cublaslt, open_cuda, DriverBuild};
    use coral_backend_cuda::CudaGpu;
    use coral_device_h100::{pins, H100Vendor};
    use coral_backend_gpu_init::VendorOpener;
    use coral_runtime_plugin::plugin::pinned::PinnedFile;
    use std::ffi::CString;
    use std::process::Command;

    /// The variable of the part `environment`, which NVIDIA's driver loads a library by.
    pub const INJECTED: &str = "CUDA_INJECTION64_PATH";

    /// The words by which a machine is refused whose driver is on no line of the list of driver
    /// builds.
    pub const NO_LINE: &str = "the list of driver builds has no line for driver ";

    /// One code object, as its manifest says it.
    pub struct Kernel {
        pub code: Vec<u8>,
        pub sha256: [u8; 32],
        pub symbol: CString,
        pub block: [u32; 3],
        pub smem: u32,
    }

    /// What a GPU is opened from.
    pub struct Files {
        pub runtime: Vec<PinnedFile>,
        pub library: Vec<PinnedFile>,
        pub kernel: Kernel,
        /// `None`: the shipped call, with the list of drivers that it holds.
        pub drivers: Option<Vec<DriverBuild>>,
    }

    impl Files {
        fn gpu(&self, ordinal: i32) -> Result<CudaGpu, String> {
            let opened = match &self.drivers {
                None => H100Vendor::gpu(ordinal, &self.runtime),
                Some(list) => open_cuda(ordinal, &self.runtime, list, pins::MOST_COPIES),
            };
            opened.map_err(|e| e.why)
        }

        fn library(&self, gpus: &mut Vec<CudaGpu>) -> Result<(), String> {
            match &self.drivers {
                None => H100Vendor::matrix_library(gpus, &self.library),
                Some(_) => open_cublaslt(gpus, &self.library[0]),
            }
        }
    }

    fn hex(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Where the process has NVIDIA's driver mapped, and what `stat` says of the same file: in a
    /// container the two can differ.
    fn driver_file() {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        let mut last = "";
        for line in maps.lines().filter(|l| l.contains("libcuda.so")) {
            let path = line.split_whitespace().last().unwrap_or_default();
            if path != last {
                use std::os::unix::fs::MetadataExt;
                let stat = std::fs::metadata(path).map_or_else(
                    |e| e.to_string(),
                    |m| format!("dev {:x} ino {} size {}", m.dev(), m.ino(), m.size()),
                );
                println!("  maps: {line}\n  stat: {stat}");
                last = path;
            }
        }
    }

    /// The shipped calls, twice in this process.
    pub fn vendor(files: &Files, ordinal: i32) -> Result<(), String> {
        for time in ["first", "second"] {
            let gpu = files
                .gpu(ordinal)
                .map_err(|e| format!("the {time} open of the GPU: {e}"))?;
            println!(
                "  {time}: {:?}, libraries {:?}",
                gpu.device_name(),
                gpu.libraries_digest().map(hex)
            );
            let mut gpus = vec![gpu];
            files
                .library(&mut gpus)
                .map_err(|e| format!("cuBLASLt, {time}: {e}"))?;
            let k = &files.kernel;
            let loaded = gpus[0].load(&k.code, &k.sha256, &k.symbol, k.block, k.smem);
            loaded.map_err(|e| format!("the kernel {:?}, {time}: {e:?}", k.symbol))?;
            println!(
                "  {time}: cuBLASLt {:?}, one kernel loaded",
                gpus[0].blaslt_digest().map(hex)
            );
            if time == "first" {
                driver_file();
            }
        }
        Ok(())
    }

    /// An open that has to be refused with `word` in its reason.
    pub fn refused<T>(got: Result<T, String>, word: &str) -> Result<(), String> {
        match got {
            Ok(_) => Err("it opened, and this open has to be refused".into()),
            Err(why) if why.contains(word) => {
                println!("  refused, as it has to be: {why}");
                Ok(())
            }
            Err(why) => Err(format!("refused, but not for {word}: {why}")),
        }
    }

    /// This process has [`INJECTED`] set.
    pub fn environment(files: &Files, ordinal: i32) -> Result<(), String> {
        if std::env::var_os(INJECTED).is_none() {
            return Err(format!(
                "{INJECTED} is not set in this process: the part tests nothing"
            ));
        }
        refused(files.gpu(ordinal), INJECTED)
    }

    /// No driver is on the list.
    #[cfg(coral_graph_probe)]
    pub fn driver(files: &Files, ordinal: i32) -> Result<(), String> {
        refused(
            open_cuda(ordinal, &files.runtime, &[], pins::MOST_COPIES).map_err(|e| e.why),
            NO_LINE,
        )
    }

    /// Runs `part` as a process of its own with this one's `args`, and gives whether it was green.
    /// Its last line is its verdict; one that ended without one is red.
    pub fn child(part: &str, args: &[String], more: &[(&str, &str)]) -> bool {
        let run = std::env::current_exe().and_then(|exe| {
            let mut c = Command::new(exe);
            c.args(args)
                .args(["--part", part])
                .envs(more.iter().copied());
            // cargo test sets this one, and startup refuses it.
            c.env_remove("LD_LIBRARY_PATH").output()
        });
        let out = match run {
            Ok(out) => out,
            Err(e) => {
                println!("PART {part}: RED: it did not start: {e}");
                return false;
            }
        };
        let (said, err) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        print!("{said}");
        let verdict = format!("PART {part}: ");
        if !said.lines().any(|l| l.starts_with(&verdict)) {
            println!(
                "PART {part}: RED: it ended ({}) without a verdict: {}",
                out.status,
                err.trim()
            );
        } else if !err.is_empty() {
            println!("  its standard error: {}", err.trim());
        }
        out.status.success() && said.lines().any(|l| l == format!("PART {part}: ok"))
    }

    /// The verdict's line, and the exit code.
    pub fn verdict(part: &str, got: &Result<(), String>) -> i32 {
        match got {
            Ok(()) => println!("PART {part}: ok"),
            Err(why) => println!("PART {part}: RED: {}", why.replace('\n', " / ")),
        }
        i32::from(got.is_err())
    }
}

/// The root, with the H100's own startup and pins.
#[cfg(coral_graph_probe)]
#[path = "support/root_h100_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

/// The parts on a card, with the files that ship.
#[cfg(coral_graph_probe)]
mod card {
    use super::parts::{child, driver, environment, vendor, verdict, Files, Kernel, INJECTED};
    use super::root;
    use coral_backend_gpu::files::{kernel_files, ObjectKind};
    use coral_runtime_executor::Executor;
    use coral_device_h100::pins;
    use coral_plan_schema::config::reference_of;
    use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
    use coral_server_command::ServeTarget;
    use coral_runtime_plugin::plugin::pinned::{pinned_files, PinnedFile};
    use coral_server_startup::{Application, Card, LoadedSession, NoSession, Root};
    use coral_backend_cuda::nccl::{nccl_env, LIBRARY_SET};
    use coral_backend_cuda::vendor::{open_cuda_files, prepare_group};
    use coral_llama31_h100::{H100, H100_TWO};
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;
    use std::time::Instant;

    /// The published settings of Llama 3.1 8B that Coral reads (`std/models/configs/README.md`).
    const CONFIG: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");
    /// The kernel that the part `vendor` loads.
    const LOADED: &str = "embed_gather_bf16";
    const PARTS: [&str; 4] = ["vendor", "environment", "driver", "root"];
    /// Every option, each with a value.
    #[rustfmt::skip]
    const OPTIONS: [&str; 11] =
        ["--kernels", "--objects", "--cuda", "--lt-root", "--gpu", "--layers", "--part", "--checkpoint", "--listen", "--nccl", "--tuner"];

    /// What the command line says.
    struct Given {
        words: Vec<String>,
        paths: BTreeMap<String, String>,
    }

    impl Given {
        fn read(words: Vec<String>) -> Result<Given, String> {
            let mut paths = BTreeMap::new();
            for pair in words.chunks(2) {
                let [name, value] = pair else {
                    return Err(format!("{pair:?}: an option without its value"));
                };
                if !OPTIONS.contains(&name.as_str()) {
                    return Err(format!(
                        "{name}: no option of this program; they are {}",
                        OPTIONS.join(", ")
                    ));
                }
                if paths.insert(name.clone(), value.clone()).is_some() {
                    return Err(format!("{name}: given twice"));
                }
            }
            Ok(Given { words, paths })
        }

        fn path(&self, name: &str) -> Result<PathBuf, String> {
            self.paths
                .get(name)
                .map(PathBuf::from)
                .ok_or_else(|| format!("{name} <path> is needed"))
        }

        /// The target that is started: with a collective library the one for two GPUs.
        fn target(&self) -> Application {
            if self.paths.contains_key("--nccl") {
                H100_TWO
            } else {
                H100
            }
        }

        fn gpu(&self) -> Result<i32, String> {
            let gpu = self.paths.get("--gpu").map_or("0", String::as_str);
            gpu.parse().map_err(|_| format!("--gpu {gpu}: an ordinal"))
        }
    }

    fn read(path: &Path) -> Result<Vec<u8>, String> {
        std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The files of `list`, a line `<path> <SHA-256>` each, under `root`, held to `pin`.
    fn listed(list: &Path, root: &Path, pin: &[u8; 32]) -> Result<Vec<PinnedFile>, String> {
        let text = String::from_utf8(read(list)?).map_err(|e| e.to_string())?;
        let paths = text
            .lines()
            .filter_map(|l| l.split_once(' '))
            .map(|(path, _)| path.to_string());
        let files = paths
            .map(|p| Ok((p.clone(), read(&root.join(p))?)))
            .collect::<Result<Vec<_>, String>>()?;
        pinned_files(files, pin)
            .map_err(|_| format!("the files of {} are not the pinned ones", list.display()))
    }

    fn files(given: &Given) -> Result<Files, String> {
        let kernels = given.path("--kernels")?;
        let line = pins::KERNELS
            .lines()
            .find(|l| l.split(' ').next() == Some(LOADED))
            .ok_or("no such kernel")?;
        let manifest = kernels.join(line.split(' ').nth(1).ok_or("a line without a path")?);
        let manifest = (format!("{LOADED}.manifest"), read(&manifest)?);
        let object = (
            format!("{LOADED}.cubin"),
            read(&given.path("--objects")?.join(format!("{LOADED}.cubin")))?,
        );
        let read = kernel_files(ObjectKind::Cubin, &[manifest], &[], vec![object]);
        let mut read = read
            .map_err(|e| format!("{}: {:?}", e.manifest, e.why))?
            .kernels;
        let k = read.pop().ok_or("the kernel's object was not given")?;
        Ok(Files {
            runtime: listed(
                &kernels.join("kernels/cuda/closure-files"),
                &given.path("--cuda")?,
                &pins::RUNTIME,
            )?,
            library: listed(
                &kernels.join("kernels/cublaslt/library-files"),
                &given.path("--lt-root")?,
                &pins::MATRIX_LIBRARY,
            )?,
            kernel: Kernel {
                symbol: CString::new(k.symbol).map_err(|e| e.to_string())?,
                code: k.code,
                sha256: k.code_sha256,
                block: k.block,
                smem: k.smem,
            },
            drivers: None,
        })
    }

    /// How the two opens of the part `root` went.
    static WENT: OnceLock<Result<(), String>> = OnceLock::new();

    /// The root's own `open` and session, as the target takes them, over what the boot read.
    #[allow(
        clippy::result_large_err,
        reason = "the target's own type of a start, which is refused once"
    )]
    fn once(
        config: OpenConfig,
        session: SessionConfig,
        _: Option<u64>,
        on_opened: &mut dyn FnMut(OpenedWith),
    ) -> Result<LoadedSession, NoSession> {
        let mut opened = root::open(config).map_err(|n| {
            let (why, closed) = n.into_parts();
            NoSession::Refused { why, closed }
        })?;
        on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
        let running = opened.running(session).map_err(|n| {
            let (why, closed) = n.into_parts();
            NoSession::NotStarted {
                why,
                closed: closed.map(|_closed| ()),
            }
        })?;
        Ok(LoadedSession::new(running, root::a_step_is_late))
    }

    /// The root's own `open`, session and close, twice, over what the boot read.
    #[allow(
        clippy::result_large_err,
        reason = "the target's own type of a start, which is refused once"
    )]
    fn twice(
        config: OpenConfig,
        session: SessionConfig,
        _: Option<u64>,
        on_opened: &mut dyn FnMut(OpenedWith),
    ) -> Result<LoadedSession, NoSession> {
        let mut run = || -> Result<(), String> {
            for time in ["first", "second"] {
                let begun = Instant::now();
                let mut opened = root::open(config.clone()).map_err(|n| {
                    let (why, closed) = n.into_parts();
                    format!("the {time} open: {why:?}; its close: {closed:?}")
                })?;
                println!(
                    "  {time}: open after {:.1} s",
                    begun.elapsed().as_secs_f64()
                );
                on_opened(opened.opened_with().ok_or("it stopped as it opened")?);
                let running = opened.running(session.clone()).map_err(|n| {
                    let (why, closed) = n.into_parts();
                    format!(
                        "the {time} session: {why:?}; its close: {:?}",
                        closed.map(|_closed| ())
                    )
                })?;
                println!(
                    "  {time}: loaded and captured after {:.1} s",
                    begun.elapsed().as_secs_f64()
                );
                running
                    .close()
                    .map_err(|e| format!("the {time} close: {e:?}"))?;
                println!(
                    "  {time}: closed after {:.1} s",
                    begun.elapsed().as_secs_f64()
                );
            }
            Ok(())
        };
        let _first = WENT.set(run());
        // Nothing is served: the boot ends here, whatever happened.
        Err(NoSession::Stopped)
    }

    /// The checkpoint file `path` with one tensor of zeros, which take no room on the disk.
    fn zeros(path: &Path, name: &str, dtype: &str, shape: &[u64]) -> Result<(), String> {
        let bytes = shape.iter().product::<u64>() * if dtype == "F32" { 4 } else { 2 };
        let shape = format!("{shape:?}").replace(' ', "");
        let mut head = format!(
            r#"{{"{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[0,{bytes}]}}}}"#
        )
        .into_bytes();
        head.resize(head.len().next_multiple_of(8), b' ');
        let file = [&(head.len() as u64).to_le_bytes()[..], &head].concat();
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        std::fs::write(path, &file).map_err(at)?;
        let whole = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(at)?;
        whole.set_len(file.len() as u64 + bytes).map_err(at)
    }

    fn text(p: &Path) -> Result<String, String> {
        p.to_str()
            .map(str::to_string)
            .ok_or(format!("{}: not text", p.display()))
    }

    /// The words of `coral serve h100` for the checkpoint `at`, as a start for tests.
    fn serve_args(given: &Given, at: &str, address: &str) -> Result<Vec<String>, String> {
        let base = given.target();
        let mut args = ["serve", base.name, at, address, "--unverified-test-build"]
            .map(str::to_string)
            .to_vec();
        for name in ["--kernels", "--objects", "--cuda", "--lt-root"] {
            args.extend([name.to_string(), text(&given.path(name)?)?]);
        }
        let mut gpus = given.gpu()?.to_string();
        if base.name == H100_TWO.name {
            for name in ["--nccl", "--tuner"] {
                args.extend([name.to_string(), text(&given.path(name)?)?]);
            }
            gpus = "0,1".to_string();
        }
        args.extend(["--gpus".to_string(), gpus]);
        Ok(args)
    }

    /// The part `serve`: the exit code is the server's.
    fn serve(given: &Given) -> Result<i32, String> {
        let base = given.target();
        let target = Application {
            stand_ins: &["the root as this program compiled it: nothing served here is evidence"],
            card: Card {
                root: Root {
                    open: once,
                    ..base.card.root
                },
                ..base.card
            },
            ..base
        };
        let checkpoint = given.path("--checkpoint")?;
        let address = given
            .paths
            .get("--listen")
            .ok_or("--listen <address> is needed")?;
        let run = |args: &[String]| {
            coral_server_command::run(args, &[&target], &mut std::io::stdout())
                .map_err(|e| format!("standard output: {e}"))
        };
        let at = text(&checkpoint)?;
        if !checkpoint.join(coral_server_command::PINS).exists() {
            let code = run(&["pin", target.name, &at].map(str::to_string))?;
            if code != coral_server_command::CLEAN {
                return Ok(code);
            }
        }
        run(&serve_args(given, &at, address)?)
    }

    fn root_part(given: &Given, dir: &Path) -> Result<(), String> {
        let all = r#""num_hidden_layers":32"#;
        if CONFIG.matches(all).count() != 1 {
            return Err(format!(
                "the published configuration does not say {all} once"
            ));
        }
        let layers = given.paths.get("--layers").map_or("1", String::as_str);
        if !layers.parse::<u32>().is_ok_and(|n| (1..=32).contains(&n)) {
            return Err(format!("--layers {layers}: 1 to 32"));
        }
        let config = CONFIG.replace(all, &format!(r#""num_hidden_layers":{layers}"#));
        let at = |e: std::io::Error| format!("{}: {e}", dir.display());
        let checkpoint = dir.join("checkpoint");
        std::fs::create_dir_all(&checkpoint).map_err(at)?;
        std::fs::write(checkpoint.join("config.json"), &config).map_err(at)?;

        let base = given.target();
        let target = Application {
            stand_ins: &["a checkpoint of zeros"],
            card: Card {
                root: Root {
                    open: twice,
                    ..base.card.root
                },
                ..base.card
            },
            ..base
        };
        let mut source = coral_test_plans::config(&config)?;
        let model = reference_of(target.model, &mut source).map_err(|e| format!("{e:?}"))?;
        let mut files = vec![];
        for (i, (w, t)) in model
            .data
            .weights
            .iter()
            .flat_map(|w| w.tensors.iter().map(move |t| (w, t)))
            .enumerate()
        {
            let file = checkpoint.join(format!("{i:03}.safetensors"));
            zeros(&file, &t.name, &w.dtype, &t.shape)?;
            files.push((file, format!("\"{}\"", t.name)));
        }
        // The tensors that `coral pin` makes itself, some of them out of the others, are taken out
        // again. The whole name, quoted, is looked for in the head of a made file, since one name
        // may end as another does.
        let tables = target.tables(&checkpoint)?;
        let made = |name: &str| {
            tables.iter().any(|t| {
                String::from_utf8_lossy(&t.bytes[..t.bytes.len().min(1024)]).contains(name)
            })
        };
        for (file, _) in files.iter().filter(|(_, name)| made(name)) {
            std::fs::remove_file(file).map_err(|e| format!("{}: {e}", file.display()))?;
        }

        let run = |args: &[String]| {
            coral_server_command::run(args, &[&target], &mut std::io::stdout())
                .map_err(|e| format!("standard output: {e}"))
        };
        let at = text(&checkpoint)?;
        if run(&["pin", target.name, &at].map(str::to_string))? != coral_server_command::CLEAN {
            return Err(format!(
                "`coral pin {}` refused the checkpoint of zeros",
                target.name
            ));
        }
        let code = run(&serve_args(given, &at, "127.0.0.1:0")?)?;
        match WENT.get() {
            Some(went) => {
                println!("  the line above, of devices that did not come to rest, is how this part ends the boot, whatever happened; what happened follows");
                went.clone()
            }
            None => Err(format!(
                "the boot ended with code {code} before device initialization; its last line above says why"
            )),
        }
    }

    /// `run` with a new folder, which goes afterwards.
    fn in_a_folder<T>(run: impl FnOnce(&Path) -> Result<T, String>) -> Result<T, String> {
        let dir = std::env::temp_dir().join(format!("coral-open-h100-{}", std::process::id()));
        std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let went = run(&dir);
        std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        went
    }

    /// Opens NCCL without a GPU, in startup's order: the tuner and NCCL's variables, the CUDA
    /// files, NCCL from its pinned bytes, and a group's id.
    fn nccl(given: &Given) -> Result<(), String> {
        let (runtime, lib, tuner) = (
            files(given)?.runtime,
            read(&given.path("--nccl")?)?,
            read(&given.path("--tuner")?)?,
        );
        let _group = prepare_group(2, &pins::TUNED_WORLDS, &pins::TABLES, pins::BANDS, &tuner)
            .map_err(|e| format!("the tuner: {e}"))?;
        println!("  the tuner is loaded, NCCL's variables are set");
        open_cuda_files(&runtime, &pins::DRIVERS).map_err(|e| format!("the CUDA files: {e:?}"))?;
        println!("  the CUDA files are open");
        let list = nccl_env(2, pins::BANDS, "").ok_or("no list")?;
        let list: Vec<(&str, String)> = list
            .iter()
            .map(|(name, _)| (*name, std::env::var(name).unwrap_or_default()))
            .collect();
        let list: Vec<(&str, &str)> = list
            .iter()
            .map(|(name, value)| (*name, value.as_str()))
            .collect();
        let lib = coral_driver_cuda::nccl::require_pinned(&lib, &pins::NCCL, &list)
            .map_err(|e| format!("{}: {e:?}", LIBRARY_SET[0]))?;
        println!(
            "  NCCL is open: {}",
            lib.digest()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        let id = lib
            .unique_id()
            .map_err(|e| format!("a group's id: {e:?}"))?;
        println!(
            "  a group's id: {} bytes, {} of them not 0",
            id.len(),
            id.iter().filter(|b| **b != 0).count()
        );
        Ok(())
    }

    fn part(name: &str, given: &Given) -> Result<(), String> {
        match name {
            "nccl" => nccl(given),
            "vendor" => vendor(&files(given)?, given.gpu()?),
            "environment" => environment(&files(given)?, given.gpu()?),
            "driver" => driver(&files(given)?, given.gpu()?),
            "root" => in_a_folder(|dir| root_part(given, dir)),
            other => Err(format!(
                "--part {other}: one of {}, nccl, serve",
                PARTS.join(", ")
            )),
        }
    }

    pub fn run() -> Result<i32, String> {
        let given = Given::read(std::env::args().skip(1).collect())?;
        match given.paths.get("--part").map(String::as_str) {
            // As the `coral` binary ends: a GPU that did not come to rest is left by an exit
            // without the libraries' own code.
            Some("serve") => coral_server_command::end(serve(&given)?, |code| {
                coral_driver_ffi::process_end::end_at_once(code)
            }),
            Some(name) => return Ok(verdict(name, &part(name, &given))),
            None => {}
        }
        let more = |name: &str| {
            if name == "environment" {
                vec![(INJECTED, "/nowhere.so")]
            } else {
                vec![]
            }
        };
        // All of them run, whatever one says.
        let red = PARTS
            .iter()
            .filter(|name| !child(name, &given.words, &more(name)))
            .count();
        println!(
            "END: {} of {} parts are green",
            PARTS.len() - red,
            PARTS.len()
        );
        Ok(i32::from(red > 0))
    }
}

/// The first three parts over small C libraries in the vendor's place.
#[cfg(all(coral_fake_driver, not(coral_graph_probe)))]
mod rehearsal {
    use super::parts::{child, environment, refused, vendor, verdict, Files, Kernel, INJECTED, NO_LINE};
    use coral_driver_cuda::{CudaClosure, DriverBuild};
    use coral_backend_gpu::device::{JOB_ENV, LEASE_ENV, REQUIRE_LEASE_ENV};
    use coral_fake_driver::stand_in::code_object;
    use coral_ffi_fakes::stand_ins::{fake_cuda_libraries, DRIVER_OTHER};
    use coral_ffi_fakes::stub_library::bound_symbols;
    use coral_runtime_plugin::plugin::pinned::PinnedFile;
    use coral_tcb::digest::sha256;
    use std::path::Path;

    const VERSION: &str = "580.196.07";
    const RUNTIME: &str = "libcudart.so.13";
    const LIBRARY: &str = "libcublasLt.so.13";

    fn pinned(dir: &Path, name: &str) -> Result<PinnedFile, String> {
        let bytes = std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
        let pin = sha256(&bytes);
        Ok((name.into(), bytes, pin))
    }

    fn files(dir: &Path) -> Result<Files, String> {
        let others = vec![(DRIVER_OTHER, pinned(dir, DRIVER_OTHER)?.2)];
        let sha256_of = pinned(dir, "libcuda.so.1")?.2;
        let others = Box::leak(others.into());
        let build = DriverBuild {
            version: VERSION,
            sha256: sha256_of,
            others,
            for_nccl: &[],
        };
        let code = code_object("first", "abi 0 8\n", "none")?;
        Ok(Files {
            runtime: vec![pinned(dir, RUNTIME)?],
            library: vec![pinned(dir, LIBRARY)?],
            kernel: Kernel {
                sha256: sha256(&code),
                code,
                symbol: c"first".into(),
                block: [1; 3],
                smem: 0,
            },
            drivers: Some(vec![build]),
        })
    }

    /// The made-up machine: the folders of the driver and its version, and the libraries.
    fn machine(dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/drivers/cuda/src");
        fake_cuda_libraries(dir, bound_symbols(&src).map_err(std::io::Error::other)?)
            .map_err(std::io::Error::other)?;
        let (folder, proc) = (
            dir.join("root/usr/lib64"),
            dir.join("root/proc/driver/nvidia"),
        );
        std::fs::create_dir_all(&folder)?;
        std::fs::create_dir_all(&proc)?;
        for name in ["libcuda.so.1", DRIVER_OTHER] {
            std::fs::copy(dir.join(name), folder.join(name))?;
        }
        std::fs::write(
            proc.join("version"),
            format!("NVRM version: NVIDIA  {VERSION}  Release\n"),
        )
    }

    fn part(name: &str, dir: &Path) -> Result<(), String> {
        let files = files(dir)?;
        // The made-up machine, whose driver is on the list `drivers` or is not.
        let runtime: Vec<_> = files
            .runtime
            .iter()
            .map(|f| (f.0.as_str(), f.1.as_slice(), f.2))
            .collect();
        let root = dir.join("root");
        let root = root.to_str().ok_or("a path")?;
        let on_the_machine = |drivers: &[DriverBuild]| {
            CudaClosure::require_under(&runtime, drivers, root)
                .map(drop)
                .map_err(|e| format!("{e:?}"))
        };
        if name == "vendor" {
            // The open below asks for the same files and driver, and gets this set.
            on_the_machine(files.drivers.as_deref().unwrap_or_default())?;
        }
        match name {
            "vendor" => vendor(&files, 0),
            "environment" => environment(&files, 0),
            // The backend's own open looks for a driver where the system has it, so this part asks
            // the binding, on the made-up machine.
            "driver" => refused(on_the_machine(&[]), NO_LINE),
            // A control of the lines themselves: a part that ends without a verdict is red.
            "silent" => std::process::exit(0),
            other => Err(format!("--part {other}")),
        }
    }

    pub fn run() -> Result<i32, String> {
        let words: Vec<String> = std::env::args().skip(1).collect();
        if let [dir, option, name] = &words[..] {
            if option != "--part" {
                return Err(format!("{option}: only --part"));
            }
            return Ok(verdict(name, &part(name, Path::new(dir))));
        }
        // As `cargo test` says it: run.sh counts by these lines.
        println!("running 1 test");
        let dir = std::env::temp_dir().join(format!("coral-open-h100-{}", std::process::id()));
        machine(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let at = [dir.to_str().ok_or("a path")?.to_string()];
        let lease = [(LEASE_ENV, "7"), (JOB_ENV, "7")];
        let with = |more: &[(&'static str, &'static str)]| [&lease[..], more].concat();
        let green = ["vendor", "driver"].iter().all(|p| child(p, &at, &lease))
            && child("environment", &at, &with(&[(INJECTED, "/nowhere.so")]));
        // Controls: without the variable the part says that it tests nothing; a part that ends
        // without a verdict, and one with no lease where one is required, are red.
        let red = !child("environment", &at, &lease)
            && !child("silent", &at, &lease)
            && !child("vendor", &at, &[(REQUIRE_LEASE_ENV, "1")]);
        std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        println!("rehearsal: the three parts green: {green}; the three controls red: {red}");
        println!(
            "test rehearsal ... {}",
            if green && red { "ok" } else { "FAILED" }
        );
        println!(
            "test result: {}",
            if green && red {
                "ok. 1 passed; 0 failed"
            } else {
                "FAILED. 0 passed; 1 failed"
            }
        );
        Ok(i32::from(!(green && red)))
    }
}

#[cfg(coral_graph_probe)]
use card::run;
#[cfg(all(coral_fake_driver, not(coral_graph_probe)))]
use rehearsal::run;

#[cfg(any(coral_graph_probe, coral_fake_driver))]
fn main() -> std::process::ExitCode {
    let code = run().unwrap_or_else(|why| {
        println!("open_h100: {why}");
        2
    });
    std::process::ExitCode::from(u8::try_from(code).unwrap_or(2))
}

#[cfg(not(any(coral_graph_probe, coral_fake_driver)))]
fn main() {
    println!("open_h100: build it with RUSTFLAGS=\"--cfg coral_graph_probe\" for a card");
}
