//! The recording fake GPU in the card's place: stand-in files under pins of their own, kernels
//! declared by the plans' own contracts, weights of zeros.
use crate::card::{FakeTarget, Gpu, Target};
use crate::drive::Drive;
use crate::model::{config, CARD, PINS};
pub use crate::model::{ROW, PROMPT_TOKENS};
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::startup::{pinned_collectives, FakeCollectives};
use coral_fake_driver::stand_in::{declare, list, make, StandIn, KERNELS};
use coral_backend_gpu_init::Pins;
use coral_plan_schema::model::{CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::open::{NamedFile, OpenConfig};
use coral_plan_schema::read_config::read_config;
use coral_server_command::{ServeTarget, Options, Say};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_server_startup::{Application, Card};
use std::path::Path;
use std::sync::OnceLock;

type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<Gpu, String>;

/// No kernel runs here, so no control can be seen and no word is the session's.
pub const KERNELS_RUN: bool = false;

/// The server's target, but that it has 1 TiB of host memory whatever this machine has.
const ROOMY: Application = Application {
    card: Card {
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        ..CARD.card
    },
    ..CARD
};

/// The server's target.
pub fn card() -> &'static Application {
    &ROOMY
}

/// There is none to look for.
pub fn find_device(_: &Options<'_>, _: &mut Say<'_>) -> Result<(), String> {
    Ok(())
}

/// The target that the root opens, with the fake's device.
pub type Inner = FakeTarget<Make, FakeCollectives>;

static MADE: OnceLock<StandIn> = OnceLock::new();

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<Gpu, String> {
    // Two GPUs load at the same time.
    coral_fake_driver::register_kernels_on(ordinal, kernels);
    coral_fake_driver::fake_device(ordinal, matrix)
}

/// The target of the stand-in files. In `config` each launch goes by its stand-in's digest.
pub fn inner(config: &mut OpenConfig) -> Result<Inner, String> {
    // Nobody here asks which calls came, and what a whole run uploads fills a machine.
    coral_ffi_fakes::recorder::keep_no_calls();
    let made = MADE.get().ok_or("no stand-in files")?;
    made.rename(&mut config.plan);
    declare(config)?;
    Ok(FakeTarget {
        target: Target::pinned(Pins {
            bands: PINS.bands,
            ..made.pins()
        }),
        device: device as Make,
        collectives: pinned_collectives as FakeCollectives,
    })
}

/// The launch digest by which this GPU has the kernel that the served tables launch as `served`.
pub fn launched_as(served: &[u8]) -> Option<Vec<u8>> {
    MADE.get()?.in_place_of(served).map(<[u8]>::to_vec)
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    std::fs::create_dir_all(path.parent().ok_or("a path without a directory")?).map_err(at)?;
    std::fs::write(path, bytes).map_err(at)
}

/// The weights that the `config.json` `json` asks for, as files of zeros that take no room on the
/// disk. The tables of angles are not among them: `coral pin` makes them.
fn write_zeros(dir: &Path, json: &str) -> Result<(), String> {
    let source = read_config(json.as_bytes())
        .map_err(|e| format!("config.json: byte {}: {}", e.at, e.what))?;
    let made: Vec<&str> = CARD
        .model
        .tables(source.clone())?
        .iter()
        .map(|t| t.name)
        .collect();
    let rows = CARD
        .model
        .read(source)
        .map_err(|e| format!("{e:?}"))?
        .reference
        .data
        .weights;
    let is_made = |w: &WeightSourceWire| w.tensors.iter().any(|t| made.contains(&t.name.as_str()));
    let sources: Vec<WeightSourceWire> = rows.into_iter().filter(|w| !is_made(w)).collect();
    for (n, sources) in sources.chunks(sources.len().div_ceil(8).max(1)).enumerate() {
        let (mut listed, mut end) = (Vec::new(), 0);
        for (w, CheckpointTensorWire { name, shape }) in sources
            .iter()
            .flat_map(|w| w.tensors.iter().map(move |t| (w, t)))
        {
            let from = end;
            let width = match w.dtype.as_str() {
                "F32" | "I32" => 4,
                "I64" => 8,
                _ => 2,
            };
            end += shape.iter().product::<u64>() * width;
            let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
            let (dtype, shape) = (&w.dtype, shape.join(","));
            listed.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{shape}],"data_offsets":[{from},{end}]}}"#
            ));
        }
        let head = format!("{{{}}}", listed.join(","));
        let header = [&(head.len() as u64).to_le_bytes()[..], head.as_bytes()].concat();
        let path = dir.join(format!("zeros-{n}.safetensors"));
        write(&path, &header)?;
        let file = std::fs::OpenOptions::new().write(true).open(&path);
        file.and_then(|f| f.set_len(header.len() as u64 + end))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

/// Makes the inputs in a new directory, runs `coral pin` and the boot order on them, and removes
/// the directory.
pub fn boot(more: &[String]) -> Result<i32, String> {
    let dir = std::env::temp_dir().join(format!("coral-graph-order-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let code = boot_in(&dir, more);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    code
}

fn boot_in(dir: &Path, more: &[String]) -> Result<i32, String> {
    let made = make(Path::new(KERNELS))?;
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
    set("collective", &made.collective_files)?;
    write(
        &dir.join("kernels/rocm/closure-files"),
        list(&made.runtime_files).as_bytes(),
    )?;
    write(
        &dir.join("kernels/hipblaslt/library-files"),
        list(&made.matrix_files).as_bytes(),
    )?;
    let json = config()?;
    write(&dir.join("checkpoint/config.json"), json.as_bytes())?;
    write_zeros(&dir.join("checkpoint"), &json)?;
    MADE.set(made)
        .map_err(|_| "the stand-in files were made before")?;

    let text = |p: &str| {
        dir.join(p)
            .to_str()
            .map(str::to_string)
            .ok_or(format!("{}: not text", dir.display()))
    };
    let checkpoint = text("checkpoint")?;
    let coral = |args: Vec<String>, out: &mut dyn coral_server_command::Output| {
        coral_server_command::run(&args, &[&Drive], out).map_err(|e| e.to_string())
    };
    let mut listed = Vec::new();
    if coral(
        ["pin", CARD.name(), &checkpoint]
            .map(str::to_string)
            .to_vec(),
        &mut listed,
    )? != coral_server_command::CLEAN
    {
        return Err(String::from_utf8_lossy(&listed).into_owned());
    }
    let mut args = [
        "serve",
        CARD.name(),
        &checkpoint,
        "127.0.0.1:0",
        "--unverified-test-build",
    ]
    .map(str::to_string)
    .to_vec();
    let of_all = [
        ("--kernels", "kernels"),
        ("--objects", "objects"),
        ("--rocm", "rocm"),
        ("--lt-root", "hipblaslt"),
    ];
    // A server on one GPU has no such option.
    let of_several = [
        ("--rccl", "collective/librccl.so.1"),
        ("--tuner", "collective/coral_tuner.so"),
    ];
    let several = CARD.config.world.devices > 1;
    for (name, path) in of_all
        .into_iter()
        .chain(of_several.into_iter().filter(|_| several))
    {
        args.extend([name.to_string(), text(path)?]);
    }
    // A server that keeps pages of the host has plans that copy them, which are no steps and which
    // this program does not build.
    if !more.iter().any(|x| x == "--host-cache-pages") {
        args.extend(["--host-cache-pages", "0"].map(str::to_string));
    }
    args.extend(more.iter().cloned());
    crate::say("FAKE GPU: no kernel runs, the weights are zeros and the tokens are the fake's");
    coral(args, &mut std::io::stdout())
}
