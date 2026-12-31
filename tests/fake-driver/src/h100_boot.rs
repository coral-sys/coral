//! **A server of the H100's on the fake NVIDIA driver, made ready**: the inputs in a directory, and
//! the served target with stand-ins in it: eight GPUs in place of the driver's list, the small
//! model's catalog and kernel table ([`crate::h100`]), and the open of the root that the caller
//! passes. The tests that open or serve a small H100 model start here.
use crate::ckpt::checkpoint;
use crate::h100::{llama, SmallServed, Small};
use crate::pinned_once::pinned_once;
use crate::stand_in::{list, StandIn};
use coral_plan_schema::open::NamedFile;
use coral_server_command::{run, ServeTarget};
use coral_server_startup::{Application, Card, Files, CardKernels, Listed, OpenRoot, Root, TargetGroup};
use std::path::Path;

/// A start that is ready.
pub struct H100Start {
    /// The stand-ins that it opens.
    pub made: StandIn,
    /// The H100's target over them.
    pub target: Application,
    /// The words for `coral`, but for further options.
    pub args: Vec<String>,
}

/// Makes the inputs in the empty directory `dir`, has them pinned by `coral pin h100` (once for
/// each build folder: [`pinned_once`]), and gives what `coral serve h100` at `address` is started
/// with, on the one GPU 0 if no `--gpus` is added.
///
/// # Errors
/// The small model was not made, a file was not written, or the pins were refused.
pub fn ready_in(dir: &Path, address: &str, open: OpenRoot) -> Result<H100Start, String> {
    ready_with(dir, address, open, llama()?)
}

/// [`ready_in`], for the model `of`.
///
/// # Errors
/// As [`ready_in`].
pub fn ready_with(
    dir: &Path,
    address: &str,
    open: OpenRoot,
    of: SmallServed,
) -> Result<H100Start, String> {
    let SmallServed {
        target: served,
        text: config,
        small: Small { made, weights },
    } = of;
    let set = |at: &str, files: &[NamedFile]| {
        files
            .iter()
            .try_for_each(|f| write(&dir.join(at).join(&f.name), &f.bytes))
    };
    set("table/fake/kernels", &made.kernel_manifests)?;
    set("table/fake/picks", &made.pick_manifests)?;
    set("table/fake/structs", &made.struct_tables)?;
    set("objects", &made.objects)?;
    set("cuda", &made.runtime_files)?;
    set("cublaslt", &made.matrix_files)?;
    set("several", &made.collective_files)?;
    write(
        &dir.join("table/kernels/cuda/closure-files"),
        list(&made.runtime_files).as_bytes(),
    )?;
    write(
        &dir.join("table/kernels/cublaslt/library-files"),
        list(&made.matrix_files).as_bytes(),
    )?;
    write(&dir.join("checkpoint/config.json"), config.as_bytes())?;

    let tables: String = made
        .struct_tables
        .iter()
        .map(|f| format!("{0} fake/structs/{0} -\n", f.name))
        .collect();
    // The target's own groups in its order, those of the kernel table from the stand-ins' folders.
    let of_table = |g: &TargetGroup| match g.name {
        "pick manifests" => TargetGroup {
            files: Files::Folder("fake/picks"),
            ..*g
        },
        "struct tables" => TargetGroup {
            files: Files::CommittedList(tables.clone().leak()),
            ..*g
        },
        _ => *g,
    };
    let groups: Vec<TargetGroup> = served.card.groups.iter().map(of_table).collect();
    let target = Application {
        stand_ins: &[
            "the fake NVIDIA driver, in the H100's place",
            "kernels declared by the plans' own contracts, weights of zeros and small widths",
        ],
        card: Card {
            gpus: || Ok(Listed { own: 8, all: 8 }),
            host_memory: || Some(1 << 40),
            kernels: CardKernels {
                manifests: Files::Folder("fake/kernels"),
                ..served.card.kernels
            },
            groups: groups.leak(),
            root: Root {
                open,
                ..served.card.root
            },
            ..served.card
        },
        ..served
    };
    let at = dir.join("checkpoint");
    let tables = checkpoint(&weights, &at, |dir| target.tables(dir))?;
    // `coral pin` makes these files too, but it does not run in every start.
    tables
        .iter()
        .try_for_each(|t| write(&at.join(&t.name), &t.bytes))?;

    let text = |p: &str| {
        dir.join(p)
            .to_str()
            .map(str::to_string)
            .ok_or(format!("{}: not text", dir.display()))
    };
    let folder = at;
    let at = text("checkpoint")?;
    pinned_once(&folder, || {
        let mut listed = Vec::new();
        let pin = ["pin", served.name, &at].map(str::to_string);
        if run(&pin, &[&target], &mut listed).map_err(|e| e.to_string())?
            != coral_server_command::CLEAN
        {
            return Err(String::from_utf8_lossy(&listed).into_owned());
        }
        Ok(())
    })?;
    let mut args = [
        "serve",
        served.name,
        &at,
        address,
        "--unverified-test-build",
    ]
    .map(str::to_string)
    .to_vec();
    for (name, path) in [
        ("--kernels", "table"),
        ("--objects", "objects"),
        ("--cuda", "cuda"),
        ("--lt-root", "cublaslt"),
    ] {
        args.extend([name.to_string(), text(path)?]);
    }
    // A card that serves on several GPUs asks for its collective library's files by options of its
    // own.
    for (option, name) in served.card.several.iter().flat_map(|s| s.files) {
        args.extend([option.to_string(), text(&format!("several/{name}"))?]);
    }
    Ok(H100Start { made, target, args })
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    std::fs::create_dir_all(path.parent().ok_or("a path without a directory")?).map_err(at)?;
    std::fs::write(path, bytes).map_err(at)
}
