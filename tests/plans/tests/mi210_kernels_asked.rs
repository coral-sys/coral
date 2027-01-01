//! **What startup asks of a kernel's build, asked of every MI210 target**, on each number of GPUs
//! that it has an entry for, with the plans that a start without `--pages` builds: that a file has
//! the code of each launch, that the plans keep what the builds took for granted, and that no
//! kernel asks for more shared memory than a block has (`asked_of`). It is `h100_kernels_asked.rs`
//! for the other card, and the files are those that the target hands its startup: its folder of
//! manifests, and the struct tables of its group of that name. A kernel that takes its arguments in
//! a struct has another code without its table, so a target that hands none over is refused here as
//! on a card. No GPU is opened.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_gpu::backend::marks::asked_of;
use coral_backend_gpu::files::{pick_files, KernelFile, ObjectKind, PickFile};
use coral_backend_gpu::lib_words::product_multiples;
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_device_mi210::pins;
use coral_plan_ir::data::DeploymentData;
use coral_server_startup::{Application, Files};
use coral_test_plans::h100_files::without_its_object;
use coral_test_plans::read::ReadPlans;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the models beside the plans, and DeepSeek-V4 whole"
)]
mod as_started;
#[path = "../support/marked_pointers.rs"]
mod marked_pointers;
use marked_pointers::each_is_asked;

/// The shared memory of a block of gfx90a, in bytes.
const MOST_SHARED: u32 = 65_536;

/// What a server is given as `--kernels`.
fn kernels() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/mi210/kernels")
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The launch digests that `d` names.
fn launched(d: &DeploymentData) -> BTreeSet<String> {
    d.contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .map(|l| hex(&l.digest))
        .collect()
}

/// The struct table of `entry`, where `target` hands one to its startup.
fn table_of(target: &Application, entry: &str) -> Result<Option<Vec<u8>>, String> {
    let Some(group) = target
        .card
        .groups
        .iter()
        .find(|g| g.name == "struct tables")
    else {
        return Ok(None);
    };
    let Files::CommittedList(list) = group.files else {
        return Err("the struct tables are no list of paths".into());
    };
    let line = list
        .lines()
        .find_map(|l| l.strip_prefix(entry)?.strip_prefix(' ')?.split(' ').next());
    line.map(|path| std::fs::read(kernels().join(path)).map_err(|e| format!("{path}: {e}")))
        .transpose()
}

/// The kernels of `target` that the launches of `d` name.
fn kernels_of(target: &Application, d: &DeploymentData) -> Result<Vec<KernelFile>, String> {
    let Files::Folder(dir) = target.card.kernels.manifests else {
        return Err("the manifests are no folder".into());
    };
    let named = launched(d);
    let mut out = vec![];
    for (entry, _) in target
        .card
        .kernels
        .digests
        .iter()
        .filter(|(_, digest)| named.contains(*digest))
    {
        // A product's or a collective's manifest lies in another folder.
        let Ok(text) =
            std::fs::read_to_string(kernels().join(dir).join(format!("{entry}.manifest")))
        else {
            continue;
        };
        if text.lines().any(|l| l.starts_with("symbol ")) {
            out.push(without_its_object(
                (ObjectKind::Hsaco, "hsaco"),
                entry,
                &text,
                table_of(target, entry)?,
            )?);
        }
    }
    Ok(out)
}

/// The products of hipBLASLt that the launches of `d` name.
fn products_of(d: &DeploymentData) -> Result<Vec<PickFile>, String> {
    let named = launched(d);
    let mut given = vec![];
    for file in
        std::fs::read_dir(kernels().join("hipblaslt/manifests")).map_err(|e| e.to_string())?
    {
        let file = file.map_err(|e| e.to_string())?.path();
        let bytes = std::fs::read(&file).map_err(|e| e.to_string())?;
        let product = pick_parts(&bytes).map_err(|e| format!("{}: {e}", file.display()))?;
        if named.contains(&hex(&product.digest)) {
            given.push((file.display().to_string(), bytes));
        }
    }
    let takes = product_multiples(pins::MI210.matrix_operand, pins::MI210.matrix_workspace);
    pick_files(given, takes).map_err(|e| format!("{}: {:?}", e.manifest, e.why))
}

/// Asks it of `target`; and once more with one of its kernels gone, which has to be refused.
fn ask(target: &Application, config: &str) -> Result<(), String> {
    let gpus = target.config.world.devices;
    let d = ReadPlans::from(as_started::started(target, config)?.plans).deployment;
    let (mut kernels, products) = (kernels_of(target, &d)?, products_of(&d)?);
    println!(
        "{} on {} GPUs: {} kernels, {} products",
        target.name,
        gpus,
        kernels.len(),
        products.len()
    );
    asked_of(&kernels, &products, &d, MOST_SHARED, 1)?;
    let far = each_is_asked(&d, (&kernels, &products), |d| {
        asked_of(&kernels, &products, d, MOST_SHARED, 1)
    })?;
    println!(
        "{} on {gpus} GPUs: {} pointers with 32-bit offsets, each refused past its reach: {far:?}",
        target.name,
        far.len()
    );
    // Two names may have one launch digest: every file with the digest of the one taken out goes
    // too.
    let gone = kernels.pop().ok_or("no kernel was found")?;
    kernels.retain(|k| kernel_digest(k) != kernel_digest(&gone));
    match asked_of(&kernels, &products, &d, MOST_SHARED, 1) {
        Err(why) if why.contains("no file that was opened has the code of a launch") => Ok(()),
        other => Err(format!("without {}: {other:?}", gone.manifest)),
    }
}

#[test]
fn startup_takes_the_kernels_of_every_target() -> Result<(), String> {
    let targets = as_started::on_card("mi210")?;
    let wrong: Vec<String> = std::thread::scope(|s| {
        let asked: Vec<_> = targets
            .iter()
            .map(|(t, c)| {
                s.spawn(move || {
                    let gpus = t.config.world.devices;
                    ask(t, c).map_err(|why| format!("{} on {gpus} GPUs: {why}", t.name))
                })
            })
            .collect();
        asked
            .into_iter()
            .filter_map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err("a panic".to_string()))
                    .err()
            })
            .collect()
    });
    wrong
        .is_empty()
        .then_some(())
        .ok_or_else(|| wrong.join("\n"))
}
