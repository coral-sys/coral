//! **Each kernel of `tests/planted` can stand in its right one's place**
//! (`graph_order/engine/planted_files.rs`; compiled only with `--cfg coral_fake_driver`): the tool
//! that asks a kernel reads its files, the table of its struct too, and it takes the arguments that
//! the served kernel takes. No object is in git, so a stand-in under a pin of its own is read in
//! its place.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_gpu::files::{KernelFile, ObjectKind};
use coral_backend_gpu::table::kernel_digest;
use coral_tcb::digest::sha256;
use planted_files::read;
use std::path::{Path, PathBuf};

#[path = "graph_order/engine/planted_files.rs"]
mod planted_files;

/// The served kernels of each card, and the broken ones.
const H100: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/h100/kernels"
);
const MI210: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/mi210/kernels"
);
const PLANTED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../planted");

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The files of `dir`, by name.
fn listed(dir: &Path) -> Vec<PathBuf> {
    let all = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut all: Vec<PathBuf> = all.map(|f| f.expect("a file").path()).collect();
    all.sort();
    all
}

/// The files of one kernel as a run on a card has them, in a folder of their own: the manifest with
/// a stand-in's pin, the stand-in, and the table of its struct if the tree has one.
struct Laid {
    dir: PathBuf,
    kind: ObjectKind,
    manifest: PathBuf,
    object: PathBuf,
    /// The pin that the tree's manifest has.
    pin: String,
}

impl Laid {
    fn of(kind: ObjectKind, manifest: &Path) -> Laid {
        let entry = manifest
            .file_stem()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        let dir =
            std::env::temp_dir().join(format!("coral-planted-{}-{entry}", std::process::id()));
        std::fs::create_dir(&dir).expect("a new folder");
        let text = std::fs::read_to_string(manifest).expect("a manifest");
        let pin = text
            .lines()
            .find_map(|l| l.strip_prefix("code-sha256 "))
            .expect("a pin")
            .to_string();
        let code = format!("a stand-in for {entry}\n\0").into_bytes();
        let ending = if matches!(kind, ObjectKind::Cubin) {
            "cubin"
        } else {
            "hsaco"
        };
        let of = |ending: &str| dir.join(format!("{entry}.{ending}"));
        let laid = Laid {
            kind,
            manifest: of("manifest"),
            object: of(ending),
            pin,
            dir: dir.clone(),
        };
        std::fs::write(
            &laid.manifest,
            text.replace(&laid.pin, &hex(&sha256(&code))),
        )
        .expect("the manifest");
        std::fs::write(&laid.object, code).expect("the object");
        let table = manifest
            .parent()
            .and_then(Path::parent)
            .expect("a folder")
            .join(format!("structs/{entry}.fields"));
        if table.exists() {
            std::fs::copy(table, of("fields")).expect("the table");
        }
        laid
    }

    fn read(&self) -> Result<KernelFile, String> {
        read(
            self.kind,
            self.manifest.to_str().expect("text"),
            self.object.to_str().expect("text"),
        )
    }
}

impl Drop for Laid {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The served kernel `entry` of the card whose kernels are in `tree`, by its one manifest there.
fn served(tree: &str, kind: ObjectKind, entry: &str) -> Laid {
    let sets = listed(Path::new(tree));
    let all: Vec<PathBuf> = sets
        .iter()
        .map(|s| s.join(format!("manifests/{entry}.manifest")))
        .filter(|m| m.exists())
        .collect();
    let [one] = all.as_slice() else {
        panic!("{entry}: {} served manifests", all.len())
    };
    Laid::of(kind, one)
}

/// What a launch of it is made by.
fn launched(k: &KernelFile) -> String {
    format!(
        "{:?}",
        (
            &k.slots,
            &k.by_value,
            &k.abi_sizes,
            k.block,
            k.cluster,
            k.smem,
            &k.symbol
        )
    )
}

#[test]
fn a_broken_kernel_takes_what_the_right_one_takes() {
    let (mut structs, mut read) = (0, [0, 0]);
    for folder in listed(Path::new(PLANTED)).iter().filter(|f| f.is_dir()) {
        let h100 = folder
            .file_name()
            .expect("a name")
            .to_string_lossy()
            .starts_with("sm90");
        let (tree, kind, digests) = if h100 {
            (
                H100,
                ObjectKind::Cubin,
                coral_kernel_h100::launch_digests::LAUNCH_DIGESTS,
            )
        } else {
            (
                MI210,
                ObjectKind::Hsaco,
                coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS,
            )
        };
        for manifest in listed(&folder.join("manifests")) {
            let entry = manifest
                .file_stem()
                .expect("a name")
                .to_string_lossy()
                .into_owned();
            let right = entry
                .split_once("_mut_")
                .unwrap_or_else(|| panic!("{entry}: no broken kernel's name"))
                .0;
            let (laid, good) = (Laid::of(kind, &manifest), served(tree, kind, right));
            let broken = laid.read().unwrap_or_else(|why| panic!("{entry}: {why}"));
            let mut whole = good.read().unwrap_or_else(|why| panic!("{right}: {why}"));
            assert_eq!(launched(&broken), launched(&whole), "{entry}");

            // By its own pin the right one has the digest that the tool looks it up by.
            let byte =
                |i: usize| u8::from_str_radix(&good.pin[2 * i..2 * i + 2], 16).expect("a digest");
            whole.code_sha256 = std::array::from_fn(byte);
            let listed = digests
                .iter()
                .find(|d| d.0 == right)
                .unwrap_or_else(|| panic!("{right} is in no list"));
            assert_eq!(
                kernel_digest(&whole).map(|d| hex(&d)).as_deref(),
                Some(listed.1),
                "{right}"
            );

            // A struct without its table says nothing of a launch's arguments, and is refused
            // before any launch.
            let table = laid.manifest.with_extension("fields");
            if table.exists() {
                std::fs::remove_file(&table).expect("the table goes");
                let why = laid.read().expect_err("a struct without its table");
                assert!(
                    why.contains("takes a struct") && why.contains(&*table.to_string_lossy()),
                    "{why}"
                );
                structs += 1;
            }
            std::fs::write(&laid.object, "another object").expect("the object");
            assert!(
                laid.read().is_err_and(|why| why.contains("OffItsPin")),
                "{entry}: another object"
            );
            read[usize::from(h100)] += 1;
        }
    }
    assert!(
        structs > 0 && read[0] > 0 && read[1] > 0,
        "{structs} structs, {read:?} kernels"
    );
}
