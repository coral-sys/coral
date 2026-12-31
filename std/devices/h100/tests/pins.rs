//! Compares each pin of the vendor's files with the committed kernel tree: a changed tree fails
//! here with the value to review. The servers' lists and their pins are compared in
//! `tests/plans/tests/h100_pins.rs`.
use coral_backend_cuda::nccl::{first_calls, library_set_digest, tuner_sha256, BandTable, TunerFile};
use coral_device_h100::{pins, H100Vendor};
use coral_backend_gpu_init::VendorOpener;
use coral_tcb::digest::sha256;
use std::path::Path;

type Failure = Box<dyn std::error::Error>;

const TREE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/h100");

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The digest of a list of files, one line `<name> <sha256>` for each.
fn digest(files: &[(&str, &str)]) -> [u8; 32] {
    sha256(
        files
            .iter()
            .map(|(name, sha)| format!("{name} {sha}\n"))
            .collect::<String>()
            .as_bytes(),
    )
}

#[test]
fn the_library_lists_are_the_pinned_ones() -> Result<(), Failure> {
    let runtime = std::fs::read(Path::new(TREE).join("kernels/cuda/closure-files"))?;
    assert_eq!(
        hex(&sha256(&runtime)),
        hex(&pins::RUNTIME),
        "left is the tree's"
    );
    let library = std::fs::read_to_string(Path::new(TREE).join("kernels/cublaslt/library-files"))?;
    assert_eq!(
        hex(&sha256(library.as_bytes())),
        hex(&pins::MATRIX_LIBRARY),
        "left is the tree's"
    );
    // The picks were recorded on that library: the record's line names the same file and digest,
    // and then its version.
    let record = std::fs::read_to_string(Path::new(TREE).join("kernels/cublaslt/library"))?;
    assert!(
        record.starts_with(library.trim_end()) && library.lines().count() == 1,
        "{record}"
    );
    Ok(())
}

/// Every collective in the kernel tree was recorded on the pinned NCCL.
#[test]
fn every_collective_names_the_pinned_nccl() -> Result<(), Failure> {
    let own = format!("code-sha256 {}", hex(&pins::NCCL));
    let mut seen = 0;
    for file in std::fs::read_dir(Path::new(TREE).join("kernels/nccl/manifests"))? {
        let path = file?.path();
        let text = std::fs::read_to_string(&path)?;
        assert!(
            text.lines().any(|l| l == "vendor-lib libnccl.so.2"),
            "{}: another library",
            path.display()
        );
        assert!(
            text.lines().any(|l| l == own),
            "{}: another NCCL",
            path.display()
        );
        seen += 1;
    }
    assert!(seen > 0, "no manifest was read");
    Ok(())
}

/// The pin of each collective library is the digest that the launch digests of its collectives are
/// made from: that of the list of the two files' own pins, the tuner's being the one that the
/// table's row names. Control: with the other row's plug-in the digest is another.
#[test]
fn the_collective_library_is_the_set_that_its_launches_name() {
    let [two, four] = pins::TABLES;
    assert_eq!([two.bands, four.bands], [pins::BANDS, pins::BANDS_FOUR]);
    let of = |table: BandTable<TunerFile>| {
        hex(&library_set_digest(pins::NCCL, tuner_sha256(table.with)))
    };
    for (table, other, pin) in [
        (two, four, pins::COLLECTIVE_LIBRARY),
        (four, two, pins::COLLECTIVE_LIBRARY_OF_FOUR),
    ] {
        assert_eq!(of(table), hex(&pin), "{}", table.bands);
        assert_ne!(of(other), hex(&pin), "{}: another plug-in", table.bands);
    }
}

/// The plug-in's own test uses the band tables of the pins.
#[test]
fn the_plug_ins_test_takes_these_tables() {
    let test = include_str!("../../../kernels/h100/kernels/nccl/tuner/coral_tuner_test.c");
    for (name, table) in [("GOOD", pins::BANDS), ("FOUR", pins::BANDS_FOUR)] {
        let line = format!("static const char* {name} = \"{table}\";");
        assert!(test.contains(&line), "{name}");
    }
}

/// **Every sum of four H100s is by the tree**, whatever its size: with the ring, a row's sum
/// depends on its position in the buffer. Control: two H100s use the ring, which rounds only once
/// there.
#[test]
fn four_gpus_add_by_the_tree_alone() {
    let by = |table| -> Vec<_> {
        first_calls(table)
            .unwrap_or_default()
            .iter()
            .filter(|c| c.op == "ar")
            .map(|c| c.algorithm)
            .collect()
    };
    assert_eq!(by(pins::BANDS_FOUR), ["tree"; 2]);
    assert_eq!(by(pins::BANDS), ["ring"; 3]);
}

/// **The driver files that one H100 opens from** are these four, in this order. The file for NCCL
/// is listed separately, and device initialization without NCCL does not read it
/// (`std/drivers/cuda/tests/opening`).
#[test]
fn one_h100_opens_from_four_files_of_the_driver() {
    let [d] = &pins::DRIVERS;
    let shas: Vec<(&str, String)> = [("libcuda.so.1", d.sha256)]
        .iter()
        .chain(d.others)
        .map(|(name, sha)| (*name, hex(sha)))
        .collect();
    let list: Vec<(&str, &str)> = shas
        .iter()
        .map(|(name, sha)| (*name, sha.as_str()))
        .collect();
    assert_eq!((d.version, list.len()), ("580.196.07", 4));
    assert_eq!(
        hex(&digest(&list)),
        "78f3180daad53a75b9f102077ee0316ffb3acd33263859c76297950785b66c41",
        "{list:#?}"
    );
    assert_eq!(
        d.for_nccl.iter().map(|f| f.0).collect::<Vec<_>>(),
        ["libnvidia-ml.so.1"]
    );
}

/// Within a driver build, no two files have the same digest.
#[test]
fn a_driver_build_names_each_file_once() {
    for d in &pins::DRIVERS {
        let named = || d.others.iter().chain(d.for_nccl);
        let mut all: Vec<[u8; 32]> = named().map(|o| o.1).chain([d.sha256]).collect();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), named().count() + 1, "{}", d.version);
    }
    assert_eq!(
        (
            H100Vendor::runtime_name(),
            H100Vendor::matrix_library_name()
        ),
        ("CUDA runtime", "cuBLASLt")
    );
}

/// The alignments that were measured for the pinned cuBLASLt: 16 bytes for an operand, 256 for the
/// workspace. Another library has to be measured again.
#[test]
fn the_matrix_library_asks_what_was_measured() {
    assert_eq!(
        (pins::H100.matrix_operand, pins::H100.matrix_workspace),
        (16, 256)
    );
}
