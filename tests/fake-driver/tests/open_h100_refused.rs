//! **The H100's startup runs only what the H100's own kernels are declared to be**: its startup
//! with its own lists of kernels and products, over the small plans of `open_mi210.rs`, whose
//! kernels are the MI210's. By the H100's declarations they are refused for that. With made-up
//! kernels that declare them they pass that check, and are refused as no contract of the H100's
//! card names a build of their code.
//!
//! The manifests are the tree's, under the pins that ship. The CUDA runtime and cuBLASLt are
//! stand-ins with pins of their own: neither is in the tree, and no case here gets as far as
//! loading one.
#![cfg(coral_fake_driver)]
use coral_fake_driver::startup::{open_as, open_as_root};
use coral_fake_driver::small;
use coral_device_h100::{pins, H100Kernels, H100Target};
use coral_backend_gpu_init::Pins;
use coral_plan_devices::declared::{not_as_declared, not_made_for, other_target};
use coral_plan_schema::data::DeviceKindWire;
use coral_plan_schema::open::{FileGroup, NamedFile, OpenConfig, OpenRefusedWire};
use coral_tcb::digest::sha256;
use std::path::Path;

const TREE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../std/kernels/h100");

/// The files that `list` names in the tree, a line for each: entry, path, digest. Each is given by
/// its entry and the ending `ext`.
fn listed(list: &str, ext: &str) -> Result<Vec<NamedFile>, String> {
    let file = |line: &str| {
        let [entry, path, _] = line.split(' ').collect::<Vec<_>>()[..] else {
            return Err(format!("no line: {line}"));
        };
        let bytes =
            std::fs::read(Path::new(TREE).join(path)).map_err(|e| format!("{path}: {e}"))?;
        Ok(NamedFile {
            name: format!("{entry}.{ext}"),
            bytes,
        })
    };
    list.lines()
        .filter(|l| !l.starts_with('#'))
        .map(file)
        .collect()
}

/// The pin of a group with this one file.
fn pin(file: &NamedFile) -> [u8; 32] {
    let sha: String = sha256(&file.bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    sha256(format!("{} {sha}\n", file.name).as_bytes())
}

/// The small one-GPU plans with their weights, for the H100: its files in place of the MI210's.
fn config() -> Result<(OpenConfig, Pins), String> {
    let (mut c, _) = small::right()?;
    let runtime = NamedFile {
        name: "libcudart.so.13".into(),
        bytes: b"a runtime".to_vec(),
    };
    let library = NamedFile {
        name: "libcublasLt.so.13".into(),
        bytes: b"a library".to_vec(),
    };
    let own = Pins {
        runtime: pin(&runtime),
        matrix_library: pin(&library),
        ..pins::H100
    };
    let group = |name: &str, files| FileGroup {
        name: name.into(),
        files,
    };
    c.files = vec![
        group("kernel manifests", listed(pins::KERNELS, "manifest")?),
        group("pick manifests", listed(pins::PICKS, "manifest")?),
        group("struct tables", listed(pins::STRUCTS, "fields")?),
        group("CUDA runtime", vec![runtime]),
        group("cuBLASLt", vec![library]),
        group("code objects", vec![]),
    ];
    Ok((c, own))
}

/// **The H100's startup takes a plan of its own kernels alone**: the MI210's plans, with every file
/// of the H100 in its place, are refused since their GPU is another card. Taken for the H100's
/// kernels with their device renamed, they are refused still: no kernel of the H100 is declared so.
/// Control: with made-up kernels that declare them, the same config passes that check and is
/// refused as no contract of the H100's card names a build of the kernels' code.
#[test]
fn plans_of_another_targets_kernels_are_refused() -> Result<(), String> {
    let refused =
        |c: OpenConfig, own: Pins, by_the_h100: bool| -> Result<OpenRefusedWire, String> {
            let target = H100Target::pinned(own);
            let left = if by_the_h100 {
                open_as::<H100Kernels, _, _>(c, target)
                    .err()
                    .map(|n| n.into_parts())
            } else {
                open_as_root(c, target).err().map(|n| n.into_parts())
            };
            let (why, closed) = left.ok_or("an H100 opened")?;
            closed.map_err(|f| format!("no GPU is asked for here: {f:?}"))?;
            Ok(why)
        };
    let (c, own) = config()?;
    let why = format!("{:?}", refused(c, own, true)?);
    assert!(
        why.contains(other_target()),
        "the plans are an MI210's: {why}"
    );
    let (mut c, own) = config()?;
    for d in &mut c.plan.devices {
        if let DeviceKindWire::Device { backend } = &mut d.kind {
            *backend = coral_device_h100::constants().backend;
        }
    }
    let why = format!("{:?}", refused(c, own, true)?);
    assert!(
        why.contains(not_made_for()) || why.contains(not_as_declared()),
        "{why}"
    );
    let (c, own) = config()?;
    let OpenRefusedWire::Files { group, why } = refused(c, own, false)? else {
        return Err("another refusal".into());
    };
    assert_eq!(group, "kernel manifests");
    assert!(
        why.contains("is launched, and no contract of the card names it"),
        "{why}"
    );
    Ok(())
}
