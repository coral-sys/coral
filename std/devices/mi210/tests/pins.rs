//! Compares each pin with the committed kernel tree: a changed tree fails here with the value to
//! review.
use coral_backend_hip::rccl::{library_set_digest, TUNER_SHA256};
use coral_device_mi210::{constants, pins};
use coral_runtime_plugin::plugin::pinned::{pinned_files, NamedBytes};
use coral_tcb::digest::sha256;

type Failure = Box<dyn std::error::Error>;

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The digest as `src/pins.rs` writes it, to paste there once it is reviewed.
fn constant(d: &[u8; 32]) -> String {
    let row = |r: &[u8]| {
        format!(
            "    {},\n",
            r.iter()
                .map(|b| format!("0x{b:02x}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    d.chunks(16).map(row).collect()
}

/// The files of directory `dir` that end in `suffix`, by file name.
fn named(dir: &str, suffix: &str) -> Result<Vec<NamedBytes>, Failure> {
    let mut files = vec![];
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(suffix) {
            files.push((name, std::fs::read(e.path())?));
        }
    }
    files.sort();
    Ok(files)
}

/// The digest of the list of `files`, a line `<name> <sha256>` for each.
fn listed(files: &[NamedBytes]) -> [u8; 32] {
    let list: String = files
        .iter()
        .map(|(n, b)| format!("{n} {}\n", hex(&sha256(b))))
        .collect();
    sha256(list.as_bytes())
}

/// The manifests of directory `dir`, by file name. A directory without any is an error.
fn manifests(dir: &str) -> Result<Vec<NamedBytes>, Failure> {
    let files = named(dir, ".manifest")?;
    if files.is_empty() {
        return Err(format!("{dir}: no manifest").into());
    }
    Ok(files)
}

fn kernels() -> Result<Vec<NamedBytes>, Failure> {
    manifests(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/gfx90a/manifests"
    ))
}

fn picks() -> Result<Vec<NamedBytes>, Failure> {
    manifests(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/hipblaslt/manifests"
    ))
}

fn collectives() -> Result<Vec<NamedBytes>, Failure> {
    manifests(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/rccl/manifests"
    ))
}

#[test]
fn the_library_lists_are_the_pinned_ones() -> Result<(), Failure> {
    let list = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/rocm/closure-files"
    ))?;
    assert_eq!(
        hex(&sha256(&list)),
        hex(&pins::ROCM_CLOSURE),
        "left is the tree's"
    );
    let list = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/mi210/kernels/hipblaslt/library-files"
    ))?;
    assert_eq!(
        hex(&sha256(&list)),
        hex(&pins::HIPBLASLT),
        "left is the tree's"
    );
    Ok(())
}

/// What the line `key` of `text` says.
fn said<'a>(text: &'a str, key: &str) -> Result<&'a str, String> {
    let value = text.lines().find_map(|l| {
        l.strip_prefix(key)?
            .strip_prefix(" = \"")?
            .strip_suffix('"')
    });
    value.ok_or_else(|| format!("no line `{key} = \"...\"`"))
}

/// Checks that `vendor`, a vendor.toml, names the vendor of this crate's backend, and `files`, a
/// runtime-files.toml, the list of runtime files that the test above compares with `ROCM_CLOSURE`.
fn check_vendor_file(vendor: &str, files: &str) -> Result<(), Failure> {
    let (vendor, backend) = (said(vendor, "vendor")?, constants().backend);
    if backend.split(':').next() != Some(vendor) {
        return Err(format!("it says the vendor {vendor}, and this opens {backend}").into());
    }
    let list = said(files, "runtime_files")?;
    if list != "std/kernels/mi210/kernels/rocm/closure-files"
        || pins::MI210.runtime != pins::ROCM_CLOSURE
    {
        return Err(
            format!("it names {list}, and that is not the pinned list of runtime files").into(),
        );
    }
    Ok(())
}

/// The MI210's `vendor.toml` names the vendor whose card it really is, and the `runtime-files.toml`
/// of its compared replays the files that it really opens. By both, `tools/replay_sources.py`
/// decides which sources those replays rest on: it leaves out what belongs to another vendor.
#[test]
fn the_vendor_file_and_the_replays_list_say_what_is_opened_here() -> Result<(), Failure> {
    let vendor = include_str!("../vendor.toml");
    let files = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../release/replays/mi210/runtime-files.toml"
    ))?;
    check_vendor_file(vendor, &files)?;
    let refused = |from: &str, to: &str| {
        check_vendor_file(&vendor.replace(from, to), &files.replace(from, to))
            .map_err(|e| e.to_string())
    };
    let other = refused("\"hip\"", "\"cuda\"");
    assert_eq!(
        other,
        Err("it says the vendor cuda, and this opens hip:gfx90a".to_owned())
    );
    let other = refused("rocm/closure-files", "hipblaslt/library-files");
    let named = "std/kernels/mi210/kernels/hipblaslt/library-files";
    assert_eq!(
        other,
        Err(format!(
            "it names {named}, and that is not the pinned list of runtime files"
        ))
    );
    assert_eq!(
        refused("vendor =", "seller ="),
        Err("no line `vendor = \"...\"`".to_owned())
    );
    assert_eq!(
        refused("runtime_files =", "files ="),
        Err("no line `runtime_files = \"...\"`".to_owned())
    );
    Ok(())
}

#[test]
fn the_manifests_are_the_pinned_sets() -> Result<(), Failure> {
    let mut off = vec![];
    for (files, pin, what) in [
        (kernels()?, pins::KERNEL_MANIFESTS, "KERNEL_MANIFESTS"),
        (picks()?, pins::PICK_MANIFESTS, "PICK_MANIFESTS"),
    ] {
        let tree = listed(&files);
        if tree != pin {
            off.push(format!(
                "{what} is not of the {} manifests in the tree: write\n{}",
                files.len(),
                constant(&tree)
            ));
            continue;
        }
        // Control: the set without one manifest does not match the pin.
        assert!(pinned_files(files[1..].to_vec(), &pin).is_err());
        assert!(pinned_files(files, &pin).is_ok());
    }
    assert!(
        off.is_empty(),
        "std/devices/mi210/src/pins.rs: {}",
        off.join("\n")
    );
    Ok(())
}

/// The pin of the collective library is the digest of its two files' own pins, from which the
/// collectives' launch digests are made.
#[test]
fn the_collective_library_is_the_set_that_its_launches_name() {
    assert_eq!(
        hex(&library_set_digest(pins::RCCL, TUNER_SHA256)),
        hex(&pins::COLLECTIVE_LIBRARY),
        "left is the two files'"
    );
}

/// The tuner's own test uses the band tables of the pins.
#[test]
fn the_tuners_test_takes_these_tables() {
    let test = include_str!("../../../kernels/mi210/kernels/rccl/tuner/coral_tuner_test.c");
    for (name, table) in ["GOOD", "TREE"].into_iter().zip(pins::TABLES) {
        let line = format!("static const char* {name} = \"{}\";", table.bands);
        assert!(test.contains(&line), "{name}");
    }
}

#[test]
fn every_collective_and_every_pick_names_its_pinned_library() -> Result<(), Failure> {
    for (files, pin) in [(collectives()?, pins::RCCL), (picks()?, pins::HIPBLASLT)] {
        let line = format!("code-sha256 {}", hex(&pin));
        for (name, bytes) in files {
            assert!(
                String::from_utf8(bytes)?.lines().any(|l| l == line),
                "{name}"
            );
        }
    }
    Ok(())
}
