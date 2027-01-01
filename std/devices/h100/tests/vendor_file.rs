//! The H100's `vendor.toml` names the vendor whose card it really is, and the `runtime-files.toml`
//! of its compared replays the files that it really opens. By both, `tools/replay_sources.py`
//! decides which sources those replays rest on: it leaves out what belongs to another vendor.
use coral_device_h100::{constants, pins};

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
/// runtime-files.toml, the list of runtime files that `tests/pins.rs` compares with
/// `pins::RUNTIME`.
fn check_vendor_file(vendor: &str, files: &str) -> Result<(), String> {
    let (vendor, backend) = (said(vendor, "vendor")?, constants().backend);
    if backend.split(':').next() != Some(vendor) {
        return Err(format!(
            "it says the vendor {vendor}, and this opens {backend}"
        ));
    }
    let list = said(files, "runtime_files")?;
    if list != "std/kernels/h100/kernels/cuda/closure-files" || pins::H100.runtime != pins::RUNTIME
    {
        return Err(format!(
            "it names {list}, and that is not the pinned list of runtime files"
        ));
    }
    Ok(())
}

#[test]
fn the_vendor_file_and_the_replays_list_say_what_is_opened_here() -> Result<(), String> {
    let vendor = include_str!("../vendor.toml");
    let files = include_str!("../../../../release/replays/h100/runtime-files.toml");
    check_vendor_file(vendor, files)?;
    let refused = |from: &str, to: &str| {
        check_vendor_file(&vendor.replace(from, to), &files.replace(from, to))
    };
    let other = refused("\"cuda\"", "\"hip\"");
    assert_eq!(
        other,
        Err("it says the vendor hip, and this opens cuda:sm_90".to_owned())
    );
    let named = "std/kernels/h100/kernels/cublaslt/library-files";
    let other = refused("cuda/closure-files", "cublaslt/library-files");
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
