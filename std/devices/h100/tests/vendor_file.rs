//! The H100's `vendor.toml` names the vendor and the files that the H100 really opens. By that
//! file, `tools/replay_sources.py` decides which sources the H100's compared replays rest on: it
//! leaves out what belongs to another vendor.
use coral_device_h100::{constants, pins};

/// Checks that `text`, a vendor.toml, names the vendor of this crate's backend and the list of
/// runtime files that `tests/pins.rs` compares with `pins::RUNTIME`.
fn check_vendor_file(text: &str) -> Result<(), String> {
    let said = |key: &str| {
        let value = text.lines().find_map(|l| {
            l.strip_prefix(key)?
                .strip_prefix(" = \"")?
                .strip_suffix('"')
        });
        value.ok_or_else(|| format!("no line `{key} = \"...\"`"))
    };
    let (vendor, backend) = (said("vendor")?, constants().backend);
    if backend.split(':').next() != Some(vendor) {
        return Err(format!(
            "it says the vendor {vendor}, and this opens {backend}"
        ));
    }
    let list = said("runtime_files")?;
    if list != "std/kernels/h100/kernels/cuda/closure-files" || pins::H100.runtime != pins::RUNTIME
    {
        return Err(format!(
            "it names {list}, and that is not the pinned list of runtime files"
        ));
    }
    Ok(())
}

#[test]
fn the_replays_vendor_file_says_what_is_opened_here() -> Result<(), String> {
    let text = include_str!("../../../../release/replays/h100/vendor.toml");
    check_vendor_file(text)?;
    let refused = |from: &str, to: &str| check_vendor_file(&text.replace(from, to));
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
    Ok(())
}
