//! Which cfgs and features make a build a test build. The build script and the crate's tests both
//! compile this file.
use std::collections::BTreeSet;

/// The cfgs that rustc itself sets for the target of every served build (x86-64 Linux with glibc),
/// each with the values it may have there. A cfg with several values at once must match one entry
/// whole. `None`: any value, since a build may choose the processor's features. Any cfg that is not
/// listed makes a test build.
const OF_RUSTC: [(&str, Option<&[&str]>); 14] = [
    ("debug_assertions", Some(&[""])),
    ("panic", Some(&["unwind", "abort"])),
    ("target_abi", Some(&[""])),
    ("target_arch", Some(&["x86_64"])),
    ("target_endian", Some(&["little"])),
    ("target_env", Some(&["gnu"])),
    ("target_family", Some(&["unix"])),
    ("target_feature", None),
    ("target_has_atomic", Some(&["16,32,64,8,ptr"])),
    (
        "target_has_atomic_primitive_alignment",
        Some(&["16,32,64,8,ptr"]),
    ),
    ("target_os", Some(&["linux"])),
    ("target_pointer_width", Some(&["64"])),
    ("target_vendor", Some(&["unknown"])),
    ("unix", Some(&[""])),
];

/// The cfgs that make a build a test build, sorted and written as rustc is given them, from the
/// build script's environment `variables` (name and value). These are every cfg that is not rustc's
/// own ([`OF_RUSTC`]) or has another value than listed, and every feature of this crate except
/// `default`. So a new cfg counts without anybody adding it to a list.
///
/// Cargo gives a build script `CARGO_CFG_<NAME>` for each cfg of the build, whether it comes from
/// `RUSTFLAGS` or from cargo's configuration, with commas between its values. A feature set by
/// `RUSTFLAGS` is only in `CARGO_CFG_FEATURE`. A feature asked of cargo is always in
/// `CARGO_FEATURE_<NAME>`, which is needed because a bare `--cfg feature` empties the other
/// variable; `_` is read as `-` there. A bare `--cfg feature` alone is not seen, since cargo gives
/// the same for no feature at all; the served build refuses it (`tools/served_rustc.sh`).
pub fn test_cfgs(variables: impl Iterator<Item = (String, String)>) -> Vec<String> {
    let (mut features, mut found) = (Vec::new(), BTreeSet::new());
    for (variable, value) in variables {
        if let Some(name) = variable.strip_prefix("CARGO_FEATURE_") {
            features.push(name.to_ascii_lowercase().replace('_', "-"));
        } else if variable == "CARGO_CFG_FEATURE" && !value.is_empty() {
            features.extend(value.split(',').map(str::to_string));
        } else if let Some(name) = variable
            .strip_prefix("CARGO_CFG_")
            .filter(|name| *name != "FEATURE")
        {
            let name = name.to_ascii_lowercase();
            match OF_RUSTC.iter().find(|(known, _)| *known == name) {
                Some((_, values)) if values.is_none_or(|v| v.contains(&value.as_str())) => {}
                Some(_) => found.extend([format!("{name}=\"{value}\"")]),
                None => found.extend([name]),
            }
        }
    }
    found.extend(
        features
            .into_iter()
            .filter(|name| name != "default")
            .map(|name| format!("feature=\"{name}\"")),
    );
    found.into_iter().collect()
}
