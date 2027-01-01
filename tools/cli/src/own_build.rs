//! Whether this `cargo-coral` was built from the workspace's own `tools/cli`.
//!
//! A `cargo-coral` installed once into a cargo home stays first for `cargo coral` after the tool
//! changes. On 12-31 one from before the seed went to the named crate alone measured with `build`:
//! it gave vstd the seed, and at seeds 1 to 4 no crate was measured. `cargo coral cost` therefore
//! refuses a binary whose measuring sources differ from the workspace's;
//! `cargo run -p cargo-coral -- coral cost ..` runs the checkout's own.

use std::path::Path;

/// The sources this binary was built from that decide what `cost` measures, by their names in
/// `tools/cli/src`.
const OWN_SOURCES: [(&str, &str); 3] = [
    ("cost.rs", include_str!("cost.rs")),
    ("lib.rs", include_str!("lib.rs")),
    ("main.rs", include_str!("main.rs")),
];

/// The files of `OWN_SOURCES` that differ in the workspace `workspace`'s own `tools/cli/src`
/// from the text this binary was built from; empty when the workspace has no such folder.
pub fn stale_sources(workspace: &Path) -> Vec<String> {
    let src = workspace.join("tools").join("cli").join("src");
    if !src.is_dir() {
        return Vec::new();
    }
    OWN_SOURCES
        .iter()
        .filter(|(name, text)| {
            std::fs::read_to_string(src.join(name)).ok().as_deref() != Some(text)
        })
        .map(|(name, _)| name.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A binary built from the workspace's own `tools/cli` passes; one whose `cost.rs` the
    /// workspace has since changed (the copy in a cargo home that gave vstd the seed) is named; a
    /// workspace without that folder is not looked at.
    #[test]
    fn a_binary_built_from_other_sources_is_named() {
        let ws = std::env::temp_dir().join(format!("own-build-test-{}", std::process::id()));
        std::fs::remove_dir_all(&ws).unwrap_or(());
        std::fs::create_dir_all(&ws).unwrap();
        assert!(stale_sources(&ws).is_empty());
        let src = ws.join("tools/cli/src");
        std::fs::create_dir_all(&src).unwrap();
        for (name, text) in OWN_SOURCES {
            std::fs::write(src.join(name), text).unwrap();
        }
        assert!(stale_sources(&ws).is_empty());
        let edited = OWN_SOURCES[0].1.replace("\"focus\"", "\"build\"");
        assert_ne!(edited, OWN_SOURCES[0].1);
        std::fs::write(src.join("cost.rs"), edited).unwrap();
        assert_eq!(stale_sources(&ws), ["cost.rs"]);
        std::fs::remove_file(src.join("main.rs")).unwrap();
        assert_eq!(stale_sources(&ws), ["cost.rs", "main.rs"]);
        std::fs::remove_dir_all(&ws).unwrap();
    }
}
