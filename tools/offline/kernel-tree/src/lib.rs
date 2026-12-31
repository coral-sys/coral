//! **A committed kernel tree, read by path**: the files under `std/kernels/<device>/kernels`
//! (kernel manifests, the hipBLASLt record) that the offline tools and the hardware tests read at
//! run time, through one reader rather than one walk per crate. Nothing is parsed beyond each
//! manifest's `entry` line; callers read the rest with their own readers (the verified
//! `parse_manifest`, the BLASLt line readers).
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

/// **Every manifest under kernel tree `tree`**, at any depth, sorted by path:
/// `(entry, path, text)`, the entry being the value of the manifest's `entry` line.
///
/// # Errors
/// A directory or file that does not read, or a `.manifest` file with no `entry` line.
pub fn manifests(tree: &Path) -> Result<Vec<(String, PathBuf, String)>, String> {
    let mut files = Vec::new();
    let mut stack = vec![tree.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let p = e.map_err(|e| format!("{}: {e}", dir.display()))?.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "manifest") {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut out = Vec::with_capacity(files.len());
    for p in files {
        let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let entry = text
            .lines()
            .find_map(|l| l.strip_prefix("entry "))
            .map(|e| e.trim().to_string())
            .ok_or_else(|| format!("{}: no entry line", p.display()))?;
        out.push((entry, p, text));
    }
    Ok(out)
}

/// **A file of kernel tree `tree`'s hipBLASLt record** (`hipblaslt/<name>`: `products.txt`,
/// `library-files`).
///
/// # Errors
/// A name that is not a plain file name (a path separator or `..`), or a file that does not read.
pub fn hipblaslt_file(tree: &Path, name: &str) -> Result<String, String> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        return Err(format!("{name:?}: not a file name of the hipBLASLt record"));
    }
    let p = tree.join("hipblaslt").join(name);
    std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))
}

#[cfg(test)]
mod tests;
