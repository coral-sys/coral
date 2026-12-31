//! **What this project's declarations say of a kernel's pointers.** A set of kernels has files
//! `*.family` with an entry for a build: what each parameter is, `param NAME buf USE FORMAT ..`, or
//! `param NAME null` for a pointer that no launch passes. They are written by hand from the
//! kernel's own documentation.
//!
//! **A number that stands in the kernel's compiled text** is a line `built NAME NUMBER`: a width, a
//! table's rows, the parts of an epsilon. No launch says it and the manifest does not name it, so
//! it goes into the table as a constant of the build, and a contract that does not answer for it,
//! or says another, does not compile. The line `built ROWS_MOST` gives the most rows of a launch,
//! the number of `rel AtMost rows N`.
use super::{read, stem};
use std::path::{Path, PathBuf};

/// Pointers by name, each with the file's word for its format: none for a pointer that is `null`,
/// or has no word.
pub type Pointers = Vec<(String, Option<String>)>;

/// The constant that holds the most rows of a launch, for an entry that says `built ROWS_MOST`.
pub const ROWS_MOST: &str = "ROWS_MOST";

/// What an entry of a `.family` file says of its build.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SaidKernel {
    pub pointers: Pointers,
    /// The numbers of its compiled text, and [`ROWS_MOST`], in the file's order.
    pub built: Vec<(String, u64)>,
}

/// One entry of a `.family` file.
#[derive(Clone, Debug)]
pub struct Declaration {
    /// The file, as a message names it.
    pub file: String,
    pub entry: String,
    /// The set of kernels that the file is of.
    set: PathBuf,
    /// The build's symbol, and the SHA-256 of the source that it was made from, by its manifest.
    made: Option<(String, String)>,
    pub pointers: Pointers,
    /// [`SaidKernel::built`].
    pub built: Vec<(String, u64)>,
}

/// The symbol of a build and the SHA-256 of its source file, where its manifest says both.
fn made(manifest: &str) -> Option<(String, String)> {
    let line = |key: &str| {
        manifest
            .lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(' '))
    };
    let sha256 = line("provenance source")?.split_whitespace().nth(1)?;
    Some((line("symbol")?.to_string(), sha256.to_string()))
}

/// The entries of a `.family` text, each with what it says.
///
/// # Errors
/// A `built` line that is not a name and a whole number, a name that an entry says twice, and
/// [`ROWS_MOST`] of an entry whose relations before that line bound no rows.
fn entries(text: &str) -> Result<Vec<(String, SaidKernel)>, String> {
    let mut out: Vec<(String, SaidKernel, Option<u64>)> = vec![];
    for line in text.lines() {
        let words: Vec<&str> = line
            .split('#')
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        if let ["entry", name, ..] = words[..] {
            out.push((name.to_string(), SaidKernel::default(), None));
            continue;
        }
        let Some((entry, said, most)) = out.last_mut() else {
            continue;
        };
        match words[..] {
            ["param", name, "buf" | "opt", _, format, ..] => {
                said.pointers
                    .push((name.to_string(), Some(format.to_string())));
            }
            ["param", name, "buf" | "opt" | "null", ..] => {
                said.pointers.push((name.to_string(), None))
            }
            ["rel", "AtMost", "rows", n] => *most = n.parse().ok(),
            ["built", ref of @ ..] => {
                let number = match *of {
                    [ROWS_MOST] => most.map(|n| (ROWS_MOST, n)),
                    [name, n] if name != ROWS_MOST => n.parse().ok().map(|n| (name, n)),
                    _ => None,
                };
                let new = number.filter(|(name, _)| said.built.iter().all(|b| b.0 != *name));
                let wrong = || {
                    format!(
                        "{entry}: `{}` is no `built NAME NUMBER` said once",
                        line.trim()
                    )
                };
                let (name, n) = new.ok_or_else(wrong)?;
                said.built.push((name.to_string(), n));
            }
            _ => {}
        }
    }
    Ok(out
        .into_iter()
        .map(|(entry, said, _)| (entry, said))
        .collect())
}

/// The paths in `dir`, sorted; none where there is no such directory.
fn paths(dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !dir.is_dir() {
        return Ok(vec![]);
    }
    let named = |e: std::io::Error| format!("{}: {e}", dir.display());
    let all = std::fs::read_dir(dir).map_err(named)?;
    let mut all = all
        .map(|f| f.map(|f| f.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(named)?;
    all.sort();
    Ok(all)
}

/// **The declarations of the devices** whose `kernels/` directories `devices` are.
///
/// # Errors
/// A file that cannot be read, by its path.
pub fn declarations(devices: &[&Path]) -> Result<Vec<Declaration>, String> {
    let mut out = vec![];
    for device in devices {
        for set in paths(device)? {
            for path in paths(&set)?
                .iter()
                .filter(|p| p.extension().is_some_and(|e| e == "family"))
            {
                let said = entries(&read(path)?.unwrap_or_default())
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                for (entry, SaidKernel { pointers, built }) in said {
                    let manifest = read(&set.join("manifests").join(format!("{entry}.manifest")))?;
                    let made = manifest.as_deref().and_then(made);
                    let file = format!("{}.family", stem(path));
                    out.push(Declaration {
                        file,
                        entry,
                        set: set.clone(),
                        made,
                        pointers,
                        built,
                    });
                }
            }
        }
    }
    Ok(out)
}

impl Declaration {
    /// Whether it is build `entry`'s own, of `set`.
    pub fn is_of(&self, set: &Path, entry: &str) -> bool {
        self.set == set && self.entry == entry
    }
}

/// **The declarations that hold for build `entry` of `set`**: its own; or else those of a build
/// with the same symbol from the same source file, by its SHA-256, whose `pointers` have the same
/// names. So one declaration serves a kernel that is built for two devices, or under two entries. A
/// source that copies bytes serves two formats, one a build: there each build says its own, and one
/// that says none is refused, since the others disagree.
pub fn of_build<'a>(
    all: &'a [Declaration],
    set: &Path,
    entry: &str,
    manifest: &[u8],
    pointers: &[&str],
) -> Vec<&'a Declaration> {
    let made = std::str::from_utf8(manifest).ok().and_then(made);
    let own = |d: &&Declaration| d.is_of(set, entry);
    let same_names = |d: &Declaration| {
        d.pointers.len() == pointers.len()
            && d.pointers
                .iter()
                .all(|(name, _)| pointers.contains(&name.as_str()))
    };
    let twin = |d: &&Declaration| made.is_some() && d.made == made && same_names(d);
    let its: Vec<_> = all.iter().filter(own).collect();
    if its.is_empty() {
        all.iter().filter(twin).collect()
    } else {
        its
    }
}

#[cfg(test)]
#[path = "declared_tests.rs"]
mod tests;
