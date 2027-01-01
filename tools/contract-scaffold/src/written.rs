//! **The contracts of a kernel crate as their source files have them** ([`contracts`]): each one's
//! name and the rows of its attribute.

use std::path::Path;

/// A contract as its source file has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Written {
    /// `group/file.rs::name`.
    pub(super) name: String,
    /// The rows of its attribute, as text.
    pub(super) rows: String,
}

impl Written {
    /// Whether no plan picks a row of it: each says `on: UNSERVED`.
    #[cfg(test)]
    pub(super) fn is_unserved(&self) -> bool {
        let mut places = self
            .rows
            .split("on:")
            .skip(1)
            .map(str::trim_start)
            .peekable();
        places.peek().is_some() && places.all(|p| p.starts_with("UNSERVED"))
    }
}

/// The contracts of one source file, called `file`.
pub(super) fn written_in(file: &str, source: &str) -> Result<Vec<Written>, String> {
    let names = super::sync::contracts_in(source).map_err(|e| format!("{file}: {e}"))?;
    let code: Vec<&str> = source
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect();
    let code = code.join("\n");
    // The attribute may be written with its path, as `sync` reads it too.
    let is_contract = |attribute: &str| {
        let path = attribute
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != ':')
            .next()
            .unwrap_or_default();
        path.rsplit("::").next() == Some("kernel_contract")
    };
    let blocks = code.split("#[").skip(1).filter(|a| is_contract(a));
    let blocks: Vec<&str> = blocks
        .map(|b| b.split("pub fn ").next().unwrap_or_default())
        .collect();
    if blocks.len() != names.len() {
        return Err(format!(
            "{file}: {} contracts, and the rows of {}",
            names.len(),
            blocks.len()
        ));
    }
    Ok(names
        .into_iter()
        .zip(blocks)
        .map(|(n, rows)| Written {
            name: format!("{file}::{n}"),
            rows: rows.into(),
        })
        .collect())
}

/// Every contract under `dir` (`src/contracts`), by file: those in the folder of a group, and those
/// that stand beside the groups.
pub(super) fn contracts(dir: &Path) -> Result<Vec<Written>, String> {
    let named = |e: std::io::Error| format!("{}: {e}", dir.display());
    let (mut files, mut out) = (vec![], vec![]);
    for group in std::fs::read_dir(dir).map_err(named)? {
        let group = group.map_err(named)?.path();
        if group.is_dir() {
            for file in std::fs::read_dir(&group).map_err(named)? {
                files.push(file.map_err(named)?.path());
            }
        } else {
            files.push(group);
        }
    }
    files.sort();
    for path in files
        .iter()
        .filter(|p| p.extension().is_some_and(|x| x == "rs") && p.is_file())
        .filter(|p| p.file_name().is_some_and(|n| n != "mod.rs"))
    {
        let short = path.strip_prefix(dir).unwrap_or(path).display().to_string();
        out.extend(written_in(
            &short,
            &std::fs::read_to_string(path).map_err(named)?,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "written_tests.rs"]
mod tests;
