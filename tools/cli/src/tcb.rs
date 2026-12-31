//! **`cargo coral tcb --bin NAME`: the trusted code one binary links.** Read-only: it checks
//! nothing and fails only when it cannot measure.
//!
//! The trusted code is what the `tcb-inventory` rule instance counts: its
//! `include` and `exclude` lists, counted by verus-lint (code lines only). This module keeps no
//! copy of either: it runs `tools/cap_delta.py --tcb-crates`, which builds the counting config from
//! that instance exactly as the merge gate does and prints verus-lint's per-crate counts as JSON
//! ([`Counts`]).
//!
//! The binary's link set comes from `cargo metadata`: the package that has a `bin` target named
//! `NAME`, then every package reachable from it over normal dependencies (dev and build
//! dependencies are not linked into it). Cargo's resolve is the whole workspace's, with features
//! unified across its members and every target platform's dependencies, so the set can be larger
//! than what one build links, never smaller.
//!
//! The report lists every linked crate that the instance counts, with its counted non-test and
//! total lines and the trust assumptions that name it, plus the total. A trust assumption is one
//! file under the instance's ledger directory (`trust/assumptions/<name>.md`); it names a crate
//! when it is filed under the crate's path (a crate assumption) or when a path in one of its `File`
//! or `Crate` cells lies in the crate's directory (the innermost crate directory holding it).
//! Linked crates that some trust assumption names but the instance does not count are listed too.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::host::Host;
use crate::Invocation;

/// What `cargo coral tcb` was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcbOpts {
    /// The workspace directory.
    pub ws: String,
    /// The binary target's name.
    pub bin: String,
    /// `--features`, passed to `cargo metadata`.
    pub features: Option<String>,
    /// Print JSON instead of the table.
    pub json: bool,
}

/// One package `cargo metadata` lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LinkedCrate {
    /// The package name.
    pub name: String,
    /// Its version.
    pub version: String,
    /// Its directory relative to the workspace root; `None` outside it (a registry or git crate).
    pub path: Option<String>,
}

/// The binary's package and every package it links.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Closure {
    /// The package holding the binary target.
    pub package: LinkedCrate,
    /// Every linked package, the binary's own included, by name then version.
    pub linked: Vec<LinkedCrate>,
    /// The directory of every package inside the workspace root (members and path dependencies),
    /// relative to it.
    pub dirs: Vec<String>,
}

#[derive(Deserialize)]
struct Meta {
    packages: Vec<Pkg>,
    workspace_members: Vec<String>,
    workspace_root: String,
    resolve: Option<Resolve>,
}

#[derive(Deserialize)]
struct Pkg {
    id: String,
    name: String,
    version: String,
    manifest_path: String,
    targets: Vec<Target>,
}

#[derive(Deserialize)]
struct Target {
    name: String,
    kind: Vec<String>,
}

#[derive(Deserialize)]
struct Resolve {
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    id: String,
    deps: Vec<NodeDep>,
}

#[derive(Deserialize)]
struct NodeDep {
    pkg: String,
    dep_kinds: Vec<DepKind>,
}

#[derive(Deserialize)]
struct DepKind {
    kind: Option<String>,
}

impl Pkg {
    fn linked(&self, root: &Path) -> LinkedCrate {
        let dir = Path::new(&self.manifest_path)
            .parent()
            .unwrap_or(Path::new(""));
        let path = dir.strip_prefix(root).ok().map(|p| p.display().to_string());
        LinkedCrate {
            name: self.name.clone(),
            version: self.version.clone(),
            path,
        }
    }
}

/// **The binary `bin`'s [`Closure`]** from `cargo metadata --format-version 1` output `metadata`
/// (with its resolve, so not `--no-deps`): the one workspace member with a `bin` target named
/// `bin`, and every package reachable from it over dependency edges that have a normal kind.
///
/// # Errors
/// `metadata` is not such output, no member or more than one has that binary, or the resolve names
/// an unknown package.
pub fn closure(metadata: &str, bin: &str) -> Result<Closure, String> {
    let meta: Meta = serde_json::from_str(metadata).map_err(|e| format!("cargo metadata: {e}"))?;
    let root = Path::new(&meta.workspace_root);
    let by_id: BTreeMap<&str, &Pkg> = meta.packages.iter().map(|p| (p.id.as_str(), p)).collect();
    let owners: Vec<&Pkg> = meta
        .workspace_members
        .iter()
        .filter_map(|id| by_id.get(id.as_str()).copied())
        .filter(|p| {
            p.targets
                .iter()
                .any(|t| t.name == bin && t.kind.iter().any(|k| k == "bin"))
        })
        .collect();
    let start = match owners.as_slice() {
        [one] => *one,
        [] => {
            return Err(format!(
                "no workspace member has a binary target named `{bin}`"
            ))
        }
        many => {
            let names: Vec<&str> = many.iter().map(|p| p.name.as_str()).collect();
            return Err(format!(
                "several workspace members have a binary named `{bin}`: {}",
                names.join(", ")
            ));
        }
    };
    let resolve = meta
        .resolve
        .as_ref()
        .ok_or("cargo metadata has no resolve (run without --no-deps)")?;
    let edges: BTreeMap<&str, Vec<&str>> = resolve
        .nodes
        .iter()
        .map(|n| {
            let normal = n
                .deps
                .iter()
                .filter(|d| d.dep_kinds.iter().any(|k| k.kind.is_none()));
            (n.id.as_str(), normal.map(|d| d.pkg.as_str()).collect())
        })
        .collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut todo = vec![start.id.as_str()];
    while let Some(id) = todo.pop() {
        if seen.insert(id) {
            todo.extend(edges.get(id).into_iter().flatten().copied());
        }
    }
    let mut linked = seen
        .iter()
        .map(|id| {
            by_id
                .get(id)
                .map(|p| p.linked(root))
                .ok_or(format!("the resolve names unknown package {id}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    linked.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
    let mut dirs: Vec<String> = meta
        .packages
        .iter()
        .filter_map(|p| p.linked(root).path)
        .collect();
    dirs.sort();
    dirs.dedup();
    Ok(Closure {
        package: start.linked(root),
        linked,
        dirs,
    })
}

/// One crate's counted code lines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Lines {
    /// Code lines outside test files.
    pub non_test: u64,
    /// Code lines, test files included.
    pub total: u64,
}

/// `cap_delta.py --tcb-crates` output: the instance's ledger directory and each counted crate's
/// lines, by crate path.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Counts {
    /// The trust ledger's directory, relative to the workspace (the instance's `ledger.file`).
    pub ledger: String,
    /// Each counted crate's lines, by its path relative to the workspace.
    pub crates: BTreeMap<String, Lines>,
}

/// **Parse `cap_delta.py --tcb-crates` output.**
///
/// # Errors
/// `json` is not that output.
pub fn counts(json: &str) -> Result<Counts, String> {
    serde_json::from_str(json).map_err(|e| format!("cap_delta.py --tcb-crates output: {e}"))
}

/// The innermost directory of `dirs` that holds `path` (or is it).
fn owner<'a>(path: &str, dirs: &'a [String]) -> Option<&'a str> {
    let path = path.trim_end_matches('/');
    dirs.iter()
        .filter(|d| {
            path == d.as_str()
                || path
                    .strip_prefix(d.as_str())
                    .is_some_and(|r| r.starts_with('/'))
        })
        .max_by_key(|d| d.len())
        .map(String::as_str)
}

/// The backquoted words of a table cell.
fn quoted(cell: &str) -> impl Iterator<Item = &str> {
    cell.split('`').skip(1).step_by(2)
}

/// The lines of a trust assumption, where a line right after a table row and indented deeper than
/// it goes on with that row (joined with one space, as verus-lint reads its ledger).
fn logical_lines(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    // The indentation of the row that the last line belongs to.
    let mut row: Option<usize> = None;
    for line in text.lines() {
        let own = line.trim();
        let indent = line.len() - line.trim_start().len();
        match out.last_mut() {
            Some(last) if !own.is_empty() && row.is_some_and(|r| indent > r) => {
                last.push(' ');
                last.push_str(own);
            }
            _ => {
                row = own.starts_with('|').then_some(indent);
                out.push(own.to_string());
            }
        }
    }
    out
}

/// **The trust assumptions that name each crate directory of `dirs`**: `rows` holds each
/// assumption's name (its file's path under the ledger directory, without `.md`) and text. An
/// assumption names the crate filed under its name, and the innermost crate directory holding each
/// backquoted path in a `File` or `Crate` column of its tables.
pub fn rows_by_crate(
    rows: &[(String, String)],
    dirs: &[String],
) -> BTreeMap<String, BTreeSet<String>> {
    let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (row, text) in rows {
        if dirs.contains(row) {
            out.entry(row.clone()).or_default().insert(row.clone());
        }
        // The current table's `File` and `Crate` column indexes; `None` outside a table.
        let mut columns: Option<Vec<usize>> = None;
        for line in logical_lines(text) {
            if !line.starts_with('|') {
                columns = None;
                continue;
            }
            let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
            if cells
                .iter()
                .all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':'))
            {
                continue;
            }
            let Some(cols) = &columns else {
                // A table's first line is its header.
                let named = cells
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| matches!(**c, "File" | "Crate"));
                columns = Some(named.map(|(i, _)| i).collect());
                continue;
            };
            for word in cols
                .iter()
                .filter_map(|&i| cells.get(i))
                .flat_map(|c| quoted(c))
            {
                if let Some(d) = owner(word, dirs) {
                    out.entry(d.to_string()).or_default().insert(row.clone());
                }
            }
        }
    }
    out
}

/// One crate of the report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TcbCrate {
    /// The package name.
    pub name: String,
    /// Its directory relative to the workspace.
    pub path: String,
    /// Its counted lines (zero for a crate the instance does not count).
    #[serde(flatten)]
    pub lines: Lines,
    /// The trust assumptions that name it.
    pub rows: Vec<String>,
}

/// What `cargo coral tcb` prints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TcbReport {
    /// The binary target.
    pub bin: String,
    /// Its package.
    pub package: String,
    /// `--features`, as given.
    pub features: Option<String>,
    /// How many packages it links (its own included).
    pub linked: usize,
    /// The linked crates the instance counts, by path.
    pub crates: Vec<TcbCrate>,
    /// Their sum.
    pub total: Lines,
    /// Linked crates a trust assumption names that the instance does not count, by path.
    pub uncounted_with_rows: Vec<TcbCrate>,
    /// Counted crates the binary does not link.
    pub counted_not_linked: Vec<String>,
}

/// **The report for `opts`'s binary** from its [`Closure`], the [`Counts`] and the trust
/// assumptions ([`rows_by_crate`]).
pub fn report(
    opts: &TcbOpts,
    c: &Closure,
    counts: &Counts,
    rows: &BTreeMap<String, BTreeSet<String>>,
) -> TcbReport {
    let mut crates = Vec::new();
    let mut uncounted_with_rows = Vec::new();
    let mut total = Lines::default();
    let mut linked_paths = BTreeSet::new();
    for l in &c.linked {
        let Some(path) = &l.path else { continue };
        linked_paths.insert(path.clone());
        let named: Vec<String> = rows.get(path).into_iter().flatten().cloned().collect();
        let entry = |lines| TcbCrate {
            name: l.name.clone(),
            path: path.clone(),
            lines,
            rows: named.clone(),
        };
        match counts.crates.get(path) {
            Some(lines) => {
                total.non_test += lines.non_test;
                total.total += lines.total;
                crates.push(entry(*lines));
            }
            None if !named.is_empty() => uncounted_with_rows.push(entry(Lines::default())),
            None => {}
        }
    }
    crates.sort_by(|a, b| a.path.cmp(&b.path));
    uncounted_with_rows.sort_by(|a, b| a.path.cmp(&b.path));
    TcbReport {
        bin: opts.bin.clone(),
        package: c.package.name.clone(),
        features: opts.features.clone(),
        linked: c.linked.len(),
        crates,
        total,
        uncounted_with_rows,
        counted_not_linked: counts
            .crates
            .keys()
            .filter(|p| !linked_paths.contains(*p))
            .cloned()
            .collect(),
    }
}

/// **The report as a table**, one line per counted crate, then the total and the notes.
pub fn render(r: &TcbReport) -> String {
    let feats = r
        .features
        .as_ref()
        .map(|f| format!(" with --features {f}"))
        .unwrap_or_default();
    let mut out = format!(
        "trusted code linked by binary `{}` (package {}{feats}; {} packages linked):\n",
        r.bin, r.package, r.linked
    );
    let width = r
        .crates
        .iter()
        .map(|e| e.path.len())
        .chain([5])
        .max()
        .unwrap_or(5);
    out += &format!(
        "  {:width$}  {:>8}  {:>8}  trust assumptions\n",
        "crate", "non-test", "total"
    );
    for e in &r.crates {
        let rows = if e.rows.is_empty() {
            "(none)".to_string()
        } else {
            e.rows.join(", ")
        };
        out += &format!(
            "  {:width$}  {:>8}  {:>8}  {rows}\n",
            e.path, e.lines.non_test, e.lines.total
        );
    }
    out += &format!(
        "  {:width$}  {:>8}  {:>8}\n",
        "total", r.total.non_test, r.total.total
    );
    if r.crates.is_empty() {
        out += "  it links no crate the tcb-inventory instance counts\n";
    }
    for e in &r.uncounted_with_rows {
        out += &format!(
            "linked, named by a trust assumption, not counted: {} ({})\n",
            e.path,
            e.rows.join(", ")
        );
    }
    if !r.counted_not_linked.is_empty() {
        out += &format!("counted, not linked: {}\n", r.counted_not_linked.join(", "));
    }
    out
}

/// Every `.md` file under `dir`, as (path relative to `base` without `.md`, text), in path order.
fn row_files(base: &Path, dir: &Path, out: &mut Vec<(String, String)>) -> Result<(), String> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            row_files(base, &p, out)?;
        } else if p.extension().is_some_and(|x| x == "md") {
            let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let rel = p.with_extension("");
            out.push((
                rel.strip_prefix(base).unwrap_or(&rel).display().to_string(),
                text,
            ));
        }
    }
    Ok(())
}

/// The `cargo metadata` invocation for `opts`.
pub fn metadata_invocation(opts: &TcbOpts) -> Invocation {
    let mut args: Vec<String> = ["metadata", "--format-version", "1", "--manifest-path"]
        .map(String::from)
        .into();
    args.push(Path::new(&opts.ws).join("Cargo.toml").display().to_string());
    if let Some(f) = &opts.features {
        args.extend(["--features".to_string(), f.clone()]);
    }
    Invocation {
        program: "cargo".to_string(),
        args,
    }
}

/// The `cap_delta.py --tcb-crates` invocation for `opts`, with verus-lint-ast at `vla`.
pub fn counts_invocation(opts: &TcbOpts, vla: &str) -> Invocation {
    let script = Path::new(&opts.ws)
        .join("tools")
        .join("cap_delta.py")
        .display()
        .to_string();
    let args = [
        script.as_str(),
        "--vla",
        vla,
        "--workspace",
        &opts.ws,
        "--tcb-crates",
    ];
    Invocation {
        program: "python3".to_string(),
        args: args.map(String::from).into(),
    }
}

/// Run `inv` through `host` and return its stdout, or the failure.
fn output(host: &mut dyn Host, inv: &Invocation) -> Result<String, String> {
    let out = host
        .run(inv, true)
        .map_err(|e| format!("cannot run {}: {e}", inv.program))?;
    if out.code != 0 {
        return Err(format!(
            "`{} {}` failed (exit {}): {}",
            inv.program,
            inv.args.join(" "),
            out.code,
            out.stderr
        ));
    }
    Ok(out.stdout)
}

/// **`cargo coral tcb`**: `cargo metadata` and the counts through `host` (verus-lint-ast at `vla`),
/// the trust assumptions read from the workspace.
///
/// # Errors
/// A tool fails or prints what this module cannot read, the binary is unknown, or the ledger cannot
/// be read.
pub fn run(opts: &TcbOpts, host: &mut dyn Host, vla: &str) -> Result<TcbReport, String> {
    let c = closure(&output(host, &metadata_invocation(opts))?, &opts.bin)?;
    let counts = counts(&output(host, &counts_invocation(opts, vla))?)?;
    let ledger = Path::new(&opts.ws).join(&counts.ledger);
    let mut rows = Vec::new();
    row_files(&ledger, &ledger, &mut rows)?;
    Ok(report(opts, &c, &counts, &rows_by_crate(&rows, &c.dirs)))
}

#[cfg(test)]
#[path = "tcb_tests.rs"]
mod tests;
