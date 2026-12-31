//! The content key of a package's base cost ([`crate::cost_gate`]): what the package's per-function
//! `rlimit` at a commit can depend on, read from that commit's git tree without a checkout.
//!
//! A cache keyed by the base commit misses each time main moves, though most moves touch neither
//! the judged crate nor anything it builds on, and a miss measures the base again, which takes
//! minutes. The content key lets an entry measured at one commit serve every later commit where the
//! inputs below are unchanged.
//!
//! The key's *material* ([`material`]) lists, in a fixed order:
//! - the recipe version [`VERSION`], the Verus release and the package name;
//! - each crate directory in the package's dependency closure with its git tree id (every file
//!   under it: sources, manifest, build script), the closure followed through every
//!   `*dependencies*` section of each manifest (normal, dev, build, per target), by key,
//!   `package = ".."` and `path = ".."`, so it over-approximates;
//! - each path a closure crate declares it reads outside its directory
//!   (`[package.metadata.coral] reads`);
//! - `rust-toolchain.toml`, `rust-toolchain` and `.cargo/` under the workspace;
//! - the workspace manifest, less the `members`/`exclude` arrays and the `[workspace.dependencies]`
//!   lines of workspace crates outside the closure (adding an unrelated crate edits those lines;
//!   nothing else is dropped).
//!
//! A package no manifest names gets the material `absent` (its base is "absent at the base" at any
//! such commit). The cache file stores the whole material and is read only when it equals the
//! material computed now, so the file name's 64-bit hash only finds the file and never decides
//! reuse. Every parse doubt is an error, and the caller then falls back to the commit key: fail
//! closed, never a wrong base.

use std::collections::{BTreeMap, BTreeSet};

use crate::host::Host;
use crate::Invocation;

/// The recipe version: bump it when the material's meaning changes, so old entries stop matching.
pub const VERSION: u32 = 1;

/// Workspace-level files whose content enters every key (git id, or `absent`).
pub const TOOLCHAIN_FILES: [&str; 3] = ["rust-toolchain.toml", "rust-toolchain", ".cargo"];

/// A commit's tree under the workspace directory: every blob and tree id by its path relative to
/// the workspace (`""` is not listed), and every `Cargo.toml`'s text by its directory (`""` for the
/// workspace manifest).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BaseTree {
    /// Path (relative to the workspace) to git object id, blobs and trees.
    pub ids: BTreeMap<String, String>,
    /// Directory (relative to the workspace; `""` the workspace root) to the text of its
    /// `Cargo.toml`.
    pub manifests: BTreeMap<String, String>,
}

/// Parse `git ls-tree -r -t -z REV [-- PREFIX]` run at the repository's top level: entries under
/// `prefix` (the workspace's path from the top, `""` or ending in `/`), with the prefix removed.
pub fn parse_ls_tree(out: &str, prefix: &str) -> Result<BTreeMap<String, String>, String> {
    let mut ids = BTreeMap::new();
    for rec in out.split('\0').filter(|r| !r.is_empty()) {
        let (meta, path) = rec
            .split_once('\t')
            .ok_or_else(|| format!("git ls-tree: no tab in {rec:?}"))?;
        let f: Vec<&str> = meta.split(' ').collect();
        let [_mode, _kind, id] = f.as_slice() else {
            return Err(format!("git ls-tree: bad entry {rec:?}"));
        };
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!("git ls-tree: bad object id in {rec:?}"));
        }
        let Some(rel) = path.strip_prefix(prefix) else {
            continue;
        };
        if !rel.is_empty() {
            ids.insert(rel.to_string(), id.to_string());
        }
    }
    if ids.is_empty() {
        return Err(format!("git ls-tree listed nothing under {prefix:?}"));
    }
    Ok(ids)
}

/// The paths of every `Cargo.toml` in `ids`, with their directories.
pub fn manifest_paths(ids: &BTreeMap<String, String>) -> Vec<(String, String)> {
    ids.keys()
        .filter_map(|p| {
            if p == "Cargo.toml" {
                Some((String::new(), p.clone()))
            } else {
                p.strip_suffix("/Cargo.toml")
                    .map(|d| (d.to_string(), p.clone()))
            }
        })
        .collect()
}

/// Parse `git cat-file --batch` output for the ids asked for, in order: each object's text.
pub fn parse_batch(out: &[u8], asked: usize) -> Result<Vec<String>, String> {
    let mut texts = Vec::new();
    let mut rest = out;
    while texts.len() < asked {
        let nl = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("git cat-file: truncated header")?;
        let header =
            std::str::from_utf8(&rest[..nl]).map_err(|e| format!("git cat-file header: {e}"))?;
        let f: Vec<&str> = header.split(' ').collect();
        let [_, "blob", size] = f.as_slice() else {
            return Err(format!("git cat-file: not a blob: {header}"));
        };
        let size: usize = size
            .parse()
            .map_err(|e| format!("git cat-file size {size}: {e}"))?;
        let body = rest
            .get(nl + 1..nl + 1 + size)
            .ok_or("git cat-file: truncated object")?;
        texts.push(
            String::from_utf8(body.to_vec())
                .map_err(|e| format!("git cat-file: manifest not UTF-8: {e}"))?,
        );
        if rest.get(nl + 1 + size) != Some(&b'\n') {
            return Err("git cat-file: object not followed by a newline".to_string());
        }
        rest = &rest[nl + 2 + size..];
    }
    if !rest.is_empty() {
        return Err("git cat-file: more objects than asked".to_string());
    }
    Ok(texts)
}

/// A TOML section header's name (`[a.b]` -> `a.b`, `[[bin]]` -> `bin`), or `None` for any other
/// line.
fn header(line: &str) -> Option<String> {
    let t = line.trim();
    if !t.starts_with('[') || t.starts_with("[\"") {
        return None;
    }
    let t = t.split('#').next().unwrap_or("").trim();
    let inner = t.trim_start_matches('[').trim_end_matches(']').trim();
    (t.ends_with(']') && !inner.is_empty() && !inner.contains('=')).then(|| inner.to_string())
}

/// The quoted string value of `key = "v"` anywhere in `line` (a key at a word boundary), if any.
fn string_value(line: &str, key: &str) -> Option<String> {
    let mut from = 0;
    while let Some(i) = line[from..].find(key) {
        let at = from + i;
        let before = line[..at].chars().last();
        let after = line[at + key.len()..].trim_start();
        if before.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '-')) {
            if let Some(v) = after.strip_prefix('=') {
                let v = v.trim_start();
                if let Some(v) = v.strip_prefix('"') {
                    return v.split_once('"').map(|(s, _)| s.to_string());
                }
            }
        }
        from = at + key.len();
    }
    None
}

/// The leading bare key of a `key = ..` or `key.sub = ..` line.
fn line_key(line: &str) -> Option<String> {
    let t = line.trim_start();
    let end = t.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))?;
    let rest = t[end..].trim_start();
    (end > 0 && (rest.starts_with('=') || rest.starts_with('.'))).then(|| t[..end].to_string())
}

/// A manifest's `[package] name`. `Ok(None)` for a manifest with no `[package]`; `Err` for one
/// whose name cannot be read on a single `name = "..."` line.
pub fn package_name(text: &str) -> Result<Option<String>, String> {
    let mut section = String::new();
    let mut has_package = false;
    for line in text.lines() {
        if let Some(h) = header(line) {
            section = h;
            has_package |= section == "package";
            continue;
        }
        if section == "package" && line_key(line).as_deref() == Some("name") {
            return string_value(line, "name")
                .map(Some)
                .ok_or_else(|| format!("unreadable package name: {line}"));
        }
    }
    if has_package {
        Err("a [package] section with no name line".to_string())
    } else {
        Ok(None)
    }
}

/// What one manifest's dependency sections name: dependency keys, `package = ".."` names and
/// `path = ".."` paths.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Deps {
    /// Dependency keys (the name a crate uses, possibly an alias).
    pub keys: BTreeSet<String>,
    /// `package = ".."` values (the real crate names behind aliases).
    pub packages: BTreeSet<String>,
    /// `path = ".."` values, as written.
    pub paths: BTreeSet<String>,
}

/// Whether a section header names a dependency table (`dependencies`, `dev-dependencies`,
/// `build-dependencies`, `target.'cfg(..)'.dependencies`, their `.NAME` sub-tables and
/// `workspace.dependencies`).
fn dep_section(h: &str) -> Option<Option<String>> {
    for tag in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if h == tag || h.ends_with(&format!(".{tag}")) {
            return Some(None);
        }
        if let Some(i) = h.find(&format!("{tag}.")) {
            let starts = i == 0 || h[..i].ends_with('.');
            if starts {
                return Some(Some(h[i + tag.len() + 1..].trim_matches('"').to_string()));
            }
        }
    }
    None
}

/// The dependencies a manifest's dependency sections name (all kinds; over-approximate by design).
pub fn deps_of(text: &str) -> Deps {
    let mut d = Deps::default();
    let mut in_deps = false;
    for line in text.lines() {
        if let Some(h) = header(line) {
            in_deps = match dep_section(&h) {
                Some(Some(name)) => {
                    d.keys.insert(name);
                    true
                }
                Some(None) => true,
                None => false,
            };
            continue;
        }
        if !in_deps || line.trim_start().starts_with('#') {
            continue;
        }
        if let Some(k) = line_key(line) {
            d.keys.insert(k);
        }
        if let Some(p) = string_value(line, "package") {
            d.packages.insert(p);
        }
        if let Some(p) = string_value(line, "path") {
            d.paths.insert(p);
        }
    }
    d
}

/// A manifest's `[package.metadata.coral] reads = [..]` paths; `Err` when the array spans lines.
pub fn declared_reads(text: &str) -> Result<Vec<String>, String> {
    let mut section = String::new();
    let mut out = Vec::new();
    let mut open = false;
    for line in text.lines() {
        if let Some(h) = header(line) {
            if open {
                return Err("unterminated reads array".to_string());
            }
            section = h;
            continue;
        }
        let in_reads =
            section == "package.metadata.coral" && line_key(line).as_deref() == Some("reads");
        if !(in_reads || open) {
            continue;
        }
        let body = if in_reads {
            line.split_once('=').map_or("", |(_, v)| v)
        } else {
            line
        };
        let body = body.split('#').next().unwrap_or("");
        out.extend(body.split('"').skip(1).step_by(2).map(str::to_string));
        open = !body.contains(']');
    }
    if open {
        return Err("unterminated reads array".to_string());
    }
    Ok(out)
}

/// `base/rel` with `.` and `..` removed; `Err` for a path leaving the workspace or an absolute one.
pub fn join(base: &str, rel: &str) -> Result<String, String> {
    if rel.starts_with('/') {
        return Err(format!("absolute path {rel}"));
    }
    let mut parts: Vec<&str> = base.split('/').filter(|s| !s.is_empty()).collect();
    for seg in rel.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts
                    .pop()
                    .ok_or_else(|| format!("{rel} from {base:?} leaves the workspace"))?;
            }
            s => parts.push(s),
        }
    }
    Ok(parts.join("/"))
}

/// The workspace manifest without what adding an unrelated crate edits: the `members` and `exclude`
/// arrays of `[workspace]`, and the single-line `[workspace.dependencies]` entries naming a path
/// outside `keep` (the closure's directories). A multi-line entry, or one with no path, is kept.
pub fn root_manifest_part(text: &str, keep: &BTreeSet<String>) -> String {
    let mut out = String::new();
    let mut section = String::new();
    let mut skipping = false;
    for line in text.lines() {
        if let Some(h) = header(line) {
            section = h;
            skipping = false;
        } else if skipping {
            skipping = !line.trim_start().starts_with(']');
            continue;
        } else if section == "workspace"
            && matches!(line_key(line).as_deref(), Some("members" | "exclude"))
        {
            skipping = !line.contains(']');
            continue;
        } else if section == "workspace.dependencies"
            && line
                .trim_start()
                .starts_with(|c: char| c.is_ascii_alphanumeric())
        {
            let closed = line.matches('{').count() == line.matches('}').count();
            let outside = string_value(line, "path")
                .and_then(|p| join("", &p).ok())
                .is_some_and(|p| !keep.contains(&p));
            if closed && outside {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// The key material of `package` under Verus `verus` at the commit `tree` lists (see the module
/// docs).
pub fn material(tree: &BaseTree, package: &str, verus: &str) -> Result<String, String> {
    let root = tree.manifests.get("").ok_or("no workspace Cargo.toml")?;
    let mut dirs_of: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (dir, text) in &tree.manifests {
        if let Some(name) = package_name(text).map_err(|e| format!("{dir}/Cargo.toml: {e}"))? {
            dirs_of.entry(name).or_default().insert(dir.clone());
        }
    }
    // The workspace's dependency keys with a path: `alias = { package = .., path = .. }` resolves
    // by its path.
    let mut root_paths: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut section = String::new();
    for line in root.lines() {
        if let Some(h) = header(line) {
            section = h;
        } else if section == "workspace.dependencies" {
            if let (Some(k), Some(p)) = (line_key(line), string_value(line, "path")) {
                root_paths.entry(k).or_default().insert(join("", &p)?);
            }
        }
    }
    let mut m = format!("coral-cost-content-key v{VERSION}\nverus {verus}\npackage {package}\n");
    let Some(start) = dirs_of.get(package) else {
        m.push_str("absent\n");
        return Ok(m);
    };
    let mut closure: BTreeSet<String> = BTreeSet::new();
    let mut todo: Vec<String> = start.iter().cloned().collect();
    while let Some(dir) = todo.pop() {
        if !closure.insert(dir.clone()) {
            continue;
        }
        let text = tree
            .manifests
            .get(&dir)
            .ok_or_else(|| format!("no Cargo.toml in {dir}"))?;
        let d = deps_of(text);
        for name in d.keys.iter().chain(&d.packages) {
            todo.extend(dirs_of.get(name).into_iter().flatten().cloned());
            todo.extend(root_paths.get(name).into_iter().flatten().cloned());
        }
        for p in &d.paths {
            todo.push(join(&dir, p)?);
        }
    }
    let mut reads = BTreeSet::new();
    for dir in &closure {
        let id = tree
            .ids
            .get(dir)
            .ok_or_else(|| format!("crate directory {dir} not in the tree"))?;
        m.push_str(&format!("crate {dir} {id}\n"));
        for r in
            declared_reads(&tree.manifests[dir]).map_err(|e| format!("{dir}/Cargo.toml: {e}"))?
        {
            reads.insert(join(dir, &r)?);
        }
    }
    let id = |p: &str| tree.ids.get(p).map_or("absent", String::as_str).to_string();
    for r in &reads {
        m.push_str(&format!("read {r} {}\n", id(r)));
    }
    for f in TOOLCHAIN_FILES {
        m.push_str(&format!("file {f} {}\n", id(f)));
    }
    m.push_str("workspace-manifest\n");
    m.push_str(&root_manifest_part(root, &closure));
    Ok(m)
}

fn git(host: &mut dyn Host, args: &[&str]) -> Result<String, String> {
    let inv = Invocation {
        program: "git".to_string(),
        args: args.iter().map(|s| s.to_string()).collect(),
    };
    let out = host.run(&inv, true)?;
    if out.code != 0 {
        return Err(format!(
            "git {} failed (exit {}): {}",
            args.join(" "),
            out.code,
            out.stderr.trim()
        ));
    }
    Ok(out.stdout)
}

/// Read the tree of commit `rev` under the workspace directory `workspace` from git (no checkout):
/// one `ls-tree` and one `cat-file --batch` of every `Cargo.toml`.
pub fn read_tree(host: &mut dyn Host, workspace: &str, rev: &str) -> Result<BaseTree, String> {
    let at = git(
        host,
        &[
            "-C",
            workspace,
            "rev-parse",
            "--show-toplevel",
            "--show-prefix",
        ],
    )?;
    let mut lines = at.lines();
    let (top, prefix) = (
        lines.next().unwrap_or("").to_string(),
        lines.next().unwrap_or("").to_string(),
    );
    if top.is_empty() {
        return Err(format!(
            "git rev-parse --show-toplevel printed nothing for {workspace}"
        ));
    }
    let commit = format!("{rev}^{{commit}}");
    let mut args = vec![
        "-C",
        top.as_str(),
        "ls-tree",
        "-r",
        "-t",
        "-z",
        commit.as_str(),
    ];
    if !prefix.is_empty() {
        args.extend(["--", prefix.as_str()]);
    }
    let ids = parse_ls_tree(&git(host, &args)?, &prefix)?;
    let paths = manifest_paths(&ids);
    let script = r#"printf '%s\n' "${@:2}" | git -C "$1" cat-file --batch"#;
    let mut args: Vec<String> = ["-o", "pipefail", "-c", script, "batch", top.as_str()]
        .iter()
        .map(|s| s.to_string())
        .collect();
    args.extend(paths.iter().map(|(_, p)| ids[p].clone()));
    let out = host.run(
        &Invocation {
            program: "bash".to_string(),
            args,
        },
        true,
    )?;
    if out.code != 0 {
        return Err(format!(
            "git cat-file --batch failed (exit {}): {}",
            out.code,
            out.stderr.trim()
        ));
    }
    let texts = parse_batch(out.stdout.as_bytes(), paths.len())?;
    let manifests = paths.into_iter().map(|(d, _)| d).zip(texts).collect();
    Ok(BaseTree { ids, manifests })
}

/// Whether key material ([`material`]) says its package is absent at that commit.
pub fn absent(material: &str) -> bool {
    material.ends_with("\nabsent\n")
}

/// The 64-bit FNV-1a hash of `s`, in hex: a cache file name only (the stored material decides
/// reuse).
pub fn digest(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

#[cfg(test)]
#[path = "cost_key_tests.rs"]
mod tests;
