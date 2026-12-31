//! **`cargo coral meanings`**: the meaning digest of every op and codec plugin, and the check that
//! each plugin's `meaning_exec` returns it.
//!
//! An op's meaning is the text of its `exact` and its `class`, of its `decides` where it chooses (a
//! codec's: its `decode`), and of every spec function and type they reach. No bound of an error and
//! no list of mistakes is in it: those are the oracle's (`tools/coral-oracle`). The digest is
//! [`digest`] of [`PluginMeaning::entries`]: the impl's own functions the roots reach (the roots,
//! and any other function of the same impl they call through `Self::`), then every workspace item
//! the closure ([`crate::pin::closure`], over one [`crate::pin::Index`] of every definition)
//! reaches, sorted by name, each text without white space and without the commas that mean nothing
//! ([`crate::pin::pinned_text`]): another layout has the same digest. The oracle's judge pins the
//! digest of each operator it judges, so a changed `exact`, or a changed helper it calls, is seen
//! there.
//!
//! The closure follows three kinds of words ([`crate::pin::Refs`]). A name (a type, a constant, a
//! called function) must resolve to one item. A method call `x.m(..)` or an associated path `T::m`
//! cannot be resolved without types, so it reaches every `impl` or `trait` member named `m` in the
//! crates the caller depends on that spec code can call (a `spec fn`, a `const`, or an exec `fn`
//! through its `when_used_as_spec` form), each an entry `.m/k`; for `x.m(..)` only members taking
//! `self`, since no other can be called with a dot. A method no workspace member has (`len` of a
//! `Seq`) is vstd's or std's. A function passed by name (`map(f)`) is followed like a call when it
//! names a workspace function. More entries than the meaning needs only change the digest more
//! often; a missed one would let a changed helper go unseen.
//!
//! An impl for a type that another type fills in, `impl<M: Formula> OpSpec for Op<M>`, is one
//! plugin for each `impl Formula for X`: the generic impl's functions with `X` for `M`, and `X`'s
//! own, whose `meaning_exec` the generic one hands on. So a formula's digest changes with it, and
//! not with another's.
//!
//! Every name the closure follows must be defined once in the files read (`workspace_sources`,
//! private `*_proof` modules left out): a second definition could stand in for the real one, so it
//! is refused ([`MeaningError::Duplicate`]); and a name it follows that no file defines and no
//! known outside list has is refused ([`MeaningError::Missing`]). An alias (`use .. as Name`) in a
//! plugin's file is refused too ([`MeaningError::Alias`]): `Name` may be another item's name.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::pin;

/// **Which plugin trait an impl implements**, and the functions its meaning starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecTrait {
    /// `OpSpec`: `exact`, `class`, and `decides` of an op that writes one.
    Op,
    /// `CodecSpec`: `decode`.
    Codec,
}

impl SpecTrait {
    /// The impl functions the meaning starts from.
    #[must_use]
    pub fn roots(self) -> &'static [&'static str] {
        match self {
            SpecTrait::Op => &["exact", "class"],
            SpecTrait::Codec => &["decode"],
        }
    }

    /// Those that count where the impl writes them, and have a default in the trait.
    fn further_roots(self) -> &'static [&'static str] {
        match self {
            SpecTrait::Op => &["decides"],
            SpecTrait::Codec => &[],
        }
    }

    fn name(self) -> &'static str {
        match self {
            SpecTrait::Op => "OpSpec",
            SpecTrait::Codec => "CodecSpec",
        }
    }
}

/// **What an impl's `meaning_exec` returns.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Declared {
    /// The placeholder `PENDING`: no digest written yet.
    Pending,
    /// A 32-byte array literal.
    Bytes([u8; 32]),
    /// Something else (its body text).
    Other(String),
}

/// **One plugin's meaning.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PluginMeaning {
    /// The file the impl is in.
    pub file: String,
    /// The trait.
    pub spec: SpecTrait,
    /// The type it is implemented for.
    pub ty: String,
    /// The entries the digest is taken over ([`digest`]): name and text as a pin hashes it, the
    /// impl's own functions first (`Type::name`), then every reached workspace item, sorted by
    /// name.
    pub entries: Vec<(String, String)>,
    /// What `meaning_exec` returns.
    pub declared: Declared,
}

/// **Why the meanings cannot be computed.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeaningError {
    /// A name the closure follows is defined in more than one place.
    Duplicate {
        /// The name.
        name: String,
        /// Where it is defined.
        files: Vec<String>,
    },
    /// A reached name names no workspace item and no known outside one: a changed definition could
    /// not change the digest.
    Missing {
        /// The name.
        name: String,
        /// The item whose text names it.
        from: String,
    },
    /// An impl lacks a root function.
    MissingRoot {
        /// The file.
        file: String,
        /// The impl's type.
        ty: String,
        /// The missing function.
        root: String,
    },
    /// A plugin's file gives a type another name (`use .. as Name`). The closure follows names, so
    /// it would read the item that is called `Name` elsewhere, or none.
    Alias {
        /// The file.
        file: String,
        /// The other name.
        name: String,
    },
}

impl std::fmt::Display for MeaningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeaningError::Duplicate { name, files } => {
                write!(
                    f,
                    "`{name}` is defined more than once ({}): a meaning resolves it by name",
                    files.join(", ")
                )
            }
            MeaningError::Missing { name, from } => {
                write!(
                    f,
                    "`{name}` (named by {from}) is no workspace item and no known outside name"
                )
            }
            MeaningError::MissingRoot { file, ty, root } => {
                write!(f, "{file}: the impl for {ty} has no `{root}`")
            }
            MeaningError::Alias { file, name } => {
                write!(
                    f,
                    "{file}: `use .. as {name}`: a meaning resolves names and no aliases, so write the item's own"
                )
            }
        }
    }
}

/// Whether `path` is in a `*_proof` module (a private proof module: no public definition can name
/// its items).
fn proof_only(path: &str) -> bool {
    path.split('/')
        .any(|seg| seg.trim_end_matches(".rs").ends_with("_proof"))
}

/// The type names that the `use` items of `text`, a scrubbed source, make up (`use .. as Name`). A
/// trait taken without a name (`as _`) is none.
fn aliases(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for item in text.split(';') {
        let words: Vec<&str> = item
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|w| !w.is_empty())
            .collect();
        let Some(at) = words.iter().rposition(|w| *w == "use") else {
            continue;
        };
        let named = words[at..]
            .windows(2)
            .filter(|w| w[0] == "as" && w[1].starts_with(|c: char| c.is_ascii_uppercase()));
        found.extend(named.map(|w| w[1].to_string()));
    }
    found
}

/// The top folders of the workspace that hold no plugin and nothing that a plugin's meaning can
/// reach: the program, the tests and the tools. Every other one is read, so a crate in a folder
/// that is new here is read too, and nobody has to name it.
const NOT_READ: [&str; 3] = ["cli", "tests", "tools"];

/// The crates of `tests` that are read all the same: the simulated device, its backend and the
/// plugins of the small block-diffusion model. An operator or a codec that is written there has to
/// have its meaning, as one in `std` has.
const READ_IN_TESTS: [&str; 3] = [
    "tests/block-diffusion-plugins",
    "tests/simulated-backend",
    "tests/simulated-driver",
];

/// The crate of `READ_IN_TESTS` that the file `path` is in, and its path inside of it.
fn in_read_crate(path: &str) -> Option<(&'static str, &str)> {
    READ_IN_TESTS
        .into_iter()
        .find_map(|at| Some((at, path.strip_prefix(at)?.strip_prefix('/')?)))
}

/// The top folders of the workspace `ws` that hold a crate and are read for the meanings, and the
/// crates of `READ_IN_TESTS`, by name, sorted.
pub fn source_folders(ws: &Path) -> Result<Vec<String>, String> {
    let files = workspace_sources(ws)?;
    let top = |path: &String| {
        let first = || path.split('/').next().unwrap_or_default();
        in_read_crate(path)
            .map_or_else(first, |(at, _)| at)
            .to_string()
    };
    Ok(files
        .iter()
        .map(|(path, _)| top(path))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect())
}

/// Every `.rs` file under a `src` folder of the workspace `ws` and every crate's `Cargo.toml` (it
/// gives the crate's name), as (path from `ws`, text), but for `NOT_READ`, `target` folders and the
/// crates' `tests`; then those of `READ_IN_TESTS`, each of which has to be there. The one reader:
/// the command and the tests that ask its digests call it.
pub fn workspace_sources(ws: &Path) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for top in entries(ws)? {
        let name = top
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if top.is_dir()
            && !name.starts_with('.')
            && !NOT_READ.contains(&name.as_str())
            && name != "target"
        {
            sources_under(&top, &name, &mut out)?;
        }
    }
    for at in READ_IN_TESTS {
        if !ws.join(at).join("Cargo.toml").is_file() {
            return Err(format!(
                "{at}: no crate stands there, and the meanings are read from it (`READ_IN_TESTS`)"
            ));
        }
        sources_under(&ws.join(at), at, &mut out)?;
    }
    Ok(out)
}

/// What is in the folder `dir`, in path order.
fn entries(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    let read = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut all: Vec<_> = read.flatten().map(|e| e.path()).collect();
    all.sort();
    Ok(all)
}

/// [`workspace_sources`] of the folder `dir` alone, whose files are named by `at` before their path
/// in it.
pub fn sources_under(dir: &Path, at: &str, out: &mut Vec<(String, String)>) -> Result<(), String> {
    for p in entries(dir)? {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let path = format!("{at}/{name}");
        if p.is_dir() {
            if name != "target" && name != "tests" {
                sources_under(&p, &path, out)?;
            }
        } else if name == "Cargo.toml"
            || (name.ends_with(".rs") && at.split('/').any(|part| part == "src"))
        {
            out.push((
                path,
                std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?,
            ));
        }
    }
    Ok(())
}

/// **The source files that are test code**: every file under a crate's `tests/` directory (or under
/// the workspace's, but for `READ_IN_TESTS`), and every file a module under `#[cfg(test)]` names
/// (`mod tests;`, or a `#[path = "x_tests.rs"]` one), with the files those name in turn. No served
/// binary links them, so a plugin implemented there gets no meaning.
#[must_use]
pub fn test_files(files: &[(String, String)]) -> BTreeSet<String> {
    let paths: BTreeSet<&str> = files.iter().map(|(p, _)| p.as_str()).collect();
    let mut test: BTreeSet<String> = files
        .iter()
        .filter(|(p, _)| {
            in_read_crate(p)
                .map_or(p.as_str(), |(_, inside)| inside)
                .split('/')
                .any(|seg| seg == "tests")
        })
        .map(|(p, _)| p.clone())
        .collect();
    // Modules under #[cfg(test)] in any file, then every module a test file names, to a fixed
    // point.
    let mut todo: Vec<(&str, bool)> = files
        .iter()
        .map(|(p, _)| (p.as_str(), test.contains(p)))
        .collect();
    let text_of = |p: &str| files.iter().find(|(q, _)| q == p).map(|(_, t)| t.as_str());
    while let Some((file, all)) = todo.pop() {
        let Some(text) = text_of(file) else { continue };
        for (child, gated) in module_files(file, text) {
            if (gated || all) && paths.contains(child.as_str()) && test.insert(child.clone()) {
                let c = paths.get(child.as_str()).copied().unwrap_or_default();
                todo.push((c, true));
            }
        }
    }
    test
}

/// The files the out-of-line modules of `file` (`mod name;`) name, each with whether the module is
/// under `#[cfg(test)]`: `#[path = ".."]` relative to the file's directory, else `name.rs` beside a
/// `lib.rs`, `main.rs` or `mod.rs` and in the file's own directory (`a/b.rs` names `a/b/name.rs`)
/// otherwise.
fn module_files(file: &str, text: &str) -> Vec<(String, bool)> {
    let dir = file.rfind('/').map_or("", |k| &file[..k]);
    let stem = file
        .rsplit('/')
        .next()
        .unwrap_or(file)
        .trim_end_matches(".rs");
    let own = if matches!(stem, "lib" | "main" | "mod") {
        dir.to_string()
    } else {
        format!("{dir}/{stem}")
    };
    let mut out = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    for (k, line) in lines.iter().enumerate() {
        let t = line.trim();
        let rest = t.strip_prefix("pub ").unwrap_or(t).trim_start();
        let Some(name) = rest
            .strip_prefix("mod ")
            .and_then(|r| r.trim().strip_suffix(';'))
        else {
            continue;
        };
        // The attribute lines right above the module.
        let attrs: Vec<&str> = lines[..k]
            .iter()
            .rev()
            .map(|l| l.trim())
            .take_while(|l| l.starts_with("#["))
            .collect();
        let gated = attrs
            .iter()
            .any(|a| a.replace(' ', "").starts_with("#[cfg(test)]"));
        let path = attrs.iter().find_map(|a| {
            let a = a
                .strip_prefix("#[path")?
                .trim_start()
                .strip_prefix('=')?
                .trim_start()
                .strip_prefix('"')?;
            a.split('"').next()
        });
        let child = match path {
            Some(p) => format!("{dir}/{p}"),
            None => format!("{own}/{}.rs", name.trim()),
        };
        out.push((child, gated));
    }
    out
}

/// The byte spans of the inline modules of `code` under `#[cfg(test)]` (`mod tests { .. }`).
fn inline_test_modules(code: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(k) = code[from..].find("#[cfg(test)]") {
        let at = from + k;
        from = at + 1;
        let after = code[at + "#[cfg(test)]".len()..].trim_start();
        let after = after.strip_prefix("pub ").unwrap_or(after);
        let Some(rest) = after.strip_prefix("mod ") else {
            continue;
        };
        let Some(brace) = rest.find(['{', ';']) else {
            continue;
        };
        if rest.as_bytes()[brace] == b';' {
            continue;
        }
        let open = code.len() - rest.len() + brace;
        let mut depth = 0usize;
        for (j, c) in code[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        out.push((open, open + j));
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// **The plugin impls in test code** ([`test_files`], and inline `#[cfg(test)]` modules), as (file,
/// type): the command skips them and lists them.
#[must_use]
pub fn skipped_test_impls(files: &[(String, String)]) -> Vec<(String, String)> {
    let test = test_files(files);
    let mut out = Vec::new();
    for (file, text) in files.iter().filter(|(p, _)| p.ends_with(".rs")) {
        let code = pin::scrub(text);
        let inline = inline_test_modules(&code);
        for (_, ty, block) in impls(&code) {
            let at = block.as_ptr() as usize - code.as_ptr() as usize;
            if test.contains(file) || inline.iter().any(|&(o, c)| o < at && at < c) {
                out.push((file.clone(), ty));
            }
        }
    }
    out
}

/// The impl blocks of `code` for the plugin traits: (trait, type, block text).
fn impls(code: &str) -> Vec<(SpecTrait, String, &str)> {
    let named = |b: Block<'_>| {
        [SpecTrait::Op, SpecTrait::Codec]
            .into_iter()
            .find(|s| s.name() == b.of)
    };
    blocks(code)
        .into_iter()
        .filter_map(|b| Some((named(b)?, b.ty.to_string(), b.text)))
        .collect()
}

/// One `impl Trait for Type` block.
#[derive(Clone, Copy)]
struct Block<'a> {
    /// The trait's name.
    of: &'a str,
    /// The type's name, without what stands in angle brackets.
    ty: &'a str,
    /// A type parameter that the type takes, and the trait that bounds it:
    /// `impl<M: Formula> OpSpec for Op<M>`.
    filled: Option<(&'a str, &'a str)>,
    /// From its opening brace to its closing one.
    text: &'a str,
}

/// Every `impl Trait for Type` block of `code`.
fn blocks(code: &str) -> Vec<Block<'_>> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = code[from..].find("impl") {
        let at = from + p;
        from = at + 4;
        let b = code.as_bytes();
        let boundary = (at == 0 || !(b[at - 1].is_ascii_alphanumeric() || b[at - 1] == b'_'))
            && !b
                .get(at + 4)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
        if !boundary {
            continue;
        }
        let Some(brace) = code[at..].find('{').map(|q| at + q) else {
            break;
        };
        if code[at..brace].contains(';') {
            continue;
        }
        let header: Vec<&str> = code[at..brace]
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .collect();
        let header: Vec<&str> = header.into_iter().filter(|w| !w.is_empty()).collect();
        if let Some((k, ty)) = header
            .iter()
            .position(|w| *w == "for")
            .and_then(|k| Some((k.checked_sub(1)?, *header.get(k + 1)?)))
        {
            let mut depth = 0usize;
            let mut end = code.len();
            for (j, c) in code[brace..].char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = brace + j + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            // `impl<P: Bound> .. for Type<P>`.
            let filled = match header[1..] {
                [p, bound, ..]
                    if code[at + 4..brace].trim_start().starts_with('<')
                        && k >= 3
                        && header.get(k + 3) == Some(&p) =>
                {
                    Some((p, bound))
                }
                _ => None,
            };
            out.push(Block {
                of: header[k],
                ty,
                filled,
                text: &code[brace..end],
            });
        }
    }
    out
}

/// `body` with `to` for each word `from`.
fn with_word(body: &str, from: &str, to: &str) -> String {
    let part = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    let (mut out, mut done) = (String::new(), 0);
    for (k, _) in body.match_indices(from) {
        if !part(body[..k].chars().next_back()) && !part(body[k + from.len()..].chars().next()) {
            out.push_str(&body[done..k]);
            out.push_str(to);
            done = k + from.len();
        }
    }
    out + &body[done..]
}

/// `body` with each `Self::r`, or the same by the type's own name, for a root `r` blanked: those
/// calls are the impl's own entries already, while a call of the same name on another type
/// (`x.exact(`, `Other::exact(`) stays a member to follow.
fn without_self_calls(body: &str, calls: &[String], roots: &BTreeSet<String>) -> String {
    let mut out = body.to_string();
    for (k, by) in calls.iter().flat_map(|by| body.match_indices(by.as_str())) {
        let name: String = body[k + by.len()..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if roots.contains(&name) {
            let whole = by.len() + name.len();
            out.replace_range(k..k + whole, &" ".repeat(whole));
        }
    }
    out
}

/// What `meaning_exec`'s body returns.
fn declared(body: Option<&str>) -> Declared {
    let Some(body) = body else {
        return Declared::Other(String::new());
    };
    if pin::words(body).contains("PENDING") {
        return Declared::Pending;
    }
    // The array literal in the body (after the `{`, past the `[u8; 32]` return type).
    let after_brace = body.find('{').map_or(body, |b| &body[b..]);
    let inner = after_brace
        .find('[')
        .zip(after_brace.rfind(']'))
        .map(|(a, z)| &after_brace[a + 1..z]);
    let bytes: Option<Vec<u8>> = inner.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .filter_map(|t| {
                t.strip_prefix("0x")
                    .and_then(|h| u8::from_str_radix(h.trim_end_matches("u8"), 16).ok())
            })
            .collect()
    });
    match bytes.and_then(|v| <[u8; 32]>::try_from(v).ok()) {
        Some(b) => Declared::Bytes(b),
        None => Declared::Other(pin::pinned_text(body)),
    }
}

/// **The meaning of every op and codec plugin** in `files` (path, source text), and every plugin's
/// refusal: one plugin's refusal never hides another plugin's meaning.
#[must_use]
pub fn meanings(files: &[(String, String)]) -> (Vec<PluginMeaning>, Vec<MeaningError>) {
    // Sources scrubbed; each crate's Cargo.toml kept as it is (the index reads its package name).
    let scrubbed: Vec<(String, String)> = files
        .iter()
        .map(|(p, t)| {
            (
                p.clone(),
                if p.ends_with(".rs") {
                    pin::scrub(t)
                } else {
                    t.clone()
                },
            )
        })
        .collect();
    // Test code is no plugin a server links: left out of the index and of the meanings
    // (`skipped_test_impls`).
    let test = test_files(files);
    let public: Vec<(String, String)> = scrubbed
        .iter()
        .filter(|(p, _)| !proof_only(p) && !test.contains(p))
        .cloned()
        .collect();
    let index = pin::Index::build(&public);
    let mut out = Vec::new();
    let mut refused = Vec::new();
    for (file, text) in scrubbed
        .iter()
        .filter(|(p, _)| p.ends_with(".rs") && !test.contains(p))
    {
        let inline = inline_test_modules(text);
        let live = |block: &str, of: &str, inline: &[(usize, usize)]| {
            let at = block.as_ptr() as usize - of.as_ptr() as usize;
            !inline.iter().any(|&(o, c)| o < at && at < c)
        };
        // An impl for a type that another one fills in is one plugin a type that does: its
        // functions, with that type for the parameter, and the type's own.
        let mut plugins: Vec<(String, SpecTrait, String, BTreeMap<String, String>)> = Vec::new();
        for b in blocks(text)
            .into_iter()
            .filter(|b| live(b.text, text, &inline))
        {
            let Some(spec) = [SpecTrait::Op, SpecTrait::Codec]
                .into_iter()
                .find(|s| s.name() == b.of)
            else {
                continue;
            };
            let local: BTreeMap<String, String> = pin::fns(b.text).into_iter().collect();
            let Some((p, bound)) = b.filled else {
                plugins.push((file.clone(), spec, b.ty.to_string(), local));
                continue;
            };
            for (file, text) in scrubbed
                .iter()
                .filter(|(p, _)| p.ends_with(".rs") && !test.contains(p))
            {
                let inline = inline_test_modules(text);
                for x in blocks(text)
                    .into_iter()
                    .filter(|x| x.of == bound && live(x.text, text, &inline))
                {
                    let mut all: BTreeMap<String, String> = local
                        .iter()
                        .map(|(name, body)| (name.clone(), with_word(body, p, x.ty)))
                        .collect();
                    let given = format!("{}::meaning_exec()", x.ty);
                    if !all
                        .get("meaning_exec")
                        .is_some_and(|body| pin::pinned_text(body).contains(&given))
                    {
                        all.insert("meaning_exec".into(), String::new());
                        plugins.push((file.clone(), spec, x.ty.to_string(), all));
                        continue;
                    }
                    all.extend(pin::fns(x.text));
                    plugins.push((file.clone(), spec, x.ty.to_string(), all));
                }
            }
        }
        if !plugins.is_empty() {
            refused.extend(aliases(text).into_iter().map(|name| MeaningError::Alias {
                file: file.clone(),
                name,
            }));
        }
        for (file, spec, ty, local) in plugins {
            let calls = [String::from("Self::"), format!("{ty}::")];
            // The impl's own functions the roots reach through `Self::`.
            let mut roots: BTreeSet<String> = BTreeSet::new();
            let mut todo: Vec<String> = spec.roots().iter().map(|r| (*r).to_string()).collect();
            if let Some(r) = spec.roots().iter().find(|r| !local.contains_key(**r)) {
                refused.push(MeaningError::MissingRoot {
                    file: file.clone(),
                    ty,
                    root: (*r).to_string(),
                });
                continue;
            }
            todo.extend(
                spec.further_roots()
                    .iter()
                    .filter(|r| local.contains_key(**r))
                    .map(|r| (*r).to_string()),
            );
            while let Some(r) = todo.pop() {
                if !roots.insert(r.clone()) {
                    continue;
                }
                let body = &local[&r];
                let selfs: Vec<String> = calls
                    .iter()
                    .flat_map(|by| body.match_indices(by.as_str()))
                    .map(|(k, by)| {
                        body[k + by.len()..]
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect()
                    })
                    .filter(|name: &String| local.contains_key(name) && name != "meaning_exec")
                    .collect();
                todo.extend(selfs);
            }
            // The workspace items the roots reach (not the impl's own functions, which are entries
            // already). Every root is a spec function.
            let mut start = pin::Refs {
                spec: true,
                ..pin::Refs::default()
            };
            for r in &roots {
                let refs = pin::Refs::of(&without_self_calls(&local[r], &calls, &roots));
                start
                    .names
                    .extend(refs.names.into_iter().filter(|w| !local.contains_key(w)));
                start.members.extend(refs.members);
                start.methods.extend(refs.methods);
                start
                    .values
                    .extend(refs.values.into_iter().filter(|w| !local.contains_key(w)));
            }
            let reached =
                match pin::closure(&index, &format!("{ty}'s {}", spec.name()), &file, start) {
                    Ok(r) => r,
                    Err(pin::ClosureError::Ambiguous { name, files }) => {
                        refused.push(MeaningError::Duplicate { name, files });
                        continue;
                    }
                    Err(pin::ClosureError::Missing { name, from }) => {
                        refused.push(MeaningError::Missing { name, from });
                        continue;
                    }
                };
            let mut entries: Vec<(String, String)> = roots
                .iter()
                .map(|r| (format!("{ty}::{r}"), pin::pinned_text(&local[r])))
                .collect();
            entries.extend(
                reached
                    .iter()
                    .map(|(n, t)| (n.clone(), pin::pinned_text(t))),
            );
            out.push(PluginMeaning {
                file: file.clone(),
                spec,
                ty,
                entries,
                declared: declared(local.get("meaning_exec").map(String::as_str)),
            });
        }
    }
    (out, refused)
}

/// **Whether `m`'s `meaning_exec` returns its digest**: `ok`, `pending` (it says so) or `differs`.
#[must_use]
pub fn status(m: &PluginMeaning) -> &'static str {
    match &m.declared {
        Declared::Bytes(b) if *b == digest(m) => "ok",
        Declared::Pending => "pending",
        _ => "differs",
    }
}

/// **The byte array literal** of `digest`, as a plugin's `meaning_exec` returns it.
#[must_use]
pub fn literal(digest: &[u8; 32]) -> String {
    let parts: Vec<String> = digest.iter().map(|b| format!("0x{b:02x}")).collect();
    format!("[{}]", parts.join(", "))
}

#[cfg(test)]
#[path = "meanings_tests.rs"]
mod tests;

/// **The digest of `m`**: the SHA-256 of its entries, each the name's length (8 bytes, the least
/// first), the name, the text's length and the text. So no two lists of entries have one digest.
#[must_use]
pub fn digest(m: &PluginMeaning) -> [u8; 32] {
    digest_of(&m.entries)
}

fn digest_of(entries: &[(String, String)]) -> [u8; 32] {
    let mut bytes = Vec::new();
    for part in entries.iter().flat_map(|(name, text)| [name, text]) {
        bytes.extend_from_slice(&(part.len() as u64).to_le_bytes());
        bytes.extend_from_slice(part.as_bytes());
    }
    coral_tcb::digest::sha256(&bytes)
}
