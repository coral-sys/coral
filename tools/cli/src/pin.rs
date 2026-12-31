//! **Deep pins of Rust and Verus items**, read from source text: the items a statement or a meaning
//! names, and every workspace item their text mentions, transitively. The meaning digests
//! (`cargo coral meanings`) are taken over this closure.
//!
//! - [`scrub`] blanks comments and literals the way Rust lexes them, so nothing inside a comment or
//!   a string is code.
//! - An item is a `fn`, `struct`, `enum`, `type`, `const` or `static` (a `trait` shares their name
//!   space), found by its keyword and name. [`Index`] reads every definition once.
//! - [`reference_words`] are the words of an item's text that can name an item: an upper-case word
//!   or a call, never a method or field after `.`, an associated item or variant after `Type::`, a
//!   macro, a builtin or prelude name, or a name the text binds itself (parameters, `let`, closure
//!   and pattern bindings); the item's own declared names (an enum's variants, a struct's fields)
//!   are blanked first.
//! - [`closure`] follows them transitively and refuses, by name, one that is defined more than once
//!   (a decoy could shadow the real one) or that names nothing (a changed definition must change
//!   the digest).
//! - [`pinned_text`] is an item's text without white space and without the commas that mean
//!   nothing: the form a pin hashes.
//!
//! What it does not read: what a macro generates. Outside names it knows are listed (`EXTERNAL`,
//! `BUILTIN`).

use std::collections::{BTreeMap, BTreeSet};

mod idle;

/// **Blank every comment and literal** of `text` in one left-to-right pass, as Rust lexes them:
/// line comments, nested block comments, string and byte-string literals, raw strings (`r"..."`,
/// `r#"..."#`) and char literals. Newlines are kept; a string becomes `""`, a char `' '`.
#[must_use]
pub fn scrub(text: &str) -> String {
    let b = text.as_bytes();
    let n = b.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    let newlines = |from: usize, to: usize| text[from..to].bytes().filter(|&c| c == b'\n').count();
    let word_before = |i: usize| i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
    while i < n {
        if text[i..].starts_with("//") {
            i = text[i..].find('\n').map_or(n, |j| i + j);
            continue;
        }
        if text[i..].starts_with("/*") {
            let (mut depth, start) = (1, i);
            i += 2;
            while i < n && depth > 0 {
                if text[i..].starts_with("/*") {
                    depth += 1;
                    i += 2;
                } else if text[i..].starts_with("*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            out.push_str(&"\n".repeat(newlines(start, i.min(n))));
            continue;
        }
        // Raw strings: r"..", r#".."#, br"..".
        if !word_before(i) {
            let mut j = i;
            if b[j] == b'b' && j + 1 < n && b[j + 1] == b'r' {
                j += 1;
            }
            if b[j] == b'r' {
                let mut k = j + 1;
                while k < n && b[k] == b'#' {
                    k += 1;
                }
                if k < n && b[k] == b'"' {
                    let close = format!("\"{}", "#".repeat(k - j - 1));
                    let end = text[k + 1..]
                        .find(&close)
                        .map_or(n, |p| k + 1 + p + close.len());
                    out.push_str("\"\"");
                    out.push_str(&"\n".repeat(newlines(i, end)));
                    i = end;
                    continue;
                }
            }
        }
        let c = b[i];
        if c == b'"' || (c == b'b' && i + 1 < n && b[i + 1] == b'"' && !word_before(i)) {
            let start = i;
            i += if c == b'"' { 1 } else { 2 };
            while i < n && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i = (i + 1).min(n);
            out.push_str("\"\"");
            out.push_str(&"\n".repeat(newlines(start, i)));
            continue;
        }
        if c == b'\'' {
            if let Some(len) = char_literal(&text[i..]) {
                out.push_str("' '");
                i += len;
                continue;
            }
        }
        // Copy one whole character.
        let ch = text[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The length of the char literal `s` starts with (`'a'`, `'\n'`, `'\x41'`, `'\u{1F600}'`), or
/// `None` for a lifetime.
fn char_literal(s: &str) -> Option<usize> {
    let mut it = s.char_indices().skip(1);
    let (_, c) = it.next()?;
    let after = match c {
        '\\' => {
            let (_, e) = it.next()?;
            match e {
                'n' | 'r' | 't' | '0' | '\'' | '"' | '\\' => it.next()?,
                'x' => {
                    let (_, h1) = it.next()?;
                    let (_, h2) = it.next()?;
                    if !h1.is_ascii_hexdigit() || !h2.is_ascii_hexdigit() {
                        return None;
                    }
                    it.next()?
                }
                'u' => {
                    if it.next()?.1 != '{' {
                        return None;
                    }
                    let mut count = 0;
                    loop {
                        let (_, h) = it.next()?;
                        if h == '}' {
                            break;
                        }
                        if !h.is_ascii_hexdigit() || count == 6 {
                            return None;
                        }
                        count += 1;
                    }
                    it.next()?
                }
                _ => return None,
            }
        }
        '\'' | '\n' => return None,
        _ => it.next()?,
    };
    (after.1 == '\'').then_some(after.0 + 1)
}

/// Words after an item keyword that are no item name (`const fn`, `const unsafe fn`, ...).
const NOT_NAMES: [&str; 4] = ["fn", "unsafe", "extern", "async"];

/// The keywords that introduce an item a closure follows.
const ITEM_KW: [&str; 6] = ["fn", "struct", "enum", "type", "const", "static"];

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Every identifier of `text`, with its byte offset.
fn idents(text: &str) -> Vec<(usize, &str)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if is_ident_start(b[i]) && (i == 0 || !is_ident(b[i - 1])) {
            let start = i;
            while i < b.len() && is_ident(b[i]) {
                i += 1;
            }
            out.push((start, &text[start..i]));
        } else {
            i += 1;
        }
    }
    out
}

/// Every item definition in `code` with one of `keywords`: (name, offset of the keyword, offset
/// past the name). A keyword right after `'` (a lifetime such as `'static`) is no keyword.
fn definitions<'a>(code: &'a str, keywords: &[&str]) -> Vec<(&'a str, usize, usize)> {
    let ids = idents(code);
    let b = code.as_bytes();
    let mut out = Vec::new();
    for w in ids.windows(2) {
        let ((kpos, kw), (npos, name)) = (w[0], w[1]);
        if !keywords.contains(&kw)
            || (kpos > 0 && b[kpos - 1] == b'\'')
            || NOT_NAMES.contains(&name)
        {
            continue;
        }
        // Only whitespace between the keyword and the name.
        if code[kpos + kw.len()..npos]
            .bytes()
            .all(|c| c.is_ascii_whitespace())
            && npos > kpos + kw.len()
        {
            out.push((name, kpos, npos + name.len()));
        }
    }
    out
}

/// **The source text of item `name`** in `code` (its first definition): from its keyword to its
/// closing brace, or to its `;` when one comes before any brace. `None` when `code` defines no such
/// item.
#[must_use]
pub fn item_text<'a>(code: &'a str, name: &str) -> Option<&'a str> {
    let (_, start, end) = definitions(code, &ITEM_KW)
        .into_iter()
        .find(|d| d.0 == name)?;
    Some(item_span(code, start, end))
}

/// The item that starts at `start` and whose name ends at `end`: up to its first `;` or `{` outside
/// any `()`, `[]` or `<>` (a `[u8; 32]` in a signature is no end), then, for a brace, to the
/// matching closing brace.
fn item_span(code: &str, start: usize, end: usize) -> &str {
    let mut depth = 0i64;
    let mut open = None;
    for (k, c) in code[end..].char_indices() {
        match c {
            '(' | '[' | '<' => depth += 1,
            ')' | ']' => depth -= 1,
            '>' if !code[..end + k].ends_with('-') && !code[..end + k].ends_with('=') => depth -= 1,
            ';' if depth <= 0 => return &code[start..end + k + 1],
            '{' if depth <= 0 => {
                open = Some(end + k);
                break;
            }
            _ => {}
        }
    }
    let Some(brace) = open else {
        return &code[start..];
    };
    let mut level = 0usize;
    for (k, c) in code[brace..].char_indices() {
        match c {
            '{' => level += 1,
            '}' => {
                level -= 1;
                if level == 0 {
                    return &code[start..brace + k + 1];
                }
            }
            _ => {}
        }
    }
    &code[start..]
}

/// **An item's text with its own declared names blanked**: an enum's variant names and a struct's
/// (or a struct variant's) field names are declarations, not references. Payload and field types
/// are kept.
#[must_use]
pub fn refs_text(t: &str) -> String {
    let head = t.trim_start();
    let head = head.strip_prefix("pub").map_or(head, |h| {
        let h = h.trim_start();
        if h.starts_with('(') {
            h.find(')').map_or(h, |p| &h[p + 1..])
        } else {
            h
        }
    });
    let head = head.trim_start();
    let head = ["tracked ", "ghost "]
        .iter()
        .fold(head, |h, p| h.strip_prefix(p).unwrap_or(h))
        .trim_start();
    let (is_struct, is_enum) = (head.starts_with("struct"), head.starts_with("enum"));
    let Some(brace) = t.find('{') else {
        return t.to_string();
    };
    if !is_struct && !is_enum {
        return t.to_string();
    }
    let mut out = String::with_capacity(t.len());
    out.push_str(&t[..=brace]);
    for line in t[brace + 1..].split_inclusive('\n') {
        out.push_str(&blank_declared(line));
    }
    out
}

/// One line of a struct or enum body with its leading declared name blanked:
/// `[pub[(..)]] [ghost|tracked] NAME` followed by `:` (not `::`), `,`, `(`, `{` or the line's end.
fn blank_declared(line: &str) -> String {
    let b = line.as_bytes();
    let mut i = 0;
    let skip_ws = |i: &mut usize| {
        while *i < b.len() && (b[*i] == b' ' || b[*i] == b'\t') {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    if line[i..].starts_with("pub") && !b.get(i + 3).is_some_and(|&c| is_ident(c)) {
        i += 3;
        if b.get(i) == Some(&b'(') {
            if let Some(p) = line[i..].find(')') {
                i += p + 1;
            }
        }
        skip_ws(&mut i);
    }
    for kw in ["ghost", "tracked"] {
        if line[i..].starts_with(kw) && b.get(i + kw.len()).is_some_and(|c| c.is_ascii_whitespace())
        {
            i += kw.len();
            skip_ws(&mut i);
        }
    }
    if i >= b.len() || !is_ident_start(b[i]) {
        return line.to_string();
    }
    let start = i;
    while i < b.len() && is_ident(b[i]) {
        i += 1;
    }
    let mut j = i;
    skip_ws(&mut j);
    let next = &line[j..];
    let declares = (next.starts_with(':') && !next.starts_with("::"))
        || next.starts_with(',')
        || next.starts_with('(')
        || next.starts_with('{')
        || next.trim().is_empty();
    if declares {
        format!("{}{}{}", &line[..start], " ".repeat(i - start), &line[i..])
    } else {
        line.to_string()
    }
}

/// The keywords whose items share a name space with the followed items: two definitions of one name
/// among these make the name ambiguous.
const DEF_KW: [&str; 7] = ["fn", "struct", "enum", "type", "trait", "const", "static"];

/// Names that are not workspace items: Rust's and Verus's builtin types and prelude names, and
/// vstd's and std's items a spec may name. A word here is never followed and never refused as
/// missing.
const EXTERNAL: &[&str] = &[
    "PI",
    "E",
    "MAX",
    "MIN",
    "BITS",
    "EPSILON",
    "INFINITY",
    "NEG_INFINITY",
    "NAN",
    "Self",
    "Some",
    "None",
    "Ok",
    "Err",
    "Option",
    "Result",
    "Box",
    "Vec",
    "String",
    "Seq",
    "Map",
    "Set",
    "Multiset",
    "Ghost",
    "Tracked",
    "FnSpec",
    "Fn",
    "FnMut",
    "FnOnce",
    "Iterator",
    "Clone",
    "Copy",
    "Debug",
    "PartialEq",
    "Eq",
    "Ord",
    "PartialOrd",
    "Hash",
    "Default",
    "Sized",
    "Send",
    "Sync",
    "From",
    "Into",
    "TryFrom",
    "TryInto",
    "AsRef",
    "Deref",
    "Drop",
    "BTreeMap",
    "BTreeSet",
    "HashMap",
    "HashSet",
    "Rc",
    "Arc",
];

/// Lower-case builtin names: primitive and Verus types, and keywords a scan can meet in call
/// position.
const BUILTIN: &[&str] = &[
    "int", "nat", "real", "bool", "char", "str", "u8", "u16", "u32", "u64", "u128", "usize", "i8",
    "i16", "i32", "i64", "i128", "isize", "f32", "f64", "if", "match", "while", "for", "loop",
    "return", "forall", "exists", "choose", "spec", "spec_fn", "let", "in", "as", "mut", "ref",
    "else", "move", "unsafe", "impl", "dyn", "where", "pub", "use", "true", "false", "crate",
    "super", "self", "type", "const", "fn", "proof", "tracked", "ghost", "open", "closed",
];

/// **Every item definition of the files, indexed once by name**: for each name, the (path, item
/// text) of each definition among the followed kinds, and the paths of every definition among
/// `DEF_KW` (a `trait` included), so an ambiguous name is known without a second scan.
pub struct Index {
    items: BTreeMap<String, Vec<(String, String)>>,
    /// Every definition among `DEF_KW`: its path and whether it is `pub` (a private one is seen
    /// only from its own file).
    defs: BTreeMap<String, Vec<(String, bool)>>,
    /// Each crate directory's Rust name (`coral-math` read as `coral_math`), from its `Cargo.toml`.
    crates: BTreeMap<String, String>,
    /// Each source file's `use` imports: (first path segment, a name it brings in, or `*`).
    imports: BTreeMap<String, Vec<(String, String)>>,
    /// Every `fn` and `const` defined inside an `impl` or `trait` block, by name: (path, item text,
    /// the block's own generic parameters, which the item may name). A method call `x.m(..)` and an
    /// associated path `T::m` reach these; which `impl` is not known without types.
    members: BTreeMap<String, Vec<Member>>,
    /// Each workspace crate's Rust name and the workspace crates it depends on, transitively,
    /// itself included (from the `[dependencies]` of each `Cargo.toml`).
    deps: BTreeMap<String, BTreeSet<String>>,
    /// The (name, path) of each followed item spec code can name: a type, a constant, a `spec fn`
    /// (`spec_usable`).
    spec: BTreeSet<(String, String)>,
}

impl Index {
    /// **Index `files`** (path, scrubbed text): the `.rs` sources' definitions and `use` imports,
    /// and each crate's name from its `Cargo.toml` (a file of that name in the list).
    #[must_use]
    pub fn build(files: &[(String, String)]) -> Index {
        let mut items: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        let mut defs: BTreeMap<String, Vec<(String, bool)>> = BTreeMap::new();
        let mut crates: BTreeMap<String, String> = BTreeMap::new();
        let mut imports: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        let mut members: BTreeMap<String, Vec<Member>> = BTreeMap::new();
        let mut spec: BTreeSet<(String, String)> = BTreeSet::new();
        let mut direct: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (path, text) in files {
            if let Some(dir) = path.strip_suffix("/Cargo.toml") {
                if let Some(name) = package_name(text) {
                    crates.insert(dir.to_string(), name.replace('-', "_"));
                    direct.insert(name.replace('-', "_"), dependency_names(text));
                }
                continue;
            }
            imports.insert(path.clone(), use_imports(text));
            let blocks = impl_blocks(text);
            for (name, start, end) in definitions(text, &["fn", "const"]) {
                // The innermost block holding the item (the last one opened before it).
                if let Some(Block { generics, .. }) = blocks
                    .iter()
                    .filter(|b| b.open < start && start < b.close)
                    .max_by_key(|b| b.open)
                {
                    members.entry(name.to_string()).or_default().push(Member {
                        path: path.clone(),
                        text: item_span(text, start, end).to_string(),
                        generics: generics.clone(),
                        spec: spec_usable(text, start),
                        as_spec: as_spec(text, start),
                        receiver: has_receiver(&text[end..]),
                    });
                }
            }
            for (name, start, end) in definitions(text, &DEF_KW) {
                let line_start = text[..start].rfind('\n').map_or(0, |k| k + 1);
                let public = idents(&text[line_start..start])
                    .iter()
                    .any(|w| w.1 == "pub");
                defs.entry(name.to_string())
                    .or_default()
                    .push((path.clone(), public));
                let kw_end = text[start..]
                    .find(|c: char| c.is_whitespace())
                    .map_or(start, |k| start + k);
                if ITEM_KW.contains(&&text[start..kw_end]) {
                    let t = item_span(text, start, end).to_string();
                    items
                        .entry(name.to_string())
                        .or_default()
                        .push((path.clone(), t));
                    if spec_usable(text, start) || !text[start..].starts_with("fn") {
                        spec.insert((name.to_string(), path.clone()));
                    }
                }
            }
        }
        // Each crate's dependencies, transitively, restricted to workspace crates.
        let mut deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for name in direct.keys() {
            let mut reach = BTreeSet::from([name.clone()]);
            let mut todo = vec![name.clone()];
            while let Some(c) = todo.pop() {
                for d in direct.get(&c).into_iter().flatten() {
                    if direct.contains_key(d) && reach.insert(d.clone()) {
                        todo.push(d.clone());
                    }
                }
            }
            deps.insert(name.clone(), reach);
        }
        Index {
            items,
            defs,
            crates,
            imports,
            members,
            deps,
            spec,
        }
    }

    /// Whether code in file `from` can reach an item of file `path` at all: `path`'s crate is
    /// `from`'s or one it depends on, transitively. A crate the index has no `Cargo.toml` for
    /// limits nothing.
    fn reachable(&self, from: &str, path: &str) -> bool {
        match (self.crate_name(from), self.crate_name(path)) {
            (Some(f), Some(p)) => self.deps.get(f).is_none_or(|d| d.contains(p)),
            _ => true,
        }
    }

    /// **Every `fn` or `const` named `name` defined in an `impl` or `trait` block that code in
    /// `from` can reach**, as (path, text): what a method call `x.name(..)` or an associated path
    /// `T::name` may run. Without types the `impl` is not known, so all of them are followed; none
    /// means the member is outside the workspace (`len` of a `Vec`).
    #[must_use]
    pub fn members(&self, name: &str, from: &str) -> Vec<&Member> {
        let all = self
            .members
            .get(name)
            .map(Vec::as_slice)
            .unwrap_or_default();
        all.iter()
            .filter(|m| self.reachable(from, &m.path))
            .collect()
    }

    /// **Every followed item named `name` that code in `from` can reach and see**: the candidates
    /// of a bare word that is not a call (a function passed as a value, `map(f)`), each as (path,
    /// text).
    fn visible_items(&self, name: &str, from: &str) -> Vec<(&str, &str)> {
        let all = self.items.get(name).map(Vec::as_slice).unwrap_or_default();
        let public = |p: &str| {
            self.defs
                .get(name)
                .is_some_and(|v| v.iter().any(|(q, public)| q == p && *public))
        };
        all.iter()
            .filter(|(p, _)| (p == from || public(p)) && self.reachable(from, p))
            .map(|(p, t)| (p.as_str(), t.as_str()))
            .collect()
    }

    /// Whether the item `name` of file `path` can be named by spec code (a type, a constant, a
    /// `spec fn`).
    fn is_spec(&self, name: &str, path: &str) -> bool {
        self.spec.contains(&(name.to_string(), path.to_string()))
    }

    /// The Rust name of the crate `path` is in.
    fn crate_name(&self, path: &str) -> Option<&str> {
        self.crates.get(crate_of(path)).map(String::as_str)
    }

    /// Whether file `from` imports `name` by name (not by a glob) from a crate that is not in the
    /// workspace.
    fn imports_from_outside(&self, from: &str, name: &str) -> bool {
        let ours = |c: &str| c == "crate" || self.crates.values().any(|k| k == c);
        self.imports
            .get(from)
            .is_some_and(|v| v.iter().any(|(c, n)| n == name && !ours(c)))
    }

    /// Whether file `from` imports `name` from crate `krate` (by name, in a list, or by a glob).
    fn imports_from(&self, from: &str, krate: &str, name: &str) -> bool {
        self.imports
            .get(from)
            .is_some_and(|v| v.iter().any(|(c, n)| c == krate && (n == name || n == "*")))
    }

    /// **The one item named `name` as seen from file `from`**, among those of its own crate and of
    /// the crates that it depends on: `Found` (its path and text) for exactly one definition, or,
    /// when the name is defined more than once, for exactly one in `from`'s own crate (Rust
    /// resolves a bare name in its own crate before any other); `Ambiguous` with the paths
    /// otherwise; `NotFollowed` for one definition of a kind the closure does not follow (a trait);
    /// `Missing` when no such item has it.
    #[must_use]
    pub fn resolve(&self, name: &str, from: &str) -> Resolved<'_> {
        // The definitions `from` can see: its own file's, and every `pub` one of a crate that its
        // own depends on. The only `pub` item of a name can stand in a crate that has nothing to do
        // with `from`.
        let defs: Vec<&String> = self
            .defs
            .get(name)
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .filter(|(p, public)| p == from || *public && self.reachable(from, p))
            .map(|(p, _)| p)
            .collect();
        let item = |p: &String| {
            self.items
                .get(name)
                .and_then(|v| v.iter().find(|(q, _)| q == p))
        };
        let one =
            |p: &String| item(p).map_or(Resolved::NotFollowed, |(q, t)| Resolved::Found(q, t));
        let ambiguous = || Resolved::Ambiguous(defs.iter().map(|p| (*p).clone()).collect());
        match defs.as_slice() {
            // A name the file imports by name from a crate outside the workspace (vstd, std) is
            // that crate's.
            [] if self.imports_from_outside(from, name) => return Resolved::NotFollowed,
            [] => return Resolved::Missing,
            [p] => return one(p),
            _ => {}
        }
        // Several: its own file's, then its own crate's (Rust resolves a bare name there first).
        for near in [
            |p: &str, f: &str| p == f,
            |p: &str, f: &str| crate_of(p) == crate_of(f),
        ] {
            let close: Vec<&&String> = defs.iter().filter(|p| near(p, from)).collect();
            match close.as_slice() {
                [p] => return one(p),
                [] => {}
                _ => return ambiguous(),
            }
        }
        // Then the one whose crate the file imports the name from.
        let imported: Vec<&&String> = defs
            .iter()
            .filter(|p| {
                self.crate_name(p)
                    .is_some_and(|k| self.imports_from(from, k, name))
            })
            .collect();
        match imported.as_slice() {
            [p] => one(p),
            _ => ambiguous(),
        }
    }
}

/// The `name` of a `Cargo.toml`'s `[package]` table.
fn package_name(toml: &str) -> Option<&str> {
    let pkg = &toml[toml.find("[package]")?..];
    let line = pkg.lines().find(|l| l.trim_start().starts_with("name"))?;
    let v = line.split_once('=')?.1.trim();
    v.strip_prefix('"')?.split('"').next()
}

/// The workspace-style dependency names of a `Cargo.toml` (`-` read as `_`): the keys of its
/// `[dependencies]` table.
fn dependency_names(toml: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut inside = false;
    for line in toml.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            inside = l == "[dependencies]";
            continue;
        }
        if !inside || l.starts_with('#') {
            continue;
        }
        let key = l.split(['=', '.']).next().unwrap_or("").trim();
        if !key.is_empty() {
            out.insert(key.replace('-', "_"));
        }
    }
    out
}

/// **An `impl` or `trait` member** (a `fn` or `const` defined in the block).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    /// Its file.
    pub path: String,
    /// Its item text.
    pub text: String,
    /// Its block's generic parameters (`impl<T> V<T>` gives `T`), which the text may name.
    pub generics: Vec<String>,
    /// Whether spec code can call it (`spec_usable`: a `spec fn`, a `const`, or an exec `fn` with a
    /// spec form).
    pub spec: bool,
    /// The spec function its `when_used_as_spec` attribute names: what a call of it in spec code
    /// means.
    pub as_spec: Option<String>,
    /// Whether its first parameter is `self` (`self`, `&self`, `&mut self`, `self: T`): only such a
    /// member can be called as `x.m(..)`.
    pub receiver: bool,
}

/// Whether the parameter list that starts after a function's name (`after`, from just past the
/// name) opens with `self`: the first parameter's first word past `&`, lifetimes, `mut`, `tracked`
/// and `ghost`.
fn has_receiver(after: &str) -> bool {
    let Some(open) = after.find('(') else {
        return false;
    };
    let first = after[open + 1..].split([',', ')']).next().unwrap_or("");
    let b = first.as_bytes();
    idents(first)
        .into_iter()
        .filter(|(pos, _)| *pos == 0 || b[pos - 1] != b'\'')
        .map(|x| x.1)
        .find(|w| !matches!(*w, "mut" | "tracked" | "ghost"))
        == Some("self")
}

/// The spec function named by a `when_used_as_spec(name)` attribute right above the item at
/// `start`.
fn as_spec(text: &str, start: usize) -> Option<String> {
    let line_start = text[..start].rfind('\n').map_or(0, |k| k + 1);
    let mut end = line_start;
    while end > 0 {
        let prev_start = text[..end - 1].rfind('\n').map_or(0, |k| k + 1);
        let line = text[prev_start..end - 1].trim();
        if !line.starts_with("#[") && !line.ends_with(']') {
            return None;
        }
        if let Some(k) = line.find("when_used_as_spec(") {
            let rest = &line[k + "when_used_as_spec(".len()..];
            return Some(
                rest.chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect(),
            );
        }
        end = prev_start;
    }
    None
}

/// **Whether spec code can name the item whose keyword is at `start`**: a `const`, a `spec fn`
/// (`open`, `closed`, `uninterp`), or an exec `fn` whose attributes give a spec form
/// (`when_used_as_spec`). Spec code calls no `proof fn` and no other exec `fn`, so those are not
/// candidates of a call in a meaning.
fn spec_usable(text: &str, start: usize) -> bool {
    if text[start..].starts_with("const") {
        return true;
    }
    let line_start = text[..start].rfind('\n').map_or(0, |k| k + 1);
    if idents(&text[line_start..start])
        .iter()
        .any(|w| w.1 == "spec")
    {
        return true;
    }
    // The attribute lines right above the item.
    let mut end = line_start;
    while end > 0 {
        let prev_start = text[..end - 1].rfind('\n').map_or(0, |k| k + 1);
        let line = text[prev_start..end - 1].trim();
        if !line.starts_with("#[") && !line.ends_with(']') {
            break;
        }
        if line.contains("when_used_as_spec") {
            return true;
        }
        end = prev_start;
    }
    false
}

/// An `impl` or `trait` block of a source.
struct Block {
    /// The offset of its opening brace.
    open: usize,
    /// The offset of its closing brace.
    close: usize,
    /// Its header's generic parameters (`impl<T> Foo<T>` gives `T`).
    generics: Vec<String>,
}

/// The `impl` and `trait` blocks of a scrubbed source. An `impl` in a return type (`-> impl Fn`)
/// also opens a span (the function's body), which only adds candidates.
fn impl_blocks(text: &str) -> Vec<Block> {
    let mut out = Vec::new();
    for (pos, w) in idents(text) {
        if w != "impl" && w != "trait" {
            continue;
        }
        let Some(open) = text[pos..].find(['{', ';']).map(|k| pos + k) else {
            continue;
        };
        if text.as_bytes()[open] == b';' {
            continue;
        }
        let mut level = 0usize;
        for (k, c) in text[open..].char_indices() {
            match c {
                '{' => level += 1,
                '}' => {
                    level -= 1;
                    if level == 0 {
                        let generics = generic_params(&text[pos..open])
                            .into_iter()
                            .map(String::from)
                            .collect();
                        out.push(Block {
                            open,
                            close: open + k,
                            generics,
                        });
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// The `use` imports of a scrubbed source: per `use` item, its first path segment and each name it
/// brings in (every later segment, which covers the last one and each name of a `{..}` list), and
/// `*` for a glob.
fn use_imports(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let b = text.as_bytes();
    for (pos, w) in idents(text) {
        let at_start = text[..pos].trim_end().is_empty()
            || text[..pos].trim_end().ends_with([';', '}', '{', ')', ']'])
            || text[..pos].trim_end().ends_with("pub");
        if w != "use" || !at_start || b.get(pos + 3).is_some_and(|c| is_ident(*c)) {
            continue;
        }
        let Some(end) = text[pos..].find(';').map(|e| pos + e) else {
            continue;
        };
        let body = &text[pos + 3..end];
        let names: Vec<&str> = idents(body).into_iter().map(|x| x.1).collect();
        let Some(&first) = names.first() else {
            continue;
        };
        let first = if matches!(first, "crate" | "self" | "super") {
            "crate"
        } else {
            first
        };
        out.extend(
            names[1..]
                .iter()
                .map(|n| (first.to_string(), (*n).to_string())),
        );
        if body.contains('*') {
            out.push((first.to_string(), "*".to_string()));
        }
    }
    out
}

/// The crate directory of a source path: everything before its `/src/` (or the path itself).
fn crate_of(path: &str) -> &str {
    path.find("/src/").map_or(path, |k| &path[..k])
}

/// **What a name resolves to** in an [`Index`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolved<'a> {
    /// One definition: its path and text.
    Found(&'a str, &'a str),
    /// Defined in more than one place: the paths.
    Ambiguous(Vec<String>),
    /// Not followed: defined once as a kind the closure does not follow (a trait), or imported by
    /// name from a crate outside the workspace.
    NotFollowed,
    /// No workspace definition.
    Missing,
}

/// The names `text` binds itself: a function's parameters, `let` bindings, closure and quantifier
/// parameters (`|x: int|`), and a `match` arm's or pattern's lower-case bindings (`Some(x) =>`). A
/// use of one of them is a local, not an item.
fn bound_names(text: &str) -> BTreeSet<&str> {
    let ids = idents(text);
    let b = text.as_bytes();
    let mut out = BTreeSet::new();
    let next_char = |pos: usize, len: usize| text[pos + len..].trim_start().chars().next();
    let prev_char = |pos: usize| text[..pos].trim_end().chars().last();
    for (k, &(pos, w)) in ids.iter().enumerate() {
        let lower = w.starts_with(|c: char| c.is_ascii_lowercase() || c == '_');
        if !lower || BUILTIN.contains(&w) {
            continue;
        }
        let (nc, pc) = (next_char(pos, w.len()), prev_char(pos));
        // `name: Type` inside parentheses or bars (a parameter), not `path::`.
        let typed = nc == Some(':') && !text[pos + w.len()..].trim_start().starts_with("::");
        let after_let = k > 0
            && matches!(ids[k - 1].1, "let" | "mut" | "ref")
            && !text[ids[k - 1].0..pos].contains(';');
        // `|x|`, `|x, y|`, `(x, y) =>`, `Some(x) =>`: a bar or an open parenthesis or comma before,
        // a bar, comma or close parenthesis after.
        let in_bars = matches!(pc, Some('|' | ',')) && matches!(nc, Some('|' | ',' | ':'));
        let in_pattern = matches!(pc, Some('(' | ',')) && nc == Some(')') && {
            let close = text[pos..].find(')').map_or(pos, |c| pos + c);
            text[close + 1..].trim_start().starts_with("=>")
        };
        if (typed && b.get(pos.wrapping_sub(1)) != Some(&b'.'))
            || after_let
            || in_bars
            || in_pattern
        {
            out.insert(w);
        }
    }
    out
}

/// The generic parameters of an item's header: the identifier that opens each entry of the first
/// `<..>` before its `(` or `{` (`fn f<A: Clone, const N: usize>` gives `A` and `N`).
fn generic_params(t: &str) -> BTreeSet<&str> {
    let head_end = t.find(['(', '{']).unwrap_or(t.len());
    let Some(open) = t[..head_end].find('<') else {
        return BTreeSet::new();
    };
    let b = t.as_bytes();
    let mut out = BTreeSet::new();
    let (mut depth, mut expect, mut i) = (0i64, true, open);
    while i < head_end {
        match b[i] {
            b'<' => {
                depth += 1;
                expect |= depth == 1;
            }
            b'>' if i > 0 && b[i - 1] != b'-' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            b',' if depth == 1 => expect = true,
            c if depth == 1 && expect && is_ident_start(c) => {
                let start = i;
                while i < head_end && is_ident(b[i]) {
                    i += 1;
                }
                if &t[start..i] != "const" {
                    out.insert(&t[start..i]);
                    expect = false;
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// The offsets of the names a `struct` or `enum` body declares: at the body's own depth, the
/// identifier right after its `{` or a `,` (past `pub`, `pub(..)`, `ghost`, `tracked` and
/// attributes): a field or a variant, never a reference. Empty for any other item.
fn body_declared(t: &str) -> BTreeSet<usize> {
    let head: Vec<&str> = idents(t).into_iter().take(4).map(|x| x.1).collect();
    if !head.iter().any(|w| *w == "struct" || *w == "enum") {
        return BTreeSet::new();
    }
    let Some(open) = t.find('{') else {
        return BTreeSet::new();
    };
    let b = t.as_bytes();
    let mut out = BTreeSet::new();
    let mut depth = 0i64;
    let mut expect = true;
    let mut i = open + 1;
    while i < b.len() {
        let c = b[i];
        match c {
            b'{' | b'(' | b'[' | b'<' => depth += 1,
            b'}' | b')' | b']' => depth -= 1,
            b'>' if i > 0 && b[i - 1] != b'-' && b[i - 1] != b'=' => depth -= 1,
            b',' if depth == 0 => expect = true,
            b'#' if depth == 0 => {
                // An attribute: skip to its closing bracket.
                if let Some(close) = t[i..].find(']') {
                    i += close;
                }
            }
            _ if depth == 0 && expect && is_ident_start(c) && (i == 0 || !is_ident(b[i - 1])) => {
                let start = i;
                while i < b.len() && is_ident(b[i]) {
                    i += 1;
                }
                let w = &t[start..i];
                if matches!(w, "pub" | "ghost" | "tracked" | "crate") {
                    continue;
                }
                out.insert(start);
                expect = false;
                continue;
            }
            _ => {}
        }
        if depth < 0 {
            break;
        }
        i += 1;
    }
    out
}

/// **The words of item text `t` that can name a workspace item**, after blanking its own declared
/// names ([`refs_text`]): an upper-case word (a type, a variant's enum, a constant) or a lower-case
/// word used as a call (`f(`, `f::<`); never a word after `.` (a method or field), after `X::` with
/// `X` upper-case (an associated item or a variant: `X` itself is followed), a macro (`m!`), a
/// builtin or prelude name, or a name the text binds itself. The words after `.` and `X::` are
/// [`Refs::members`]; a bare lower-case word that is no call is [`Refs::values`].
#[must_use]
pub fn reference_words(t: &str) -> BTreeSet<String> {
    Refs::of(t).names
}

/// **The words of an item's text that can reach other code**, in three kinds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Refs {
    /// Words that must each name one workspace item or a known outside one ([`reference_words`]).
    pub names: BTreeSet<String>,
    /// Members by path: a word after `X::` or `Self::` (an associated function, used as a call or
    /// as a value, or an associated constant). Each reaches every `impl` or `trait` member of that
    /// name ([`Index::members`]).
    pub members: BTreeSet<String>,
    /// Methods: a word called after `.` (`x.m(`, `x.m::<`). Each reaches every member of that name
    /// that takes `self` ([`Member::receiver`]): a function without a receiver cannot be called
    /// with a dot.
    pub methods: BTreeSet<String>,
    /// A lower-case word that is no call and no local (a function passed as a value, `map(f)`):
    /// followed when it names a workspace function, and otherwise a local the scan did not see
    /// bound.
    pub values: BTreeSet<String>,
    /// Whether the text is spec code: its members and values then reach only what spec code can
    /// call ([`Member::spec`]). [`Refs::of`] cannot tell (an item's text starts at its keyword);
    /// the caller or the index sets it.
    pub spec: bool,
}

impl Refs {
    /// The three kinds of words of item text `t`.
    #[must_use]
    pub fn of(t: &str) -> Refs {
        let refs = refs_text(t);
        let mut bound = bound_names(&refs);
        bound.extend(generic_params(&refs));
        let declared = body_declared(&refs);
        let ids = idents(&refs);
        let mut out = Refs::default();
        for (k, &(pos, w)) in ids.iter().enumerate() {
            let before = refs[..pos].trim_end();
            let after = refs[pos + w.len()..].trim_start();
            let defines = k > 0 && DEF_KW.contains(&ids[k - 1].1);
            // Verus's field accessor `x->Variant_field` (no space before the arrow, unlike a return
            // type's `-> T`).
            let accessor = refs[..pos].ends_with("->")
                && refs[..pos - 2]
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ')' | ']'));
            let called = after.starts_with('(') || after.starts_with("::<");
            if accessor || after.starts_with('!') || defines || declared.contains(&pos) {
                continue;
            }
            // After one `.` (not a range's `..`): a field, or a method when called.
            if before.ends_with('.') && !before.ends_with("..") {
                if called {
                    out.methods.insert(w.to_string());
                }
                continue;
            }
            if let Some(head) = before.strip_suffix("::") {
                let seg = head
                    .rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .next()
                    .unwrap_or("");
                if seg.starts_with(|c: char| c.is_ascii_uppercase()) || seg == "Self" {
                    out.members.insert(w.to_string());
                    continue;
                }
            }
            if EXTERNAL.contains(&w) || BUILTIN.contains(&w) || bound.contains(w) {
                continue;
            }
            let upper = w.starts_with(|c: char| c.is_ascii_uppercase());
            if upper || called {
                out.names.insert(w.to_string());
            } else if !after.starts_with("::") {
                out.values.insert(w.to_string());
            }
        }
        out
    }
}

/// **Why a closure cannot be taken.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClosureError {
    /// A reached name is defined in more than one place.
    Ambiguous {
        /// The name.
        name: String,
        /// Where it is defined.
        files: Vec<String>,
    },
    /// A reached name names no workspace item and no known outside one.
    Missing {
        /// The name.
        name: String,
        /// The item whose text names it.
        from: String,
    },
}

/// **Every workspace item the words `start` reach**, transitively, through [`Refs`] resolved in
/// `index` from the file each word is read in (`file` for `start`), as (entry name, item text)
/// sorted by entry name. A name is its own entry; the candidates of a member `m` (every reachable
/// `impl` member of that name) are entries `.m/0`, `.m/1`, ... in the order of their texts, and a
/// value word with several candidates likewise `~w/0`, ..., so neither a file's path nor its place
/// changes the digest. `from` names the text `start` came from in a refusal.
///
/// # Errors
/// A reached name that is ambiguous or names nothing ([`ClosureError`]).
pub fn closure(
    index: &Index,
    from: &str,
    file: &str,
    start: Refs,
) -> Result<BTreeMap<String, String>, ClosureError> {
    // Single entries (a resolved name, or a value word with one candidate) and multi entries
    // (members, values with several candidates): entry name to (path, text) of each candidate.
    let mut seen: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut multi: BTreeMap<String, BTreeSet<(String, String)>> = BTreeMap::new();
    let mut todo: Vec<(Refs, String, String)> = vec![(start, from.to_string(), file.to_string())];
    let mut reached: Vec<(Refs, String, String)> = Vec::new();
    while let Some((refs, src, src_file)) = todo.pop() {
        let mut follow = |entry: String,
                          p: &str,
                          t: &str,
                          single: bool,
                          spec: bool,
                          reached: &mut Vec<(Refs, String, String)>| {
            let fresh = if single {
                if let Some((q, _)) = seen.get(&entry) {
                    if q != p {
                        return Err(ClosureError::Ambiguous {
                            name: entry,
                            files: vec![q.clone(), p.to_string()],
                        });
                    }
                    false
                } else {
                    seen.insert(entry.clone(), (p.to_string(), t.to_string()));
                    true
                }
            } else {
                multi
                    .entry(entry.clone())
                    .or_default()
                    .insert((p.to_string(), t.to_string()))
            };
            if fresh {
                reached.push((
                    Refs {
                        spec,
                        ..Refs::of(t)
                    },
                    entry,
                    p.to_string(),
                ));
            }
            Ok(())
        };
        for name in &refs.names {
            match index.resolve(name, &src_file) {
                Resolved::Found(p, t) => follow(
                    name.clone(),
                    p,
                    t,
                    true,
                    index.is_spec(name, p),
                    &mut reached,
                )?,
                Resolved::Ambiguous(files) => {
                    return Err(ClosureError::Ambiguous {
                        name: name.clone(),
                        files,
                    })
                }
                Resolved::NotFollowed => {}
                Resolved::Missing => {
                    return Err(ClosureError::Missing {
                        name: name.clone(),
                        from: src.clone(),
                    })
                }
            }
        }
        let paths = refs.members.iter().map(|m| (m, false));
        for (m, dot) in paths.chain(refs.methods.iter().map(|m| (m, true))) {
            let fits = |c: &&Member| (c.spec || !refs.spec) && (c.receiver || !dot);
            for c in index.members(m, &src_file).into_iter().filter(fits) {
                let before = reached.len();
                follow(
                    format!(".{m}"),
                    &c.path,
                    &c.text,
                    false,
                    c.spec,
                    &mut reached,
                )?;
                // The block's generic parameters are the item's own names, not items.
                for r in &mut reached[before..] {
                    r.0.names.retain(|w| !c.generics.contains(w));
                }
                // In spec code, an exec function with a spec form means that spec function.
                if let (true, Some(n)) = (refs.spec, &c.as_spec) {
                    let refs = Refs {
                        members: BTreeSet::from([n.clone()]),
                        spec: true,
                        ..Refs::default()
                    };
                    reached.push((refs, format!(".{m}"), c.path.clone()));
                }
            }
        }
        for v in &refs.values {
            if refs.names.contains(v) {
                continue;
            }
            let cands: Vec<(&str, &str)> = index
                .visible_items(v, &src_file)
                .into_iter()
                .filter(|(p, _)| !refs.spec || index.is_spec(v, p))
                .collect();
            match cands.as_slice() {
                [] => {}
                [(p, t)] => follow(v.clone(), p, t, true, index.is_spec(v, p), &mut reached)?,
                several => {
                    for (p, t) in several {
                        follow(
                            format!("~{v}"),
                            p,
                            t,
                            false,
                            index.is_spec(v, p),
                            &mut reached,
                        )?;
                    }
                }
            }
        }
        todo.append(&mut reached);
    }
    let mut out: BTreeMap<String, String> = seen.into_iter().map(|(n, (_, t))| (n, t)).collect();
    for (entry, cands) in multi {
        let mut texts: Vec<String> = cands.into_iter().map(|(_, t)| t).collect();
        texts.sort();
        texts.dedup();
        out.extend(
            texts
                .into_iter()
                .enumerate()
                .map(|(k, t)| (format!("{entry}/{k}"), t)),
        );
    }
    Ok(out)
}

/// **`t` with every whitespace character and every idle comma removed**: the form a pin hashes, so
/// another layout does not change it. An idle comma is one that means nothing, behind the last
/// entry of a list (`idle_commas`). `t` is text whose comments and literals are blank ([`scrub`]).
#[must_use]
pub fn pinned_text(t: &str) -> String {
    let idle = idle::idle_commas(t);
    t.char_indices()
        .filter(|(i, c)| !c.is_whitespace() && !idle.contains(i))
        .map(|(_, c)| c)
        .collect()
}

/// Every identifier of `text`, once each, sorted.
#[must_use]
pub fn words(text: &str) -> BTreeSet<String> {
    idents(text).into_iter().map(|w| w.1.to_string()).collect()
}

/// Every `fn` defined in `code`, with its text (the impl-local functions of a block).
#[must_use]
pub fn fns(code: &str) -> Vec<(String, String)> {
    definitions(code, &["fn"])
        .into_iter()
        .map(|(n, s, e)| (n.to_string(), item_span(code, s, e).to_string()))
        .collect()
}

#[cfg(test)]
#[path = "pin_tests.rs"]
mod tests;
