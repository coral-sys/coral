//! The functions of a Rust source by their lines, read without a parser: comments, strings and char
//! literals are skipped.

use std::collections::BTreeMap;

/// One function of a Rust source: its name, `Type::name` when it is a method of an `impl` or
/// `trait` block, and the lines from its `fn` keyword to its closing brace (1-based, inclusive),
/// with its body's opening brace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSpan {
    /// The name.
    pub name: String,
    /// `Type::name` for a method.
    pub qualified: Option<String>,
    /// The line of `fn`.
    pub start: usize,
    /// The line of the body's opening brace.
    pub body: usize,
    /// The line of the closing brace.
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Punct(u8),
}

/// The identifiers and punctuation of Rust source `src`, each with its line; comments, string,
/// byte-string, raw string and char literals are skipped (a literal leaves a `"` token), and so are
/// lifetimes.
fn tokens(src: &str) -> Vec<(Tok, usize)> {
    let b = src.as_bytes();
    let (mut i, mut line, mut out) = (0usize, 1usize, Vec::new());
    let skip_to = |from: usize, to: usize, line: &mut usize| {
        *line += b[from..to.min(b.len())]
            .iter()
            .filter(|&&c| c == b'\n')
            .count();
        to
    };
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut j = i + 2;
            while j + 1 < b.len() && !(b[j] == b'*' && b[j + 1] == b'/') {
                j += 1;
            }
            i = skip_to(i, j + 2, &mut line);
        } else if c == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            i = skip_to(i, j + 1, &mut line);
            out.push((Tok::Punct(b'"'), line));
        } else if c == b'\'' {
            // A char literal ('x', '\n', '\u{..}') or a lifetime ('a).
            let end = if b.get(i + 1) == Some(&b'\\') {
                b[i + 2..]
                    .iter()
                    .position(|&x| x == b'\'')
                    .map(|p| i + 2 + p + 1)
            } else if b.get(i + 2) == Some(&b'\'') {
                Some(i + 3)
            } else {
                None
            };
            i = end.unwrap_or(i + 1);
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let mut j = i;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            let word = &src[i..j];
            let hashes = b[j..].iter().take_while(|&&x| x == b'#').count();
            if matches!(word, "r" | "br") && b.get(j + hashes) == Some(&b'"') {
                // A raw string: r"..", r#".."#.
                let close: Vec<u8> = std::iter::once(b'"')
                    .chain(std::iter::repeat_n(b'#', hashes))
                    .collect();
                let body = j + hashes + 1;
                let end = b[body..]
                    .windows(close.len())
                    .position(|w| w == close.as_slice());
                i = skip_to(
                    i,
                    end.map_or(b.len(), |p| body + p + close.len()),
                    &mut line,
                );
                out.push((Tok::Punct(b'"'), line));
                continue;
            }
            out.push((Tok::Ident(word.to_string()), line));
            i = j;
        } else {
            if c == b'\n' {
                line += 1;
            } else if !c.is_ascii_whitespace() && !c.is_ascii_digit() {
                out.push((Tok::Punct(c), line));
            }
            i += 1;
        }
    }
    out
}

/// The type an `impl` header names (`impl<..> Trait for Type<..>` or `impl<..> Type<..>`): the last
/// identifier outside angle brackets before `where`. `header` runs from after `impl` up to its `{`.
fn impl_type(header: &[(Tok, usize)]) -> Option<String> {
    let mut depth = 0i32;
    let mut start = 0usize;
    // Skip the `impl<..>` generics.
    if matches!(header.first(), Some((Tok::Punct(b'<'), _))) {
        for (k, (t, _)) in header.iter().enumerate() {
            match t {
                Tok::Punct(b'<') => depth += 1,
                Tok::Punct(b'>') => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                start = k + 1;
                break;
            }
        }
    }
    let rest = &header[start..];
    let rest = match rest
        .iter()
        .position(|(t, _)| *t == Tok::Ident("for".to_string()))
    {
        Some(k) => &rest[k + 1..],
        None => rest,
    };
    let (mut depth, mut last) = (0i32, None);
    for (t, _) in rest {
        match t {
            Tok::Punct(b'<') => depth += 1,
            Tok::Punct(b'>') => depth -= 1,
            Tok::Ident(w) if w == "where" && depth == 0 => break,
            Tok::Ident(w) if depth == 0 && !matches!(w.as_str(), "dyn" | "mut" | "const") => {
                last = Some(w.clone())
            }
            _ => {}
        }
    }
    last
}

/// **Every function with a body in Rust source `src`** (inside `verus!` too). A body is the first
/// `{` after the name outside parentheses and brackets; a `;` there first means a declaration
/// without one.
pub fn functions(src: &str) -> Vec<FnSpan> {
    let toks = tokens(src);
    // What each block-opening `{` (by token index) opens: an owner (impl or trait type) or a
    // function.
    let mut owner_at: BTreeMap<usize, String> = BTreeMap::new();
    let mut fn_at: BTreeMap<usize, (String, usize)> = BTreeMap::new();
    // The matching `}` of each `{`, by token index.
    let mut close: BTreeMap<usize, usize> = BTreeMap::new();
    let mut opened = Vec::new();
    for (k, (t, _)) in toks.iter().enumerate() {
        match t {
            Tok::Punct(b'{') => opened.push(k),
            Tok::Punct(b'}') => {
                if let Some(o) = opened.pop() {
                    close.insert(o, k);
                }
            }
            _ => {}
        }
    }
    // After a block in a signature (a Verus `requires`/`ensures` clause such as
    // `r matches Ok(f) ==> { .. }`) comes a comma, an operator, `else` or the body; after a body
    // comes the next item or the end of the enclosing block.
    let ends_item = |after: Option<&(Tok, usize)>| match after {
        None => true,
        Some((Tok::Punct(c), _)) => !b",{&|=<>!+-*/.?)]%^:".contains(c),
        Some((Tok::Ident(w), _)) => !matches!(w.as_str(), "else" | "as"),
    };
    // The body of the item whose header starts at token `from`: the first `{` outside parentheses
    // and brackets whose block ends the item; a `;` there first means a declaration without a body.
    let open = |from: usize| -> Option<usize> {
        let (mut depth, mut j) = (0i32, from);
        while let Some((t, _)) = toks.get(j) {
            match t {
                Tok::Punct(b'(' | b'[') => depth += 1,
                Tok::Punct(b')' | b']') => depth -= 1,
                Tok::Punct(b';') if depth == 0 => return None,
                Tok::Punct(b'{') => {
                    let end = *close.get(&j)?;
                    if depth == 0 && ends_item(toks.get(end + 1)) {
                        return Some(j);
                    }
                    j = end;
                }
                _ => {}
            }
            j += 1;
        }
        None
    };
    for (k, (t, line)) in toks.iter().enumerate() {
        let Tok::Ident(w) = t else { continue };
        match (w.as_str(), toks.get(k + 1)) {
            ("fn", Some((Tok::Ident(name), _))) => {
                if let Some(j) = open(k + 2) {
                    fn_at.insert(j, (name.clone(), *line));
                }
            }
            ("trait", Some((Tok::Ident(name), _))) => {
                if let Some(j) = open(k + 2) {
                    owner_at.insert(j, name.clone());
                }
            }
            ("impl", _) => {
                if let Some(j) = open(k + 1) {
                    if let Some(ty) = impl_type(&toks[k + 1..j]) {
                        owner_at.insert(j, ty);
                    }
                }
            }
            _ => {}
        }
    }
    // Each open block: the owner it declares, or the function it is the body of (with that
    // function's owner).
    enum Frame {
        Plain,
        Owner(String),
        Fn(String, Option<String>, usize, usize),
    }
    let mut stack: Vec<Frame> = Vec::new();
    let mut out = Vec::new();
    for (k, (t, line)) in toks.iter().enumerate() {
        match t {
            Tok::Punct(b'{') => {
                // A function's body first: an `impl Trait` argument or return type also reaches it.
                let frame = if let Some((name, start)) = fn_at.get(&k) {
                    let owner = match stack.last() {
                        Some(Frame::Owner(o)) => Some(format!("{o}::{name}")),
                        _ => None,
                    };
                    Frame::Fn(name.clone(), owner, *start, *line)
                } else if let Some(o) = owner_at.get(&k) {
                    Frame::Owner(o.clone())
                } else {
                    Frame::Plain
                };
                stack.push(frame);
            }
            Tok::Punct(b'}') => {
                if let Some(Frame::Fn(name, qualified, start, body)) = stack.pop() {
                    out.push(FnSpan {
                        name,
                        qualified,
                        start,
                        body,
                        end: *line,
                    });
                }
            }
            _ => {}
        }
    }
    out
}
