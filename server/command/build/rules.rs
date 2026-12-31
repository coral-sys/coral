//! Finds the decode rules of this repository in the sources of `std/decode`, so that nobody keeps a
//! list: each type with an `impl .. StepRule<..> for` it, by the id that its `impl` of `Named` in
//! the same file registers. The build script and the crate's tests both compile this file.
//!
//! **A rule that is missed here cannot be served**: its id begins with `coral/`, and the server
//! refuses such an id if it does not know it, before anything opens (`src/unverified.rs`). So it is
//! safe that this reads only the plain form and does not look into macros, cfgs or `mod` files. A
//! rule under a cfg that is off is listed, but no session has it. What must not happen is that a
//! wrong id is taken, so anything unclear is refused. One case is left: a rule of ours that is
//! hidden from this reader and registered without `coral/`. The server would call it a rule from
//! outside.
use std::path::{Path, PathBuf};

fn in_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The code of `text` without comments and with each run of whitespace as one space. Each quoted
/// text is replaced by its number, in quotes, and the texts are returned beside the code.
fn code(text: &str) -> (String, Vec<String>) {
    let s: Vec<char> = text.chars().collect();
    let is = |at: usize, what: &str| {
        what.chars()
            .enumerate()
            .all(|(i, c)| s.get(at + i) == Some(&c))
    };
    let (mut out, mut texts, mut at) = (String::new(), Vec::new(), 0);
    while at < s.len() {
        // A raw string: `r"`, `r#"` and so on, where the `r` does not end a name.
        let raw = s[at] == 'r' && !out.ends_with(in_word);
        let marks = s[at + 1..].iter().take_while(|c| raw && **c == '#').count();
        if is(at, "//") {
            at += s[at..].iter().take_while(|c| **c != '\n').count();
        } else if is(at, "/*") {
            let mut depth = 0;
            while at < s.len() {
                let (opens, closes) = (is(at, "/*"), is(at, "*/"));
                depth += i32::from(opens) - i32::from(closes);
                at += if opens || closes { 2 } else { 1 };
                if depth == 0 {
                    break;
                }
            }
            out.push(' ');
        } else if s[at] == '"' || raw && is(at + 1 + marks, "\"") {
            let from = if raw { at + marks + 2 } else { at + 1 };
            let end = format!("\"{}", "#".repeat(marks));
            let mut to = from;
            while to < s.len() && !is(to, &end) {
                to += if s[to] == '\\' && !raw { 2 } else { 1 };
            }
            out.push_str(&format!("\"{}\"", texts.len()));
            texts.push(s[from..to.min(s.len())].iter().collect());
            at = to + end.len();
        } else if s[at] == '\'' && (is(at + 1, "\\") || is(at + 2, "'")) {
            // A character literal, not a lifetime.
            at += 3 + s[(at + 3).min(s.len())..]
                .iter()
                .take_while(|c| is(at + 1, "\\") && **c != '\'')
                .count();
            at += usize::from(is(at, "'"));
        } else {
            if !s[at].is_whitespace() {
                out.push(s[at]);
            } else if !out.ends_with(' ') {
                out.push(' ');
            }
            at += 1;
        }
    }
    (out, texts)
}

/// Where the bracket is closed that was opened just before `s`.
fn closed(s: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 1;
    s.find(|c: char| {
        depth += i32::from(c == open) - i32::from(c == close);
        depth == 0
    })
}

/// Each `impl .. <name><..> for <type>` in `code`: the position of `name`, and the text from the
/// type on.
fn impls<'a>(code: &'a str, name: &'a str) -> impl Iterator<Item = (usize, &'a str)> {
    let whole = move |at: &usize| !code[..*at].ends_with(in_word);
    code.match_indices(name)
        .map(|(at, _)| at)
        .filter(whole)
        .filter_map(move |at| {
            let rest = &code[at + name.len()..];
            let rest = rest
                .strip_prefix('<')
                .map_or(Some(rest), |s| s.get(closed(s, '<', '>')? + 1..))?;
            Some((at, rest.strip_prefix(" for ")?))
        })
}

/// The type that `s` begins with. Refused: a type written with a path or anything else than its
/// bare name, since another type of that name could exist beside it.
fn type_of(s: &str) -> Result<&str, String> {
    let name = s.split(|c| !in_word(c)).next().unwrap_or("");
    let plain = !name.is_empty() && !s[name.len()..].starts_with("::");
    plain.then_some(name).ok_or(format!(
        "the type of a rule is not written by its name alone: {}",
        s.split('{').next().unwrap_or("")
    ))
}

/// How the tests of a file begin.
const TESTS: &str = "#[cfg(test)] mod ";
/// What comes right before the id; [`code`] puts a number in the id's place.
const ID: &str = "fn id_exec() -> (s: &'static str) { \"";

/// The ids of the decode rules that the source text `text` declares.
fn declared(text: &str) -> Result<Vec<String>, String> {
    let (mut code, texts) = code(text);
    while let Some(at) = code.find(TESTS) {
        let body = code[at..]
            .find(['{', ';'])
            .map_or(code.len(), |i| at + i + 1);
        let end = if code[..body].ends_with('{') {
            closed(&code[body..], '{', '}').map_or(code.len(), |i| body + i + 1)
        } else {
            body
        };
        code.replace_range(at..end, " ");
    }
    // The modules of this file that contain a position, each by where its body begins.
    let around = |at: usize| -> Vec<usize> {
        let bodies = code
            .match_indices("mod ")
            .filter(|(i, _)| !code[..*i].ends_with(in_word))
            .filter_map(|(i, _)| {
                let name = code[i + 4..].find(|c| !in_word(c))? + i + 4;
                code[name..]
                    .trim_start()
                    .starts_with('{')
                    .then(|| code[name..].find('{').map(|b| name + b + 1))?
            });
        bodies
            .filter(|b| *b <= at && closed(&code[*b..], '{', '}').is_none_or(|end| at < b + end))
            .collect()
    };
    let named: Vec<_> = impls(&code, "Named").collect();
    let mut ids = Vec::new();
    for (at, of) in impls(&code, "StepRule") {
        let rule = type_of(of)?;
        // Every `Named` of a type whose last name is this one, by whatever path.
        let last = |s: &str| {
            s.split(['<', ' ', '{'])
                .next()
                .and_then(|path| path.rsplit("::").next())
                == Some(rule)
        };
        let mut own = named.iter().filter(|(_, s)| last(s));
        let (Some((place, s)), None) = (own.next(), own.next()) else {
            return Err(format!(
                "{rule} has no `impl` of Named beside it, or more than one of that name has"
            ));
        };
        if type_of(s)? != rule || around(*place) != around(at) {
            return Err(format!(
                "the `impl` of Named for {rule} may be of another type of that name"
            ));
        }
        let body = s
            .find('{')
            .and_then(|i| Some(&s[i + 1..i + 1 + closed(&s[i + 1..], '{', '}')?]))
            .unwrap_or("");
        // Only in the one form that our rules have, and only once: two would be under different
        // cfgs.
        let once = body.matches("fn id_exec(").count() == 1;
        let id = body
            .split_once(ID)
            .filter(|_| once)
            .and_then(|(_, s)| s.split_once("\" }"));
        let id = id
            .and_then(|(at, _)| texts.get(at.parse::<usize>().ok()?))
            .filter(|id| !id.contains('\\'));
        let id = id.ok_or(format!(
            "the id of {rule} is not written as `fn id_exec() -> (s: &'static str) {{ \"..\" }}`, with no `\\` in it"
        ))?;
        if !id.starts_with("coral/") {
            return Err(format!(
                "the id {id} of {rule} does not begin with coral/, so the server would take it for a rule from outside"
            ));
        }
        ids.push(id.clone());
    }
    Ok(ids)
}

/// Every Rust file under `dir`, except those whose names end in `tests.rs`.
fn sources(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let at = |e: std::io::Error| format!("{}: {e}", dir.display());
    let mut all = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(at)? {
        let path = entry.map_err(at)?.path();
        if path.is_dir() {
            all.extend(sources(&path)?);
        } else if path
            .to_str()
            .is_some_and(|p| p.ends_with(".rs") && !p.ends_with("tests.rs"))
        {
            all.push(path);
        }
    }
    Ok(all)
}

/// **The ids of the decode rules under `decode`**, sorted. Refused: a rule whose id cannot be read,
/// an id that does not begin with `coral/`, two rules with the same id, and no rule at all, as when
/// the folder is the wrong one.
pub fn read_rules(decode: &Path) -> Result<Vec<String>, String> {
    let mut ids = Vec::new();
    for path in sources(decode)? {
        let of = |why: String| format!("{}: {why}", path.display());
        ids.extend(
            declared(&std::fs::read_to_string(&path).map_err(|e| of(e.to_string()))?)
                .map_err(of)?,
        );
    }
    ids.sort();
    match ids.windows(2).find(|two| two[0] == two[1]) {
        Some(two) => Err(format!("two decode rules register the id {}", two[0])),
        None if ids.is_empty() => Err(format!("{}: no decode rule", decode.display())),
        None => Ok(ids),
    }
}
