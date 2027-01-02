//! Finds the decode rules (`std/decode`), operators (`std/ops`, `std/decode`), and rewrite laws
//! (`std/rewrites`) of this repository in their sources, so that nobody keeps a list: each type
//! with an `impl .. StepRule<..> for` it (or `OpSpec`/`Meaning`/`MxPart`/`LawSpec`), by the id
//! that its `impl` of `Named` in the same file registers. The build script and the crate's tests
//! both compile this file.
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
/// What comes right before the id of a `Named` impl; [`code`] puts a number in the id's place.
const ID: &str = "fn id_exec() -> (s: &'static str) { \"";
/// What comes right before the id of a `Meaning` or `MxPart` impl; [`code`] puts a number in the
/// id's place.
const NAME: &str = "fn name_exec() -> (s: &'static str) { \"";

/// Strips `#[cfg(test)] mod ...` blocks from `code`.
fn without_tests(mut code: String) -> String {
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
    code
}

/// The modules of `code` that contain `at`, each by where its body begins.
fn around(code: &str, at: usize) -> Vec<usize> {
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
}

/// Extracts a single literal `"coral/..."` returned by `fn_marker` (`fn id_exec(` or
/// `fn name_exec(`) from the impl body starting in `s`.
fn literal_id(
    s: &str,
    texts: &[String],
    ty: &str,
    fn_marker: &str,
    sig: &str,
    kind: &str,
) -> Result<String, String> {
    let body = s
        .find('{')
        .and_then(|i| Some(&s[i + 1..i + 1 + closed(&s[i + 1..], '{', '}')?]))
        .unwrap_or("");
    // Only in the one form that our plugins have, and only once: two would be under different cfgs.
    let once = body.matches(fn_marker).count() == 1;
    let id = body
        .split_once(sig)
        .filter(|_| once)
        .and_then(|(_, s)| s.split_once("\" }"));
    let id = id
        .and_then(|(at, _)| texts.get(at.parse::<usize>().ok()?))
        .filter(|id| !id.contains('\\'));
    let id = id.ok_or(format!(
        "the id of {ty} is not written as `{sig}..\" }}`, with no `\\` in it"
    ))?;
    if !id.starts_with("coral/") {
        return Err(format!(
            "the id {id} of {ty} does not begin with coral/, so the server would take it for a {kind} from outside"
        ));
    }
    Ok(id.clone())
}

/// The ids declared by `impl .. <trait_name><..> for <Type>` paired with `impl .. Named for <Type>`
/// in the same module of `code`, skipping wrapper types listed in `skip`.
fn declared_named(
    code: &str,
    texts: &[String],
    trait_name: &str,
    skip: &[&str],
    kind: &str,
) -> Result<Vec<String>, String> {
    let named: Vec<_> = impls(code, "Named").collect();
    let mut ids = Vec::new();
    for (at, of) in impls(code, trait_name) {
        let ty = type_of(of)?;
        if skip.contains(&ty) {
            continue;
        }
        // Every `Named` of a type whose last name is this one, by whatever path.
        let last = |s: &str| {
            s.split(['<', ' ', '{'])
                .next()
                .and_then(|path| path.rsplit("::").next())
                == Some(ty)
        };
        let mut own = named.iter().filter(|(_, s)| last(s));
        let (Some((place, s)), None) = (own.next(), own.next()) else {
            return Err(format!(
                "{ty} has no `impl` of Named beside it, or more than one of that name has"
            ));
        };
        if type_of(s)? != ty || around(code, *place) != around(code, at) {
            return Err(format!(
                "the `impl` of Named for {ty} may be of another type of that name"
            ));
        }
        ids.push(literal_id(s, texts, ty, "fn id_exec(", ID, kind)?);
    }
    Ok(ids)
}

/// The ids declared directly inside `impl .. <trait_name><..> for <Type> { fn name_exec() .. }`.
fn declared_by_name_exec(
    code: &str,
    texts: &[String],
    trait_name: &str,
    kind: &str,
) -> Result<Vec<String>, String> {
    let mut ids = Vec::new();
    for (_, of) in impls(code, trait_name) {
        let ty = type_of(of)?;
        ids.push(literal_id(of, texts, ty, "fn name_exec(", NAME, kind)?);
    }
    Ok(ids)
}

/// The ids of the decode rules that the source text `text` declares.
fn declared(text: &str) -> Result<Vec<String>, String> {
    let (code, texts) = code(text);
    let code = without_tests(code);
    declared_named(&code, &texts, "StepRule", &[], "rule")
}

/// The ids of the operators that the source text `text` declares: direct `OpSpec` impls (skipping
/// the generic wrappers `ShapedOp` and `PartOp`), plus concrete `Meaning` and `MxPart` impls.
fn declared_ops(text: &str) -> Result<Vec<String>, String> {
    let (code, texts) = code(text);
    let code = without_tests(code);
    let mut ids = declared_named(&code, &texts, "OpSpec", &["ShapedOp", "PartOp"], "operator")?;
    ids.extend(declared_by_name_exec(&code, &texts, "Meaning", "operator")?);
    ids.extend(declared_by_name_exec(&code, &texts, "MxPart", "operator")?);
    Ok(ids)
}

/// The ids of the rewrite laws that the source text `text` declares (`LawSpec`).
fn declared_laws(text: &str) -> Result<Vec<String>, String> {
    let (code, texts) = code(text);
    let code = without_tests(code);
    declared_named(&code, &texts, "LawSpec", &[], "law")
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

/// Reads and validates sorted unique plugin ids across `dirs` using `extract`.
fn read_kind(
    dirs: &[&Path],
    kind_plural: &str,
    none_label: &str,
    extract: fn(&str) -> Result<Vec<String>, String>,
) -> Result<Vec<String>, String> {
    let mut ids = Vec::new();
    for dir in dirs {
        for path in sources(dir)? {
            let of = |why: String| format!("{}: {why}", path.display());
            ids.extend(
                extract(&std::fs::read_to_string(&path).map_err(|e| of(e.to_string()))?)
                    .map_err(of)?,
            );
        }
    }
    ids.sort();
    match ids.windows(2).find(|two| two[0] == two[1]) {
        Some(two) => Err(format!("two {kind_plural} register the id {}", two[0])),
        None if ids.is_empty() => Err(format!("{}: {none_label}", dirs[0].display())),
        None => Ok(ids),
    }
}

/// **The ids of the decode rules under `decode`**, sorted. Refused: a rule whose id cannot be read,
/// an id that does not begin with `coral/`, two rules with the same id, and no rule at all, as when
/// the folder is the wrong one.
pub fn read_rules(decode: &Path) -> Result<Vec<String>, String> {
    read_kind(&[decode], "decode rules", "no decode rule", declared)
}

/// **The ids of this repository's operators under `dirs` (`ops/` and `decode/`)**, sorted.
/// Refused: an operator whose id cannot be read, an id that does not begin with `coral/`, two
/// operators with the same id, and no operator at all.
pub fn read_ops(dirs: &[&Path]) -> Result<Vec<String>, String> {
    read_kind(dirs, "operators", "no operator", declared_ops)
}

/// **The ids of this repository's rewrite laws under `rewrites`**, sorted. Refused: a law whose id
/// cannot be read, an id that does not begin with `coral/`, two laws with the same id, and no law
/// at all.
pub fn read_laws(rewrites: &Path) -> Result<Vec<String>, String> {
    read_kind(&[rewrites], "rewrite laws", "no rewrite law", declared_laws)
}
