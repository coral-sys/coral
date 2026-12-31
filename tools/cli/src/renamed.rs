//! **Functions that a diff only renames.** A function of a changed file that its merge-base side
//! does not have is the renamed one of a function that the head side has no more when their texts
//! are the same but for names, comments and the layout, and the names change alike in the whole
//! file: each old name stands nowhere in the head's file, each new one nowhere in the merge base's,
//! and no two become one. `tools/cap_delta.py` counts an open spec that has only a new name as the
//! one that was there.
//!
//! A number, a string, an operator or an attribute that differs is another text. So is a word of
//! the language (`FIXED`) in place of another.

use std::collections::{BTreeMap, BTreeSet};

use crate::functions::functions;

/// Words that nobody can give a new name to: with one of them in place of another the text says
/// something else.
const FIXED: &str = "as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true \
     type unsafe use where while proof spec exec open closed uninterp broadcast group axiom ghost tracked global opens_invariants no_unwind returns recommends requires ensures decreases \
     invariant invariant_except_break default_ensures assert assume admit assert_by assert_forall_by calc by via when forall exists choose implies is has matches old hide reveal \
     reveal_with_fuel nonlinear_arith bit_vector compute compute_only verifier trigger auto external_body external rlimit spinoff_prover opaque int nat bool char str u8 u16 u32 u64 u128 usize i8 i16 \
     i32 i64 i128 isize f32 f64";

/// Each function of `src` with a body: its name (`Type::name` for a method) and its span's first
/// and last line, the first taken up over the attribute and doc comment lines right above `fn`.
fn fn_spans(src: &str) -> Vec<(String, usize, usize)> {
    let lines: Vec<&str> = src.lines().collect();
    functions(src)
        .into_iter()
        .map(|g| {
            let mut first = g.start;
            while first > 1 {
                let above = lines.get(first - 2).map_or("", |l| l.trim_start());
                if above.starts_with("#[") || above.starts_with("///") || above.starts_with("//!") {
                    first -= 1;
                } else {
                    break;
                }
            }
            (g.qualified.unwrap_or(g.name), first, g.end)
        })
        .collect()
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// A piece of source text: a name, or anything else as it stands.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Name(String),
    Other(String),
}

/// The pieces of `src` without its comments, its white space and the commas that a formatter puts
/// behind the last item of a list.
fn pieces(src: &str) -> Vec<Piece> {
    let c: Vec<char> = src.chars().collect();
    let text = |from: usize, to: usize| c[from..to.min(c.len())].iter().collect::<String>();
    let mut out: Vec<Piece> = Vec::new();
    // Of each open bracket: where it stands in `out`, and how many commas it holds itself.
    let mut lists: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let next = c.get(i + 1).copied();
        let from = i;
        match c[i] {
            '/' if next == Some('/') => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            '/' if next == Some('*') => {
                let mut depth = 0;
                while i < c.len() {
                    match (c[i], c.get(i + 1)) {
                        ('/', Some('*')) => (depth, i) = (depth + 1, i + 2),
                        ('*', Some('/')) => (depth, i) = (depth - 1, i + 2),
                        _ => i += 1,
                    }
                    if depth == 0 {
                        break;
                    }
                }
            }
            '"' => {
                i += 1;
                while i < c.len() && c[i] != '"' {
                    i += if c[i] == '\\' { 2 } else { 1 };
                }
                i += 1;
                out.push(Piece::Other(text(from, i)));
            }
            // A char; the `'` of a lifetime stands alone, and its name follows.
            '\'' if next == Some('\\') || c.get(i + 2) == Some(&'\'') => {
                i += if next == Some('\\') { 3 } else { 2 };
                while i < c.len() && c[i] != '\'' {
                    i += 1;
                }
                i += 1;
                out.push(Piece::Other(text(from, i)));
            }
            x if is_word_char(x) => {
                while i < c.len() && is_word_char(c[i]) {
                    i += 1;
                }
                let word = text(from, i);
                let hashes = c[i..].iter().take_while(|&&x| x == '#').count();
                if matches!(word.as_str(), "r" | "br") && c.get(i + hashes) == Some(&'"') {
                    i += hashes + 1;
                    while i < c.len()
                        && !(c[i] == '"'
                            && c[i + 1..]
                                .iter()
                                .take(hashes)
                                .filter(|&&x| x == '#')
                                .count()
                                == hashes)
                    {
                        i += 1;
                    }
                    i += 1 + hashes;
                    out.push(Piece::Other(text(from, i)));
                } else if x.is_ascii_digit() {
                    out.push(Piece::Other(word));
                } else {
                    out.push(Piece::Name(word));
                }
            }
            x => {
                i += 1;
                match x {
                    '(' | '[' | '{' => lists.push((out.len(), 0)),
                    ',' => {
                        if let Some(l) = lists.last_mut() {
                            l.1 += 1;
                        }
                    }
                    ')' | ']' | '}' => {
                        let (at, commas) = lists.pop().unwrap_or((0, 0));
                        // `(a,)` is a tuple of one, and `(a)` is not: its comma stays, but for a
                        // call's.
                        let called = at > 0
                            && match &out[at - 1] {
                                Piece::Name(n) => !FIXED.split_whitespace().any(|w| w == n),
                                Piece::Other(o) => matches!(o.as_str(), ">" | ")" | "]" | "!"),
                            };
                        if out.last() == Some(&Piece::Other(",".to_string()))
                            && (x != ')' || commas > 1 || called)
                        {
                            out.pop();
                        }
                    }
                    _ => {}
                }
                if !x.is_whitespace() {
                    out.push(Piece::Other(x.to_string()));
                }
            }
        }
    }
    out
}

/// The names that differ between two texts, old to new; `None` when anything else differs, or one
/// name becomes two, or two one.
fn names_changed(old: &[Piece], new: &[Piece]) -> Option<BTreeMap<String, String>> {
    let (mut to, mut from) = (BTreeMap::new(), BTreeMap::new());
    if old.len() != new.len() {
        return None;
    }
    for both in old.iter().zip(new) {
        match both {
            (Piece::Name(a), Piece::Name(b)) => {
                if to.insert(a, b).is_some_and(|x| x != b)
                    || from.insert(b, a).is_some_and(|x| x != a)
                {
                    return None;
                }
            }
            (a, b) if a == b => {}
            _ => return None,
        }
    }
    Some(
        to.into_iter()
            .filter(|(a, b)| a != b)
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect(),
    )
}

/// Each function of a file that the diff only renames: its name at the head (`Type::name` for a
/// method) to its name at the merge base. `base`, `head`: the file's text on both sides.
pub fn renamed(base: &str, head: &str) -> BTreeMap<String, String> {
    let names = |src: &str| -> BTreeSet<String> {
        pieces(src)
            .into_iter()
            .filter_map(|p| {
                if let Piece::Name(n) = p {
                    Some(n)
                } else {
                    None
                }
            })
            .collect()
    };
    let bodies = |src: &str, other: &str| -> Vec<(String, Vec<Piece>)> {
        let there: BTreeSet<String> = fn_spans(other).into_iter().map(|(f, _, _)| f).collect();
        let lines: Vec<&str> = src.lines().collect();
        let spans = fn_spans(src)
            .into_iter()
            .filter(|(f, _, _)| !there.contains(f));
        spans
            .map(|(f, a, b)| (f, pieces(&lines.get(a - 1..b).unwrap_or(&[]).join("\n"))))
            .collect()
    };
    let mut gone = bodies(base, head);
    let (at_base, at_head) = (names(base), names(head));
    let fixed: BTreeSet<&str> = FIXED.split_whitespace().collect();
    let (mut to, mut from) = (
        BTreeMap::<String, String>::new(),
        BTreeMap::<String, String>::new(),
    );
    let mut out = BTreeMap::new();
    for (new, text) in bodies(head, base) {
        // The type of a method stands outside its text: its name changes with the rest.
        let with_type = |f: &str, t: &[Piece]| [pieces(f), t.to_vec()].concat();
        let found = gone.iter().position(|(old, was)| {
            names_changed(&with_type(old, was), &with_type(&new, &text)).is_some_and(|pairs| {
                pairs.iter().all(|(a, b)| {
                    !fixed.contains(a.as_str())
                        && !fixed.contains(b.as_str())
                        && !at_head.contains(a)
                        && !at_base.contains(b)
                        && to.get(a).is_none_or(|x| x == b)
                        && from.get(b).is_none_or(|x| x == a)
                })
            })
        });
        if let Some(k) = found {
            let (old, was) = gone.remove(k);
            for (a, b) in
                names_changed(&with_type(&old, &was), &with_type(&new, &text)).unwrap_or_default()
            {
                from.insert(b.clone(), a.clone());
                to.insert(a, b);
            }
            out.insert(new, old);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const OLD: &str = "/// A row's box.\n#[verifier::rlimit(20)]\nproof fn lemma_row_box(c: RowsAt, len: int)\n    requires c.row < 10,\n{\n    assert(c.row + 1 <= 10); // the row\n    lemma_mul(c.row, len);\n}\n\n\
                       impl RowsAt {\n    fn row_of(&self) -> u32 {\n        self.row\n    }\n}\n";

    fn renamings(text: &str) -> String {
        [
            ("lemma_row_box", "lemma_place_box"),
            ("RowsAt", "ScatterAt"),
            ("row_of", "place_of"),
            ("row", "place"),
        ]
        .iter()
        .fold(text.to_string(), |t, (a, b)| t.replace(a, b))
    }

    fn found(base: &str, head: &str) -> Vec<(String, String)> {
        renamed(base, head).into_iter().collect()
    }

    #[test]
    fn a_consistent_change_of_names_is_a_renaming() {
        let both = [
            ("ScatterAt::place_of", "RowsAt::row_of"),
            ("lemma_place_box", "lemma_row_box"),
        ]
        .map(|(a, b)| (a.to_string(), b.to_string()));
        assert_eq!(found(OLD, &renamings(OLD)), both);
        // Laid out anew, with the formatter's last comma, and with another comment.
        let laid = renamings(OLD)
            .replace(
                "lemma_mul(c.place, len)",
                "lemma_mul(\n        c.place,\n        len,\n    )",
            )
            .replace("// the place", "/* where\n it is */");
        assert_eq!(found(OLD, &laid), both);
    }

    #[test]
    fn a_text_that_changed_besides_is_none() {
        for (a, b) in [
            ("+ 1 <=", "+ 2 <="),
            ("<= 10)", "< 10)"),
            ("rlimit(20)", "rlimit(40)"),
            ("assert(", "assume("),
            ("c: ScatterAt, len: int", "c: ScatterAt, len: nat"),
            ("    lemma_mul(c.place, len);\n", ""),
            ("lemma_mul(c.place, len)", "lemma_mul(len, c.place)"),
            ("lemma_mul(c.place, len)", "lemma_mul((c.place,), len)"),
        ] {
            let head = renamings(OLD);
            let changed = head.replacen(a, b, 1);
            assert_ne!(head, changed, "{a}");
            assert!(
                !renamed(OLD, &changed).contains_key("lemma_place_box"),
                "{a} -> {b}"
            );
        }
    }

    #[test]
    fn a_renamed_spec_with_one_conjunct_changed_is_none() {
        let was =
            "pub open spec fn row_fits(row: int) -> bool {\n    &&& 0 <= row\n    &&& row < 9\n}\n";
        let now = was.replace("row", "place");
        assert_eq!(
            found(was, &now),
            [("place_fits".to_string(), "row_fits".to_string())]
        );
        for (a, b) in [
            ("< 9", "<= 9"),
            ("< 9", "< 8"),
            ("    &&& 0 <= place\n", ""),
            ("&&& place", "||| place"),
            ("open", "closed"),
        ] {
            assert!(found(was, &now.replacen(a, b, 1)).is_empty(), "{a} -> {b}");
        }
    }

    #[test]
    fn the_names_change_alike_in_the_whole_file() {
        let more = |t: &str, f: &str| format!("{t}\nfn other() {{\n    {f}();\n}}\n");
        assert!(!found(&more(OLD, "a"), &more(&renamings(OLD), "a")).is_empty());
        assert!(
            !renamed(&more(OLD, "row"), &more(&renamings(OLD), "row"))
                .contains_key("lemma_place_box"),
            "the old name stays elsewhere"
        );
        assert!(
            !renamed(&more(OLD, "place"), &more(&renamings(OLD), "place"))
                .contains_key("lemma_place_box"),
            "the new name was there"
        );
        let two = "fn f(a: S, b: S) {\n    a.x(b);\n}\n";
        assert!(
            found(two, "fn g(c: S, c: S) {\n    c.x(c);\n}\n").is_empty(),
            "two names become one"
        );
        assert!(
            found(
                "fn f(a: S) {\n    a.x(a);\n}\n",
                "fn g(c: S) {\n    c.x(d);\n}\n"
            )
            .is_empty(),
            "one name becomes two"
        );
    }

    #[test]
    fn a_function_that_stays_or_is_only_added_is_none() {
        let copy = OLD.replace("lemma_row_box", "lemma_two");
        assert!(
            found(OLD, &format!("{OLD}{copy}")).is_empty(),
            "the old one is still there"
        );
        assert!(
            found("", OLD).is_empty() && found(OLD, "").is_empty() && found(OLD, OLD).is_empty()
        );
    }

    #[test]
    fn strings_chars_and_lifetimes_are_read_whole() {
        let f = |n: &str, s: &str| {
            format!("fn {n}<'a>(x: &'a str) {{\n    g(\"{s} // no\", '{{', r#\"a \"{s}\" b\"#, '\\'');\n}}\n")
        };
        assert_eq!(found(&f("one", "s"), &f("two", "s")).len(), 1);
        assert!(found(&f("one", "s"), &f("two", "t")).is_empty());
    }
}
