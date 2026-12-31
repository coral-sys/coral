//! **Commas that mean nothing**: a formatter sets one behind the last entry of a list that it
//! breaks over lines, and takes it away where the list fits one line again. [`idle_commas`] finds
//! them in a text whose comments and literals are blank ([`super::scrub`]), so a string or a
//! character holds none.
//!
//! A comma counts as idle only directly before the end of its own list: `)`, `]`, `}`, the `>` of a
//! list of types, or the `|` that ends a closure's or a quantifier's parameters. Two stay all the
//! same: the one of `(x,)`, which makes a tuple, and every comma inside a macro's brackets, since a
//! macro reads tokens. [`COMMA_BLIND`] names the one macro that takes a last comma and does nothing
//! with it. Where this reader is in doubt the comma stays; then a new layout moves the digest, and
//! nothing goes unseen.

use std::collections::BTreeSet;

use super::is_ident;

/// Macros of which a last comma changes nothing: `vstd::seq!` hands its tokens to
/// `[$($elem:expr),* $(,)?]`.
const COMMA_BLIND: [&str; 1] = ["seq"];

/// Words that end no operand, so that a bracket behind one is no call and a `|` behind one begins
/// parameters.
const NO_OPERAND: [&str; 42] = [
    "as",
    "assert",
    "async",
    "box",
    "break",
    "by",
    "choose",
    "closed",
    "const",
    "decreases",
    "dyn",
    "else",
    "ensures",
    "exists",
    "for",
    "forall",
    "ghost",
    "has",
    "if",
    "implies",
    "in",
    "invariant",
    "is",
    "let",
    "match",
    "matches",
    "move",
    "mut",
    "open",
    "proof",
    "pub",
    "recommends",
    "ref",
    "requires",
    "return",
    "returns",
    "static",
    "tracked",
    "unsafe",
    "when",
    "where",
    "while",
];

/// An open bracket, list of types (`<`) or list of parameters (`|`).
struct Open {
    by: u8,
    /// How many commas stand in it, not counting those of a bracket inside.
    commas: usize,
    /// The place of the last one.
    last: Option<usize>,
    /// It is behind a name or a value: the brackets of a call or of a declaration, never a tuple.
    called: bool,
    /// It is in a macro's brackets.
    in_macro: bool,
}

/// What stands before a token.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Token<'t> {
    Nothing,
    Word(&'t str),
    /// The `>` that ends a list of types.
    TypesEnd,
    /// The `|` that ends a list of parameters.
    ParametersEnd,
    Sign(u8),
}

impl Token<'_> {
    /// Whether an operand can end here: a name, a number, a literal or a closed bracket.
    fn ends_operand(self) -> bool {
        match self {
            Token::Word(w) => !NO_OPERAND.contains(&w),
            Token::Sign(c) => matches!(c, b')' | b']' | b'}' | b'?' | b'"' | b'\''),
            Token::TypesEnd => true,
            Token::Nothing | Token::ParametersEnd => false,
        }
    }
}

/// Whether a `<` behind `before` (and `earlier` before that) opens a list of types.
fn opens_types(before: Token<'_>, earlier: Token<'_>) -> bool {
    match before {
        Token::Sign(b':') | Token::Word("impl") => true,
        Token::Word(w) => {
            w.starts_with(|c: char| c.is_ascii_uppercase())
                || matches!(earlier, Token::Word("fn" | "struct" | "enum" | "type"))
        }
        _ => false,
    }
}

/// The last comma of a list that ends now, right behind that comma, when it is idle.
fn idle(list: &Open, before: Token<'_>) -> Option<usize> {
    let tuple_of_one = list.by == b'(' && !list.called && list.commas == 1;
    (before == Token::Sign(b',') && !list.in_macro && !tuple_of_one)
        .then_some(list.last)
        .flatten()
}

/// The places of the commas of `text` that mean nothing.
pub(super) fn idle_commas(text: &str) -> BTreeSet<usize> {
    let b = text.as_bytes();
    let mut found = BTreeSet::new();
    let mut open: Vec<Open> = Vec::new();
    let (mut earlier, mut before) = (Token::Nothing, Token::Nothing);
    let mut i = 0;
    while i < b.len() {
        let at = i;
        let c = b[at];
        i += 1;
        if c.is_ascii_whitespace() {
            continue;
        }
        let mut token = Token::Sign(c);
        let in_macro = open.last().is_some_and(|o| o.in_macro);
        let list = |called, in_macro| Open {
            by: c,
            commas: 0,
            last: None,
            called,
            in_macro,
        };
        match c {
            _ if is_ident(c) => {
                while i < b.len() && is_ident(b[i]) {
                    i += 1;
                }
                // A lifetime is no operand: `&'a (x,)` is a tuple.
                let lifetime = at > 0 && b[at - 1] == b'\'';
                token = if lifetime {
                    Token::Nothing
                } else {
                    Token::Word(&text[at..i])
                };
            }
            b'(' | b'[' | b'{' => {
                let of_macro = before == Token::Sign(b'!')
                    && matches!(earlier, Token::Word(w) if !NO_OPERAND.contains(&w) && !COMMA_BLIND.contains(&w));
                open.push(list(before.ends_operand(), in_macro || of_macro));
            }
            b')' | b']' | b'}' => {
                while open.last().is_some_and(|o| matches!(o.by, b'<' | b'|')) {
                    open.pop();
                }
                if let Some(o) = open.pop() {
                    found.extend(idle(&o, before));
                }
            }
            b'<' if opens_types(before, earlier) => open.push(list(true, in_macro)),
            b'>' if open.last().is_some_and(|o| o.by == b'<')
                && !matches!(before, Token::Sign(b'-' | b'=')) =>
            {
                found.extend(open.pop().and_then(|o| idle(&o, before)));
                token = Token::TypesEnd;
            }
            b'|' if open.last().is_some_and(|o| o.by == b'|') => {
                found.extend(open.pop().and_then(|o| idle(&o, before)));
                token = Token::ParametersEnd;
            }
            b'|' if b.get(i) == Some(&b'|') => i += 1, // `||`: an operator, or no parameters
            b'|' if !before.ends_operand() => open.push(list(true, in_macro)),
            // A `=` stands in no list of parameters: the `|` before it was a pattern's.
            b'=' if open.last().is_some_and(|o| o.by == b'|') => {
                open.pop();
            }
            b',' => {
                if let Some(o) = open.last_mut() {
                    o.commas += 1;
                    o.last = Some(at);
                }
            }
            _ => {}
        }
        (earlier, before) = (before, token);
    }
    found
}
