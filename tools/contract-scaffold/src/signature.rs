//! **The arguments that a C++ kernel's symbol states** ([`arguments`]). A compiler writes a
//! function's argument types into its symbol, so the object itself says that a kernel takes a
//! `bfloat16 *`. A kernel declared `extern "C"` has a plain name and states none.
//!
//! This reads the part of the Itanium C++ ABI's mangling that the committed kernels use, and gives
//! none for a symbol with a form that it does not know, such as a function given as a template
//! argument. The tests hold it against what `c++filt` says of each.

/// What a kernel takes at one argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Argument {
    /// A pointer to the type of this name, without its `const`.
    To(String),
    /// Anything else.
    Value,
}

/// The types with a letter of their own.
const LETTERS: [(char, &str); 15] = [
    ('v', "void"),
    ('b', "bool"),
    ('a', "signed char"),
    ('h', "unsigned char"),
    ('c', "char"),
    ('s', "short"),
    ('t', "unsigned short"),
    ('i', "int"),
    ('j', "unsigned int"),
    ('l', "long"),
    ('m', "unsigned long"),
    ('x', "long long"),
    ('y', "unsigned long long"),
    ('f', "float"),
    ('d', "double"),
];

/// A symbol as far as it is read.
struct Reader<'a> {
    left: &'a str,
    /// The names and types met so far, which a later `S1_` stands for.
    met: Vec<String>,
    /// The function's template arguments, which `T0_` stands for.
    template: Vec<String>,
    /// Whether the function has template arguments: its return type then stands before its
    /// arguments.
    templated: bool,
}

impl Reader<'_> {
    fn eat(&mut self, word: &str) -> bool {
        let rest = self.left.strip_prefix(word);
        self.left = rest.unwrap_or(self.left);
        rest.is_some()
    }

    fn meet(&mut self, name: String) -> String {
        self.met.push(name.clone());
        name
    }

    /// The place that `_`, `0_`, `1_` .. stand for: the first, the second, ..
    fn place(&mut self, base: u32) -> Option<usize> {
        let (number, rest) = self.left.split_once('_')?;
        self.left = rest;
        if number.is_empty() {
            Some(0)
        } else {
            usize::from_str_radix(number, base).ok()?.checked_add(1)
        }
    }

    /// A name behind its length.
    fn word(&mut self) -> Option<String> {
        let digits = self.left.find(|c: char| !c.is_ascii_digit())?;
        let (length, rest) = self.left.split_at(digits);
        let length = length.parse().ok()?;
        let word = rest.get(..length)?;
        self.left = &rest[length..];
        Some(word.to_string())
    }

    /// The template arguments behind an `I`, or those of a pack behind a `J`.
    fn list(&mut self) -> Option<Vec<String>> {
        let mut out = vec![];
        while !self.eat("E") {
            if self.eat("L") {
                let of = self.a_type()?;
                let (value, rest) = self.left.split_once('E')?;
                self.left = rest;
                out.push(format!("({of}){value}"));
            } else if self.eat("J") {
                out.extend(self.list()?);
            } else {
                out.push(self.a_type()?);
            }
        }
        Some(out)
    }

    /// The name behind an `N`: the `function`'s own, or a type's.
    fn nested(&mut self, function: bool) -> Option<String> {
        let mut name = String::new();
        while !self.eat("E") {
            if self.eat("S") {
                let at = self.place(36)?;
                name = self.met.get(at)?.clone();
            } else if name.is_empty() && self.eat("T") {
                let at = self.place(10)?;
                let of = self.template.get(at)?.clone();
                name = self.meet(of);
            } else if self.eat("I") {
                let all = self.list()?;
                if function && self.left.starts_with('E') {
                    (self.template, self.templated) = (all, true);
                } else {
                    name = self.meet(format!("{name}<{}>", all.join(", ")));
                }
            } else {
                let word = self.word()?;
                name = if name.is_empty() {
                    word
                } else {
                    format!("{name}::{word}")
                };
                // A function without template arguments is no name that a later one stands for.
                if !(function && self.left.starts_with('E')) {
                    name = self.meet(name);
                }
            }
        }
        Some(name)
    }

    fn a_type(&mut self) -> Option<String> {
        if let Some((letter, name)) = LETTERS
            .iter()
            .find(|(letter, _)| self.left.starts_with(*letter))
        {
            self.left = &self.left[letter.len_utf8()..];
            return Some(name.to_string());
        }
        // The mangling has a small letter for each type of the language. One without a word here is
        // named by its letter, so that a pointer to it is seen; `r` and `u` stand before a type and
        // are not read.
        if let Some(letter) = self
            .left
            .chars()
            .next()
            .filter(|c| c.is_ascii_lowercase() && !"ru".contains(*c))
        {
            self.left = &self.left[1..];
            return Some(format!("type letter {letter}"));
        }
        for (mark, behind) in [("P", "*"), ("R", "&"), ("K", " const"), ("V", " volatile")] {
            if self.eat(mark) {
                let of = self.a_type()?;
                return Some(self.meet(of + behind));
            }
        }
        if self.eat("N") {
            return self.nested(false);
        }
        if self.eat("T") {
            let at = self.place(10)?;
            let of = self.template.get(at)?.clone();
            return Some(self.meet(of));
        }
        let name = if self.eat("S") {
            let at = self.place(36)?;
            self.met.get(at)?.clone()
        } else {
            let word = self.word()?;
            self.meet(word)
        };
        if self.eat("I") {
            let all = self.list()?;
            return Some(self.meet(format!("{name}<{}>", all.join(", "))));
        }
        Some(name)
    }
}

/// What the kernel of `symbol` takes, in order; none for a plain name and for a form that this does
/// not read.
pub fn arguments(symbol: &str) -> Option<Vec<Argument>> {
    let left = symbol.strip_prefix("_Z").filter(|s| s.is_ascii())?;
    let mut r = Reader {
        left,
        met: vec![],
        template: vec![],
        templated: false,
    };
    if r.eat("N") {
        r.nested(true)?;
    } else {
        let name = r.word()?;
        if r.eat("I") {
            r.meet(name);
            (r.template, r.templated) = (r.list()?, true);
        }
    }
    if r.templated {
        r.a_type()?;
    }
    let mut out = vec![];
    while !r.left.is_empty() {
        out.push(r.a_type()?);
    }
    if out == ["void"] {
        out.clear();
    }
    let argument = |of: String| match of.strip_suffix('*') {
        Some(to) => Argument::To(
            to.trim_end_matches(" const")
                .trim_end_matches(" volatile")
                .to_string(),
        ),
        None => Argument::Value,
    };
    Some(out.into_iter().map(argument).collect())
}

#[cfg(test)]
#[path = "signature_tests.rs"]
mod tests;
