//! Every value of a printed answer by its place in it ([`places`]).

/// A value and where it stands, as
/// `contract.events[0].launches[0].args[3].Ptr.offset.linear.constant`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct PrintedPlace {
    /// Its path from the outside in.
    pub path: String,
    /// Its text.
    pub value: String,
}

/// The values of `text`, which is what `{:?}` prints of a value.
pub fn places(text: &str) -> Vec<PrintedPlace> {
    let mut read = Read {
        left: text,
        out: vec![],
    };
    read.value(String::new());
    // What is left over was not understood, and stands as a value of its own, so that no two texts
    // are equal by it.
    if !read.left.is_empty() {
        read.leaf("not read".into(), read.left);
    }
    read.out
}

struct Read<'a> {
    left: &'a str,
    out: Vec<PrintedPlace>,
}

impl<'a> Read<'a> {
    fn leaf(&mut self, path: String, value: &str) {
        self.out.push(PrintedPlace {
            path,
            value: value.to_owned(),
        });
    }

    /// Takes `sign` and the spaces before it.
    fn takes(&mut self, sign: char) -> bool {
        let left = self.left.trim_start();
        let rest = left.strip_prefix(sign);
        self.left = rest.unwrap_or(self.left);
        rest.is_some()
    }

    /// Takes a name or a number.
    fn word(&mut self) -> &'a str {
        let left = self.left.trim_start();
        let end = left
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
            .unwrap_or(left.len());
        let (word, rest) = left.split_at(end);
        self.left = rest;
        word
    }

    fn value(&mut self, path: String) {
        let left = self.left.trim_start();
        if let Some(inner) = left.strip_prefix('"') {
            let mut escaped = false;
            let end = inner.find(|c| {
                let ends = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                ends
            });
            let (text, rest) = left.split_at(end.map_or(left.len(), |n| n + 2));
            self.left = rest;
            return self.leaf(path, text);
        }
        let kind = self.word();
        // The name of a case says what the value is; that of a record is always the same.
        let same = kind.is_empty()
            || kind.ends_with("Wire")
            || kind.starts_with("Declared")
            || kind == "Some";
        let within = if same {
            path.clone()
        } else {
            format!("{path}.{kind}")
        };
        for (open, close) in [('{', '}'), ('(', ')'), ('[', ']')] {
            if !self.takes(open) {
                continue;
            }
            let mut nth = 0;
            while !self.takes(close) {
                let before = self.left.len();
                let at = if open == '{' {
                    let name = self.word();
                    self.takes(':');
                    if within.is_empty() {
                        name.to_owned()
                    } else {
                        format!("{within}.{name}")
                    }
                } else {
                    format!("{within}[{nth}]")
                };
                self.value(at);
                self.takes(',');
                nth += 1;
                if self.left.len() == before {
                    return;
                }
            }
            if nth == 0 {
                self.leaf(path, "empty");
            }
            return;
        }
        self.leaf(path, kind);
    }
}
