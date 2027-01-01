//! The generic form of a StableHLO text, `%v = "name"(operands) <{attributes}> ({ region }) :
//! (types) -> type`, before anybody asks what a name means.
use coral_backend_compiled_driver::arrays::{ArrayType, Element};

use crate::tokens::{tokens, TextToken};

/// The value of an attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum Attribute<'a> {
    /// A word: a number or a truth value.
    Word(&'a str),
    /// `array<i64: ..>`.
    List(Vec<u64>),
    /// `dense<[[..], ..]>`: its numbers row after row, and its lengths.
    Table(Vec<u64>, Vec<u64>),
    /// `dense<x> : type`, one number at every place.
    Dense(&'a str, ArrayType),
    /// `#stablehlo.name<field = .., ..>`; a number is a list of one.
    Record(&'a str, Vec<RecordField<'a>>),
    /// `#stablehlo<kind name>`.
    Choice(&'a str, &'a str),
    /// Several of them, `[#stablehlo<kind name>, ..]`.
    Choices(Vec<(&'a str, &'a str)>),
    /// `@name`.
    Symbol(&'a str),
}

/// One field of a record; a number is a list of one.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordField<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its numbers.
    pub numbers: Vec<u64>,
}

/// One operation as it is written.
#[derive(Clone, Debug, PartialEq)]
pub struct OpLine<'a> {
    /// The name of what it makes, and how many.
    pub makes: Option<(&'a str, usize)>,
    /// Its own name.
    pub name: &'a str,
    /// What it reads.
    pub operands: Vec<&'a str>,
    /// Its attributes.
    pub attributes: Vec<(&'a str, Attribute<'a>)>,
    /// Its region.
    pub region: Option<RegionText<'a>>,
    /// The operands' types.
    pub from: Vec<ArrayType>,
    /// The results' types.
    pub to: Vec<ArrayType>,
    /// Where it stands.
    pub line: usize,
}

/// A list of operations with its own arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionText<'a> {
    /// The arguments.
    pub arguments: Vec<(&'a str, ArrayType)>,
    /// The operations.
    pub lines: Vec<OpLine<'a>>,
}

/// The main function.
#[derive(Clone, Debug, PartialEq)]
pub struct MainText<'a> {
    /// Its arguments, each with the output that is written into its memory.
    pub arguments: Vec<(&'a str, ArrayType, Option<usize>)>,
    /// What it says that it gives.
    pub gives: Vec<ArrayType>,
    /// Its operations.
    pub lines: Vec<OpLine<'a>>,
}

/// A function that the program calls: a pinned kernel's, whose body only the chips can run, or one
/// of plain operations.
#[derive(Clone, Debug, PartialEq)]
pub struct Private<'a> {
    /// Its name.
    pub name: &'a str,
    /// What it takes.
    pub from: Vec<ArrayType>,
    /// What it gives.
    pub to: Vec<ArrayType>,
    /// Its operations, where they stand in the form of the program's own. `None` for a kernel's.
    pub body: Option<MainText<'a>>,
}

/// A module.
#[derive(Clone, Debug, PartialEq)]
pub struct ModuleText<'a> {
    /// The number of replicas.
    pub replicas: usize,
    /// The program.
    pub main: MainText<'a>,
    /// The functions that it calls.
    pub kernels: Vec<Private<'a>>,
}

/// The type that `text` names, `8x16xf32` for example.
fn array_type(text: &str) -> Option<ArrayType> {
    let (dims, element) = match text.rsplit_once('x') {
        Some(("", _)) => return None,
        Some(both) => both,
        None => ("", text),
    };
    let element = match element {
        "i1" => Element::Bool,
        "i8" => Element::I8,
        "i32" => Element::I32,
        "i64" => Element::I64,
        "ui8" => Element::U8,
        "ui16" => Element::U16,
        "ui32" => Element::U32,
        "f8E4M3FN" => Element::F8E4M3Fn,
        "bf16" => Element::Bf16,
        "f16" => Element::F16,
        "f32" => Element::F32,
        _ => return None,
    };
    let each = dims.split('x').filter(|_| !dims.is_empty());
    let dims: Option<Vec<u64>> = each.map(|d| d.parse().ok()).collect();
    let of = ArrayType {
        element,
        dims: dims?,
    };
    of.bytes()?;
    Some(of)
}

struct Reader<'a> {
    tokens: Vec<(TextToken<'a>, usize)>,
    at: usize,
}

type Read<T> = Result<T, String>;

impl<'a> Reader<'a> {
    fn line(&self) -> usize {
        let last = self.tokens.len().saturating_sub(1);
        self.tokens.get(self.at.min(last)).map_or(1, |t| t.1)
    }

    fn no<T>(&self, expected: &str) -> Read<T> {
        let found = self.tokens.get(self.at).map(|t| t.0);
        let line = self.line();
        match found {
            Some(t) => Err(format!("line {line}: expected {expected}, found {t:?}")),
            None => Err(format!(
                "line {line}: expected {expected}, and the text ends"
            )),
        }
    }

    fn peek(&self) -> Option<TextToken<'a>> {
        self.tokens.get(self.at).map(|t| t.0)
    }

    /// Takes the next word if it is `token`.
    fn takes(&mut self, token: TextToken<'_>) -> bool {
        let is = self.peek() == Some(token);
        self.at += usize::from(is);
        is
    }

    fn mark(&mut self, c: char) -> Read<()> {
        if self.takes(TextToken::Mark(c)) {
            Ok(())
        } else {
            self.no(&format!("`{c}`"))
        }
    }

    fn marks(&mut self, all: &str) -> Read<()> {
        all.chars().try_for_each(|c| self.mark(c))
    }

    fn word(&mut self) -> Read<&'a str> {
        match self.peek() {
            Some(TextToken::Word(w)) => {
                self.at += 1;
                Ok(w)
            }
            _ => self.no("a word"),
        }
    }

    fn keyword(&mut self, word: &str) -> Read<()> {
        if self.takes(TextToken::Word(word)) {
            Ok(())
        } else {
            self.no(&format!("`{word}`"))
        }
    }

    fn number(&mut self) -> Read<u64> {
        match self.peek() {
            Some(TextToken::Word(w)) if w.parse::<u64>().is_ok() => {
                self.at += 1;
                w.parse().or_else(|_| self.no("a number"))
            }
            _ => self.no("a number"),
        }
    }

    fn value(&mut self) -> Read<&'a str> {
        match self.peek() {
            Some(TextToken::Value(v)) => {
                self.at += 1;
                Ok(v)
            }
            _ => self.no("a value"),
        }
    }

    fn symbol(&mut self) -> Read<&'a str> {
        match self.peek() {
            Some(TextToken::Symbol(v)) => {
                self.at += 1;
                Ok(v)
            }
            _ => self.no("a function's name"),
        }
    }

    /// Items with commas between them, up to `end`, which is taken.
    fn list<T>(&mut self, end: char, mut item: impl FnMut(&mut Self) -> Read<T>) -> Read<Vec<T>> {
        let mut out = vec![];
        if self.takes(TextToken::Mark(end)) {
            return Ok(out);
        }
        loop {
            out.push(item(self)?);
            if self.takes(TextToken::Mark(end)) {
                return Ok(out);
            }
            self.mark(',')?;
        }
    }

    fn ty(&mut self) -> Read<ArrayType> {
        self.keyword("tensor")?;
        self.mark('<')?;
        let Some(of) = self.peek().and_then(|t| match t {
            TextToken::Word(w) => array_type(w),
            _ => None,
        }) else {
            return self.no("a shape with an element type that is known");
        };
        self.at += 1;
        self.mark('>')?;
        Ok(of)
    }

    /// One type, or several in brackets.
    fn types(&mut self) -> Read<Vec<ArrayType>> {
        if self.takes(TextToken::Mark('(')) {
            self.list(')', Self::ty)
        } else {
            Ok(vec![self.ty()?])
        }
    }

    /// `= x : i32`.
    fn typed_number(&mut self) -> Read<u64> {
        self.mark('=')?;
        let n = self.number()?;
        self.marks(":")?;
        self.keyword("i32")?;
        Ok(n)
    }

    /// The numbers of a table, row after row. Its opening bracket is taken.
    fn table(&mut self) -> Read<Vec<u64>> {
        let rows = self.list(']', |r| {
            if r.takes(TextToken::Mark('[')) {
                r.table()
            } else {
                Ok(vec![r.number()?])
            }
        })?;
        Ok(rows.concat())
    }

    /// `#stablehlo<kind name>`.
    fn choice(&mut self) -> Read<(&'a str, &'a str)> {
        if !self.takes(TextToken::Hash("stablehlo")) {
            return self.no("`#stablehlo`");
        }
        self.mark('<')?;
        let both = (self.word()?, self.word()?);
        self.mark('>')?;
        Ok(both)
    }

    fn attribute(&mut self) -> Read<Attribute<'a>> {
        match self.peek() {
            Some(TextToken::Symbol(s)) => {
                self.at += 1;
                Ok(Attribute::Symbol(s))
            }
            Some(TextToken::Hash("stablehlo")) => {
                let (kind, name) = self.choice()?;
                Ok(Attribute::Choice(kind, name))
            }
            Some(TextToken::Mark('[')) => {
                self.at += 1;
                Ok(Attribute::Choices(self.list(']', Self::choice)?))
            }
            Some(TextToken::Hash(name)) => {
                self.at += 1;
                self.mark('<')?;
                let fields = self.list('>', |r| {
                    let field = r.word()?;
                    r.mark('=')?;
                    let numbers = if r.takes(TextToken::Mark('[')) {
                        r.table()?
                    } else {
                        vec![r.number()?]
                    };
                    Ok(RecordField {
                        name: field,
                        numbers,
                    })
                })?;
                Ok(Attribute::Record(name, fields))
            }
            Some(TextToken::Word("array")) => {
                self.at += 1;
                self.mark('<')?;
                self.keyword("i64")?;
                if self.takes(TextToken::Mark('>')) {
                    return Ok(Attribute::List(vec![]));
                }
                self.mark(':')?;
                Ok(Attribute::List(self.list('>', Self::number)?))
            }
            Some(TextToken::Word("dense")) => {
                self.at += 1;
                self.mark('<')?;
                if self.takes(TextToken::Mark('[')) {
                    let numbers = self.table()?;
                    self.marks(">:")?;
                    let dims = self.ty()?.dims;
                    if crate::program::count(&dims) != Some(numbers.len()) {
                        return self.no("a table of as many numbers as its type has");
                    }
                    return Ok(Attribute::Table(numbers, dims));
                }
                let number = self.word()?;
                self.marks(">:")?;
                Ok(Attribute::Dense(number, self.ty()?))
            }
            Some(TextToken::Word(_)) => {
                let word = self.word()?;
                if self.takes(TextToken::Mark(':')) {
                    self.word()?;
                }
                Ok(Attribute::Word(word))
            }
            _ => self.no("the value of an attribute"),
        }
    }

    fn operation(&mut self) -> Read<OpLine<'a>> {
        let line = self.line();
        let mut makes = None;
        if let Some(TextToken::Value(name)) = self.peek() {
            self.at += 1;
            let mut n = 1;
            if self.takes(TextToken::Mark(':')) {
                n = self.number()? as usize;
            }
            self.mark('=')?;
            makes = Some((name, n));
        }
        let Some(TextToken::Text(name)) = self.peek() else {
            return self.no("an operation's name in quotes");
        };
        self.at += 1;
        self.mark('(')?;
        let operands = self.list(')', Self::value)?;
        let mut attributes = vec![];
        if self.takes(TextToken::Mark('<')) {
            self.mark('{')?;
            attributes = self.list('}', |r| {
                let key = r.word()?;
                r.mark('=')?;
                Ok((key, r.attribute()?))
            })?;
            self.mark('>')?;
        }
        let mut region = None;
        if self.takes(TextToken::Mark('(')) {
            self.mark('{')?;
            region = Some(self.block()?);
            self.marks("})")?;
        }
        self.marks(":(")?;
        let from = self.list(')', Self::ty)?;
        if !self.takes(TextToken::Arrow) {
            return self.no("`->`");
        }
        let to = self.types()?;
        if from.len() != operands.len() || makes.map_or(0, |m| m.1) != to.len() {
            return Err(format!(
                "line {line}: `{name}` has another number of types than of operands or results"
            ));
        }
        Ok(OpLine {
            makes,
            name,
            operands,
            attributes,
            region,
            from,
            to,
            line,
        })
    }

    /// Operations up to a closing bracket, which stays.
    fn operations(&mut self) -> Read<Vec<OpLine<'a>>> {
        let mut lines = vec![];
        while self.peek() != Some(TextToken::Mark('}')) {
            lines.push(self.operation()?);
        }
        Ok(lines)
    }

    fn block(&mut self) -> Read<RegionText<'a>> {
        if !matches!(self.peek(), Some(TextToken::Block(_))) {
            return self.no("a block's name");
        }
        self.at += 1;
        self.mark('(')?;
        let arguments = self.list(')', |r| {
            let name = r.value()?;
            r.mark(':')?;
            Ok((name, r.ty()?))
        })?;
        self.mark(':')?;
        Ok(RegionText {
            arguments,
            lines: self.operations()?,
        })
    }

    fn main(&mut self) -> Read<MainText<'a>> {
        self.mark('(')?;
        let arguments = self.list(')', |r| {
            let name = r.value()?;
            r.mark(':')?;
            let of = r.ty()?;
            let mut into = None;
            if r.takes(TextToken::Mark('{')) {
                r.keyword("tf.aliasing_output")?;
                into = Some(r.typed_number()? as usize);
                r.mark('}')?;
            }
            Ok((name, of, into))
        })?;
        if !self.takes(TextToken::Arrow) {
            return self.no("`->`");
        }
        let gives = self.types()?;
        self.mark('{')?;
        let lines = self.operations()?;
        self.mark('}')?;
        Ok(MainText {
            arguments,
            gives,
            lines,
        })
    }

    /// Goes behind the bracket that closes the one just taken.
    fn skip(&mut self) -> Read<()> {
        let mut open = 1usize;
        while open > 0 {
            match self.peek() {
                Some(TextToken::Mark('{')) => open += 1,
                Some(TextToken::Mark('}')) => open -= 1,
                Some(_) => {}
                None => return self.no("`}`"),
            }
            self.at += 1;
        }
        Ok(())
    }

    fn private(&mut self) -> Read<Private<'a>> {
        let name = self.symbol()?;
        self.mark('(')?;
        let arguments = self.list(')', |r| {
            let name = r.value()?;
            r.mark(':')?;
            Ok((name, r.ty()?, None))
        })?;
        if !self.takes(TextToken::Arrow) {
            return self.no("`->`");
        }
        let to = self.types()?;
        self.mark('{')?;
        let begins = self.at;
        let lines = self.operations();
        let end = self.mark('}');
        self.at = begins;
        self.skip()?;
        Ok(Private {
            name,
            from: arguments.iter().map(|a| a.1.clone()).collect(),
            to: to.clone(),
            body: lines
                .and_then(|lines| end.map(|()| lines))
                .ok()
                .map(|lines| MainText {
                    arguments,
                    gives: to,
                    lines,
                }),
        })
    }

    fn module(&mut self) -> Read<ModuleText<'a>> {
        self.keyword("module")?;
        self.symbol()?;
        self.keyword("attributes")?;
        self.mark('{')?;
        let sizes = self.list('}', |r| Ok((r.word()?, r.typed_number()?)))?;
        let (mut partitions, mut replicas) = (None, None);
        for (name, n) in sizes {
            match name {
                "mhlo.num_partitions" => partitions = Some(n),
                "mhlo.num_replicas" => replicas = Some(n),
                other => return Err(format!("the module has the attribute `{other}`")),
            }
        }
        if partitions != Some(1) {
            return Err(format!(
                "the program has {partitions:?} partitions, and it is one of replicas"
            ));
        }
        self.mark('{')?;
        let (mut main, mut kernels) = (None, vec![]);
        while !self.takes(TextToken::Mark('}')) {
            self.keyword("func.func")?;
            if self.takes(TextToken::Word("public")) {
                if self.symbol()? != "main" || main.is_some() {
                    return Err("the module has a public function beside its one `main`".into());
                }
                main = Some(self.main()?);
            } else {
                self.keyword("private")?;
                kernels.push(self.private()?);
            }
        }
        if self.at != self.tokens.len() {
            return self.no("the end of the text");
        }
        match (main, replicas) {
            (Some(main), Some(n)) if n > 0 => Ok(ModuleText {
                replicas: n as usize,
                main,
                kernels,
            }),
            (None, _) => Err("the module has no function `main`".into()),
            _ => Err("the module does not say how many replicas run it".into()),
        }
    }
}

/// The module that `text` writes down.
pub fn read(text: &str) -> Read<ModuleText<'_>> {
    let tokens = tokens(text)?;
    Reader { tokens, at: 0 }.module()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_is_a_shape_and_an_element() {
        let of = array_type("8x16xbf16").expect("a type");
        assert_eq!((of.element, of.dims), (Element::Bf16, vec![8, 16]));
        assert_eq!(array_type("i1").map(|t| t.dims), Some(vec![]));
        assert_eq!(array_type("0xf32").map(|t| t.dims), Some(vec![0]));
        for wrong in [
            "8x16",
            "?xf32",
            "8xf64",
            "xf32",
            "9999999999x9999999999xf32",
        ] {
            assert_eq!(array_type(wrong), None, "{wrong}");
        }
    }
}
