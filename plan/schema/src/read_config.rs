//! A checkpoint's `config.json`, read into a [`ConfigReader`]. Plain Rust, no proof: the model
//! reads the values through the reader, which refuses a key no part of the model read, so a setting
//! this file holds is never ignored. The parser is strict JSON (RFC 8259): one object at the top,
//! no duplicate key, no trailing comma, no comment. An integer is [`ConfigValue::Int`] when it fits
//! `i64`; a number with a fraction or an exponent is [`ConfigValue::Real`].
use crate::config::{ConfigReader, ConfigValue};
use std::collections::BTreeMap;

/// Why a `config.json` could not be read: what was wrong, and at which byte.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError {
    /// The byte offset in the file.
    pub at: usize,
    /// What was wrong.
    pub what: &'static str,
}

/// Reads `json`, a whole `config.json`, into a reader of its keys.
pub fn read_config(json: &[u8]) -> Result<ConfigReader, ConfigError> {
    let mut p = Parser { b: json, i: 0 };
    p.ws();
    if p.peek() != Some(b'{') {
        return p.fail("the file is not one JSON object");
    }
    let ConfigValue::Map(top) = p.value(0)? else {
        return p.fail("the file is not one JSON object");
    };
    p.ws();
    if p.i != json.len() {
        return p.fail("text after the object");
    }
    Ok(ConfigReader::new(top))
}

/// Nesting deeper than this is refused: no configuration needs it, and it bounds the recursion.
const DEPTH: usize = 64;

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn fail<T>(&self, what: &'static str) -> Result<T, ConfigError> {
        Err(ConfigError { at: self.i, what })
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8, what: &'static str) -> Result<(), ConfigError> {
        self.ws();
        if self.peek() != Some(c) {
            return self.fail(what);
        }
        self.i += 1;
        Ok(())
    }

    fn value(&mut self, depth: usize) -> Result<ConfigValue, ConfigError> {
        if depth > DEPTH {
            return self.fail("nested too deep");
        }
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.list(depth),
            Some(b'"') => self.string().map(ConfigValue::Text),
            Some(b't') => self.word(b"true", ConfigValue::Bool(true)),
            Some(b'f') => self.word(b"false", ConfigValue::Bool(false)),
            Some(b'n') => self.word(b"null", ConfigValue::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => self.fail("not a JSON value"),
            None => self.fail("the file ends inside a value"),
        }
    }

    fn word(&mut self, w: &[u8], v: ConfigValue) -> Result<ConfigValue, ConfigError> {
        if !self.b[self.i..].starts_with(w) {
            return self.fail("not a JSON value");
        }
        self.i += w.len();
        Ok(v)
    }

    fn object(&mut self, depth: usize) -> Result<ConfigValue, ConfigError> {
        self.i += 1;
        let mut m = BTreeMap::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(ConfigValue::Map(m));
        }
        loop {
            self.ws();
            if self.peek() != Some(b'"') {
                return self.fail("a key is not a string");
            }
            let at = self.i;
            let k = self.string()?;
            self.eat(b':', "no ':' after a key")?;
            let v = self.value(depth + 1)?;
            if m.insert(k, v).is_some() {
                return Err(ConfigError {
                    at,
                    what: "a key given twice",
                });
            }
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(ConfigValue::Map(m));
                }
                _ => return self.fail("no ',' or '}' after a value"),
            }
        }
    }

    fn list(&mut self, depth: usize) -> Result<ConfigValue, ConfigError> {
        self.i += 1;
        let mut l = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(ConfigValue::List(l));
        }
        loop {
            l.push(self.value(depth + 1)?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(ConfigValue::List(l));
                }
                _ => return self.fail("no ',' or ']' after a value"),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, ConfigError> {
        let Some(h) = self.b.get(self.i..self.i + 4) else {
            return self.fail("a short \\u escape");
        };
        // Every byte a hex digit first: `from_str_radix` would also take a leading `+`.
        let hex = h.iter().all(u8::is_ascii_hexdigit);
        let Some(n) = std::str::from_utf8(h)
            .ok()
            .filter(|_| hex)
            .and_then(|h| u32::from_str_radix(h, 16).ok())
        else {
            return self.fail("a \\u escape that is not four hex digits");
        };
        self.i += 4;
        Ok(n)
    }

    fn string(&mut self) -> Result<String, ConfigError> {
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(c) = self.peek() else {
                return self.fail("the file ends inside a string");
            };
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let Some(e) = self.peek() else {
                        return self.fail("the file ends inside a string");
                    };
                    self.i += 1;
                    let ch = match e {
                        b'"' | b'\\' | b'/' => e as char,
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = match hi {
                                0xD800..=0xDBFF => {
                                    if !self.b[self.i..].starts_with(b"\\u") {
                                        return self.fail("a lone high surrogate");
                                    }
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&lo) {
                                        return self.fail("a high surrogate without its low one");
                                    }
                                    0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                                }
                                0xDC00..=0xDFFF => return self.fail("a lone low surrogate"),
                                n => n,
                            };
                            match char::from_u32(code) {
                                Some(ch) => ch,
                                None => return self.fail("a \\u escape that is no character"),
                            }
                        }
                        _ => return self.fail("an unknown escape"),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                0x00..=0x1F => return self.fail("a control character inside a string"),
                _ => out.push(c),
            }
        }
        String::from_utf8(out).or_else(|_| self.fail("a string that is not UTF-8"))
    }

    fn number(&mut self) -> Result<ConfigValue, ConfigError> {
        let s = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => self.digits(),
            _ => return self.fail("a number without digits"),
        }
        let mut real = false;
        if self.peek() == Some(b'.') {
            self.i += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.fail("a fraction without digits");
            }
            self.digits();
            real = true;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.fail("an exponent without digits");
            }
            self.digits();
            real = true;
        }
        // The bytes are ASCII digits, signs, '.', 'e' and 'E' only: valid UTF-8.
        let t = std::str::from_utf8(&self.b[s..self.i]).unwrap_or_default();
        match (real, t.parse::<i64>()) {
            (false, Ok(n)) => Ok(ConfigValue::Int(n)),
            _ => match t.parse::<f64>() {
                Ok(x) if x.is_finite() => Ok(ConfigValue::Real(x)),
                _ => Err(ConfigError {
                    at: s,
                    what: "a number out of range",
                }),
            },
        }
    }

    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.i += 1;
        }
    }
}

#[cfg(test)]
mod tests;
