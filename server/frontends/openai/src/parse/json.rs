//! **A JSON reader for request bodies** (RFC 8259). [`Reader`] walks one body front to back: the
//! body parsers ask it for the value they expect next (an object's members, an array's items, a
//! string, a number, a literal) and it refuses anything else with [`Malformed`]. It builds no
//! document tree: a value the request does not read is checked and skipped ([`Reader::skip`])
//! without being stored.
//!
//! The grammar is RFC 8259's, with these choices:
//! - Whitespace is space, tab, CR and LF, between any two tokens.
//! - A string's bytes from 0x20 up, other than `"` and `\`, stand for themselves, and must be UTF-8
//!   (RFC 8259 section 8.1): invalid UTF-8 (a stray continuation byte, an overlong form, an encoded
//!   surrogate, a sequence cut short) refuses, so every decoded string, a stop string included, is
//!   UTF-8. The escapes `\" \\ \/ \b \f \n \r \t` and `\uXXXX` decode to UTF-8; a code point above
//!   U+FFFF is a surrogate pair. A control byte, an unknown escape or a lone surrogate refuses.
//! - A number is lexed as `-? digits (. digits)? ([eE] [+-]? digits)?` and kept as its text; the
//!   key that reads it decides what it means ([`uint`], [`decimal`], [`signed_decimal`]): an
//!   integer key refuses a sign, fraction, exponent or leading zero, and a decimal key refuses a
//!   leading zero and a sign it does not allow.
//! - Object keys are compared after unescaping (`"pr\u006fmpt"` is `prompt`).
//! - A skipped value nests at most [`MAX_SKIP_DEPTH`] arrays or objects. The values a parser reads
//!   have a fixed nesting depth of their own, so no input makes the reader recurse more than that
//!   plus a few levels.

use crate::byte_strings::ByteStrings;

/// The deepest nesting of arrays and objects a skipped value may have: a deeper one refuses.
pub const MAX_SKIP_DEPTH: u32 = 32;

/// The most fraction digits a [`Decimal`] keeps: any 19 digits fit a `u64` (`10^19 < 2^64`).
pub const MAX_FRAC_DIGITS: u32 = 19;

/// **The body is refused**: it is not well-formed JSON, or a value is outside the grammar of the
/// key it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

/// A non-negative decimal `int.frac`: its value is `int + frac / 10^frac_digits`, with at most
/// [`MAX_FRAC_DIGITS`] fraction digits. [`decimal`] says which digits of a number it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decimal {
    /// The integer part.
    pub int: u64,
    /// The fraction digits, as an integer (`0.05` has `frac` 5 and `frac_digits` 2).
    pub frac: u64,
    /// How many fraction digits `frac` has, leading zeros included.
    pub frac_digits: u32,
}

/// **A cursor over one JSON document.** A method that reads a token or value takes the one at the
/// cursor (after any whitespace) and leaves the cursor past it. After an `Err` the document is
/// refused and the cursor is no longer meaningful.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    /// A reader at the start of `bytes`.
    pub fn new(bytes: &'a [u8]) -> Self {
        Reader { bytes, at: 0 }
    }

    fn skip_ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.at) {
            self.at += 1;
        }
    }

    /// The next byte after whitespace, not consumed (`None` at the end).
    pub fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.at).copied()
    }

    /// The first byte of the first item of the array at the cursor, if the next value is an array;
    /// nothing consumed.
    pub fn first_item(&self) -> Option<u8> {
        let mut probe = *self;
        if probe.eat(b'[') {
            probe.peek()
        } else {
            None
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        let next = self.peek() == Some(c);
        if next {
            self.at += 1;
        }
        next
    }

    fn expect(&mut self, c: u8) -> Result<(), Malformed> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(Malformed)
        }
    }

    fn word(&mut self, w: &[u8]) -> bool {
        self.skip_ws();
        let next = self
            .bytes
            .get(self.at..)
            .is_some_and(|rest| rest.starts_with(w));
        if next {
            self.at += w.len();
        }
        next
    }

    /// Whether the next value is `null`, consuming it if so.
    pub fn null(&mut self) -> bool {
        self.word(b"null")
    }

    /// `true` or `false`.
    pub fn bool(&mut self) -> Result<bool, Malformed> {
        if self.word(b"true") {
            Ok(true)
        } else if self.word(b"false") {
            Ok(false)
        } else {
            Err(Malformed)
        }
    }

    /// A number's text (see the module doc for its lexical form).
    pub fn number(&mut self) -> Result<&'a [u8], Malformed> {
        self.skip_ws();
        let b = self.bytes;
        let start = self.at;
        let digits = |i: &mut usize| {
            let from = *i;
            while b.get(*i).is_some_and(u8::is_ascii_digit) {
                *i += 1;
            }
            *i > from
        };
        let mut i = start;
        if b.get(i) == Some(&b'-') {
            i += 1;
        }
        if !digits(&mut i) {
            return Err(Malformed);
        }
        if b.get(i) == Some(&b'.') {
            i += 1;
            if !digits(&mut i) {
                return Err(Malformed);
            }
        }
        if matches!(b.get(i), Some(b'e' | b'E')) {
            i += 1;
            if matches!(b.get(i), Some(b'+' | b'-')) {
                i += 1;
            }
            if !digits(&mut i) {
                return Err(Malformed);
            }
        }
        self.at = i;
        b.get(start..i).ok_or(Malformed)
    }

    /// The number at the cursor if it is written as one to nine digits, without a leading zero, a
    /// fraction or an exponent. For any other value it returns `None` and consumes only whitespace,
    /// so [`Self::number`] can read it. This is a fast path for token ids: a prompt may have a
    /// hundred thousand of them, nearly all in this form.
    pub fn short_uint(&mut self) -> Option<u32> {
        self.skip_ws();
        let rest = self.bytes.get(self.at..)?;
        let (mut n, mut len) = (0, 0);
        while let Some(d @ b'0'..=b'9') = rest.get(len) {
            if len == 9 {
                return None;
            }
            n = n * 10 + u32::from(d - b'0');
            len += 1;
        }
        let plain = len == 1 || (len > 1 && rest.first() != Some(&b'0'));
        if !plain || matches!(rest.get(len), Some(b'.' | b'e' | b'E')) {
            return None;
        }
        self.at += len;
        Some(n)
    }

    /// A string's decoded bytes.
    pub fn string(&mut self) -> Result<Vec<u8>, Malformed> {
        let mut out = Vec::new();
        self.string_into(|piece| out.extend_from_slice(piece))?;
        Ok(out)
    }

    /// A string, its decoded bytes handed to `sink` piece by piece.
    fn string_into(&mut self, mut sink: impl FnMut(&[u8])) -> Result<(), Malformed> {
        self.expect(b'"')?;
        loop {
            let rest = self.bytes.get(self.at..).ok_or(Malformed)?;
            let run = rest
                .iter()
                .position(|&c| c == b'"' || c == b'\\' || c < 0x20)
                .ok_or(Malformed)?;
            // A run ends at an ASCII byte, which no multi-byte UTF-8 sequence holds, so the string
            // is UTF-8 exactly when each run is.
            let raw = rest.get(..run).ok_or(Malformed)?;
            std::str::from_utf8(raw).map_err(|_| Malformed)?;
            sink(raw);
            self.at += run + 1;
            match rest.get(run) {
                Some(b'"') => return Ok(()),
                Some(b'\\') => {
                    let e = *self.bytes.get(self.at).ok_or(Malformed)?;
                    self.at += 1;
                    let one = match e {
                        b'"' | b'\\' | b'/' => e,
                        b'b' => 0x08,
                        b'f' => 0x0c,
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'u' => {
                            let c = self.unicode_escape()?;
                            sink(c.encode_utf8(&mut [0u8; 4]).as_bytes());
                            continue;
                        }
                        _ => return Err(Malformed),
                    };
                    sink(&[one]);
                }
                // A control byte.
                _ => return Err(Malformed),
            }
        }
    }

    /// Four hex digits.
    fn hex4(&mut self) -> Result<u32, Malformed> {
        let digits = self.bytes.get(self.at..self.at + 4).ok_or(Malformed)?;
        let mut v = 0u32;
        for &d in digits {
            v = v * 16 + char::from(d).to_digit(16).ok_or(Malformed)?;
        }
        self.at += 4;
        Ok(v)
    }

    /// The character of a `\u` escape whose `\u` was just read: one code point, or a high surrogate
    /// followed by `\u` and a low one.
    fn unicode_escape(&mut self) -> Result<char, Malformed> {
        let u = self.hex4()?;
        let cp = match u {
            0xD800..=0xDBFF => {
                if self.bytes.get(self.at..self.at + 2) != Some(b"\\u") {
                    return Err(Malformed);
                }
                self.at += 2;
                let low = self.hex4()?;
                if !(0xDC00..=0xDFFF).contains(&low) {
                    return Err(Malformed);
                }
                0x10000 + ((u - 0xD800) << 10) + (low - 0xDC00)
            }
            0xDC00..=0xDFFF => return Err(Malformed),
            _ => u,
        };
        char::from_u32(cp).ok_or(Malformed)
    }

    /// **The object at the cursor**: `on_key` is called with each key (its decoded bytes) in order,
    /// with the cursor at the key's value, and must read that value. A key may repeat; the body
    /// parsers refuse the keys they read more than once.
    pub fn object<E: From<Malformed>>(
        &mut self,
        mut on_key: impl FnMut(&mut Self, Vec<u8>) -> Result<(), E>,
    ) -> Result<(), E> {
        self.expect(b'{')?;
        if self.eat(b'}') {
            return Ok(());
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(Malformed.into());
            }
            let key = self.string()?;
            self.expect(b':')?;
            on_key(self, key)?;
            if !self.eat(b',') {
                self.expect(b'}')?;
                return Ok(());
            }
        }
    }

    /// **The array at the cursor**: `item` is called with the cursor at each item in order, and
    /// must read it.
    pub fn array<E: From<Malformed>>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<(), E>,
    ) -> Result<(), E> {
        self.expect(b'[')?;
        if self.eat(b']') {
            return Ok(());
        }
        loop {
            item(self)?;
            if !self.eat(b',') {
                self.expect(b']')?;
                return Ok(());
            }
        }
    }

    /// **Skips the value at the cursor**, checking it is well formed and nested at most
    /// [`MAX_SKIP_DEPTH`] deep; returns whether it is blank: `null`, `false`, the integer `0`, `[]`
    /// or `{}` (a key that asks for nothing).
    pub fn skip(&mut self) -> Result<bool, Malformed> {
        self.skip_within(MAX_SKIP_DEPTH)
    }

    fn skip_within(&mut self, depth: u32) -> Result<bool, Malformed> {
        match self.peek() {
            Some(b'"') => self.string_into(|_| ()).map(|()| false),
            Some(b'{' | b'[') if depth == 0 => Err(Malformed),
            Some(b'{') => {
                let mut blank = true;
                self.object(|r, _| {
                    blank = false;
                    r.skip_within(depth - 1).map(|_| ())
                })?;
                Ok(blank)
            }
            Some(b'[') => {
                let mut blank = true;
                self.array(|r| {
                    blank = false;
                    r.skip_within(depth - 1).map(|_| ())
                })?;
                Ok(blank)
            }
            Some(b't' | b'f') => self.bool().map(|v| !v),
            Some(b'n') => {
                if self.null() {
                    Ok(true)
                } else {
                    Err(Malformed)
                }
            }
            _ => self.number().map(|text| text == b"0"),
        }
    }

    /// The document ends here: nothing but whitespace follows.
    pub fn end(&mut self) -> Result<(), Malformed> {
        if self.peek().is_none() {
            Ok(())
        } else {
            Err(Malformed)
        }
    }
}

/// **A value that may be `null`** (vLLM's `None`): `None` for `null`, else `read`'s value.
pub fn nullable<'a, T>(
    r: &mut Reader<'a>,
    read: impl FnOnce(&mut Reader<'a>) -> Result<T, Malformed>,
) -> Result<Option<T>, Malformed> {
    if r.null() {
        Ok(None)
    } else {
        read(r).map(Some)
    }
}

/// A run of ASCII digits' value, `None` past `u64::MAX` (or for no digit).
fn digits_value(text: &[u8]) -> Option<u64> {
    if text.is_empty() || !text.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.iter().try_fold(0u64, |n, &d| {
        n.checked_mul(10)?.checked_add(u64::from(d - b'0'))
    })
}

/// **An integer from 0 below 2^64**, written with no sign, fraction, exponent or leading zero.
pub fn uint(text: &[u8]) -> Option<u64> {
    if text.len() > 1 && text.first() == Some(&b'0') {
        return None;
    }
    digits_value(text)
}

/// **A non-negative decimal**: any JSON number without a sign (RFC 8259: `int (. digits)? ([eE]
/// [+-]? digits)?`, no leading zero), so `1e-3`, `5E-2` and `2.5e+1` too. The exponent shifts the
/// digits. They are kept exactly through the [`MAX_FRAC_DIGITS`]-th fraction digit and the later
/// ones are dropped, except that a positive number never reads as 0 (one below `10^-19` reads as
/// `10^-19`); an integer part past `u64::MAX` reads as `u64::MAX`.
pub fn decimal(text: &[u8]) -> Option<Decimal> {
    let (mant, exp) = match text.iter().position(|&c| c == b'e' || c == b'E') {
        Some(p) => (text.get(..p)?, Some(text.get(p + 1..)?)),
        None => (text, None),
    };
    let (int, frac) = match mant.iter().position(|&c| c == b'.') {
        Some(p) => (mant.get(..p)?, Some(mant.get(p + 1..)?)),
        None => (mant, None),
    };
    let all_digits = |d: &[u8]| !d.is_empty() && d.iter().all(u8::is_ascii_digit);
    if !all_digits(int)
        || (int.len() > 1 && int.first() == Some(&b'0'))
        || frac.is_some_and(|f| !all_digits(f))
    {
        return None;
    }
    let frac = frac.unwrap_or_default();
    // The exponent, capped far past any digit count a body can hold (a cap changes no digit kept).
    let exp: i64 = match exp {
        None => 0,
        Some(e) => {
            let (neg, mag) = match e.first() {
                Some(b'-') => (true, e.get(1..)?),
                Some(b'+') => (false, e.get(1..)?),
                _ => (false, e),
            };
            if !all_digits(mag) {
                return None;
            }
            let m = mag.iter().try_fold(0i64, |n, &d| {
                n.checked_mul(10)?.checked_add(i64::from(d - b'0'))
            });
            let m = m.unwrap_or(i64::MAX).min(1 << 40);
            if neg {
                -m
            } else {
                m
            }
        }
    };
    // Digit `k` of `int ++ frac` stands for `10^(point - 1 - k)`.
    let point = i64::try_from(int.len()).ok()?.checked_add(exp)?;
    let (mut ip, mut f, mut fd, mut dropped) = (0u64, 0u64, 0u32, false);
    for (k, &c) in int.iter().chain(frac).enumerate() {
        let d = u64::from(c - b'0');
        let place = point.checked_sub(1)?.checked_sub(i64::try_from(k).ok()?)?;
        if place >= 0 {
            ip = ip
                .checked_mul(10)
                .and_then(|v| v.checked_add(d))
                .unwrap_or(u64::MAX);
        } else if -place <= i64::from(MAX_FRAC_DIGITS) {
            // Fraction digit `-place`: zeros fill the places before it.
            while i64::from(fd) < -place - 1 {
                f *= 10;
                fd += 1;
            }
            f = f * 10 + d;
            fd += 1;
        } else {
            dropped |= d != 0;
        }
    }
    // Integer places past the last digit are zeros.
    let digits = i64::try_from(int.len() + frac.len()).ok()?;
    if ip != 0 && point > digits {
        ip = u32::try_from(point - digits)
            .ok()
            .and_then(|z| 10u64.checked_pow(z))
            .and_then(|p| ip.checked_mul(p))
            .unwrap_or(u64::MAX);
    }
    if ip == 0 && f == 0 && dropped {
        return Some(Decimal {
            int: 0,
            frac: 1,
            frac_digits: MAX_FRAC_DIGITS,
        });
    }
    Some(Decimal {
        int: ip,
        frac: f,
        frac_digits: fd,
    })
}

/// **A decimal with an optional `-`**: whether it is negative, and its magnitude ([`decimal`]).
pub fn signed_decimal(text: &[u8]) -> Option<(bool, Decimal)> {
    match text.strip_prefix(b"-") {
        Some(rest) => decimal(rest).map(|d| (true, d)),
        None => decimal(text).map(|d| (false, d)),
    }
}

/// **The keys of one object a parser has read**: each at most once, so a repeated key (a `null`
/// too) refuses.
#[derive(Debug, Default)]
pub struct KeysRead(Vec<&'static str>);

impl KeysRead {
    /// Records `key`; refuses it if it was recorded before. Aliases (`adapter` and `lora_adapter`)
    /// record one name.
    pub fn first(&mut self, key: &'static str) -> Result<(), Malformed> {
        if self.0.contains(&key) {
            return Err(Malformed);
        }
        self.0.push(key);
        Ok(())
    }
}

/// **What an ignored key's value is**, as far as admission asks. `false` has its own variant
/// because it asks for nothing, as [`SkippedValue::Blank`] does, except for a key whose default is
/// `true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkippedValue {
    /// `null`, `0`, `[]` or `{}`.
    Blank,
    /// `false`.
    False,
    /// `true`.
    True,
    /// Any other value.
    Other,
}

/// **The keys a request ignored**, in order: each name and what its value is ([`SkippedValue`]).
/// Admission refuses one that could change the reply. The names share one buffer, so a body of many
/// short ignored keys costs a few bytes per key beyond its own bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ignored {
    names: ByteStrings,
    values: Vec<SkippedValue>,
}

impl Ignored {
    /// No key ignored.
    pub fn new() -> Self {
        Ignored::default()
    }

    /// Skips the value at `r` (an unknown key's) and records key `name` with what the value is.
    pub fn skip(&mut self, name: &[u8], r: &mut Reader<'_>) -> Result<(), Malformed> {
        let first = r.peek();
        let value = match (r.skip()?, first) {
            (true, Some(b'f')) => SkippedValue::False,
            (true, _) => SkippedValue::Blank,
            (false, Some(b't')) => SkippedValue::True,
            (false, _) => SkippedValue::Other,
        };
        self.names.push_string(name);
        self.values.push(value);
        Ok(())
    }

    /// Each ignored key's name and what its value is, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], SkippedValue)> + '_ {
        self.names.iter().zip(self.values.iter().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole document `s` as one string.
    fn str_of(s: &str) -> Result<Vec<u8>, Malformed> {
        let mut r = Reader::new(s.as_bytes());
        let v = r.string()?;
        r.end()?;
        Ok(v)
    }

    #[test]
    fn strings_decode_escapes_and_pass_utf8_through() {
        assert_eq!(str_of(r#""a\"b\\c\/d""#), Ok(b"a\"b\\c/d".to_vec()));
        assert_eq!(
            str_of(r#""\b\f\n\r\t""#),
            Ok(vec![8, 12, b'\n', b'\r', b'\t'])
        );
        assert_eq!(
            str_of(r#""\u0041\u00e9\u20AC""#),
            Ok("Aé€".as_bytes().to_vec())
        );
        // A surrogate pair is one supplementary code point.
        assert_eq!(str_of(r#""\ud83d\ude00""#), Ok("😀".as_bytes().to_vec()));
        // Raw UTF-8 and DEL stand for themselves.
        assert_eq!(
            str_of("\"héllo\u{7f}\""),
            Ok("héllo\u{7f}".as_bytes().to_vec())
        );
        // `\u0000` is the zero byte.
        assert_eq!(str_of(r#""\u0000""#), Ok(vec![0]));
    }

    #[test]
    fn bad_strings_refuse() {
        for bad in [
            "\"a",                // unterminated
            "\"\\x\"",            // unknown escape
            "\"\\u12\"",          // short \u
            "\"\\u12G4\"",        // not hex
            "\"\\ud83d\"",        // lone high surrogate
            "\"\\ud83d\\u0041\"", // high surrogate then a non-surrogate
            "\"\\ude00\"",        // lone low surrogate
            "\"a\nb\"",           // raw control byte
            "\"tab\there\"",      // raw tab
            "\"\\",               // escape at the end
        ] {
            assert_eq!(str_of(bad), Err(Malformed), "{bad:?}");
        }
    }

    /// **Invalid UTF-8 in a string refuses**, wherever it is (next to an escape too), so every
    /// decoded string is UTF-8. Control: valid multi-byte characters read back.
    #[test]
    fn invalid_utf8_strings_refuse() {
        for bad in [
            &[0xffu8, 0xfe][..],        // never UTF-8
            &[0xc3, 0x28],              // a lead byte, then no continuation
            &[0x80],                    // a stray continuation byte
            &[0xc0, 0xaf],              // an overlong `/`
            &[0xed, 0xa0, 0x80],        // an encoded surrogate
            &[0xe2, 0x82],              // a sequence cut short by the closing quote
            &[b'a', b'\\', b'n', 0xe9], // after an escape
        ] {
            let raw = [&b"\""[..], bad, b"\""].concat();
            assert_eq!(Reader::new(&raw).string(), Err(Malformed), "{bad:x?}");
            let mut skip = Reader::new(&raw);
            assert_eq!(skip.skip(), Err(Malformed), "skipped too: {bad:x?}");
        }
        let ok = [&b"\""[..], "é€😀".as_bytes(), b"\""].concat();
        assert_eq!(Reader::new(&ok).string(), Ok("é€😀".as_bytes().to_vec()));
    }

    /// `short_uint` reads what `number` reads and stops at the same byte; what it does not take, it
    /// leaves for `number`.
    #[test]
    fn a_short_number_is_read_as_the_long_way_reads_it() {
        let texts = [
            "0",
            "7",
            "10",
            "128009",
            "999999999",
            "1000000000",
            "4294967295",
            "4294967296",
            "18446744073709551616",
            "00",
            "007",
            "-0",
            "-1",
            "1.0",
            "1.",
            "1e3",
            "2E1",
            "",
            "x",
            "+1",
            "1x",
        ];
        let mut short = 0;
        for text in texts {
            for (before, behind) in [("", ""), (" \n\t\r", ""), ("", ","), (" ", " ]")] {
                let all = format!("{before}{text}{behind}");
                let (mut a, mut b) = (Reader::new(all.as_bytes()), Reader::new(all.as_bytes()));
                let long = b.number().map(uint);
                match a.short_uint() {
                    Some(n) => {
                        assert_eq!(long, Ok(Some(u64::from(n))), "{all:?}");
                        assert_eq!(a.at, b.at, "{all:?}");
                        short += 1;
                    }
                    None => {
                        assert!(
                            all[..a.at].trim().is_empty(),
                            "{all:?}: a part of it is gone"
                        );
                        assert_eq!(a.number().map(uint), long, "{all:?}");
                    }
                }
            }
        }
        // 0, 7, 10, 128009, 999999999, and the 1 of "1x", which the array's own reader then
        // refuses.
        assert_eq!(short, 6 * 4);
    }

    #[test]
    fn numbers_lex_loosely_and_read_strictly() {
        let lex = |s: &str| Reader::new(s.as_bytes()).number().map(<[u8]>::to_vec);
        for ok in ["0", "-0", "12", "1.5", "1e9", "1E+9", "-2.5e-3", "007"] {
            assert_eq!(lex(ok), Ok(ok.as_bytes().to_vec()), "{ok}");
        }
        for bad in ["", "-", "1.", ".5", "1e", "1e+", "+1", "x"] {
            assert_eq!(lex(bad), Err(Malformed), "{bad}");
        }
        assert_eq!(uint(b"0"), Some(0));
        assert_eq!(uint(b"18446744073709551615"), Some(u64::MAX));
        for bad in [
            &b"18446744073709551616"[..],
            b"01",
            b"-1",
            b"1.0",
            b"1e3",
            b"",
        ] {
            assert_eq!(uint(bad), None, "{:?}", String::from_utf8_lossy(bad));
        }
        assert_eq!(
            decimal(b"0.05"),
            Some(Decimal {
                int: 0,
                frac: 5,
                frac_digits: 2
            })
        );
        assert_eq!(
            decimal(b"2"),
            Some(Decimal {
                int: 2,
                frac: 0,
                frac_digits: 0
            })
        );
        assert_eq!(
            decimal(b"1.9999999999999999999").map(|d| d.frac_digits),
            Some(19)
        );
        for bad in [
            &b"1."[..],
            b"-1",
            b"01.5",
            b".5",
            b"1e",
            b"1e+",
            b"1e-x",
            b"1.5e2.0",
            b"1ee2",
            b"+1",
        ] {
            assert_eq!(decimal(bad), None, "{:?}", String::from_utf8_lossy(bad));
        }
        // RFC 8259 exponents: the digits shift, exactly.
        let dec = |int, frac, frac_digits| {
            Some(Decimal {
                int,
                frac,
                frac_digits,
            })
        };
        assert_eq!(decimal(b"1e-3"), dec(0, 1, 3));
        assert_eq!(decimal(b"5E-2"), dec(0, 5, 2));
        assert_eq!(decimal(b"2.5e+1"), dec(25, 0, 0));
        assert_eq!(decimal(b"1.5e2"), dec(150, 0, 0));
        assert_eq!(decimal(b"1e0"), dec(1, 0, 0));
        assert_eq!(decimal(b"0e5"), dec(0, 0, 0));
        assert_eq!(decimal(b"12.345e-1"), dec(1, 2345, 4));
        assert_eq!(decimal(b"0.0005e1"), dec(0, 5, 3));
        // Past 19 fraction digits the rest are dropped; past `u64::MAX` the integer part caps; a
        // positive number never reads as 0, a zero one always does.
        assert_eq!(
            decimal(b"1.99999999999999999999"),
            dec(1, 9_999_999_999_999_999_999, 19)
        );
        assert_eq!(
            decimal(b"0.12345678901234567890123"),
            dec(0, 1_234_567_890_123_456_789, 19)
        );
        assert_eq!(
            decimal(b"123456789012345678901234567890"),
            dec(u64::MAX, 0, 0)
        );
        assert_eq!(decimal(b"1e400"), dec(u64::MAX, 0, 0));
        assert_eq!(decimal(b"1e-400"), dec(0, 1, 19));
        assert_eq!(decimal(b"1e-99999999999999999999999"), dec(0, 1, 19));
        assert_eq!(decimal(b"0.000000000000000000000e-5"), dec(0, 0, 19));
        assert_eq!(
            signed_decimal(b"-0.5"),
            Some((
                true,
                Decimal {
                    int: 0,
                    frac: 5,
                    frac_digits: 1
                }
            ))
        );
        assert_eq!(signed_decimal(b"--1"), None);
    }

    #[test]
    fn skip_checks_structure_depth_and_blankness() {
        let skip = |s: &str| {
            let mut r = Reader::new(s.as_bytes());
            let blank = r.skip()?;
            r.end()?;
            Ok::<bool, Malformed>(blank)
        };
        for blank in ["null", "false", "0", "[]", "{ }", " [ ] "] {
            assert_eq!(skip(blank), Ok(true), "{blank}");
        }
        for not_blank in [
            "true",
            "1",
            "0.0",
            "-0",
            "\"\"",
            "[0]",
            r#"{"a":null}"#,
            "1e5",
        ] {
            assert_eq!(skip(not_blank), Ok(false), "{not_blank}");
        }
        for bad in [
            "[1,]",
            "{\"a\"}",
            "{\"a\":1,}",
            "[1 2]",
            "{1:2}",
            "nul",
            "tru",
            "[",
            "{",
        ] {
            assert_eq!(skip(bad), Err(Malformed), "{bad}");
        }
        let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert_eq!(skip(&deep(MAX_SKIP_DEPTH as usize)), Ok(false));
        assert_eq!(skip(&deep(MAX_SKIP_DEPTH as usize + 1)), Err(Malformed));
        // A deep input refuses without deep recursion.
        assert_eq!(skip(&"[".repeat(1 << 20)), Err(Malformed));
    }

    /// **The wire round trip**: the renderer's escaping (`crate::render::json::push_esc`) reads
    /// back exactly through this reader: every ASCII byte alone, and a mixed UTF-8 string. Control:
    /// a byte from 0x80 alone is not UTF-8, so the reader refuses it.
    #[test]
    fn the_renderers_escaping_reads_back_exactly() {
        let round = |s: &[u8]| {
            let mut doc = vec![b'"'];
            crate::render::json::push_esc(&mut doc, s);
            doc.push(b'"');
            let mut r = Reader::new(&doc);
            let back = r.string();
            (back, r.end())
        };
        for b in 0..=127u8 {
            assert_eq!(round(&[b]), (Ok(vec![b]), Ok(())), "byte {b}");
        }
        for b in 128..=255u8 {
            assert_eq!(round(&[b]).0, Err(Malformed), "byte {b} alone");
        }
        let mixed = "a\"b\\c/\n\r\t\u{1}\u{1f}é😀\u{7f}".as_bytes();
        assert_eq!(round(mixed), (Ok(mixed.to_vec()), Ok(())));
    }

    #[test]
    fn objects_and_arrays_visit_in_order_and_refuse_trailing_bytes() {
        let mut r = Reader::new(br#" { "a" : [1, 2] , "b\u0021": {} } "#);
        let mut keys = Vec::new();
        r.object(|r, k| {
            keys.push(k);
            r.skip().map(|_| ())
        })
        .unwrap();
        r.end().unwrap();
        assert_eq!(keys, vec![b"a".to_vec(), b"b!".to_vec()]);
        let mut r = Reader::new(b"{} x");
        r.object(|r, _| r.skip().map(|_| ())).unwrap();
        assert_eq!(r.end(), Err(Malformed));
    }
}
