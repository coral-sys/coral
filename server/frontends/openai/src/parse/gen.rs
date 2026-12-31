//! **The keys both generation bodies share** (completions and chat), and the value readers both
//! use. Each key at most once; `null` is vLLM's `None` (the key's default) for every key but
//! `ignore_eos`, which vLLM types plain `bool`:
//! - `"top_p"`: a decimal with `0 < top_p <= 1`; `"min_p"`: a decimal with `0 <= min_p <= 1`;
//! - `"top_k"`: an integer below 2^32, or `-1` (vLLM's "off", read as `0`);
//! - `"ignore_eos"`: `true` or `false`;
//! - `"stream_options"`: an object, only on a request that streams (an empty one asks for nothing,
//!   so any request may send it, as in vLLM). `include_usage` is `true` or `false` (`false` when
//!   absent or `null`, as in OpenAI's API). Any other option (`include_obfuscation`, vLLM's
//!   `continuous_usage_stats`) is served only as `null` or `false`, which asks for nothing;
//! - `"presence_penalty"`, `"frequency_penalty"`, `"repetition_penalty"`: a decimal with an
//!   optional `-`;
//! - `"n"`: an integer; `"user"`: a string (the client's end-user id, unused).
//! - `"draft_tokens_from"`: `"own"` or `"server"` (as without it). Ours, not vLLM's: `"own"` keeps
//!   the request apart where the server searches the answers of all requests for draft tokens.
//!
//! Neither body serves a penalty other than its default, or `n` other than 1: [`Gen::unserved`]
//! names the key, and the request is refused naming it.

use crate::byte_strings::ByteStrings;

use crate::parse::json::{
    decimal, signed_decimal, uint, nullable, Decimal, Malformed, Reader, KeysRead,
};
use crate::parse::stop::StopStrings;

/// The most stop token ids a request may name: a longer list refuses the request (400).
pub const MAX_STOP_TOKEN_IDS: usize = 64;

/// The most stop strings a request may name: a longer list refuses the request (400).
pub const MAX_STOP_STRINGS: usize = 64;

/// The longest stop string a request may name, in bytes (after JSON unescaping): a longer one
/// refuses the request (400). It bounds the text a stream holds between tokens: fewer characters
/// than this are held back, and at most twice the needed bytes are kept, so tens of KiB at most.
pub const MAX_STOP_BYTES: usize = 4096;

/// **A key whose non-default values this server does not serve**: the request is refused naming it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unserved {
    /// `presence_penalty` other than 0.
    PresencePenalty,
    /// `frequency_penalty` other than 0.
    FrequencyPenalty,
    /// `repetition_penalty` other than 1.
    RepetitionPenalty,
    /// A `stream_options` option other than `include_usage` that asks for something.
    StreamOption,
    /// `stream_options` on a request that does not stream.
    StreamOptionsWhole,
    /// `n` other than 1 (the engine does not fork a request).
    N,
    /// `logprobs` asking for log probabilities: a chat's `true`, a completion's any integer.
    Logprobs,
    /// `top_logprobs` above 0.
    TopLogprobs,
    /// A completion's `echo` true (the prompt is not echoed).
    Echo,
    /// A completion's `best_of` other than 1.
    BestOf,
    /// A completion's non-empty `suffix`.
    Suffix,
    /// A completion's `prompt` array of more than one prompt (no batching).
    Prompts,
}

/// **A request's `stream_options`.**
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamOptions {
    /// `"include_usage"`: the stream ends with a usage event.
    pub include_usage: bool,
    /// Another option asks for something, which this server does not serve.
    pub other: bool,
}

/// **The shared keys' values**; `None` where the request omits a key or sends it as `null`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Gen {
    /// `"top_p"`.
    pub top_p: Option<Decimal>,
    /// `"top_k"` (`0`: off).
    pub top_k: Option<u32>,
    /// `"min_p"`.
    pub min_p: Option<Decimal>,
    /// `"ignore_eos"`.
    pub ignore_eos: Option<bool>,
    /// `"stream_options"`.
    pub stream_options: Option<StreamOptions>,
    /// `"presence_penalty"`: whether it is negative, and its magnitude.
    pub presence: Option<(bool, Decimal)>,
    /// `"frequency_penalty"`.
    pub frequency: Option<(bool, Decimal)>,
    /// `"repetition_penalty"`.
    pub repetition: Option<(bool, Decimal)>,
    /// `"n"`.
    pub n: Option<u64>,
    /// `"user"`.
    pub user: Option<Vec<u8>>,
    /// `"draft_tokens_from"` is `"own"`: draft tokens come from this request's own text alone, and
    /// none of its answer is tried for another request.
    pub own_text: bool,
}

impl Gen {
    /// **Reads `key`'s value at `r` if it is a shared key**: `Ok(true)` when it was one (recorded
    /// in `seen`), `Ok(false)` when it is not (nothing read).
    pub fn read(
        &mut self,
        key: &[u8],
        r: &mut Reader<'_>,
        seen: &mut KeysRead,
    ) -> Result<bool, Malformed> {
        let name = match key {
            b"top_p" => "top_p",
            b"top_k" => "top_k",
            b"min_p" => "min_p",
            b"ignore_eos" => "ignore_eos",
            b"stream_options" => "stream_options",
            b"presence_penalty" => "presence_penalty",
            b"frequency_penalty" => "frequency_penalty",
            b"repetition_penalty" => "repetition_penalty",
            b"n" => "n",
            b"user" => "user",
            b"draft_tokens_from" => "draft_tokens_from",
            _ => return Ok(false),
        };
        seen.first(name)?;
        if name == "ignore_eos" {
            self.ignore_eos = Some(r.bool()?);
            return Ok(true);
        }
        if r.null() {
            return Ok(true);
        }
        match name {
            "top_p" => self.top_p = Some(unit_decimal(r, true)?),
            "min_p" => self.min_p = Some(unit_decimal(r, false)?),
            "top_k" => self.top_k = Some(top_k(r)?),
            "stream_options" => self.stream_options = stream_options(r)?,
            "presence_penalty" => self.presence = Some(signed(r)?),
            "frequency_penalty" => self.frequency = Some(signed(r)?),
            "repetition_penalty" => self.repetition = Some(signed(r)?),
            "n" => self.n = Some(u64_value(r)?),
            "draft_tokens_from" => {
                self.own_text = match r.string()?.as_slice() {
                    b"own" => true,
                    b"server" => false,
                    _ => return Err(Malformed),
                }
            }
            _ => self.user = Some(r.string()?),
        }
        Ok(true)
    }

    /// Whether a stream ends with a usage event (`stream_options.include_usage`).
    pub fn include_usage(&self) -> bool {
        self.stream_options.is_some_and(|o| o.include_usage)
    }

    /// **The first shared key whose value this server does not serve**, for a request that streams
    /// or not (`stream`): a penalty other than its default (0, or 1 for `repetition_penalty`), then
    /// `n` other than 1, then `stream_options` without `stream` or with an option not served, in
    /// that order.
    pub fn unserved(&self, stream: bool) -> Option<Unserved> {
        let zero = |p: Option<(bool, Decimal)>| p.is_none_or(|(_, d)| d.int == 0 && d.frac == 0);
        let one =
            |p: Option<(bool, Decimal)>| p.is_none_or(|(neg, d)| !neg && d.int == 1 && d.frac == 0);
        if !zero(self.presence) {
            Some(Unserved::PresencePenalty)
        } else if !zero(self.frequency) {
            Some(Unserved::FrequencyPenalty)
        } else if !one(self.repetition) {
            Some(Unserved::RepetitionPenalty)
        } else if self.n.is_some_and(|n| n != 1) {
            Some(Unserved::N)
        } else if self.stream_options.is_some() && !stream {
            Some(Unserved::StreamOptionsWhole)
        } else if self.stream_options.is_some_and(|o| o.other) {
            Some(Unserved::StreamOption)
        } else {
            None
        }
    }
}

/// A decimal in `(0, 1]` when `open_at_zero`, else in `[0, 1]`.
fn unit_decimal(r: &mut Reader<'_>, open_at_zero: bool) -> Result<Decimal, Malformed> {
    let d = decimal(r.number()?).ok_or(Malformed)?;
    let in_range = if open_at_zero {
        (d.int == 0 && d.frac > 0) || (d.int == 1 && d.frac == 0)
    } else {
        d.int == 0 || (d.int == 1 && d.frac == 0)
    };
    if in_range {
        Ok(d)
    } else {
        Err(Malformed)
    }
}

/// `top_k`: an integer below 2^32, or `-1` (off), read as 0.
fn top_k(r: &mut Reader<'_>) -> Result<u32, Malformed> {
    match r.number()? {
        b"-1" => Ok(0),
        text => uint(text)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Malformed),
    }
}

/// A decimal with an optional `-`.
fn signed(r: &mut Reader<'_>) -> Result<(bool, Decimal), Malformed> {
    signed_decimal(r.number()?).ok_or(Malformed)
}

/// `stream_options`: an object. `include_usage` at most once, a boolean or `null`; another option
/// is skipped, noting whether it asks for something (it is not `null` or `false`). `None` when it
/// is empty.
fn stream_options(r: &mut Reader<'_>) -> Result<Option<StreamOptions>, Malformed> {
    let mut options = StreamOptions::default();
    let mut empty = true;
    let mut seen = KeysRead::default();
    r.object(|r, key| {
        empty = false;
        if key == b"include_usage" {
            seen.first("include_usage")?;
            options.include_usage = nullable(r, Reader::bool)? == Some(true);
        } else if !r.null() {
            let off = r.peek() == Some(b'f');
            r.skip()?;
            options.other |= !off;
        }
        Ok::<(), Malformed>(())
    })?;
    Ok((!empty).then_some(options))
}

/// An integer below 2^64.
pub fn u64_value(r: &mut Reader<'_>) -> Result<u64, Malformed> {
    uint(r.number()?).ok_or(Malformed)
}

/// An integer below 2^32.
pub fn u32_value(r: &mut Reader<'_>) -> Result<u32, Malformed> {
    match r.short_uint() {
        Some(n) => Ok(n),
        None => u32::try_from(u64_value(r)?).map_err(|_| Malformed),
    }
}

/// A non-negative decimal.
pub fn decimal_value(r: &mut Reader<'_>) -> Result<Decimal, Malformed> {
    decimal(r.number()?).ok_or(Malformed)
}

/// **A token-id array**: at most `max` ids, each an integer below `vocab`.
pub fn token_ids(r: &mut Reader<'_>, vocab: u32, max: usize) -> Result<Vec<u32>, Malformed> {
    let mut ids = Vec::new();
    r.array(|r| {
        let id = u32_value(r)?;
        if id >= vocab || ids.len() >= max {
            return Err(Malformed);
        }
        ids.push(id);
        Ok(())
    })?;
    Ok(ids)
}

/// **A `stop` value** (vLLM's stop strings): a string, or an array of at most [`MAX_STOP_STRINGS`]
/// strings (an empty array: none), each at most [`MAX_STOP_BYTES`] long. An empty string is
/// refused, as in vLLM: it would match everywhere.
pub fn stop_strings(r: &mut Reader<'_>) -> Result<StopStrings, Malformed> {
    let mut strings: ByteStrings = ByteStrings::new();
    let mut one = |r: &mut Reader<'_>| {
        let s = r.string()?;
        if s.is_empty() || s.len() > MAX_STOP_BYTES || strings.count() >= MAX_STOP_STRINGS {
            return Err(Malformed);
        }
        strings.push_string(&s);
        Ok(())
    };
    if r.peek() == Some(b'[') {
        r.array(one)?;
    } else {
        one(r)?;
    }
    Ok(StopStrings { strings })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ids of any length are read: up to nine digits by [`Reader::short_uint`], longer ones by
    /// [`Reader::number`]. An id past 32 bits or past the vocabulary is refused.
    #[test]
    fn token_ids_of_every_length_are_read() {
        let ids = |text: &str, vocab| token_ids(&mut Reader::new(text.as_bytes()), vocab, 8);
        let all = "[0, 9,10,999999999 ,1000000000,4294967294]";
        assert_eq!(
            ids(all, u32::MAX),
            Ok(vec![0, 9, 10, 999_999_999, 1_000_000_000, 4_294_967_294])
        );
        for bad in [
            "[4294967295]",
            "[4294967296]",
            "[01]",
            "[1.0]",
            "[1e3]",
            "[-1]",
            "[1 2]",
            "[1x]",
            "[1,]",
            "[1",
        ] {
            assert_eq!(ids(bad, u32::MAX), Err(Malformed), "{bad}");
        }
        assert_eq!(ids("[7]", 7), Err(Malformed));
        assert_eq!(
            ids("[1,2,3,4,5,6,7,8,9]", 10),
            Err(Malformed),
            "nine of at most eight"
        );
    }

    /// Reads `{"<key>": <value>}`'s value with [`Gen::read`].
    fn gen(body: &str) -> Result<Gen, Malformed> {
        let mut g = Gen::default();
        let mut seen = KeysRead::default();
        let mut r = Reader::new(body.as_bytes());
        r.object(|r, key| {
            if g.read(&key, r, &mut seen)? {
                Ok(())
            } else {
                Err(Malformed)
            }
        })?;
        r.end()?;
        Ok(g)
    }

    #[test]
    fn shared_keys_parse_and_range_check() {
        let g = gen(r#"{"top_p":0.9,"top_k":-1,"min_p":0,"ignore_eos":true,"stream_options":{"include_usage":true},
            "presence_penalty":-0.0,"repetition_penalty":1.0,"n":1,"user":"u"}"#)
        .unwrap();
        assert_eq!(g.top_k, Some(0));
        assert!(g.include_usage());
        assert_eq!(g.unserved(true), None);
        assert_eq!(gen(r#"{"top_p":null,"n":null}"#), Ok(Gen::default()));
        for bad in [
            r#"{"top_p":0}"#,
            r#"{"top_p":1.5}"#,
            r#"{"min_p":2}"#,
            r#"{"top_k":-2}"#,
            r#"{"top_k":4294967296}"#,
            r#"{"ignore_eos":null}"#,
            r#"{"stream_options":true}"#,
            r#"{"stream_options":{"include_usage":1}}"#,
            r#"{"stream_options":{"include_usage":true,"include_usage":true}}"#,
            r#"{"stream_options":{"x":falsy}}"#,
            r#"{"n":1,"n":1}"#,
            r#"{"n":null,"n":1}"#,
            r#"{"user":5}"#,
            r#"{"draft_tokens_from":true}"#,
            r#"{"draft_tokens_from":"nobody"}"#,
        ] {
            assert_eq!(gen(bad), Err(Malformed), "{bad}");
        }
        for (value, own) in [(r#""own""#, true), (r#""server""#, false), ("null", false)] {
            let body = format!(r#"{{"draft_tokens_from":{value}}}"#);
            assert_eq!(gen(&body).map(|g| g.own_text), Ok(own), "{body}");
        }
    }

    #[test]
    fn unserved_values_name_their_key_in_order() {
        let un = |body: &str| gen(body).unwrap().unserved(true);
        assert_eq!(
            un(r#"{"presence_penalty":0.5,"n":2}"#),
            Some(Unserved::PresencePenalty)
        );
        assert_eq!(
            un(r#"{"frequency_penalty":-1}"#),
            Some(Unserved::FrequencyPenalty)
        );
        assert_eq!(
            un(r#"{"repetition_penalty":-1}"#),
            Some(Unserved::RepetitionPenalty)
        );
        assert_eq!(un(r#"{"n":2}"#), Some(Unserved::N));
    }

    /// **`stream_options` as OpenAI's API has it**: every option may be left out, `include_usage`
    /// is false unless asked for, an option not served is refused unless it asks for nothing, and a
    /// request that does not stream may not send it (`null` or an empty object is not sending it).
    #[test]
    fn stream_options_are_served_or_refused() {
        let options = |v: &str| gen(&format!(r#"{{"stream_options":{v}}}"#)).unwrap();
        for (v, usage) in [
            ("null", false),
            ("{}", false),
            (r#"{"include_usage":null}"#, false),
            (r#"{"include_usage":false}"#, false),
            (
                r#"{"include_usage":true,"include_obfuscation":false,"continuous_usage_stats":null}"#,
                true,
            ),
        ] {
            let g = options(v);
            assert_eq!((g.include_usage(), g.unserved(true)), (usage, None), "{v}");
            let whole = (v != "null" && v != "{}").then_some(Unserved::StreamOptionsWhole);
            assert_eq!(g.unserved(false), whole, "{v}");
        }
        for v in [
            r#"{"include_obfuscation":true}"#,
            r#"{"include_usage":true,"continuous_usage_stats":true}"#,
            r#"{"x":{}}"#,
        ] {
            assert_eq!(
                options(v).unserved(true),
                Some(Unserved::StreamOption),
                "{v}"
            );
        }
    }

    #[test]
    fn stop_strings_and_token_ids_are_bounded() {
        let stops =
            |v: &str| stop_strings(&mut Reader::new(v.as_bytes())).map(|s| s.strings.count());
        assert_eq!(stops(r#""x""#), Ok(1));
        assert_eq!(stops(r#"["a","b"]"#), Ok(2));
        assert_eq!(stops("[]"), Ok(0));
        assert_eq!(stops(r#""""#), Err(Malformed));
        assert_eq!(stops(r#"["a",""]"#), Err(Malformed));
        let many = |n: usize| format!("[{}]", vec![r#""s""#; n].join(","));
        assert_eq!(stops(&many(MAX_STOP_STRINGS)), Ok(MAX_STOP_STRINGS));
        assert_eq!(stops(&many(MAX_STOP_STRINGS + 1)), Err(Malformed));
        let long = |n: usize| format!("\"{}\"", "s".repeat(n));
        assert_eq!(stops(&long(MAX_STOP_BYTES)), Ok(1));
        assert_eq!(stops(&long(MAX_STOP_BYTES + 1)), Err(Malformed));
        let ids = |v: &str| token_ids(&mut Reader::new(v.as_bytes()), 10, 3);
        assert_eq!(ids("[0, 9]"), Ok(vec![0, 9]));
        for bad in [
            "[10]",
            "[1,2,3,4]",
            "[-1]",
            "[1.0]",
            "[01]",
            "[\"1\"]",
            "[1,]",
        ] {
            assert_eq!(ids(bad), Err(Malformed), "{bad}");
        }
    }
}
