//! **The completion request body** (`POST /v1/completions`): one JSON object. Its own keys, each at
//! most once:
//! - `"prompt"`: a string (the text to complete), an array of token ids, each below the vocabulary
//!   size, or an array holding one of those (`["text"]`, `[[1, 2, 3]]`); required, non-empty. An
//!   array of more than one prompt is refused naming `prompt` (no batching);
//! - `"max_tokens"`, or its alias `"max_completion_tokens"` (which wins when both are given, as in
//!   chat): an integer from 1 below 2^32 (default 16, as OpenAI's completions; `null`: the rest of
//!   the context, where vLLM 0.34.0 ends the answer at 16);
//! - `"stream"`, `"return_token_ids"`, `"include_stop_str_in_output"`: `true` or `false` (default
//!   `false`); `include_stop_str_in_output` keeps the text of the stop string or stop token that
//!   ended the request in the response;
//! - `"stop"`: a string, or an array of at most
//!   [`MAX_STOP_STRINGS`](crate::parse::gen::MAX_STOP_STRINGS) strings, none empty (default none);
//!   `"stop_token_ids"`: an array of at most [`MAX_STOP_TOKEN_IDS`] token ids, each below the
//!   vocabulary size (default none);
//! - `"temperature"`: a non-negative decimal; `"seed"`: an integer below 2^64;
//! - `"model"`, `"rid"`: strings (the model name the client asked for; the client's request id, at
//!   most [`MAX_NAME`] bytes, since every event of a stream carries it);
//! - `"echo"` (`true` or `false`), `"logprobs"` (an integer), `"best_of"` (an integer), `"suffix"`
//!   (a string): only their defaults are served (`false`, `null`, 1, empty); any other value is
//!   refused naming the key;
//! - `"adapter"` or its alias `"lora_adapter"` (naming both refuses), and `"guided_fsm"`: names of
//!   1 to [`MAX_NAME`] bytes. The parse reads them, and admission refuses a request that has one.
//!
//! The generation keys shared with chat (`top_p`, `top_k`, `min_p`, `ignore_eos`, `stream_options`,
//! the penalties, `n`, `user`) are [`crate::parse::gen`]'s. The parse ignores any other key: its
//! value is skipped (it must still be well-formed JSON) and its name recorded. Admission then
//! refuses the request by that name, unless the key cannot change the reply or its value asks for
//! nothing ([`crate::admit`]).
//!
//! `null` is vLLM's `None` for every key that vLLM 0.34.0 types optional: the key's default, except
//! for the token limit (the rest of the context). The other keys refuse it (`prompt`,
//! `include_stop_str_in_output`, `ignore_eos`, `rid`, the adapter and guide keys). A repeated key
//! (a `null` too) or trailing bytes refuse.

use crate::parse::gen::{
    decimal_value, stop_strings, token_ids, u32_value, u64_value, Gen, Unserved, MAX_STOP_TOKEN_IDS,
};
use crate::parse::json::{nullable, Decimal, Ignored, Malformed, Reader, KeysRead};
use crate::parse::stop::StopStrings;

/// `max_tokens` when a request names none: 16, as OpenAI's completions API.
pub const DEFAULT_MAX_TOKENS: u32 = 16;

/// The longest adapter name, grammar name or request id accepted, in bytes (after JSON unescaping).
pub const MAX_NAME: usize = 256;

/// A prompt: text for the tokenizer, or token ids as they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prompt {
    /// UTF-8 text (the JSON reader refuses anything else).
    Text(Vec<u8>),
    /// Token ids.
    Ids(Vec<u32>),
}

impl Prompt {
    /// Whether the prompt holds nothing.
    pub fn is_empty(&self) -> bool {
        match self {
            Prompt::Text(s) => s.is_empty(),
            Prompt::Ids(s) => s.is_empty(),
        }
    }
}

/// **The constrained-decoding and adapter keys**; `None` where the request omits the key.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ext {
    /// `"adapter"` (or `"lora_adapter"`): the LoRA adapter's name.
    pub adapter: Option<Vec<u8>>,
    /// `"guided_fsm"`: the name of the grammar or finite-state machine that constrains decoding.
    pub guided_fsm: Option<Vec<u8>>,
}

/// **A parsed completion request.**
#[derive(Debug, PartialEq, Eq)]
pub struct OpenAiRequest {
    /// The prompt (never empty).
    pub prompt: Prompt,
    /// The token limit; `None` (sent as `null`): the rest of the context.
    pub max_tokens: Option<u32>,
    /// The client sent that limit, or `null`: without either it is the endpoint's own
    /// ([`DEFAULT_MAX_TOKENS`]).
    pub max_tokens_sent: bool,
    /// `"stream"`.
    pub stream: bool,
    /// `"ignore_eos"`.
    pub ignore_eos: bool,
    /// `"draft_tokens_from"` is `"own"` ([`Gen::own_text`]).
    pub own_text: bool,
    /// `"include_stop_str_in_output"`.
    pub include_stop_str: bool,
    /// `"stream_options"`'s `include_usage`.
    pub include_usage: bool,
    /// `"return_token_ids"`.
    pub return_token_ids: bool,
    /// `"model"`.
    pub model: Option<Vec<u8>>,
    /// `"rid"`: the client's request id, which the response takes as its id.
    pub rid: Option<Vec<u8>>,
    /// `"temperature"`.
    pub temperature: Option<Decimal>,
    /// `"seed"`.
    pub seed: Option<u64>,
    /// `"top_p"`.
    pub top_p: Option<Decimal>,
    /// `"top_k"` (`0`: off).
    pub top_k: Option<u32>,
    /// `"min_p"`.
    pub min_p: Option<Decimal>,
    /// The adapter and guide keys.
    pub ext: Ext,
    /// The request's stop token ids (empty: none).
    pub stop_token_ids: Vec<u32>,
    /// The request's stop strings (`stop`; empty: none).
    pub stop: StopStrings,
    /// The keys the parse does not read, in order: each name and what its value is. Admission
    /// refuses the request for one that could change the reply.
    pub ignored: Ignored,
}

/// **What a completion body means**: a request, or one refused naming the first key whose value
/// this server does not serve.
#[derive(Debug, PartialEq, Eq)]
pub enum Completion {
    /// A request to serve (boxed: its fields make it the large variant).
    Served(Box<OpenAiRequest>),
    /// A well-formed request refused naming a key.
    Unserved(Unserved),
}

/// The body's keys as read.
#[derive(Default)]
struct Fields {
    prompt: Option<Prompt>,
    /// `prompt` was an array of more than one prompt.
    batch: bool,
    max_tokens: Option<u32>,
    max_completion: Option<u32>,
    /// `max_tokens` or `max_completion_tokens` was sent as `null`.
    limit_null: bool,
    stream: Option<bool>,
    include_stop_str: Option<bool>,
    return_ids: Option<bool>,
    model: Option<Vec<u8>>,
    rid: Option<Vec<u8>>,
    temperature: Option<Decimal>,
    seed: Option<u64>,
    ext: Ext,
    gen: Gen,
    echo: Option<bool>,
    logprobs: Option<u64>,
    best_of: Option<u64>,
    suffix: Option<Vec<u8>>,
    stop_ids: Option<Vec<u32>>,
    stop: Option<StopStrings>,
}

/// An adapter or guide name: a string of 1 to [`MAX_NAME`] bytes.
fn name(r: &mut Reader<'_>) -> Result<Vec<u8>, Malformed> {
    let s = r.string()?;
    if s.is_empty() || s.len() > MAX_NAME {
        return Err(Malformed);
    }
    Ok(s)
}

/// **The `prompt` value**: one prompt (a string or a token-id array), or an array of prompts (its
/// first item is a string or an array). Returns the first prompt, and whether more follow (each
/// checked to be well-formed JSON).
fn prompt(r: &mut Reader<'_>, vocab: u32) -> Result<(Prompt, bool), Malformed> {
    let one = |r: &mut Reader<'_>| -> Result<Prompt, Malformed> {
        if r.peek() == Some(b'"') {
            r.string().map(Prompt::Text)
        } else {
            token_ids(r, vocab, usize::MAX).map(Prompt::Ids)
        }
    };
    if !matches!(r.first_item(), Some(b'"' | b'[')) {
        return one(r).map(|p| (p, false));
    }
    let mut first = None;
    let mut batch = false;
    r.array(|r| {
        if first.is_none() {
            first = Some(one(r)?);
        } else {
            batch = true;
            r.skip()?;
        }
        Ok::<(), Malformed>(())
    })?;
    first.map(|p| (p, batch)).ok_or(Malformed)
}

impl Fields {
    /// Reads the value of key `key` at `r`.
    fn member(
        &mut self,
        key: Vec<u8>,
        r: &mut Reader<'_>,
        vocab: u32,
        seen: &mut KeysRead,
        ignored: &mut Ignored,
    ) -> Result<(), Malformed> {
        // The keys vLLM types optional read `null` as their default (`nullable`); the others refuse
        // it.
        match key.as_slice() {
            b"prompt" => {
                seen.first("prompt")?;
                let (p, batch) = prompt(r, vocab)?;
                (self.prompt, self.batch) = (Some(p), batch);
            }
            b"max_tokens" => {
                seen.first("max_tokens")?;
                self.max_tokens = nullable(r, u32_value)?;
                self.limit_null |= self.max_tokens.is_none();
            }
            b"max_completion_tokens" => {
                seen.first("max_completion_tokens")?;
                self.max_completion = nullable(r, u32_value)?;
                self.limit_null |= self.max_completion.is_none();
            }
            b"stream" => {
                seen.first("stream")?;
                self.stream = nullable(r, Reader::bool)?;
            }
            b"include_stop_str_in_output" => {
                seen.first("include_stop_str_in_output")?;
                self.include_stop_str = Some(r.bool()?);
            }
            b"return_token_ids" => {
                seen.first("return_token_ids")?;
                self.return_ids = nullable(r, Reader::bool)?;
            }
            b"echo" => {
                seen.first("echo")?;
                self.echo = nullable(r, Reader::bool)?;
            }
            b"model" => {
                seen.first("model")?;
                self.model = nullable(r, Reader::string)?;
            }
            b"rid" => {
                seen.first("rid")?;
                let rid = r.string()?;
                if rid.len() > MAX_NAME {
                    return Err(Malformed);
                }
                self.rid = Some(rid);
            }
            b"suffix" => {
                seen.first("suffix")?;
                self.suffix = nullable(r, Reader::string)?;
            }
            b"temperature" => {
                seen.first("temperature")?;
                self.temperature = nullable(r, decimal_value)?;
            }
            b"seed" => {
                seen.first("seed")?;
                self.seed = nullable(r, u64_value)?;
            }
            b"logprobs" => {
                seen.first("logprobs")?;
                self.logprobs = nullable(r, u64_value)?;
            }
            b"best_of" => {
                seen.first("best_of")?;
                self.best_of = nullable(r, u64_value)?;
            }
            b"stop_token_ids" => {
                seen.first("stop_token_ids")?;
                self.stop_ids = nullable(r, |r| token_ids(r, vocab, MAX_STOP_TOKEN_IDS))?;
            }
            b"stop" => {
                seen.first("stop")?;
                self.stop = nullable(r, stop_strings)?;
            }
            b"adapter" | b"lora_adapter" => {
                seen.first("adapter")?;
                self.ext.adapter = Some(name(r)?);
            }
            b"guided_fsm" => {
                seen.first("guided_fsm")?;
                self.ext.guided_fsm = Some(name(r)?);
            }
            _ => {
                if !self.gen.read(&key, r, seen)? {
                    ignored.skip(&key, r)?;
                }
            }
        }
        Ok(())
    }

    /// The first key whose value this server does not serve: a batch of prompts, a shared key
    /// ([`Gen::unserved`]), then `best_of` other than 1, `echo` true, any `logprobs`, a non-empty
    /// `suffix`.
    fn unserved(&self) -> Option<Unserved> {
        if self.batch {
            Some(Unserved::Prompts)
        } else if let Some(u) = self.gen.unserved(self.stream == Some(true)) {
            Some(u)
        } else if self.best_of.is_some_and(|n| n != 1) {
            Some(Unserved::BestOf)
        } else if self.echo == Some(true) {
            Some(Unserved::Echo)
        } else if self.logprobs.is_some() {
            Some(Unserved::Logprobs)
        } else if self.suffix.as_ref().is_some_and(|s| !s.is_empty()) {
            Some(Unserved::Suffix)
        } else {
            None
        }
    }
}

/// **The completion body `body`**, its token ids below `vocab`: `Err` when it is malformed or out
/// of range (400).
pub fn completion(body: &[u8], vocab: u32) -> Result<Completion, Malformed> {
    let mut f = Fields::default();
    let mut seen = KeysRead::default();
    let mut ignored = Ignored::new();
    let mut r = Reader::new(body);
    r.object(|r, key| f.member(key, r, vocab, &mut seen, &mut ignored))?;
    r.end()?;
    let unserved = f.unserved();
    // `max_completion_tokens` wins over `max_tokens`; with neither, `null` means the rest of the
    // context.
    let sent = f.max_completion.or(f.max_tokens);
    let max_tokens_sent = sent.is_some() || f.limit_null;
    let max_tokens = if max_tokens_sent {
        sent
    } else {
        Some(DEFAULT_MAX_TOKENS)
    };
    let limit_ok = max_tokens.is_none_or(|n| n >= 1);
    let prompt = f.prompt.filter(|p| !p.is_empty()).ok_or(Malformed)?;
    if !limit_ok {
        return Err(Malformed);
    }
    if let Some(u) = unserved {
        return Ok(Completion::Unserved(u));
    }
    Ok(Completion::Served(Box::new(OpenAiRequest {
        prompt,
        max_tokens,
        max_tokens_sent,
        stream: f.stream == Some(true),
        ignore_eos: f.gen.ignore_eos == Some(true),
        own_text: f.gen.own_text,
        include_stop_str: f.include_stop_str == Some(true),
        include_usage: f.gen.include_usage(),
        return_token_ids: f.return_ids == Some(true),
        model: f.model,
        rid: f.rid,
        temperature: f.temperature,
        seed: f.seed,
        top_p: f.gen.top_p,
        top_k: f.gen.top_k,
        min_p: f.gen.min_p,
        ext: f.ext,
        stop_token_ids: f.stop_ids.unwrap_or_default(),
        stop: f.stop.unwrap_or_else(StopStrings::none),
        ignored,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::json::SkippedValue;

    fn parse(body: &str) -> Result<Completion, Malformed> {
        completion(body.as_bytes(), 1000)
    }

    fn req(body: &str) -> OpenAiRequest {
        match parse(body) {
            Ok(Completion::Served(r)) => *r,
            o => panic!("expected a served completion for {body}, got {o:?}"),
        }
    }

    /// **A key whose default only is served**: the default (and `null`, vLLM's `None`) is served as
    /// if the key were absent; any other value is refused naming the key. Malformed values refuse
    /// the body whatever the key.
    #[test]
    fn completion_keys_at_their_defaults_are_served_and_refused_by_name_otherwise() {
        let absent = req(r#"{"prompt":[1]}"#);
        for key in [
            r#""n":1"#,
            r#""n":null"#,
            r#""best_of":1"#,
            r#""best_of":null"#,
            r#""echo":false"#,
            r#""echo":null"#,
            r#""logprobs":null"#,
            r#""presence_penalty":0"#,
            r#""presence_penalty":-0.0"#,
            r#""frequency_penalty":0"#,
            r#""repetition_penalty":1"#,
            r#""repetition_penalty":1.00"#,
            r##""suffix":"""##,
            r#""suffix":null"#,
            r#""user":"u-1""#,
        ] {
            let r = req(&format!(r#"{{"prompt":[1],{key}}}"#));
            assert_eq!(
                (r.prompt.clone(), r.max_tokens, r.stop_token_ids.clone()),
                (
                    absent.prompt.clone(),
                    absent.max_tokens,
                    absent.stop_token_ids.clone()
                ),
                "{key}"
            );
        }
        for (key, why) in [
            (r#""n":2"#, Unserved::N),
            (r#""n":0"#, Unserved::N),
            (r#""best_of":2"#, Unserved::BestOf),
            (r#""echo":true"#, Unserved::Echo),
            (r#""logprobs":0"#, Unserved::Logprobs),
            (r#""logprobs":5"#, Unserved::Logprobs),
            (r#""presence_penalty":0.5"#, Unserved::PresencePenalty),
            (r#""frequency_penalty":-1"#, Unserved::FrequencyPenalty),
            (r#""repetition_penalty":1.1"#, Unserved::RepetitionPenalty),
            (r#""suffix":"x""#, Unserved::Suffix),
        ] {
            let body = format!(r#"{{"prompt":[1],{key}}}"#);
            assert_eq!(parse(&body), Ok(Completion::Unserved(why)), "{body}");
        }
        for body in [
            r#"{"prompt":[1],"n":1,"n":1}"#,
            r#"{"prompt":[1],"echo":"no"}"#,
            r#"{"prompt":[1],"logprobs":true}"#,
            r#"{"prompt":[1],"best_of":-1}"#,
            r#"{"prompt":[1],"suffix":7}"#,
            r#"{"prompt":[1],"echo":null,"echo":false}"#,
        ] {
            assert_eq!(parse(body), Err(Malformed), "{body}");
        }
    }

    /// **`max_completion_tokens` is `max_tokens`'s alias and wins when both are given**; `null` is
    /// the rest of the context, unless the other name gives a number; 16 when neither is given.
    /// Controls: 0, 2^32 and a repeated key refuse the body.
    #[test]
    fn max_completion_tokens_is_max_tokens_and_wins() {
        assert_eq!(
            req(r#"{"prompt":[1],"max_completion_tokens":5}"#).max_tokens,
            Some(5)
        );
        assert_eq!(
            req(r#"{"prompt":[1],"max_tokens":3,"max_completion_tokens":7}"#).max_tokens,
            Some(7)
        );
        assert_eq!(
            req(r#"{"prompt":[1],"max_completion_tokens":7,"max_tokens":3}"#).max_tokens,
            Some(7)
        );
        assert_eq!(
            req(r#"{"prompt":[1],"max_completion_tokens":null}"#).max_tokens,
            None
        );
        assert_eq!(
            req(r#"{"prompt":[1],"max_completion_tokens":null,"max_tokens":4}"#).max_tokens,
            Some(4)
        );
        assert_eq!(req(r#"{"prompt":[1],"max_tokens":3}"#).max_tokens, Some(3));
        assert_eq!(
            req(r#"{"prompt":[1]}"#).max_tokens,
            Some(DEFAULT_MAX_TOKENS)
        );
        for body in [
            r#"{"prompt":[1],"max_completion_tokens":0}"#,
            r#"{"prompt":[1],"max_completion_tokens":4294967296}"#,
            r#"{"prompt":[1],"max_completion_tokens":1,"max_completion_tokens":1}"#,
        ] {
            assert_eq!(parse(body), Err(Malformed), "{body}");
        }
    }

    /// **A request id is at most [`MAX_NAME`] bytes**: every event of a stream carries it.
    #[test]
    fn a_request_id_is_bounded() {
        let body = |n: usize| format!(r#"{{"prompt":[1],"rid":"{}"}}"#, "r".repeat(n));
        assert_eq!(req(&body(MAX_NAME)).rid.map(|r| r.len()), Some(MAX_NAME));
        assert_eq!(parse(&body(MAX_NAME + 1)), Err(Malformed));
    }

    /// **An unknown key is ignored and recorded** with what its value is (admission then refuses it
    /// by name unless it cannot change the reply). Controls: a malformed value, or a key that is
    /// not a string, refuses.
    #[test]
    fn unknown_completion_keys_are_ignored_and_recorded() {
        let r = req(
            r#"{"prompt":[1],"whatever":{"a":[1,2.5e3,"s"]},"logit_bias":{},"kv_transfer_params":{"x":1}}"#,
        );
        let seen: Vec<(String, SkippedValue)> = r
            .ignored
            .iter()
            .map(|(n, v)| (String::from_utf8_lossy(n).into_owned(), v))
            .collect();
        assert_eq!(
            seen,
            [
                ("whatever".into(), SkippedValue::Other),
                ("logit_bias".into(), SkippedValue::Blank),
                ("kv_transfer_params".into(), SkippedValue::Other)
            ]
        );
        assert_eq!(
            req(r#"{"prompt":[1]}"#).ignored.iter().count(),
            0,
            "no key ignored"
        );
        for body in [
            r#"{"prompt":[1],"whatever":[1,}"#,
            r#"{"prompt":[1],"whatever":tru}"#,
            r#"{"prompt":[1],"whatever"}"#,
            r#"{"prompt":[1],7:1}"#,
        ] {
            assert_eq!(parse(body), Err(Malformed), "{body}");
        }
    }

    /// **A prompt array of one prompt is that prompt**; more than one is refused naming `prompt`.
    /// Controls: a flat token-id array is one prompt; an empty or malformed element, or an id at
    /// the vocabulary size, refuses.
    #[test]
    fn a_prompt_array_of_one_is_served_and_of_more_refused() {
        assert_eq!(
            req(r#"{"prompt":["hello"]}"#).prompt,
            Prompt::Text(b"hello".to_vec())
        );
        assert_eq!(
            req(r#"{"prompt":[ "hi" ] }"#).prompt,
            Prompt::Text(b"hi".to_vec())
        );
        assert_eq!(
            req(r#"{"prompt":[[1,2,3]]}"#).prompt,
            Prompt::Ids(vec![1, 2, 3])
        );
        assert_eq!(
            req(r#"{"prompt":[1,2,3]}"#).prompt,
            Prompt::Ids(vec![1, 2, 3])
        );
        for body in [
            r#"{"prompt":["a","b"]}"#,
            r#"{"prompt":[[1],[2]]}"#,
            r#"{"prompt":["a",[2]]}"#,
        ] {
            assert_eq!(
                parse(body),
                Ok(Completion::Unserved(Unserved::Prompts)),
                "{body}"
            );
        }
        for body in [
            r#"{"prompt":[""]}"#,
            r#"{"prompt":[[]]}"#,
            r#"{"prompt":["a",]}"#,
            r#"{"prompt":["a"}"#,
            r#"{"prompt":[["a"]]}"#,
            r#"{"prompt":[[1000]]}"#,
            r#"{"prompt":["a" "b"]}"#,
        ] {
            assert_eq!(parse(body), Err(Malformed), "{body}");
        }
    }
}
