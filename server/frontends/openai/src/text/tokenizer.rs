//! **A model's `tokenizer.json`**: encode and decode through Hugging Face's `tokenizers` crate,
//! plus a table of each token's raw bytes for streaming.
use serde_json::Value;
use tokenizers::Tokenizer;

use super::kept_chats::{marks, Marks};
use super::TextError;

/// **How a tokenizer's decoder turns one token into bytes**, wherever the token stands. What a
/// decoder does only at the start of a sequence is its [`Lead`]; one that looks across tokens in
/// any other way is refused at load, since a streamed response could not match the decode of the
/// whole sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceBytes {
    /// GPT-2 byte-level BPE (DeepSeek, Qwen): each character stands for one byte
    /// (`bytes_to_unicode`); a token with a character outside that map (an added token such as
    /// `<｜User｜>`) is its own UTF-8 bytes.
    ByteLevel,
    /// SentencePiece-style BPE with byte fallback (Gemma): `<0xHH>` is the byte `HH`, and any other
    /// token is its text with `▁` read as a space.
    Spm,
    /// Metaspace (T5, older SentencePiece conversions): a token is its text with this character
    /// read as a space.
    Metaspace(char),
}

/// **What a decoder still drops at the start of a sequence's text**: nothing for most decoders, and
/// nothing once there is text. A SentencePiece-style tokenizer writes a space before the first word
/// of a text, and its decoder removes it again.
///
/// A response's text continues its prompt's: it is what the response's tokens add to the decode of
/// prompt and response together. So the prompt's tokens use up the drop
/// ([`TextTokenizer::lead_after`]), and a response keeps the space its first token starts with,
/// unless its prompt has no text (only a `<s>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Lead {
    /// Nothing.
    #[default]
    Kept,
    /// Each `char` in the first token (Metaspace, unless its `prepend_scheme` is `never`).
    FirstToken(char),
    /// Up to `left` bytes equal to `byte`, stopping at the first other byte (`Strip` after `Fuse`,
    /// as in Llama 2's tokenizer).
    Bytes {
        /// The byte dropped.
        byte: u8,
        /// How many may still be dropped.
        left: usize,
    },
}

/// One past the last character GPT-2's `bytes_to_unicode` uses (U+0100 plus 68 stand-ins).
const BYTE_CHARS: usize = 0x144;

/// GPT-2's `bytes_to_unicode` inverted: entry `c` is the byte character `c` stands for, if any.
/// Bytes `!..=~`, `¡..=¬` and `®..=ÿ` stand for themselves; the other 68 bytes, in increasing
/// order, are the characters U+0100 onward.
fn byte_table() -> [Option<u8>; BYTE_CHARS] {
    let printable = |b: u8| {
        (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b)
    };
    let mut table = [None; BYTE_CHARS];
    let mut next = 0x100;
    for b in 0..=u8::MAX {
        if printable(b) {
            table[usize::from(b)] = Some(b);
        } else {
            table[next] = Some(b);
            next += 1;
        }
    }
    table
}

/// The byte character `c` stands for under `table` ([`byte_table`]).
fn byte_of_char(table: &[Option<u8>; BYTE_CHARS], c: char) -> Option<u8> {
    table
        .get(usize::try_from(u32::from(c)).ok()?)
        .copied()
        .flatten()
}

/// The byte `<0xHH>` names, as Hugging Face's ByteFallback decoder reads it.
fn fallback_byte(token: &str) -> Option<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        u8::from_str_radix(token.get(3..5)?, 16).ok()
    } else {
        None
    }
}

/// `Strip` after `Fuse`: the start of the whole text loses up to `start` times `content`. `None`
/// when it also cuts the text's end (no token of a stream knows that it is the last) or drops a
/// character of more than one byte.
fn strip_lead(d: &Value) -> Option<Lead> {
    let count = |key: &str| {
        d.get(key)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    let content = d.get("content").and_then(Value::as_str)?;
    let &[byte] = content.as_bytes() else {
        return None;
    };
    match (count("start")?, count("stop")?) {
        (0, 0) => Some(Lead::Kept),
        (left, 0) => Some(Lead::Bytes { byte, left }),
        _ => None,
    }
}

/// Metaspace's character, and whether it is dropped from the first token: not when `prepend_scheme`
/// is `never`, which the older `add_prefix_space: false` also says.
fn metaspace(d: &Value) -> Option<(PieceBytes, Lead)> {
    let c = d
        .get("replacement")
        .and_then(Value::as_str)?
        .chars()
        .next()?;
    let never = d.get("prepend_scheme").and_then(Value::as_str) == Some("never")
        || d.get("add_prefix_space").and_then(Value::as_bool) == Some(false);
    Some((
        PieceBytes::Metaspace(c),
        if never {
            Lead::Kept
        } else {
            Lead::FirstToken(c)
        },
    ))
}

/// The per-token form of the decoder in `tokenizer.json`'s `decoder` field and what it drops at the
/// start of a text, or why it has no such form.
fn piece_bytes(decoder: &Value) -> Result<(PieceBytes, Lead), TextError> {
    let kind = |d: &Value| d.get("type").and_then(Value::as_str).map(str::to_owned);
    match kind(decoder).as_deref() {
        Some("ByteLevel") => return Ok((PieceBytes::ByteLevel, Lead::Kept)),
        Some("Metaspace") => {
            if let Some(form) = metaspace(decoder) {
                return Ok(form);
            }
        }
        Some("Sequence") => {
            let steps = decoder
                .get("decoders")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let space = steps.first().is_some_and(|d| {
                kind(d).as_deref() == Some("Replace")
                    && d.pointer("/pattern/String").and_then(Value::as_str) == Some("\u{2581}")
                    && d.get("content").and_then(Value::as_str) == Some(" ")
            });
            let kinds: Vec<Option<String>> = steps.iter().map(kind).collect();
            let kinds: Vec<&str> = kinds
                .iter()
                .map(|k| k.as_deref().unwrap_or_default())
                .collect();
            let lead = match (kinds.as_slice(), steps.last()) {
                (["Replace", "ByteFallback", "Fuse"], _) => Some(Lead::Kept),
                (["Replace", "ByteFallback", "Fuse", "Strip"], Some(strip)) => strip_lead(strip),
                _ => None,
            };
            if let (true, Some(lead)) = (space, lead) {
                return Ok((PieceBytes::Spm, lead));
            }
        }
        _ => {}
    }
    Err(TextError(format!("tokenizer decoder {decoder} has no per-token form (supported: ByteLevel; Metaspace; Replace(▁, space), ByteFallback, Fuse, and then Strip of one-byte characters at the start)")))
}

/// **A loaded `tokenizer.json`.** Encoding and whole-sequence decoding are Hugging Face's
/// `tokenizers` crate, so they match its Python binding id for id and byte for byte
/// (coral-openai-goldens checks it). Streaming uses the per-token byte table, whose concatenation
/// over a sequence is the sequence's decode before its [`Lead`] is dropped.
pub struct TextTokenizer {
    pub(super) inner: Tokenizer,
    /// The added tokens at which a chat's text can be cut and encoded in parts
    /// ([`super::KeptChats`]).
    pub(super) marks: Marks,
    /// Every token's bytes, end to end: token `id`'s are `bytes[ends[id - 1]..ends[id]]` (from 0
    /// for id 0).
    bytes: Vec<u8>,
    ends: Vec<usize>,
    /// What the decoder drops at the start of a sequence's text.
    lead: Lead,
    /// Whether token `id` is a special added token (`<bos>`, `<|im_end|>`), which a response's text
    /// leaves out.
    special: Vec<bool>,
}

impl std::fmt::Debug for TextTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextTokenizer")
            .field("tokens", &self.ends.len())
            .finish_non_exhaustive()
    }
}

impl TextTokenizer {
    /// Loads a `tokenizer.json` from its bytes. Fails when the file does not parse or its decoder
    /// has no per-token form.
    pub fn from_json(json: &[u8]) -> Result<Self, TextError> {
        let inner =
            Tokenizer::from_bytes(json).map_err(|e| TextError(format!("tokenizer.json: {e}")))?;
        let doc: Value =
            serde_json::from_slice(json).map_err(|e| TextError(format!("tokenizer.json: {e}")))?;
        let (form, lead) = piece_bytes(doc.get("decoder").unwrap_or(&Value::Null))?;
        let count = inner
            .get_vocab(true)
            .values()
            .max()
            .map_or(0, |&m| m as usize + 1);
        let added = inner.get_added_tokens_decoder();
        let marks = marks(&doc, &inner);
        let table = byte_table();
        let (mut bytes, mut ends, mut special) = (
            Vec::new(),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
        );
        for id in 0..count {
            let id32 = u32::try_from(id)
                .map_err(|_| TextError("tokenizer.json: more than 2^32 tokens".into()))?;
            if let Some(token) = inner.id_to_token(id32) {
                match form {
                    PieceBytes::ByteLevel => {
                        match token
                            .chars()
                            .map(|c| byte_of_char(&table, c))
                            .collect::<Option<Vec<u8>>>()
                        {
                            Some(b) => bytes.extend_from_slice(&b),
                            None => bytes.extend_from_slice(token.as_bytes()),
                        }
                    }
                    PieceBytes::Spm => match fallback_byte(&token) {
                        Some(b) => bytes.push(b),
                        None => bytes.extend_from_slice(token.replace('\u{2581}', " ").as_bytes()),
                    },
                    PieceBytes::Metaspace(c) => {
                        bytes.extend_from_slice(token.replace(c, " ").as_bytes())
                    }
                }
            }
            ends.push(bytes.len());
            special.push(added.get(&id32).is_some_and(|t| t.special));
        }
        Ok(TextTokenizer {
            inner,
            marks,
            bytes,
            ends,
            lead,
            special,
        })
    }

    /// **The tokenizer's end-of-sequence token id**: `tokenizer_config`'s `eos_token` (a string, or
    /// an object with `content`), as transformers' `tokenizer.eos_token_id` gives it: `None` when
    /// the config names none or the tokenizer does not hold the name. Of the tokens that stop a
    /// request, vLLM reports `stop_reason` null only for this one.
    pub fn eos_id(&self, tokenizer_config: &[u8]) -> Result<Option<u32>, TextError> {
        let cfg: Value = serde_json::from_slice(tokenizer_config)
            .map_err(|e| TextError(format!("tokenizer_config.json: {e}")))?;
        let name = match cfg.get("eos_token") {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::String(s)) => s.as_str(),
            Some(v) => v.get("content").and_then(Value::as_str).ok_or_else(|| {
                TextError(format!(
                    "tokenizer_config.json: eos_token {v} has no content"
                ))
            })?,
        };
        Ok(self.inner.token_to_id(name))
    }

    /// The ids of `text`, as Hugging Face's `Tokenizer.encode(text, add_special_tokens=...)` gives
    /// them. With `add_special_tokens`, the post-processor adds its specials (Gemma's `<bos>`); a
    /// special token written in the text (`<|im_end|>`) is that token, as in Hugging Face.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TextError> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| TextError(format!("encode: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// The text of `ids`, as Hugging Face's `Tokenizer.decode(ids, skip_special_tokens=...)` gives
    /// it.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, TextError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TextError(format!("decode: {e}")))
    }

    /// Token `id`'s bytes (special tokens included), or `None` for an id outside the vocabulary.
    /// The bytes may end inside a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let id = usize::try_from(id).ok()?;
        let end = *self.ends.get(id)?;
        let start = if id == 0 { 0 } else { *self.ends.get(id - 1)? };
        self.bytes.get(start..end)
    }

    /// **The longest token's bytes** (special tokens included, as their text): the most bytes of
    /// input one token stands for after normalization.
    pub fn longest_token(&self) -> usize {
        self.ends
            .iter()
            .scan(0, |start, &end| Some(end - std::mem::replace(start, end)))
            .max()
            .unwrap_or(0)
    }

    /// Whether token `id` is a special added token.
    pub fn is_special(&self, id: u32) -> bool {
        usize::try_from(id)
            .ok()
            .and_then(|i| self.special.get(i))
            .copied()
            .unwrap_or(false)
    }

    /// How many token ids the tokenizer knows (one past the largest).
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether the tokenizer knows no token.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// **A text prompt's ids**: `text` encoded with the special tokens added, as a completion
    /// request's prompt is in vLLM; `None` when it does not encode or encodes to nothing.
    ///
    /// The specials added are exactly the ones `tokenizer.json`'s post-processor adds (Gemma 3's
    /// and Llama 3.1's add a BOS; DeepSeek-V2's and Qwen's add none). `tokenizer_config.json`'s
    /// `add_bos_token` and `add_eos_token` are not applied, as in transformers 5 (which drops them
    /// when `tokenizer.json` exists) and vLLM 0.34 on it: a DeepSeek-V2-Lite prompt has no BOS
    /// there and here. transformers 4 rebuilt the post-processor from those flags, so its
    /// DeepSeek-V2 and V3 prompts start with a BOS that vLLM 0.34's do not (golden test
    /// `deepseek_completion_prompts_follow_vllm_not_add_bos_token`).
    pub fn prompt(&self, text: &str) -> Option<Vec<u32>> {
        self.encode(text, true).ok().filter(|ids| !ids.is_empty())
    }

    /// **A rendered chat prompt's ids** ([`super::ChatTemplate::render`]'s text): encoded without
    /// adding special tokens, as vLLM encodes a chat prompt, since the template already wrote them.
    /// Encoding it with [`TextTokenizer::prompt`] instead would put a second BOS in front of a
    /// Gemma prompt. `None` when it does not encode or encodes to nothing.
    pub fn chat_prompt(&self, rendered: &str) -> Option<Vec<u32>> {
        self.encode(rendered, false)
            .ok()
            .filter(|ids| !ids.is_empty())
    }

    /// **What is still dropped from the text that follows `prompt`** (specials skipped, as in the
    /// response): the state a response starts [`TextTokenizer::push_next`] with.
    pub fn lead_after(&self, prompt: &[u32]) -> Lead {
        let mut lead = self.lead;
        let mut dropped = Vec::new();
        for &id in prompt {
            if lead == Lead::Kept {
                break;
            }
            dropped.clear();
            self.push_next(id, &mut lead, &mut dropped);
        }
        lead
    }

    /// **Appends the bytes token `id` adds to a text whose start still loses `lead`**, and reduces
    /// `lead` by what the token used up. Once `lead` is [`Lead::Kept`], this is
    /// [`TextTokenizer::push_bytes`].
    pub fn push_next(&self, id: u32, lead: &mut Lead, out: &mut Vec<u8>) {
        match *lead {
            Lead::Kept => self.push_bytes(id, out),
            // A special token and an id the tokenizer does not know are left out before decoding,
            // so neither is first.
            Lead::FirstToken(c) => {
                if let Some(token) = self.inner.id_to_token(id).filter(|_| !self.is_special(id)) {
                    out.extend_from_slice(token.replace(c, "").as_bytes());
                    *lead = Lead::Kept;
                }
            }
            Lead::Bytes { byte, left } => {
                let mut piece = Vec::new();
                self.push_bytes(id, &mut piece);
                let cut = piece.iter().take(left).take_while(|&&b| b == byte).count();
                let rest = piece.get(cut..).unwrap_or_default();
                out.extend_from_slice(rest);
                *lead = if rest.is_empty() && cut < left {
                    Lead::Bytes {
                        byte,
                        left: left - cut,
                    }
                } else {
                    Lead::Kept
                };
            }
        }
    }

    /// **Appends the bytes token `id` adds to a response's text** after other text
    /// ([`TextTokenizer::push_next`] is for a text's start). Special tokens add nothing, as with
    /// vLLM's default `skip_special_tokens = true`, and neither does an id outside the vocabulary
    /// (a model's padded embedding rows).
    pub fn push_bytes(&self, id: u32, out: &mut Vec<u8>) {
        if !self.is_special(id) {
            out.extend_from_slice(self.token_bytes(id).unwrap_or_default());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_table_is_gpt2s() {
        let t = byte_table();
        assert_eq!(byte_of_char(&t, '!'), Some(b'!'));
        assert_eq!(byte_of_char(&t, '\u{0100}'), Some(0x00));
        assert_eq!(byte_of_char(&t, '\u{0120}'), Some(b' '));
        assert_eq!(byte_of_char(&t, '\u{010A}'), Some(b'\n'));
        assert_eq!(byte_of_char(&t, '\u{0143}'), Some(0xAD));
        assert_eq!(byte_of_char(&t, '\u{0144}'), None);
        let all: std::collections::BTreeSet<u8> = (0u32..0x200)
            .filter_map(char::from_u32)
            .filter_map(|c| byte_of_char(&t, c))
            .collect();
        assert_eq!(all.len(), 256);
    }

    #[test]
    fn fallback_bytes() {
        assert_eq!(fallback_byte("<0x0A>"), Some(0x0A));
        assert_eq!(fallback_byte("<0xF0>"), Some(0xF0));
        assert_eq!(fallback_byte("<0xG0>"), None);
        assert_eq!(fallback_byte("<0x0A"), None);
    }

    #[test]
    fn unsupported_decoders_are_refused() {
        let form = |json: &str| piece_bytes(&serde_json::from_str(json).expect("JSON"));
        let strip = |content: &str, start: u32, stop: u32| form(&llama2(content, start, stop));
        assert_eq!(
            strip(" ", 1, 0),
            Ok((
                PieceBytes::Spm,
                Lead::Bytes {
                    byte: b' ',
                    left: 1
                }
            ))
        );
        assert_eq!(strip(" ", 0, 0), Ok((PieceBytes::Spm, Lead::Kept)));
        assert!(strip(" ", 1, 1).is_err(), "a cut at the text's end");
        assert!(
            strip("\u{2581}", 1, 0).is_err(),
            "a character of three bytes"
        );
        assert!(
            form(r#"{"type":"Strip","content":" ","start":1,"stop":0}"#).is_err(),
            "a strip of every token"
        );
        assert!(form(r#"{"type":"Metaspace"}"#).is_err(), "no replacement");
        assert!(piece_bytes(&Value::Null).is_err());
        assert_eq!(
            form(r#"{"type":"ByteLevel"}"#),
            Ok((PieceBytes::ByteLevel, Lead::Kept))
        );
    }

    /// Llama 2's decoder, with this `Strip`.
    fn llama2(content: &str, start: u32, stop: u32) -> String {
        format!(
            r#"{{"type":"Sequence","decoders":[{{"type":"Replace","pattern":{{"String":"▁"}},"content":" "}},
                {{"type":"ByteFallback"}},{{"type":"Fuse"}},
                {{"type":"Strip","content":"{content}","start":{start},"stop":{stop}}}]}}"#
        )
    }

    /// A tokenizer whose token `k` is `TOKENS[k]`, token 0 special, with decoder `decoder`.
    fn tokenizer(decoder: &str) -> TextTokenizer {
        let vocab: Vec<String> = TOKENS
            .iter()
            .enumerate()
            .map(|(id, t)| format!(r#""{t}":{id}"#))
            .collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"normalizer":null,"pre_tokenizer":null,
                "post_processor":null,"added_tokens":[{{"id":0,"content":"<s>","single_word":false,"lstrip":false,
                "rstrip":false,"normalized":false,"special":true}}],"decoder":{decoder},
                "model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"!"}}}}"#,
            vocab.join(",")
        );
        TextTokenizer::from_json(json.as_bytes()).expect("loads")
    }

    const TOKENS: [&str; 10] = [
        "<s>",
        "\u{2581}hello",
        "\u{2581}world",
        "\u{2581}",
        "\u{2581}\u{2581}",
        "a\u{2581}b",
        "!",
        "<0x20>",
        "<0x41>",
        " c",
    ];

    const METASPACE: &str =
        "{\"type\":\"Metaspace\",\"replacement\":\"\u{2581}\",\"prepend_scheme\":\"always\",\"split\":true}";
    const METASPACE_NEVER: &str =
        "{\"type\":\"Metaspace\",\"replacement\":\"\u{2581}\",\"prepend_scheme\":\"never\",\"split\":true}";

    /// The text of `ids` after `prompt`, streamed.
    fn streamed(t: &TextTokenizer, prompt: &[u32], ids: &[u32]) -> String {
        let (mut lead, mut out) = (t.lead_after(prompt), Vec::new());
        for &id in ids {
            t.push_next(id, &mut lead, &mut out);
        }
        String::from_utf8(out).expect("UTF-8")
    }

    /// **Metaspace and Strip decode as Hugging Face's do**, worked out by hand from the decoders'
    /// rules and held to the `tokenizers` crate's own decode: Metaspace drops every `▁` of the
    /// first token, Llama 2's Strip one space of the whole text (a `<0x20>` byte too).
    #[test]
    fn metaspace_and_strip_goldens() {
        let strip = llama2(" ", 1, 0);
        for (decoder, ids, want) in [
            (METASPACE, &[1, 2, 6][..], "hello world!"),
            (METASPACE, &[0, 1, 2], "hello world"),
            (METASPACE, &[4, 1], " hello"),
            (METASPACE, &[5, 5], "aba b"),
            (METASPACE, &[9, 7], " c<0x20>"),
            (METASPACE_NEVER, &[1, 2], " hello world"),
            (&strip, &[1, 2, 6], "hello world!"),
            (&strip, &[0, 1, 2], "hello world"),
            (&strip, &[4, 1], "  hello"),
            (&strip, &[3, 1], " hello"),
            (&strip, &[5, 5], "a ba b"),
            (&strip, &[7, 8, 7], "A "),
        ] {
            let t = tokenizer(decoder);
            assert_eq!(
                t.decode(ids, true).expect("decodes"),
                want,
                "{decoder} {ids:?}: the library"
            );
            assert_eq!(streamed(&t, &[], ids), want, "{decoder} {ids:?}: streamed");
        }
    }

    /// **A response's text continues its prompt's**: the space before its first word is kept when
    /// the prompt has text and dropped when the prompt is `<s>` alone. Then, for every prompt and
    /// response of up to 2 tokens each, the response's text is what it adds to the library's decode
    /// of the two together.
    #[test]
    fn a_response_continues_its_prompts_text() {
        for decoder in [
            METASPACE,
            METASPACE_NEVER,
            &llama2(" ", 1, 0),
            &llama2(" ", 3, 0),
        ] {
            let t = tokenizer(decoder);
            assert_eq!(streamed(&t, &[0, 1], &[2]), " world", "{decoder}");
            let first = if decoder == METASPACE_NEVER {
                " world"
            } else {
                "world"
            };
            assert_eq!(streamed(&t, &[0], &[2]), first, "{decoder}");
            let n = u32::try_from(TOKENS.len()).expect("a small count");
            for (p, r) in (0..=2u32).flat_map(|p| (0..=2u32).map(move |r| (p, r))) {
                for k in 0..n.pow(p + r) {
                    let ids: Vec<u32> = (0..p + r).map(|i| k / n.pow(i) % n).collect();
                    let (prompt, response) =
                        ids.split_at(usize::try_from(p).expect("a small count"));
                    let text = |ids: &[u32]| t.decode(ids, true).expect("decodes");
                    assert_eq!(
                        text(prompt) + &streamed(&t, prompt, response),
                        text(&ids),
                        "{decoder} {prompt:?} {response:?}"
                    );
                }
            }
        }
    }
}
