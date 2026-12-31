//! **The served model, as admission reads it**: what the engine reports ([`ModelInfo`]: the served
//! name, the decode table and the number of places, or positions, a request may take), the decode
//! rule that the composition root tells this frontend to serve ([`DecodeRule`]), and the
//! checkpoint's text files. The files are read once, when the server starts, and every request
//! shares them unchanged. [`ServedModel`] also keeps recent chats with their tokens ([`KeptChats`])
//! to save encoding time; no answer depends on them.
//!
//! The limits come from the engine. Requests go to the first rule of the decode table that has the
//! served rule's id (its index is the request's `rule`). The vocabulary size comes from that rule's
//! words, read by the rule's own reader. A request may fill at most `max_request_tokens`
//! positions, which is also the length that a budget of "the rest of the context" fills.
//!
//! The load fails, naming what differs, when the table has no such rule, when the rule's words name
//! no vocabulary, or when `config.json` disagrees: its `vocab_size` must equal the rule's
//! vocabulary, and its `max_position_embeddings` must be at least `max_request_tokens` (a
//! deployment may serve shorter requests than the model could, never longer). Both are read
//! from the `text_config` object when there is one, as transformers' `get_text_config` reads a
//! multimodal model, else from the top level. The engine checks its own limits again and refuses a
//! request that does not fit its places (`SubmitErrorWire::TooLarge`).
//!
//! The stop set is the checkpoint's end tokens, in this order and without repeats:
//! 1. the tokenizer's end token (`tokenizer_config.json`'s `eos_token`, found in `tokenizer.json`);
//! 2. `config.json`'s `eos_token_id` (from the same object as above);
//! 3. `generation_config.json`'s `eos_token_id`.
//!
//! Each `eos_token_id` is an integer, a list of integers, or `null`. An end token at or past the
//! vocabulary size fails the load: the engine would refuse every request carrying it.
//!
//! The sampling defaults are `generation_config.json`'s `temperature`, `top_p`, `top_k` and
//! `min_p`, as vLLM 0.34's default `--generation-config auto` reads them: each applies when a
//! request leaves its key out (or sends `null`). No file means vLLM's fixed defaults. A default
//! this server cannot apply fails the load, naming the key: one outside its range (`top_p` in
//! `(0, 1]`, `min_p` in `[0, 1]`, a non-negative temperature, `top_k` of `-1` or more), a
//! `repetition_penalty` other than 1 (penalties are not served), or a `max_new_tokens` (not applied
//! here), so a request that leaves a key out is never sampled differently from vLLM without notice.

use coral_runtime_requests::ModelInfo;

/// **The decode rule this frontend serves**, as the composition root names it: the rule's
/// registered id, the rule's own reader of the vocabulary its words name, and what it makes of a
/// request's settings. The frontend depends on no decode crate and reads no word by position.
#[derive(Clone, Copy, Debug)]
pub struct DecodeRule {
    /// The rule's registered id (for example `coral/sample-one`).
    pub id: &'static str,
    /// The vocabulary the rule's words name, or `None` for words the rule does not take.
    pub vocab: fn(&[u64]) -> Option<u32>,
    /// The parameters of a request, how long its answer is and what ends it, from the rule's words
    /// and from what the client asked for. It refuses by its name what the rule cannot do.
    pub settings: fn(&[u64], ClientSettings<'_>) -> Result<RuleSettings, RefusedRequest>,
}

use super::{ClientSettings, RefusedRequest, RuleSettings};
use crate::parse::json::{signed_decimal, uint, Decimal, Malformed, Reader};
use crate::picture::PictureForm;
use crate::text::{ChatTemplate, KeptChats, TextError, TextTokenizer};

/// The checkpoint's text files, as bytes. Only `config.json` is required: a model without a
/// tokenizer serves token-id prompts only, and one without a chat template refuses chat requests.
#[derive(Clone, Debug, Default)]
pub struct TextFiles {
    /// `tokenizer.json`.
    pub tokenizer: Option<Vec<u8>>,
    /// `tokenizer_config.json`.
    pub tokenizer_config: Option<Vec<u8>>,
    /// `config.json`.
    pub config: Vec<u8>,
    /// `generation_config.json`.
    pub generation_config: Option<Vec<u8>>,
    /// `chat_template.jinja`, which takes precedence over the `chat_template` in
    /// `tokenizer_config.json`. Without a `tokenizer_config.json` it is not read and the model has
    /// no template.
    pub chat_template: Option<String>,
}

/// **Why the served model's text files do not load.**
#[derive(Debug)]
pub enum TextLoadError {
    /// The tokenizer or the chat template does not load.
    Text(TextError),
    /// `config.json` or `generation_config.json` is not JSON, a value is of the wrong kind, or
    /// `config.json` has no `vocab_size` or `max_position_embeddings`.
    Config(&'static str),
    /// An end token at or past the vocabulary size.
    EndPastVocab(u32),
    /// The deployment's decode table has no rule with the served rule's id.
    NoRule {
        /// The served rule's id.
        wanted: &'static str,
        /// The ids the table holds, in order.
        held: Vec<String>,
    },
    /// The served rule's reader finds no vocabulary in the rule's words. Holds the rule's id.
    RuleWords(&'static str),
    /// `config.json` disagrees with the engine: the field, its value there, and the engine's.
    Disagrees {
        /// `vocab_size` (must equal the rule's vocabulary) or `max_position_embeddings` (must be at
        /// least the engine's places).
        field: &'static str,
        /// The value in `config.json`.
        config: u64,
        /// The engine's.
        engine: u64,
    },
    /// A `generation_config.json` key this server cannot apply as a default, by name: a sampling
    /// default out of range, a `repetition_penalty` other than 1, or a `max_new_tokens`.
    Default(&'static str),
    /// The tokenizer has no single token for a picture's place, or there is no tokenizer. Holds the
    /// text that such a token must have ([`PictureForm::place`]).
    PictureToken(&'static str),
    /// The model takes pictures, but its tokenizer has ids past the model's vocabulary, where an id
    /// stands for a picture's place.
    TokenPastVocab {
        /// How many ids the tokenizer has: one past its largest.
        tokens: usize,
        /// The model's vocabulary.
        vocab: u32,
    },
}

impl std::fmt::Display for TextLoadError {
    /// Which file failed and why, for an operator.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TextLoadError::Text(e) => write!(f, "the tokenizer or chat template does not load: {e}"),
            TextLoadError::Config(m) if m.ends_with(".json") => {
                write!(f, "{m} does not load: not JSON, or a value of the wrong kind")
            }
            TextLoadError::Config(m) => f.write_str(m),
            TextLoadError::EndPastVocab(id) => {
                write!(f, "end token {id} (tokenizer_config.json, config.json or generation_config.json) is past the vocabulary")
            }
            TextLoadError::NoRule { wanted, held } => {
                write!(f, "the deployment's decode table has no {wanted} rule: it holds [{}]", held.join(", "))
            }
            TextLoadError::RuleWords(id) => write!(f, "the deployment's {id} rule has words that name no vocabulary"),
            TextLoadError::Disagrees { field: "vocab_size", config, engine } => {
                write!(f, "config.json's vocab_size is {config}, the served rule's vocabulary {engine}")
            }
            TextLoadError::Disagrees { field, config, engine } => {
                write!(f, "config.json's {field} is {config}, below the {engine} places a request may take")
            }
            TextLoadError::Default(key) => write!(
                f,
                "generation_config.json: the default `{key}` cannot be applied (out of range, or not served by this server)"
            ),
            TextLoadError::TokenPastVocab { tokens, vocab } => write!(
                f,
                "the tokenizer has {tokens} tokens and the model {vocab}: a token past the model's stands for a picture's place"
            ),
            TextLoadError::PictureToken(token) => write!(f, "the tokenizer has no token {token} for a picture's places"),
        }
    }
}

impl std::error::Error for TextLoadError {}

/// **The model's sampling defaults** (`generation_config.json`): each applies when a request leaves
/// its key out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplingDefaults {
    /// `temperature`.
    pub temperature: Option<Decimal>,
    /// `top_p`, in `(0, 1]`.
    pub top_p: Option<Decimal>,
    /// `top_k` (0: all tokens; the file's `-1` reads as 0).
    pub top_k: Option<u32>,
    /// `min_p`, in `[0, 1]`.
    pub min_p: Option<Decimal>,
}

/// **The served model**: its name, limits, stop set, tokenizer and chat template.
pub struct ServedModel {
    name: Vec<u8>,
    rule: u64,
    /// What the rule makes of a request's settings, and the rule's words, which it reads.
    settings: fn(&[u64], ClientSettings<'_>) -> Result<RuleSettings, RefusedRequest>,
    rule_words: Vec<u64>,
    vocab: u32,
    max_request_tokens: u32,
    stop_set: Vec<u32>,
    eos: Option<u32>,
    defaults: SamplingDefaults,
    tokenizer: Option<TextTokenizer>,
    template: Option<ChatTemplate>,
    chats: KeptChats,
    owner: Vec<u8>,
    /// How the model takes pictures, with the token id of a place; `None` when it takes none.
    pictures: Option<(PictureForm, u32)>,
}

impl std::fmt::Debug for ServedModel {
    // The tokenizer and template show only whether they are there.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServedModel")
            .field("name", &String::from_utf8_lossy(&self.name))
            .field("rule", &self.rule)
            .field("vocab", &self.vocab)
            .field("max_request_tokens", &self.max_request_tokens)
            .field("stop_set", &self.stop_set)
            .field("eos", &self.eos)
            .field("defaults", &self.defaults)
            .field("tokenizer", &self.tokenizer.is_some())
            .field("template", &self.template.is_some())
            .finish()
    }
}

impl ServedModel {
    /// Loads the served model from what the engine reports, the rule this frontend serves and the
    /// checkpoint's text files.
    pub fn load(
        info: &ModelInfo,
        files: &TextFiles,
        served: DecodeRule,
    ) -> Result<ServedModel, TextLoadError> {
        let Some(rule) = info.rules.iter().position(|r| r.id == served.id) else {
            let held = info.rules.iter().map(|r| r.id.clone()).collect();
            return Err(TextLoadError::NoRule {
                wanted: served.id,
                held,
            });
        };
        let vocab =
            (served.vocab)(&info.rules[rule].words).ok_or(TextLoadError::RuleWords(served.id))?;
        let model = config_model(&files.config).map_err(TextLoadError::Config)?;
        if model.vocab != vocab {
            let (config, engine) = (u64::from(model.vocab), u64::from(vocab));
            return Err(TextLoadError::Disagrees {
                field: "vocab_size",
                config,
                engine,
            });
        }
        if u64::from(model.max_request_tokens) < info.max_request_tokens {
            let (config, engine) = (u64::from(model.max_request_tokens), info.max_request_tokens);
            return Err(TextLoadError::Disagrees {
                field: "max_position_embeddings",
                config,
                engine,
            });
        }
        let tokenizer = files
            .tokenizer
            .as_deref()
            .map(TextTokenizer::from_json)
            .transpose()
            .map_err(TextLoadError::Text)?;
        let eos = match (&tokenizer, files.tokenizer_config.as_deref()) {
            (Some(t), Some(cfg)) => t.eos_id(cfg).map_err(TextLoadError::Text)?,
            _ => None,
        };
        // Without `tokenizer_config.json` there is no template in it and no special token, and
        // `chat_template.jinja` still counts.
        let config = files.tokenizer_config.as_deref().unwrap_or(b"{}");
        let template = ChatTemplate::from_hf(config, files.chat_template.as_deref())
            .map_err(TextLoadError::Text)?;
        let mut stop_set = Vec::new();
        let mut add = |id: u32| {
            if !stop_set.contains(&id) {
                stop_set.push(id);
            }
        };
        eos.into_iter().for_each(&mut add);
        model.ends.iter().copied().for_each(&mut add);
        let mut defaults = SamplingDefaults::default();
        if let Some(g) = files.generation_config.as_deref() {
            let (ids, d) = generation(g).map_err(|e| match e {
                GenErr::Malformed => TextLoadError::Config("generation_config.json"),
                GenErr::Default(key) => TextLoadError::Default(key),
            })?;
            ids.into_iter().for_each(&mut add);
            defaults = d;
        }
        let max_request_tokens =
            u32::try_from(info.max_request_tokens).unwrap_or(model.max_request_tokens);
        if let Some(&past) = stop_set.iter().find(|&&id| id >= vocab) {
            return Err(TextLoadError::EndPastVocab(past));
        }
        Ok(ServedModel {
            name: info.name.clone(),
            rule: u64::try_from(rule).unwrap_or(u64::MAX),
            settings: served.settings,
            rule_words: info.rules[rule].words.clone(),
            vocab,
            max_request_tokens,
            stop_set,
            eos,
            defaults,
            tokenizer,
            template,
            chats: KeptChats::default(),
            owner: b"coral".to_vec(),
            pictures: None,
        })
    }

    /// The same model, listed by `GET /v1/models` as owned by `owner` ("coral" unless set).
    pub fn with_owner(self, owner: &[u8]) -> Self {
        ServedModel {
            owner: owner.to_vec(),
            ..self
        }
    }

    /// The same model, taking pictures as `form` says; `None`: it takes none, as after
    /// [`ServedModel::load`]. Fails when the tokenizer has no single token for a place, or has ids
    /// past the model's vocabulary: in the engine's prompt such an id names a row of a picture.
    pub fn with_pictures(self, form: Option<PictureForm>) -> Result<Self, TextLoadError> {
        let tokens = self.tokenizer.as_ref().map_or(0, TextTokenizer::len);
        if form.is_some() && tokens > self.vocab as usize {
            return Err(TextLoadError::TokenPastVocab {
                tokens,
                vocab: self.vocab,
            });
        }
        let place = |form: PictureForm| {
            let tokenizer = self.tokenizer.as_ref();
            let ids = tokenizer
                .and_then(|t| t.encode(form.place, false).ok())
                .unwrap_or_default();
            // Text that the tokenizer does not know may also encode to one token, the unknown
            // token, so the token's bytes are compared too.
            match (tokenizer, &ids[..]) {
                (Some(t), &[id]) if t.token_bytes(id) == Some(form.place.as_bytes()) => {
                    Ok((form, id))
                }
                _ => Err(TextLoadError::PictureToken(form.place)),
            }
        };
        let pictures = form.map(place).transpose()?;
        // A template that reads a message's content as a string gets the mark in the text.
        let template = match form {
            Some(form) => self.template.map(|t| t.with_image_placeholder(form.start)),
            None => self.template,
        };
        Ok(ServedModel {
            pictures,
            template,
            ..self
        })
    }

    /// How the model takes pictures, with the token id of a place; `None` when it takes none. The
    /// text of a chat without pictures may contain that token. It is an ordinary token there,
    /// because the engine's prompt marks a picture's places with ids past the vocabulary.
    pub fn pictures(&self) -> Option<&(PictureForm, u32)> {
        self.pictures.as_ref()
    }

    /// Who `GET /v1/models` says owns the model.
    pub fn owner(&self) -> &[u8] {
        &self.owner
    }

    /// The served model's name, as the deployment gives it.
    pub fn name(&self) -> &[u8] {
        &self.name
    }

    /// The decode rule every request names: its place in the deployment's table.
    pub fn rule(&self) -> u64 {
        self.rule
    }

    /// What the served rule makes of what a client asked for.
    pub(super) fn settings(
        &self,
        asked: ClientSettings<'_>,
    ) -> Result<RuleSettings, RefusedRequest> {
        (self.settings)(&self.rule_words, asked)
    }

    /// The vocabulary size: token ids are below it.
    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    /// The most positions a request may take, prompt and output together: the engine's places,
    /// which may be fewer than the model's context length.
    pub fn max_request_tokens(&self) -> u32 {
        self.max_request_tokens
    }

    /// The checkpoint's end tokens, in stop-set order.
    pub fn stop_set(&self) -> &[u32] {
        &self.stop_set
    }

    /// The tokenizer's end token: a reply that ends on it has no stop reason (vLLM's `stop_reason`
    /// null).
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// The model's sampling defaults, for the keys a request leaves out.
    pub fn defaults(&self) -> &SamplingDefaults {
        &self.defaults
    }

    /// The tokenizer, when the checkpoint has one.
    pub fn tokenizer(&self) -> Option<&TextTokenizer> {
        self.tokenizer.as_ref()
    }

    /// The recent chats, with their tokens.
    pub fn chats(&self) -> &KeptChats {
        &self.chats
    }

    /// The chat template, when the checkpoint has one.
    pub fn template(&self) -> Option<&ChatTemplate> {
        self.template.as_ref()
    }
}

/// What `config.json` says of the text model.
struct ModelConfig {
    ends: Vec<u32>,
    vocab: u32,
    max_request_tokens: u32,
}

/// `config.json`'s end tokens, vocabulary size and context length, from its `text_config` object
/// when it has one, else from the top level.
fn config_model(json: &[u8]) -> Result<ModelConfig, &'static str> {
    let malformed = |_: Malformed| "config.json";
    let (mut top, mut text) = (ConfigFields::default(), None);
    let mut r = Reader::new(json);
    r.object(|r, key| match key.as_slice() {
        b"text_config" if r.peek() == Some(b'{') => {
            let mut t = ConfigFields::default();
            r.object(|r, key| t.read(&key, r))?;
            text = Some(t);
            Ok(())
        }
        _ => top.read(&key, r),
    })
    .map_err(malformed)?;
    r.end().map_err(malformed)?;
    let f = text.unwrap_or(top);
    Ok(ModelConfig {
        ends: f.ends,
        vocab: f.vocab.ok_or("config.json has no vocab_size")?,
        max_request_tokens: f
            .max_request_tokens
            .ok_or("config.json has no max_position_embeddings")?,
    })
}

/// The fields of one `config.json` object this server reads.
#[derive(Default)]
struct ConfigFields {
    ends: Vec<u32>,
    vocab: Option<u32>,
    max_request_tokens: Option<u32>,
}

impl ConfigFields {
    /// Reads `key`'s value if it is one of the fields, else skips it.
    fn read(&mut self, key: &[u8], r: &mut Reader<'_>) -> Result<(), Malformed> {
        match key {
            b"eos_token_id" => self.ends = ids_value(r)?,
            b"vocab_size" => self.vocab = Some(id(r)?),
            b"max_position_embeddings" => self.max_request_tokens = Some(id(r)?),
            _ => {
                r.skip()?;
            }
        }
        Ok(())
    }
}

/// Why `generation_config.json` does not load: not JSON or a value of the wrong kind, or a default
/// not applied.
enum GenErr {
    Malformed,
    Default(&'static str),
}

impl From<Malformed> for GenErr {
    fn from(_: Malformed) -> Self {
        GenErr::Malformed
    }
}

/// `generation_config.json`'s end tokens and sampling defaults.
fn generation(json: &[u8]) -> Result<(Vec<u32>, SamplingDefaults), GenErr> {
    let (mut ids, mut d) = (Vec::new(), SamplingDefaults::default());
    let mut r = Reader::new(json);
    r.object(|r, key| {
        match key.as_slice() {
            b"eos_token_id" => ids = ids_value(r)?,
            b"temperature" => d.temperature = bounded(r, "temperature", |_| true)?,
            b"top_p" => d.top_p = bounded(r, "top_p", |v| (v.int == 0 && v.frac > 0) || is_one(v))?,
            b"min_p" => d.min_p = bounded(r, "min_p", |v| v.int == 0 || is_one(v))?,
            b"top_k" => d.top_k = default_top_k(r)?,
            b"repetition_penalty" => {
                bounded(r, "repetition_penalty", is_one)?;
            }
            b"max_new_tokens" => {
                if !r.null() {
                    return Err(GenErr::Default("max_new_tokens"));
                }
            }
            _ => {
                r.skip()?;
            }
        }
        Ok(())
    })?;
    r.end()?;
    Ok((ids, d))
}

/// A non-negative decimal default that `ok` accepts, or `null` (none); a negative or refused one
/// names `key`.
fn bounded(
    r: &mut Reader<'_>,
    key: &'static str,
    ok: impl Fn(Decimal) -> bool,
) -> Result<Option<Decimal>, GenErr> {
    if r.null() {
        return Ok(None);
    }
    let (negative, v) = signed_decimal(r.number()?).ok_or(Malformed)?;
    if (negative && (v.int != 0 || v.frac != 0)) || !ok(v) {
        return Err(GenErr::Default(key));
    }
    Ok(Some(v))
}

/// Exactly 1.
fn is_one(v: Decimal) -> bool {
    v.int == 1 && v.frac == 0
}

/// A `top_k` default: an integer below 2^32, `-1` (all tokens, read as 0), or `null` (none).
fn default_top_k(r: &mut Reader<'_>) -> Result<Option<u32>, GenErr> {
    if r.null() {
        return Ok(None);
    }
    match r.number()? {
        b"-1" => Ok(Some(0)),
        text => uint(text)
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or(GenErr::Default("top_k")),
    }
}

/// An `eos_token_id` value: an id, a list of ids, or `null` (none).
fn ids_value(r: &mut Reader<'_>) -> Result<Vec<u32>, Malformed> {
    if r.null() {
        return Ok(Vec::new());
    }
    if r.peek() != Some(b'[') {
        return id(r).map(|i| vec![i]);
    }
    let mut ids = Vec::new();
    r.array(|r| id(r).map(|i| ids.push(i)))?;
    Ok(ids)
}

/// One token id.
fn id(r: &mut Reader<'_>) -> Result<u32, Malformed> {
    uint(r.number()?)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(Malformed)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::admit::named;

    /// The served rule of these tests: `coral/sample-one`, whose words (here) are its vocabulary
    /// alone.
    pub(crate) const RULE: DecodeRule = DecodeRule {
        id: "coral/sample-one",
        vocab: first_word,
        settings: as_given,
    };

    /// A rule's function that hands on what it was given, a parameter each, so that a test can read
    /// it.
    fn as_given(_: &[u64], asked: ClientSettings<'_>) -> Result<RuleSettings, RefusedRequest> {
        let max_new = asked.budget()?;
        let (s, stop) = (asked.sampling, asked.stop);
        let mut params = vec![
            named("max_new", &[max_new]),
            named("sampling", &s.words()),
            named("stop", &stop),
        ];
        params.extend(s.seed.map(|n| named("seed", &[n as u32, (n >> 32) as u32])));
        Ok(RuleSettings {
            params,
            max_new,
            stop,
        })
    }

    fn first_word(w: &[u64]) -> Option<u32> {
        w.first().and_then(|&v| u32::try_from(v).ok())
    }

    /// A deployment named `m` with one decode rule over 100 tokens and 64 places a request (as
    /// [`config`]).
    pub(crate) fn info() -> ModelInfo {
        info_of(100, 64)
    }

    /// A deployment named `m` with one decode rule over `vocab` tokens and `places` places a
    /// request.
    pub(crate) fn info_of(vocab: u32, places: u64) -> ModelInfo {
        let rule = coral_runtime_requests::RuleInfo {
            id: RULE.id.into(),
            words: vec![vocab.into()],
        };
        ModelInfo {
            name: b"m".to_vec(),
            rules: vec![rule],
            max_request_tokens: places,
            width: 1,
        }
    }

    /// A `config.json` of `vocab` tokens and context length 64, with the other fields of object
    /// `rest` (`{...}`).
    pub(crate) fn config(vocab: u32, rest: &str) -> Vec<u8> {
        let rest = rest.trim();
        let inner = rest
            .strip_prefix('{')
            .and_then(|r| r.strip_suffix('}'))
            .unwrap_or(rest)
            .trim();
        let sep = if inner.is_empty() { "" } else { "," };
        format!(r#"{{"vocab_size":{vocab},"max_position_embeddings":64{sep}{inner}}}"#).into_bytes()
    }

    /// A word-level tokenizer over `hello`, `world`, `<eos>`, `<bos>`, `<unk>` (ids 0 to 4),
    /// splitting on spaces, with a byte-level decoder (the per-token form `TextTokenizer` needs).
    pub(crate) const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,
        "added_tokens":[{"id":2,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                        {"id":3,"content":"<bos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        "normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        "model":{"type":"WordLevel","vocab":{"hello":0,"world":1,"<eos>":2,"<bos>":3,"<unk>":4},"unk_token":"<unk>"}}"#;

    /// A tokenizer config naming `<eos>`, with a template that writes each message as `<role>
    /// <content>` and a space, and the generation prompt as `assistant`.
    pub(crate) const TOKENIZER_CONFIG: &str = r#"{"eos_token":"<eos>","bos_token":"<bos>",
        "chat_template":"{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"}"#;

    fn files(vocab: u32, rest: &str, generation: Option<&str>) -> TextFiles {
        TextFiles {
            tokenizer: Some(TOKENIZER.as_bytes().to_vec()),
            tokenizer_config: Some(TOKENIZER_CONFIG.as_bytes().to_vec()),
            config: config(vocab, rest),
            generation_config: generation.map(|g| g.as_bytes().to_vec()),
            chat_template: None,
        }
    }

    /// **The stop set is the tokenizer's end token, then `config.json`'s, then
    /// `generation_config.json`'s, without repeats; `text_config` wins over the top level.**
    /// Controls: a list, an integer and `null` all read.
    #[test]
    fn the_stop_set_is_the_checkpoints_end_tokens_in_order() {
        let s = ServedModel::load(
            &info(),
            &files(
                100,
                r#"{"eos_token_id":[7,2],"x":{"a":[1]}}"#,
                Some(r#"{"eos_token_id":9}"#),
            ),
            RULE,
        );
        assert_eq!(s.expect("loads").stop_set(), [2, 7, 9]);
        let s = ServedModel::load(
            &info(),
            &files(
                100,
                r#"{"eos_token_id":5,"text_config":{"vocab_size":100,"max_position_embeddings":64,"eos_token_id":[8]}}"#,
                None,
            ),
            RULE,
        );
        let s = s.expect("loads");
        assert_eq!((s.stop_set(), s.eos()), (&[2, 8][..], Some(2)));
        let s = ServedModel::load(
            &info(),
            &files(
                100,
                r#"{"eos_token_id":null}"#,
                Some(r#"{"eos_token_id":null}"#),
            ),
            RULE,
        );
        assert_eq!(s.expect("loads").stop_set(), [2]);
    }

    /// **An end token at or past the vocabulary size fails the load**, and so does an
    /// `eos_token_id` that is not an id. Control: the same files with a larger vocabulary load.
    #[test]
    fn an_end_token_past_the_vocabulary_fails_the_load() {
        let past = ServedModel::load(
            &info_of(10, 64),
            &files(10, r#"{"eos_token_id":10}"#, None),
            RULE,
        );
        assert!(
            matches!(past, Err(TextLoadError::EndPastVocab(10))),
            "{past:?}"
        );
        assert!(ServedModel::load(
            &info_of(11, 64),
            &files(11, r#"{"eos_token_id":10}"#, None),
            RULE
        )
        .is_ok());
        let bad = ServedModel::load(&info(), &files(100, r#"{"eos_token_id":"2"}"#, None), RULE);
        assert!(
            matches!(bad, Err(TextLoadError::Config("config.json"))),
            "{bad:?}"
        );
        let bad = ServedModel::load(
            &info(),
            &files(100, "{}", Some(r#"{"eos_token_id":[-1]}"#)),
            RULE,
        );
        assert!(
            matches!(bad, Err(TextLoadError::Config("generation_config.json"))),
            "{bad:?}"
        );
    }

    fn dec(s: &str) -> Option<Decimal> {
        crate::parse::json::decimal(s.as_bytes())
    }

    /// `generation_config.json` alone: its defaults, or why it fails the load.
    fn defaults_of(generation: &'static str) -> Result<SamplingDefaults, TextLoadError> {
        ServedModel::load(
            &info_of(200_000, 64),
            &files(200_000, "{}", Some(generation)),
            RULE,
        )
        .map(|s| *s.defaults())
    }

    /// **`generation_config.json` sets the sampling defaults**: Llama 3.1's file (temperature 0.6,
    /// top_p 0.9) and Qwen3's (temperature 0.6, top_k 20, top_p 0.95) as published, with their end
    /// tokens; `top_k` -1 reads as 0 (all tokens); `null` and absent keys set nothing; no file sets
    /// nothing.
    #[test]
    fn generation_config_sets_the_sampling_defaults() {
        let llama = r#"{"bos_token_id":128000,"do_sample":true,"eos_token_id":[128001,128008,128009],
            "temperature":0.6,"top_p":0.9,"transformers_version":"4.42.3"}"#;
        let s = ServedModel::load(
            &info_of(200_000, 64),
            &files(200_000, "{}", Some(llama)),
            RULE,
        )
        .expect("loads");
        assert_eq!(s.stop_set(), [2, 128001, 128008, 128009]);
        let want = SamplingDefaults {
            temperature: dec("0.6"),
            top_p: dec("0.9"),
            ..SamplingDefaults::default()
        };
        assert_eq!(*s.defaults(), want);
        let qwen = r#"{"bos_token_id":151643,"do_sample":true,"eos_token_id":[151645,151643],"pad_token_id":151643,
            "temperature":0.6,"top_k":20,"top_p":0.95,"transformers_version":"4.51.0"}"#;
        let want = SamplingDefaults {
            temperature: dec("0.6"),
            top_p: dec("0.95"),
            top_k: Some(20),
            min_p: None,
        };
        assert_eq!(defaults_of(qwen).expect("loads"), want);
        let off = defaults_of(
            r#"{"top_k":-1,"min_p":0,"temperature":null,"repetition_penalty":1.0,"max_new_tokens":null}"#,
        );
        let want = SamplingDefaults {
            top_k: Some(0),
            min_p: dec("0"),
            ..SamplingDefaults::default()
        };
        assert_eq!(off.expect("loads"), want);
        let none = ServedModel::load(&info(), &files(100, "{}", None), RULE).expect("loads");
        assert_eq!(*none.defaults(), SamplingDefaults::default());
    }

    /// **A default this server cannot apply fails the load, naming the key**: `top_p` 0 or past 1,
    /// `min_p` past 1, a negative temperature, `top_k` below -1, a `repetition_penalty` other than
    /// 1, any `max_new_tokens`. A value of the wrong kind is a malformed file.
    #[test]
    fn a_default_this_server_cannot_apply_fails_the_load() {
        for (file, key) in [
            (r#"{"top_p":0}"#, "top_p"),
            (r#"{"top_p":1.5}"#, "top_p"),
            (r#"{"min_p":1.01}"#, "min_p"),
            (r#"{"temperature":-0.5}"#, "temperature"),
            (r#"{"top_k":-2}"#, "top_k"),
            (r#"{"repetition_penalty":1.05}"#, "repetition_penalty"),
            (r#"{"max_new_tokens":512}"#, "max_new_tokens"),
        ] {
            let r = defaults_of(file);
            assert!(
                matches!(r, Err(TextLoadError::Default(k)) if k == key),
                "{file}: {r:?}"
            );
        }
        let r = defaults_of(r#"{"temperature":"0.6"}"#);
        assert!(
            matches!(r, Err(TextLoadError::Config("generation_config.json"))),
            "{r:?}"
        );
    }

    /// **`config.json` gives the vocabulary and context length, from `text_config` when it has one;
    /// the deployment gives the name and the rule.** Controls: no `vocab_size`, no
    /// `max_position_embeddings`, an empty decode table.
    #[test]
    fn the_model_comes_from_config_json_and_the_deployment() {
        let s = ServedModel::load(&info(), &files(100, "{}", None), RULE).expect("loads");
        assert_eq!(
            (s.name(), s.vocab(), s.max_request_tokens(), s.rule()),
            (&b"m"[..], 100, 64, 0)
        );
        let nested = r#"{"vocab_size":5,"text_config":{"vocab_size":300,"max_position_embeddings":4096,"eos_token_id":7}}"#;
        let t = TextFiles {
            config: nested.as_bytes().to_vec(),
            ..TextFiles::default()
        };
        let s = ServedModel::load(&info_of(300, 4096), &t, RULE).expect("loads");
        assert_eq!(
            (s.vocab(), s.max_request_tokens(), s.stop_set()),
            (300, 4096, &[7][..])
        );
        let no_vocab = TextFiles {
            config: br#"{"max_position_embeddings":8}"#.to_vec(),
            ..TextFiles::default()
        };
        let r = ServedModel::load(&info(), &no_vocab, RULE);
        assert!(
            matches!(
                r,
                Err(TextLoadError::Config("config.json has no vocab_size"))
            ),
            "{r:?}"
        );
        let no_len = TextFiles {
            config: br#"{"vocab_size":8}"#.to_vec(),
            ..TextFiles::default()
        };
        let r = ServedModel::load(&info(), &no_len, RULE);
        assert!(
            matches!(
                r,
                Err(TextLoadError::Config(
                    "config.json has no max_position_embeddings"
                ))
            ),
            "{r:?}"
        );
        let none = ModelInfo {
            rules: vec![],
            ..info()
        };
        assert!(
            matches!(ServedModel::load(&none, &files(100, "{}", None), RULE), Err(TextLoadError::NoRule { held, .. }) if held.is_empty())
        );
    }

    /// **The limits are the engine's, and `config.json` must agree with them at start.** A
    /// deployment serving shorter requests than the model could loads with the engine's places.
    /// Controls, each refused with what differs: a config of another vocabulary than the rule's
    /// words name, a config whose context is below the places, a table without the served rule
    /// (found by id, not taken as number 0), and a rule whose words name no vocabulary.
    #[test]
    fn the_limits_are_the_engines_and_the_config_must_agree() {
        let shorter =
            ServedModel::load(&info_of(100, 32), &files(100, "{}", None), RULE).expect("loads");
        assert_eq!(shorter.max_request_tokens(), 32);
        let shown = |r: Result<ServedModel, TextLoadError>| {
            r.map(drop).map_err(|e| e.to_string()).expect_err("refused")
        };
        assert_eq!(
            shown(ServedModel::load(
                &info_of(128, 64),
                &files(100, "{}", None),
                RULE
            )),
            "config.json's vocab_size is 100, the served rule's vocabulary 128"
        );
        assert_eq!(
            shown(ServedModel::load(
                &info_of(100, 65),
                &files(100, "{}", None),
                RULE
            )),
            "config.json's max_position_embeddings is 64, below the 65 places a request may take"
        );
        let rule = |id: &str, words: Vec<u64>| coral_runtime_requests::RuleInfo {
            id: id.into(),
            words,
        };
        let wordless = ModelInfo {
            rules: vec![rule(RULE.id, vec![])],
            ..info()
        };
        assert_eq!(
            shown(ServedModel::load(&wordless, &files(100, "{}", None), RULE)),
            "the deployment's coral/sample-one rule has words that name no vocabulary"
        );
        let no_token_rule = ModelInfo {
            rules: vec![rule("coral/block-diffusion", vec![100])],
            ..info()
        };
        assert_eq!(
            shown(ServedModel::load(&no_token_rule, &files(100, "{}", None), RULE)),
            "the deployment's decode table has no coral/sample-one rule: it holds [coral/block-diffusion]"
        );
        let second = ModelInfo {
            rules: vec![
                rule("coral/block-diffusion", vec![7]),
                rule(RULE.id, vec![100]),
            ],
            ..info()
        };
        assert_eq!(
            ServedModel::load(&second, &files(100, "{}", None), RULE)
                .expect("loads")
                .rule(),
            1
        );
    }

    /// **A load error names the file and why**, as the operator reads it.
    #[test]
    fn a_load_error_names_the_file_and_why() {
        let shown = |r: Result<ServedModel, TextLoadError>| {
            r.map(drop).map_err(|e| e.to_string()).expect_err("refused")
        };
        assert_eq!(
            shown(ServedModel::load(
                &info(),
                &files(100, r#"{"eos_token_id":"2"}"#, None),
                RULE
            )),
            "config.json does not load: not JSON, or a value of the wrong kind"
        );
        let no_len = TextFiles {
            config: br#"{"vocab_size":8}"#.to_vec(),
            ..TextFiles::default()
        };
        assert_eq!(
            shown(ServedModel::load(&info(), &no_len, RULE)),
            "config.json has no max_position_embeddings"
        );
        assert!(shown(ServedModel::load(
            &info_of(10, 64),
            &files(10, r#"{"eos_token_id":10}"#, None),
            RULE
        ))
        .starts_with("end token 10 "));
        let k = shown(ServedModel::load(
            &info(),
            &files(100, "{}", Some(r#"{"max_new_tokens":5}"#)),
            RULE,
        ));
        assert!(k.contains("`max_new_tokens`"), "{k}");
        let bad_tok = TextFiles {
            tokenizer: Some(b"{".to_vec()),
            config: config(100, "{}"),
            ..TextFiles::default()
        };
        assert!(shown(ServedModel::load(&info(), &bad_tok, RULE))
            .starts_with("the tokenizer or chat template does not load: tokenizer.json"));
    }

    /// **A checkpoint with `chat_template.jinja` and no `tokenizer_config.json` has its chat
    /// template**: transformers reads each file by itself. A special token that the template names
    /// renders as nothing, since no file gives its text. Control: the same files without
    /// `chat_template.jinja` have none.
    #[test]
    fn a_chat_template_of_its_own_file_needs_no_tokenizer_config() {
        use crate::text::{ChatSegments, SegmentKind};
        let of = |chat_template: Option<&str>| {
            let chat_template = chat_template.map(str::to_owned);
            let files = TextFiles {
                tokenizer_config: None,
                chat_template,
                ..files(100, "{}", None)
            };
            ServedModel::load(&info(), &files, RULE).expect("loads")
        };
        let served = of(Some(
            "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}",
        ));
        let chat = ChatSegments::new(&["user"], &[0], &[SegmentKind::Text], &["hello"])
            .expect("one message");
        let text = served
            .template()
            .expect("the checkpoint has a template")
            .render(&chat, false);
        assert_eq!(text.expect("it renders"), "hello");
        assert!(of(None).template().is_none());
    }

    /// **Without a tokenizer the model has no end token from it, no tokenizer and no template**;
    /// `config.json` still gives its end tokens.
    #[test]
    fn a_checkpoint_without_text_files_loads_with_ids_only() {
        let s = ServedModel::load(
            &info(),
            &TextFiles {
                config: config(100, r#"{"eos_token_id":3}"#),
                ..TextFiles::default()
            },
            RULE,
        );
        let s = s.expect("loads");
        assert_eq!(
            (
                s.stop_set(),
                s.eos(),
                s.tokenizer().is_none(),
                s.template().is_none()
            ),
            (&[3][..], None, true, true)
        );
    }
}
