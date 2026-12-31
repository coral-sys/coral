//! **Prompt text**: a model's Hugging Face `tokenizer.json` and its Jinja chat template, applied
//! exactly as Hugging Face's Python libraries apply them.
//!
//! - [`TextTokenizer`] encodes text to token ids and decodes ids to text with Hugging Face's own
//!   `tokenizers` crate. It also keeps each token's raw bytes, so a server can stream a response
//!   token by token even when a token ends inside a UTF-8 character. Decoders that drop the space
//!   at the start of a text (Metaspace, Llama 2's Strip) are streamed too: a response's text
//!   continues its prompt's ([`Lead`]).
//! - [`ChatTemplate`] renders a conversation ([`ChatSegments`]) into prompt text as vLLM's chat
//!   endpoint does (its content format, then transformers' `apply_chat_template(...,
//!   tokenize=False)`). Encode the result with [`TextTokenizer::chat_prompt`], which adds no
//!   special tokens: the template writes them.
//! - [`KeptChats`] keeps recent chats with their tokens, so that a chat's next turn encodes only
//!   what is new in it. The tokens are the same as without it.
//!
//! Tokenization and chat templates are outside Coral's verified boundary
//! (docs/guarantee/60-scope.md): the claim is about the token ids, and this module only maps text
//! to and from them. It has no Verus code and no trust assumption; its evidence is the golden tests
//! against vLLM's own tokenizer path (`coral/tests/fixtures/text/gen_goldens.py`).
mod chat;
mod content_format;
#[cfg(test)]
mod deepseek_v4_tests;
mod kept_chats;
mod python_json;
mod tokenizer;

pub use chat::{ChatSegments, ChatTemplate, SegmentKind};
pub use content_format::ContentFormat;
pub use kept_chats::{ChatOwner, KeptChats, MOST_BYTES, MOST_CHATS};
pub use tokenizer::{Lead, TextTokenizer};

/// **Why a tokenizer or template could not be loaded or applied**, in words for an operator or a
/// client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextError(pub String);

impl std::fmt::Display for TextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TextError {}
