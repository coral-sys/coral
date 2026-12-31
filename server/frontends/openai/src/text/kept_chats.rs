//! **Reusing the tokens of a chat's earlier turns.** A chat endpoint gets the whole conversation
//! with every question, and most of its text was already encoded for the turn before. [`KeptChats`]
//! keeps recent chats with their tokens. For a new text it finds the kept chat that shares the
//! longest beginning, takes the tokens up to the last mark in that beginning, and encodes only from
//! the mark on.
//!
//! **What a mark is.** Hugging Face's `tokenizers` first cuts its added tokens out of a text, from
//! left to right, the longest first, and then normalizes, splits and encodes each text between them
//! by itself. So a text can be cut in front of an added token, and the tokens of the two parts,
//! encoded apart, are the tokens of the whole, if every occurrence of the added token's text is cut
//! out as that token, whatever is around it. Such an added token is a mark. [`marks`] checks this
//! once, when `tokenizer.json` is loaded:
//! - the token takes no space beside it (`lstrip`, `rstrip`), does not depend on the letters beside
//!   it (`single_word`), and does not begin with a space, which a token before it might take;
//! - no other added token contains its text, and none, itself included, ends with a beginning of
//!   its text: so no longer or earlier match covers a part of it;
//! - it is searched for in the text as it came: it is not a normalized token, or the tokenizer has
//!   no normalizer and all added tokens are searched for together;
//! - every step of the tokenizer is of a kind that was read for this and handles each text between
//!   added tokens by itself. A step that depends on the position in the whole text, or that cuts
//!   the whole to a length, is refused, and so is any unknown kind.
//!
//! If a tokenizer fails the last check, or none of its added tokens passes the others, it has no
//! mark, and every text is encoded whole. Where the marks are in a text is read from the encoder's
//! own offsets.
//!
//! **A chat is reused only for the client that sent it.** Reusing a beginning is quicker than
//! encoding it, so the response time would tell a client that somebody else had sent the same text.
//! A client ([`ChatOwner`]) is an address together with the request headers that identify it.
//! Clients behind one proxy that sends neither an authorization nor a forwarded address count as
//! one client: nothing tells them apart. A shared beginning always starts at the text's first byte,
//! so nobody can probe for a single message.
//!
//! What is kept is limited in bytes and in chats; the chat that was kept or continued longest ago
//! is dropped first.
use super::TextTokenizer;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use tokenizers::Tokenizer;

/// The most bytes that a server keeps of its chats, text and tokens together. Chats of 6,000 tokens
/// reach [`MOST_CHATS`] first: about 1,500 of them would fit.
pub const MOST_BYTES: usize = 64 << 20;
/// The most chats kept. It bounds the search: a new text is compared with every kept chat of its
/// client.
pub const MOST_CHATS: usize = 1024;

/// The tokenizer's marks (see the module doc): each one's text, by its id.
#[derive(Debug, Default)]
pub(super) struct Marks(HashMap<u32, String>);

/// The marks of `tokenizer`, described by its `tokenizer.json` `doc`. Only special tokens are
/// taken.
pub(super) fn marks(doc: &Value, tokenizer: &Tokenizer) -> Marks {
    let part = |key: &str| doc.get(key).unwrap_or(&Value::Null);
    let apart = part("truncation").is_null()
        && part("padding").is_null()
        && each(part("normalizer"), "normalizers", &|_, kind| {
            matches!(kind, "NFC" | "Replace")
        })
        && each(
            part("pre_tokenizer"),
            "pretokenizers",
            &|step, kind| match kind {
                "ByteLevel" => step.get("add_prefix_space") == Some(&Value::Bool(false)),
                _ => matches!(kind, "Split" | "Digits" | "WhitespaceSplit"),
            },
        )
        && each(part("post_processor"), "processors", &|_, kind| {
            matches!(kind, "ByteLevel" | "TemplateProcessing")
        })
        && match part("model").get("type").and_then(Value::as_str) {
            // With a dropout, the same text gets different tokens each time.
            Some("BPE") => part("model").get("dropout").is_none_or(Value::is_null),
            other => other == Some("WordLevel"),
        };
    let added: Option<Vec<Added>> = match part("added_tokens") {
        Value::Array(all) => all.iter().map(|t| Added::read(t, tokenizer)).collect(),
        _ => None,
    };
    let Some(added) = added.filter(|_| apart) else {
        return Marks::default();
    };
    let as_it_came = each(part("normalizer"), "normalizers", &|_, _| false)
        && added.iter().all(|t| t.normalized);
    let whole = |t: &Added| {
        t.alone && !t.text.starts_with(char::is_whitespace) && added.iter().all(|u| !u.covers(t))
    };
    let mark = |t: &&Added| t.special && (as_it_came || !t.normalized) && whole(t);
    Marks(
        added
            .iter()
            .filter(mark)
            .map(|t| (t.id, t.text.clone()))
            .collect(),
    )
}

/// Whether `right` holds for every part of a tokenizer step: the step is `null`, a single step, or
/// a `Sequence` whose steps are in the list `key`.
fn each(step: &Value, key: &str, right: &dyn Fn(&Value, &str) -> bool) -> bool {
    match step.get("type").and_then(Value::as_str) {
        None => step.is_null(),
        Some("Sequence") => step
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|all| all.iter().all(|s| !s.is_null() && each(s, key, right))),
        Some(kind) => right(step, kind),
    }
}

/// An added token of a `tokenizer.json`.
struct Added {
    id: u32,
    text: String,
    normalized: bool,
    special: bool,
    /// Whether it matches its own text only, wherever that is: no `single_word`, `lstrip` or
    /// `rstrip`.
    alone: bool,
}

impl Added {
    /// Reads one entry of `added_tokens`; `None` if a field is missing. The id comes from the
    /// tokenizer, because the crate renumbers a token whose id in the file does not fit.
    fn read(t: &Value, tokenizer: &Tokenizer) -> Option<Self> {
        let flag = |key: &str| t.get(key).and_then(Value::as_bool);
        let text = t
            .get("content")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())?
            .to_owned();
        let id = tokenizer.token_to_id(&text)?;
        let alone = !(flag("single_word")? || flag("lstrip")? || flag("rstrip")?);
        Some(Added {
            id,
            text,
            normalized: flag("normalized")?,
            special: flag("special")?,
            alone,
        })
    }

    /// Whether a match of this token may cover a part of `mark`'s text: it contains that text, or
    /// ends with a beginning of it.
    fn covers(&self, mark: &Added) -> bool {
        let (own, of) = (self.text.as_bytes(), mark.text.as_bytes());
        let holds = !std::ptr::eq(self, mark) && own.windows(of.len()).any(|w| w == of);
        holds || (1..of.len()).any(|n| own.len() >= n && own.ends_with(&of[..n]))
    }
}

/// One occurrence of a mark in a text.
#[derive(Clone, Copy, Debug)]
struct Mark {
    /// Its bytes in the text are `from..to`.
    from: usize,
    to: usize,
    /// How many of the text's tokens come before it.
    before: usize,
}

/// **Who sent a text**, as far as a server can tell clients apart: a hash of the client's address
/// and identifying request headers. It holds neither in readable form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatOwner([u64; 2]);

/// A chat that was encoded: its text, its tokens and the marks in it.
struct Chat {
    whose: ChatOwner,
    text: String,
    ids: Vec<u32>,
    marks: Vec<Mark>,
}

impl Chat {
    fn bytes(&self) -> usize {
        self.text.len() + size_of_val(&self.ids[..]) + size_of_val(&self.marks[..])
    }

    /// The index of the last mark that `text` shares, with everything before it.
    fn shared(&self, text: &str) -> Option<usize> {
        let same = same_start(self.text.as_bytes(), text.as_bytes());
        self.marks.partition_point(|m| m.to <= same).checked_sub(1)
    }
}

/// The length of the longest common beginning of `a` and `b`, in bytes.
fn same_start(a: &[u8], b: &[u8]) -> usize {
    const STEP: usize = 1024;
    let steps = a
        .chunks_exact(STEP)
        .zip(b.chunks_exact(STEP))
        .take_while(|(a, b)| a == b)
        .count()
        * STEP;
    steps
        + a[steps..]
            .iter()
            .zip(&b[steps..])
            .take_while(|(a, b)| a == b)
            .count()
}

/// The kept chats, the one kept or continued longest ago first, and their size.
#[derive(Default)]
struct Kept {
    chats: VecDeque<Arc<Chat>>,
    bytes: usize,
    /// How many tokens were taken from a kept chat so far, instead of encoded.
    again: u64,
}

/// **Recent chats with their tokens** (the module doc says when one is reused).
pub struct KeptChats {
    most_bytes: usize,
    most_chats: usize,
    /// Two hash keys for a [`ChatOwner`], so that two clients do not get the same one by chance.
    names: [RandomState; 2],
    kept: Mutex<Kept>,
}

impl Default for KeptChats {
    fn default() -> Self {
        Self::at_most(MOST_BYTES, MOST_CHATS)
    }
}

impl std::fmt::Debug for KeptChats {
    // Shows no client's text.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (chats, bytes) = self.size();
        f.debug_struct("KeptChats")
            .field("chats", &chats)
            .field("bytes", &bytes)
            .finish_non_exhaustive()
    }
}

impl KeptChats {
    /// An empty store that keeps at most `bytes` bytes and `chats` chats.
    pub fn at_most(bytes: usize, chats: usize) -> Self {
        let names = [RandomState::new(), RandomState::new()];
        KeptChats {
            most_bytes: bytes,
            most_chats: chats,
            names,
            kept: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The client at `address` whose request has the identifying headers `says`, as names and
    /// values.
    pub fn client<'a>(
        &self,
        address: &str,
        says: impl Iterator<Item = (&'a str, &'a [u8])>,
    ) -> ChatOwner {
        let mut names = self.names.each_ref().map(BuildHasher::build_hasher);
        names.iter_mut().for_each(|h| address.hash(h));
        says.for_each(|said| names.iter_mut().for_each(|h| said.hash(h)));
        ChatOwner(names.map(|h| h.finish()))
    }

    /// How many chats are kept, and their bytes.
    pub fn size(&self) -> (usize, usize) {
        let kept = self.lock();
        (kept.chats.len(), kept.bytes)
    }

    /// How many tokens were taken from a kept chat so far. Do not show it to a client: it tells
    /// about other clients.
    pub fn again(&self) -> u64 {
        self.lock().again
    }

    /// **The tokens of the rendered chat `text`**, the same as [`TextTokenizer::chat_prompt`]'s.
    /// Only the text from the last mark that it shares with a kept chat of `whose` is encoded.
    /// Without a client, or when the tokenizer has no mark, the text is encoded whole and not kept.
    pub fn chat_prompt(
        &self,
        tokenizer: &TextTokenizer,
        whose: Option<ChatOwner>,
        text: &str,
    ) -> Option<Vec<u32>> {
        let Some(whose) = whose.filter(|_| !tokenizer.marks.0.is_empty()) else {
            return tokenizer.chat_prompt(text);
        };
        let mine: Vec<Arc<Chat>> = self
            .lock()
            .chats
            .iter()
            .filter(|c| c.whose == whose)
            .cloned()
            .collect();
        let shared = mine.iter().filter_map(|c| c.shared(text).map(|at| (c, at)));
        let best = shared.max_by_key(|(c, at)| c.marks[*at].from);
        let (mut ids, mut marks, from) = match best {
            Some((c, at)) => (
                c.ids[..c.marks[at].before].to_vec(),
                c.marks[..at].to_vec(),
                c.marks[at].from,
            ),
            None => (vec![], vec![], 0),
        };
        let again = ids.len();
        tokenizer.encode_from(text, from, &mut ids, &mut marks)?;
        if ids.is_empty() {
            return None;
        }
        // A chat that continues from the last mark of a kept one replaces it.
        let over = best
            .filter(|(c, at)| at + 1 == c.marks.len())
            .map(|(c, _)| c);
        let chat = Chat {
            whose,
            text: text.to_owned(),
            ids: ids.clone(),
            marks,
        };
        self.keep(chat, over, again as u64);
        Some(ids)
    }

    /// Keeps `chat`, in place of `over`. A chat without a mark, or larger than an eighth of the
    /// byte limit, is not kept.
    fn keep(&self, chat: Chat, over: Option<&Arc<Chat>>, again: u64) {
        let new = chat.bytes();
        let mut kept = self.lock();
        kept.again += again;
        if chat.marks.is_empty() || new > self.most_bytes / 8 || self.most_chats == 0 {
            return;
        }
        if let Some(at) = over.and_then(|o| kept.chats.iter().position(|c| Arc::ptr_eq(c, o))) {
            kept.drop_at(at);
        }
        while kept.bytes + new > self.most_bytes || kept.chats.len() >= self.most_chats {
            kept.drop_at(0);
        }
        kept.bytes += new;
        kept.chats.push_back(Arc::new(chat));
    }
}

impl Kept {
    fn drop_at(&mut self, at: usize) {
        if let Some(c) = self.chats.remove(at) {
            self.bytes -= c.bytes();
        }
    }
}

impl TextTokenizer {
    /// Whether the tokenizer has a mark, so that a chat's beginning can be reused.
    pub fn has_marks(&self) -> bool {
        !self.marks.0.is_empty()
    }

    /// Encodes `text` from byte `from` on (a mark's place, or 0) and appends its tokens and marks
    /// to `ids` and `marks`, which hold those before it. `None` when it does not encode.
    fn encode_from(
        &self,
        text: &str,
        from: usize,
        ids: &mut Vec<u32>,
        marks: &mut Vec<Mark>,
    ) -> Option<()> {
        let rest = text.get(from..)?;
        let made = self.inner.encode(rest, false).ok()?;
        for (n, (id, (a, b))) in made.get_ids().iter().zip(made.get_offsets()).enumerate() {
            if self
                .marks
                .0
                .get(id)
                .is_some_and(|mark| rest.get(*a..*b) == Some(mark))
            {
                marks.push(Mark {
                    from: from + a,
                    to: from + b,
                    before: ids.len() + n,
                });
            }
        }
        ids.extend_from_slice(made.get_ids());
        Some(())
    }
}

#[cfg(test)]
#[path = "kept_chats_tests.rs"]
mod tests;
