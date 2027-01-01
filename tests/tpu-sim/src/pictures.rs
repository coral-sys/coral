//! **What a chat with pictures needs beside the small model** ([`text_files`], [`png`],
//! [`Running::ask_chat`]): the text files of its checkpoint, a picture as a file, and a client that
//! sends both. The vocabulary has 256 words. Word `i` is byte `i` of the text, but for the four
//! that the model or the chat has for itself.
use crate::client::{Running, WebReply};
use std::fmt::Write as _;

/// The words around a picture and in its places, as the frontend writes them, and the one that ends
/// an answer.
pub const SPECIAL: [(u32, &str); 4] = [
    (1, "<start_of_image>"),
    (2, "<end_of_image>"),
    (3, "<image_soft_token>"),
    (END, "<eos>"),
];
/// The word that ends an answer.
pub const END: u32 = 255;
/// What the frontend writes around a picture: two ends of a line on each side, and between them
/// the first of [`SPECIAL`], the picture's rows and the second.
pub const AROUND: [&[u32]; 2] = [&[10, 10, 1], &[2, 10, 10]];

/// The character that a byte-level tokenizer writes for byte `b`: itself if it can be seen, else
/// one behind the first 256.
fn stored(b: u8) -> char {
    let seen = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    if seen(b) {
        return char::from(b);
    }
    let unseen = (0..b).filter(|b| !seen(*b)).count();
    char::from_u32(256 + unseen as u32).expect("a character")
}

/// `text` as a JSON string has it.
fn quoted(text: &str) -> String {
    let mut out = String::from('"');
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if u32::from(c) < 32 => write!(out, "\\u{:04x}", u32::from(c)).expect("a string"),
            c => out.push(c),
        }
    }
    out + "\""
}

/// `tokenizer.json`: a byte-level tokenizer without merges, which adds nothing to a prompt.
fn tokenizer() -> String {
    let word = |i: u32| match SPECIAL.iter().find(|s| s.0 == i) {
        Some((_, text)) => (*text).to_string(),
        None => stored(u8::try_from(i).expect("a byte")).to_string(),
    };
    let vocab: Vec<_> = (0..256)
        .map(|i| format!("{}: {i}", quoted(&word(i))))
        .collect();
    let added = SPECIAL.map(|(id, text)| {
        format!(
            r#"{{"id": {id}, "content": {}, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#,
            quoted(text)
        )
    });
    let level = r#"{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}"#;
    format!(
        r#"{{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{}], "normalizer": null, "pre_tokenizer": {level}, "post_processor": null, "decoder": {level}, "model": {{"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": {{{}}}, "merges": []}}}}"#,
        added.join(", "),
        vocab.join(", ")
    )
}

/// The chat template: the messages one behind the other and nothing else, a picture by the word
/// that begins one.
const TEMPLATE: &str = "{% for m in messages %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}{% if p['type'] == 'image' %}<start_of_image>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";

/// The files that the frontend reads beside `config.json`.
#[must_use]
pub fn text_files() -> Vec<(&'static str, Vec<u8>)> {
    let config = r#"{"eos_token": "<eos>", "model_max_length": 128}"#;
    vec![
        ("tokenizer.json", tokenizer().into_bytes()),
        ("tokenizer_config.json", config.into()),
        ("chat_template.jinja", TEMPLATE.into()),
    ]
}

/// The checksum of a part of a PNG file.
fn crc32(bytes: &[u8]) -> u32 {
    let by_bit = |c: u32, _| {
        if c & 1 == 1 {
            0xedb8_8320 ^ (c >> 1)
        } else {
            c >> 1
        }
    };
    let of = |c: u32, b: &u8| (0..8).fold(c ^ u32::from(*b), by_bit);
    !bytes.iter().fold(!0, of)
}

/// **A picture as a PNG file**: `bytes` are the reds, then the greens, then the blues of `side`
/// rows of `side` points. Nothing in it is compressed.
///
/// # Panics
/// `bytes` are not as many, or do not fit into one stored block.
#[must_use]
pub fn png(bytes: &[u8], side: usize) -> Vec<u8> {
    let points = side * side;
    assert_eq!(bytes.len(), 3 * points);
    // Each row begins with a byte for its filter, 0 for none.
    let mut rows = Vec::with_capacity(side * (1 + 3 * side));
    for y in 0..side {
        rows.push(0);
        rows.extend((0..side).flat_map(|x| [0, 1, 2].map(|c| bytes[c * points + y * side + x])));
    }
    let long = u16::try_from(rows.len()).expect("one stored block");
    let (a, b) = rows.iter().fold((1u32, 0u32), |(a, b), n| {
        let a = (a + u32::from(*n)) % 65521;
        (a, (b + a) % 65521)
    });
    let mut data = vec![0x78, 0x01, 1];
    data.extend(long.to_le_bytes());
    data.extend((!long).to_le_bytes());
    data.extend(&rows);
    data.extend((b << 16 | a).to_be_bytes());

    let number = |n: usize| u32::try_from(n).expect("a small picture").to_be_bytes();
    let mut head = [number(side), number(side)].concat();
    head.extend([8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (name, body) in [(b"IHDR", &head), (b"IDAT", &data), (b"IEND", &vec![])] {
        out.extend(number(body.len()));
        let part = [&name[..], body].concat();
        out.extend(&part);
        out.extend(crc32(&part).to_be_bytes());
    }
    out
}

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for three in bytes.chunks(3) {
        let n = (0..3).fold(0, |n, i| n << 8 | u32::from(*three.get(i).unwrap_or(&0)));
        for i in 0..4 {
            out.push(if i <= three.len() {
                char::from(LETTERS[(n >> (18 - 6 * i)) as usize & 63])
            } else {
                '='
            });
        }
    }
    out
}

/// The picture as the address of an image in a chat, which has the whole file in it.
#[must_use]
pub fn url(bytes: &[u8], side: usize) -> String {
    format!("data:image/png;base64,{}", base64(&png(bytes, side)))
}

/// A part of what a user says.
#[derive(Clone, Debug)]
pub enum Said {
    /// Words below 128 that are none of [`SPECIAL`]: the text of a chat is UTF-8.
    Words(Vec<u32>),
    /// The bytes of a picture, as [`png`] takes them.
    Picture(Vec<u8>),
}

impl Said {
    /// The part as a request has it.
    fn json(&self, side: usize) -> String {
        match self {
            Said::Words(words) => {
                let byte = |w: &u32| {
                    let plain = *w < 128 && SPECIAL.iter().all(|s| s.0 != *w);
                    assert!(plain, "word {w} has no text of its own in a chat");
                    char::from(*w as u8)
                };
                let text: String = words.iter().map(byte).collect();
                format!(r#"{{"type": "text", "text": {}}}"#, quoted(&text))
            }
            Said::Picture(bytes) => format!(
                r#"{{"type": "image_url", "image_url": {{"url": "{}"}}}}"#,
                url(bytes, side)
            ),
        }
    }
}

/// The body of a chat's request: one message of the user with `parts`, whose pictures have `side`
/// rows and columns, for `n` words, each the likeliest.
#[must_use]
pub fn chat(parts: &[Said], side: usize, n: usize) -> String {
    chat_by(parts, side, n, r#""temperature": 0"#)
}

/// [`chat`], whose words are chosen by `settings`, fields of the request.
#[must_use]
pub fn chat_by(parts: &[Said], side: usize, n: usize, settings: &str) -> String {
    let parts: Vec<_> = parts.iter().map(|p| p.json(side)).collect();
    format!(
        r#"{{"messages": [{{"role": "user", "content": [{}]}}], "max_tokens": {n}, {settings}, "ignore_eos": true, "return_token_ids": true}}"#,
        parts.join(", ")
    )
}

impl Running {
    /// The reply to one message of a user with `parts`, for `n` words, each the likeliest.
    #[must_use]
    pub fn ask_chat(&self, parts: &[Said], side: usize, n: usize) -> WebReply {
        self.post("/v1/chat/completions", &chat(parts, side, n))
    }

    /// [`Self::ask_chat`], whose words are chosen by `settings` ([`chat_by`]).
    ///
    /// # Panics
    /// The server does not listen.
    pub fn ask_chat_by(&self, parts: &[Said], side: usize, n: usize, settings: &str) -> WebReply {
        self.post("/v1/chat/completions", &chat_by(parts, side, n, settings))
    }
}
