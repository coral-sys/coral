//! **What a request holds at each step, measured by the allocator, against what the transport
//! counts for it** ([`RequestRoom`]). The bodies are the worst of each kind. The tokenizers are one
//! that cuts a text at each digit as Qwen3.6's does, one that takes a text as a single word, and
//! one of whole words.

use super::*;
use crate::admit::served::tests::{info_of, RULE, TOKENIZER, TOKENIZER_CONFIG};
use crate::admit::TextFiles;

/// The most memory that `f` held at once and what it still holds at its end, in bytes, and its
/// result.
fn held<T>(f: impl FnOnce() -> T) -> (usize, usize, T) {
    let mut out = None;
    let info = allocation_counter::measure(|| out = Some(f()));
    let bytes = |n: u64| usize::try_from(n).expect("it fits");
    (
        bytes(info.bytes_max),
        bytes(info.bytes_current.max(0).unsigned_abs()),
        out.expect("it ran"),
    )
}

/// A tokenizer that does not cut a text: all of it is one word of the letters `a` and `b`, a token
/// each.
const ONE_WORD: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,
    "post_processor":null,"decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]},
    "model":{"type":"BPE","dropout":null,"unk_token":"a","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,
             "byte_fallback":false,"vocab":{"a":0,"b":1},"merges":[]}}"#;

/// A model of 4,194,304 places with this tokenizer.
fn served(tokenizer: Vec<u8>) -> ServedModel {
    let files = TextFiles {
        tokenizer: Some(tokenizer),
        tokenizer_config: Some(TOKENIZER_CONFIG.as_bytes().to_vec()),
        config: br#"{"vocab_size":300000,"max_position_embeddings":4194304}"#.to_vec(),
        ..TextFiles::default()
    };
    ServedModel::load(&info_of(300_000, 1 << 22), &files, RULE).expect("loads")
}

/// A tokenizer that cuts a text by Qwen3.6's own rule, so each digit is a word of its own. Each
/// byte is a token and none are merged, so a text never has fewer tokens than with Qwen's. It was
/// measured beside Qwen3.6's own tokenizer on the bodies of [`admitting`]: with either, the
/// heaviest request held 1.0002 of what is counted, and no body held less memory with this one.
fn a_token_a_byte() -> Vec<u8> {
    const CUTS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    // The character that a byte is written as in such a tokenizer: itself if it can be printed,
    // else one after the first 256.
    let mut behind = 255;
    let mut letter = |byte: u32| match byte {
        33..=126 | 161..=172 | 174..=255 => byte,
        _ => {
            behind += 1;
            behind
        }
    };
    let vocab: serde_json::Map<String, serde_json::Value> = (0..256)
        .map(|b| {
            (
                char::from_u32(letter(b)).expect("a letter").to_string(),
                b.into(),
            )
        })
        .collect();
    let bytes = |regex: bool| serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": regex});
    let cuts = serde_json::json!({"type": "Split", "pattern": {"Regex": CUTS}, "behavior": "Isolated", "invert": false});
    let model = serde_json::json!({"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
        "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []});
    // One special token. Without one no chat would be kept, and what is kept is counted too.
    let end = serde_json::json!({"id": 256, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true});
    let all = serde_json::json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [end], "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [cuts, bytes(false)]}, "post_processor": bytes(false), "decoder": bytes(false), "model": model});
    all.to_string().into_bytes()
}

fn completion(prompt: &str) -> (Kind, String) {
    (
        Kind::Completion,
        format!(r#"{{"prompt":{prompt},"max_tokens":1}}"#),
    )
}

fn chat(messages: &str) -> (Kind, String) {
    (
        Kind::Chat,
        format!(r#"{{"messages":[{messages}],"max_tokens":1}}"#),
    )
}

/// **Reading and parsing a body holds at most [`parsing`] times its bytes**, the body included. The
/// bodies are chosen to need the most: long strings, a picture whose every slash is escaped, many
/// messages, parts or unknown keys, and one more token id than a buffer of a power of two holds, so
/// that it has just doubled.
#[test]
fn parsing_keeps_to_what_is_counted() {
    let part = |url: &str| format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}}"#);
    let user = |content: &str| chat(&format!(r#"{{"role":"user","content":{content}}}"#));
    let long = "A".repeat(4 << 20);
    let keys = (0..100_000)
        .map(|i| format!(r#""k{i}":0"#))
        .collect::<Vec<_>>()
        .join(",");
    let mut wrong = Vec::new();
    for (name, (kind, body)) in [
        ("a picture", user(&format!("[{}]", part(&long)))),
        (
            "eight pictures",
            user(&format!("[{}]", vec![part(&long[..1 << 19]); 8].join(","))),
        ),
        ("a text", user(&format!("\"{long}\""))),
        (
            "escaped",
            user(&format!("[{}]", part(&"\\/A".repeat(1 << 20)))),
        ),
        (
            "many messages",
            chat(&vec![r#"{"role":"user","content":""}"#; 1 << 15].join(",")),
        ),
        (
            "many parts",
            user(&format!(
                "[{}]",
                vec![r#"{"type":"text","text":""}"#; (1 << 15) + 1].join(",")
            )),
        ),
        (
            "many keys",
            (
                Kind::Chat,
                format!(r#"{{"messages":[{{"role":"user","content":"a"}}],{keys}}}"#),
            ),
        ),
        ("a completion's text", completion(&format!("\"{long}\""))),
        ("ids", completion(&format!("[{}1]", "1,".repeat(1 << 20)))),
        (
            "many keys of a completion",
            (Kind::Completion, format!(r#"{{"prompt":[1],{keys}}}"#)),
        ),
    ] {
        let (most, _, parsed) = held(|| {
            let body = body.as_bytes().to_vec();
            match kind {
                Kind::Chat => parse_chat(&body, 300_000).is_ok(),
                Kind::Completion => {
                    matches!(parse_completion(&body, 300_000), Ok(Completion::Served(_)))
                }
            }
        });
        println!(
            "{name}: {:.2} times its body",
            most as f64 / body.len() as f64
        );
        assert!(parsed, "{name} is parsed");
        if most > parsing(kind) * body.len() {
            wrong.push(format!("{name}: {most} bytes for a body of {}", body.len()));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// **Admitting a parsed prompt holds at most what is counted for it, and the admitted request at
/// most what is counted then**: for long texts, many messages and token ids, with the tokenizer of
/// `model` (`cuts` names it). The memory is counted before it is taken: in a room of nothing the
/// same bodies are refused, and no more was held than parsing takes. Returns the largest share of
/// its count that a prompt held.
fn admitting(cuts: &str, model: &ServedModel) -> f64 {
    // Just past what is not counted, where a buffer of ids has just doubled. Even, since some texts
    // repeat two letters.
    const LONG: usize = FREE + 2;
    // An allowance for what a request holds beside its prompt, and for what a tokenizer keeps of
    // its words.
    const SMALL: usize = 64 << 10;
    let user = |text: &str| chat(&format!(r#"{{"role":"user","content":"{text}"}}"#));
    let nothing = ServeLimits {
        max_held: 0,
        ..ServeLimits::default()
    };
    let none = RequestRoom::new(&nothing, 1, true);
    let all = RequestRoom::new(&ServeLimits::default(), 1, false);
    let (mut heaviest, mut wrong) = (0.0f64, Vec::new());
    for (name, (kind, body), counted) in [
        (
            "digits",
            user(&"1".repeat(LONG)),
            ENCODING * (LONG + MESSAGE),
        ),
        ("letters", user(&"ab".repeat(LONG / 2)), ENCODING * LONG),
        (
            "words of a letter",
            user(&"a ".repeat(LONG / 2)),
            ENCODING * LONG,
        ),
        (
            "a completion's digits",
            completion(&format!("\"{}\"", "1".repeat(LONG))),
            ENCODING * LONG,
        ),
        (
            "a completion's letters",
            completion(&format!("\"{}\"", "ab".repeat(LONG / 2))),
            ENCODING * LONG,
        ),
        (
            "messages",
            chat(&vec![r#"{"role":"user","content":""}"#; 1 << 13].join(",")),
            (ENCODING * MESSAGE) << 13,
        ),
        (
            "ids",
            completion(&format!("[{}1]", "1,".repeat(LONG - 1))),
            ADMITTING * LONG,
        ),
    ] {
        let whose = Some(model.chats().client(name, std::iter::empty()));
        let (most, _, first) = held(|| {
            prepare(
                kind,
                model,
                body.clone().into(),
                whose,
                &all,
                &mut Share::default(),
            )
        });
        assert!(first.is_ok(), "{cuts}, {name}: it is admitted");
        drop(first);
        println!(
            "{cuts}, {name}: {most} bytes, {:.2} of what is counted",
            most as f64 / counted as f64
        );
        if most > counted.max(parsing(kind) * body.len()) + SMALL {
            wrong.push(format!("{cuts}, {name}: {most} bytes, counted {counted}"));
        }
        heaviest = heaviest.max(most as f64 / counted as f64);
        let (_, kept, admitted) = held(|| {
            prepare(
                kind,
                model,
                body.clone().into(),
                None,
                &all,
                &mut Share::default(),
            )
        });
        let (parsed, admitted) =
            admitted.unwrap_or_else(|_| panic!("{cuts}, {name}: it is admitted"));
        let gone = match &parsed {
            Parsed::Completion(p) => p.prompt.is_empty(),
            Parsed::Chat(c) => c.segs.bytes.total() == 0,
        };
        let tokens = admitted.prompt.len();
        assert!(gone, "{cuts}, {name}: the parsed prompt is still there");
        if kept > (REPLY + REQUEST) * tokens + SMALL {
            wrong.push(format!(
                "{cuts}, {name}: it keeps {kept} bytes for {tokens} tokens"
            ));
        }
        if body.len() <= LONG {
            continue;
        }
        let (most, _, refused) = held(|| {
            prepare(
                kind,
                model,
                body.clone().into(),
                None,
                &none,
                &mut Share::default(),
            )
        });
        let refused = refused.map(drop).expect_err("there is no room");
        assert_eq!(
            refused.head,
            errors::Head::Json(Status::PayloadTooLarge),
            "{cuts}, {name}"
        );
        if most > parsing(kind) * body.len() + SMALL {
            wrong.push(format!("{cuts}, {name}: {most} bytes before the refusal"));
        }
    }
    println!("{cuts}: the heaviest is {heaviest:.2} of what is counted");
    assert!(wrong.is_empty(), "{wrong:#?}");
    heaviest
}

/// With a token for each digit, which takes the most: more than half of what is counted, so the
/// count is not far above what is held.
#[test]
fn admitting_with_a_token_a_digit_keeps_to_what_is_counted() {
    let heaviest = admitting("a digit", &served(a_token_a_byte()));
    assert!(heaviest > 0.5, "{heaviest}");
}

/// With a tokenizer that takes a text as one word.
#[test]
fn admitting_one_long_word_keeps_to_what_is_counted() {
    admitting("one word", &served(ONE_WORD.into()));
}

/// With a tokenizer of whole words.
#[test]
fn admitting_whole_words_keeps_to_what_is_counted() {
    admitting("words", &served(TOKENIZER.into()));
}
