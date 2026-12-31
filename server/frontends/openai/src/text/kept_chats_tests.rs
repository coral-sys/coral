//! Tests with small made-up tokenizers, so that each text's tokens can be worked out by hand. The
//! served models' own tokenizers are tested in coral-openai-goldens.
use super::*;
use serde_json::json;

const MARK: &str = "<m>";

fn token(id: u32, text: &str) -> Value {
    json!({"id": id, "content": text, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})
}

/// A tokenizer with the marks `<m>` and `<e>`, changed by `edit`. Its model merges the letters of
/// `ab`, `abc` and `<m` into one token wherever they are adjacent.
fn made(edit: impl FnOnce(&mut Value)) -> TextTokenizer {
    made_with(edit).0
}

/// The same, with the text of its first added token.
fn made_with(edit: impl FnOnce(&mut Value)) -> (TextTokenizer, String) {
    let letters = [
        "a", "b", "c", "<", ">", "m", "e", " ", "ab", "abc", "<m", "?",
    ];
    let vocab: serde_json::Map<String, Value> = letters
        .iter()
        .zip(0u32..)
        .map(|(l, id)| (l.to_string(), json!(id)))
        .collect();
    let mut doc = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [token(12, MARK), token(13, "<e>")],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": "?", "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab,
                  "merges": ["a b", "ab c", "< m"]}
    });
    edit(&mut doc);
    let first = doc["added_tokens"][0]["content"]
        .as_str()
        .expect("a text")
        .to_string();
    (
        TextTokenizer::from_json(doc.to_string().as_bytes()).expect("loads"),
        first,
    )
}

fn me(kept: &KeptChats) -> Option<ChatOwner> {
    Some(kept.client("192.0.2.1", std::iter::empty()))
}

/// `count` texts of a few pieces each. Every second one continues an earlier one that is cut
/// somewhere.
fn texts(pieces: &[&str], count: usize) -> Vec<String> {
    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    let mut below = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    let mut all: Vec<String> = vec![];
    for i in 0..count {
        let mut t = match i % 2 {
            1 => {
                // One of the last 20, which may still be kept.
                let old: Vec<char> = all[i - 1 - below(i.min(20))].chars().collect();
                old[..old.len() - below(old.len().min(6) + 1)]
                    .iter()
                    .collect()
            }
            _ => String::new(),
        };
        (0..1 + below(9)).for_each(|_| t += pieces[below(pieces.len())]);
        all.push(t);
    }
    all
}

/// **A text has the same tokens from every kept beginning**: thousands of texts of marks, parts of
/// marks, letters that merge, and spaces, half of which continue another.
#[test]
fn a_text_has_the_same_tokens_from_every_kept_beginning() {
    let pieces = [
        MARK, "<e>", "<", "m", "m>", ">", "a", "b", "c", "ab", " ", "  ", "é", "<m><m>",
    ];
    let as_deepseek = |doc: &mut Value| {
        doc["normalizer"] = json!({"type": "Sequence", "normalizers": []});
        (0..2).for_each(|i| doc["added_tokens"][i]["normalized"] = json!(true));
    };
    for t in [made(|_| ()), made(as_deepseek)] {
        assert!(t.has_marks());
        let kept = KeptChats::at_most(1 << 20, 64);
        for text in texts(&pieces, 4000) {
            assert_eq!(
                kept.chat_prompt(&t, me(&kept), &text),
                t.chat_prompt(&text),
                "{text:?}"
            );
        }
        assert!(
            kept.again() > 4000,
            "{} tokens were taken from a kept text",
            kept.again()
        );
    }
}

/// **Where a mark may be**: after other text, nowhere, twice in a row, at the end; and a change of
/// one letter before it.
#[test]
fn a_mark_may_stand_anywhere() {
    let t = made(|_| ());
    let kept = KeptChats::default();
    for (text, again) in [
        ("ab", 0),
        ("abc", 0),
        ("abc<m>ab", 0),
        // `abc` is reused; the text from the mark on is encoded anew.
        ("abc<m>abc", 1),
        ("abc<m><m>", 1),
        ("abc<m><m><e>", 2),
        ("abc<m><m><e>", 3),
        ("abb<m><m><e>", 0),
        ("<m>ab", 0),
        ("<m>ab<m>", 0),
        ("<m>ab<m>c", 2),
    ] {
        let before = kept.again();
        assert_eq!(
            kept.chat_prompt(&t, me(&kept), text),
            t.chat_prompt(text),
            "{text}"
        );
        assert_eq!(kept.again() - before, again, "{text}");
    }
    assert_eq!(kept.chat_prompt(&t, me(&kept), ""), None);
}

/// **An added token across which the tokenizer may read is no mark, and a tokenizer with a step of
/// an unknown kind has none**, and the texts get the tokens of the whole. Where a case names a text
/// that shows why, the two parts, cut before the mark and encoded apart, do not give the tokens of
/// the whole.
#[test]
fn a_tokenizer_that_may_read_across_a_mark_keeps_nothing() {
    type Edit = fn(&mut Value);
    let all: [(&str, Edit, Option<&str>); 17] = [
        (
            "a mark that is a word of its own",
            |d| d["added_tokens"][0]["single_word"] = json!(true),
            Some("ab|<m> c"),
        ),
        (
            "a mark that takes the space before it",
            |d| d["added_tokens"][0]["lstrip"] = json!(true),
            Some("a |<m>b"),
        ),
        (
            "a mark that takes the space behind it",
            |d| d["added_tokens"][0]["rstrip"] = json!(true),
            None,
        ),
        (
            "a longer token around the mark",
            |d| d["added_tokens"][1] = token(13, "b<m>"),
            Some("ab|<m>c"),
        ),
        (
            "a longer token from the mark on",
            |d| d["added_tokens"][1] = token(13, "<m>c"),
            None,
        ),
        (
            "a token that ends with the mark's beginning",
            |d| d["added_tokens"][1] = token(13, "b<"),
            Some("ab|<m>c"),
        ),
        (
            "a mark that ends with its own beginning",
            |d| d["added_tokens"][0] = token(12, "<m<"),
            Some("a<m|<m<"),
        ),
        (
            "a mark that begins with a space, behind a token that takes it",
            |d| {
                d["added_tokens"] = json!([token(12, " m"), token(13, "<e>")]);
                d["added_tokens"][1]["rstrip"] = json!(true);
            },
            None,
        ),
        (
            "a normalized mark behind a normalizer",
            |d| {
                (0..2).for_each(|i| d["added_tokens"][i]["normalized"] = json!(true));
                d["normalizer"] = json!({"type": "NFC"});
            },
            None,
        ),
        (
            "a normalizer that takes the ends off",
            |d| {
                d["normalizer"] = json!({"type": "Strip", "strip_left": true, "strip_right": true});
            },
            None,
        ),
        (
            "a space before the first word of a text",
            |d| {
                d["pre_tokenizer"] = json!({"type": "Metaspace", "replacement": "?", "prepend_scheme": "first", "split": true});
            },
            None,
        ),
        (
            "a space before each",
            |d| {
                d["pre_tokenizer"] = json!({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": false});
            },
            None,
        ),
        (
            "a step that nobody read, in a list",
            |d| {
                d["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, {"type": "Punctuation", "behavior": "Isolated"}]});
            },
            None,
        ),
        (
            "a text cut to a length",
            |d| {
                d["truncation"] = json!({"direction": "Right", "max_length": 3, "strategy": "LongestFirst", "stride": 0});
            },
            Some("abcabc|<m>abcabc"),
        ),
        (
            "a text filled to a length",
            |d| {
                d["padding"] = json!({"strategy": {"Fixed": 9}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "a"});
            },
            Some("ab|<m>c"),
        ),
        (
            "another kind of model",
            |d| {
                let vocab = json!([["?", 0.0], ["a", -1.0], ["b", -1.5], ["ab", -2.0]]);
                d["model"] =
                    json!({"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": false});
            },
            None,
        ),
        (
            "two tokens of one text",
            |d| d["added_tokens"][1] = token(13, MARK),
            None,
        ),
    ];
    for (what, edit, seen) in all {
        let (t, first) = made_with(edit);
        let kept = KeptChats::default();
        for text in ["ab<m>c", "ab<m>cab", "a<m<m<", "<e> mb", "ab<m> c"] {
            // The other added token may still be a mark, so the store is used all the same.
            assert_eq!(
                kept.chat_prompt(&t, me(&kept), text),
                t.chat_prompt(text),
                "{what}: {text}"
            );
        }
        assert!(!t.marks.0.values().any(|m| *m == first), "{what}");
        if let Some((a, b)) = seen.and_then(|s| s.split_once('|')) {
            let part = |s: &str| t.chat_prompt(s).unwrap_or_default();
            assert_ne!(
                [part(a), part(b)].concat(),
                part(&format!("{a}{b}")),
                "{what}: nothing to see on {a}{b}"
            );
        }
    }
    // With a dropout the same text gets different tokens each time, so there is nothing to compare.
    assert!(!made(|d| d["model"]["dropout"] = json!(0.5)).has_marks());
}

/// **No token is added in front of a part**: a tokenizer whose post-processor puts one before a
/// prompt adds none to a chat, reused or not.
#[test]
fn a_kept_chat_gets_no_first_token() {
    let t = made(|d| {
        d["post_processor"] = json!({"type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<e>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<e>": {"id": "<e>", "ids": [13], "tokens": ["<e>"]}}});
    });
    let kept = KeptChats::default();
    for text in ["ab<m>c", "ab<m>c<m>ab"] {
        assert_eq!(kept.chat_prompt(&t, me(&kept), text), t.chat_prompt(text));
        assert_eq!(t.prompt(text).map(|ids| ids[0]), Some(13));
    }
    assert_eq!(
        kept.chat_prompt(&t, me(&kept), "ab<m>c<m>ab"),
        Some(vec![8, 12, 2, 12, 8])
    );
    assert!(kept.again() > 0);
}

/// **What is kept stays within its limits**, even with texts larger than the whole store among
/// them, and a store that keeps nothing gives the same tokens.
#[test]
fn what_is_kept_has_a_limit() {
    let t = made(|_| ());
    for (bytes, chats) in [
        (4000, 5),
        (4000, 1000),
        (1 << 20, 3),
        (0, 0),
        (100, 1),
        (1 << 20, 0),
    ] {
        let kept = KeptChats::at_most(bytes, chats);
        for i in 0..300 {
            let text = format!(
                "{}<m>{}<e>",
                "ab".repeat(i % 7),
                "c".repeat(if i % 11 == 0 { 5000 } else { i % 13 })
            );
            assert_eq!(kept.chat_prompt(&t, me(&kept), &text), t.chat_prompt(&text));
            let (n, size) = kept.size();
            assert!(
                n <= chats && size <= bytes,
                "{n} chats of {size} bytes, at most {chats} of {bytes}"
            );
        }
    }
    // The chat that was continued last stays.
    let kept = KeptChats::at_most(1 << 20, 2);
    let ask = |text: &str| {
        let before = kept.again();
        assert_eq!(kept.chat_prompt(&t, me(&kept), text), t.chat_prompt(text));
        kept.again() - before
    };
    assert_eq!(
        [ask("a<m>"), ask("b<m>"), ask("a<m>c<m>"), ask("c<m>")],
        [0, 0, 1, 0]
    );
    assert_eq!([ask("a<m>c<m>b"), ask("b<m>c")], [3, 0]);
}

/// **A text is reused only for the client that sent it.** Another address, or the same address with
/// other identifying headers or with none, reuses nothing of it. A text without a client is not
/// kept.
#[test]
fn a_text_is_used_again_for_its_own_client_alone() {
    let t = made(|_| ());
    let kept = KeptChats::default();
    let who = |last: u8, says: &[(&str, &str)]| {
        Some(kept.client(
            &format!("192.0.2.{last}"),
            says.iter().map(|(a, b)| (*a, b.as_bytes())),
        ))
    };
    let all = [
        who(1, &[]),
        who(2, &[]),
        who(1, &[("authorization", "x")]),
        who(1, &[("authorization", "y")]),
        who(1, &[("x-api-key", "x")]),
        who(1, &[("authorization", "x"), ("forwarded", "z")]),
    ];
    let text = "ab<m>c";
    kept.chat_prompt(&t, None, text);
    assert_eq!(kept.size(), (0, 0));
    for (i, one) in all.iter().enumerate() {
        assert_eq!(kept.chat_prompt(&t, *one, text), t.chat_prompt(text));
        assert_eq!((kept.again(), kept.size().0), (0, i + 1), "client {i}");
    }
    kept.chat_prompt(&t, who(1, &[("authorization", "x")]), text);
    assert_eq!((kept.again(), kept.size().0), (1, all.len()));
}
