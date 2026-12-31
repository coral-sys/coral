//! Golden tests: ids, decoded text and rendered prompts byte-identical to vLLM's own tokenizer path
//! (vLLM 0.34.0 with transformers 5.22.2 and tokenizers 0.23.3, the versions in each golden's
//! header) for Gemma 3, DeepSeek-V2-Lite and Qwen3.6. The goldens were written once by
//! `coral/tests/fixtures/text/gen_goldens.py`; these tests need neither Python nor the network.
//!
//! Qwen3.6's tokenizer files (Apache-2.0) are committed beside its goldens. Gemma 3's (Gemma Terms
//! of Use) and DeepSeek-V2-Lite's (DeepSeek model license) are not: their tests read the upstream
//! files from the directory an environment variable names (a Hugging Face snapshot directory) and
//! check each file's sha256 against the goldens before comparing, so a different file fails loudly.
//! Those tests are `#[ignore]`d in plain `cargo test` and run by the H100 package smoke, which has
//! both models' snapshots (`coral/tests/hardware/bench/README.md`).
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_frontend_openai::byte_strings::ByteStrings;
use coral_frontend_openai::stop_text::StopText;
use coral_frontend_openai::text::{
    ChatSegments, ChatTemplate, ContentFormat, KeptChats, SegmentKind, TextTokenizer,
};
use serde_json::Value;
use coral_openai_goldens::{
    fixtures, load, sha256_hex, stops, ModelFixture as Model, Source, StopReasonGolden,
};

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
        .collect()
}

fn template(m: &Model) -> ChatTemplate {
    let jinja = m
        .files
        .get("chat_template.jinja")
        .map(|b| std::str::from_utf8(b).unwrap());
    ChatTemplate::from_hf(&m.files["tokenizer_config.json"], jinja)
        .unwrap()
        .unwrap()
}

fn check(model: &str, source: Source) {
    let m = load(model, source);
    let tok = TextTokenizer::from_json(&m.files["tokenizer.json"]).unwrap();
    for case in m.golden["encode"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let add = case["add_special_tokens"].as_bool().unwrap();
        let want = ids(&case["ids"]);
        assert_eq!(tok.encode(text, add).unwrap(), want, "{model}/{name}: ids");
        assert_eq!(
            tok.decode(&want, false).unwrap(),
            case["decode"].as_str().unwrap(),
            "{model}/{name}: decode"
        );
        let skip = case["decode_skip_special"].as_str().unwrap();
        assert_eq!(
            tok.decode(&want, true).unwrap(),
            skip,
            "{model}/{name}: decode, specials skipped"
        );
        // The streamed bytes concatenate to the decode of the whole sequence.
        let all: Vec<u8> = want
            .iter()
            .flat_map(|&i| tok.token_bytes(i).unwrap().to_vec())
            .collect();
        assert_eq!(
            String::from_utf8_lossy(&all),
            case["decode"].as_str().unwrap(),
            "{model}/{name}: token bytes"
        );
        let mut streamed = Vec::new();
        for &i in &want {
            tok.push_bytes(i, &mut streamed);
        }
        assert_eq!(
            String::from_utf8_lossy(&streamed),
            skip,
            "{model}/{name}: push_bytes"
        );
        if name == "utf8_split" {
            let split = want
                .iter()
                .any(|&i| std::str::from_utf8(tok.token_bytes(i).unwrap()).is_err());
            assert!(
                split,
                "{model}: the UTF-8 case has no token ending inside a character"
            );
        }
        if add {
            assert_eq!(
                tok.prompt(text),
                Some(want.clone()).filter(|w| !w.is_empty()),
                "{model}/{name}: prompt"
            );
        }
    }
    let template = template(&m);
    let want = match m.golden["content_format"].as_str().unwrap() {
        "string" => ContentFormat::String,
        "openai" => ContentFormat::OpenAi,
        f => panic!("{model}: content format {f}"),
    };
    assert_eq!(
        template.content_format(),
        want,
        "{model}: content format, as vLLM detects it"
    );
    let mut chats = vec![];
    for case in m.golden["chat"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let prompt = render(
            &template,
            &case["messages"],
            case["add_generation_prompt"].as_bool().unwrap(),
        )
        .unwrap();
        assert_eq!(
            prompt,
            case["prompt"].as_str().unwrap(),
            "{model}/{name}: rendered prompt"
        );
        assert_eq!(
            tok.chat_prompt(&prompt),
            Some(ids(&case["ids"])),
            "{model}/{name}: chat prompt ids"
        );
        assert_eq!(
            tok.prompt(&prompt),
            Some(ids(&case["ids_with_specials"])),
            "{model}/{name}: ids with specials"
        );
        chats.push(prompt);
    }
    keeps(&tok, &m.files["tokenizer.json"], &chats, model);
    // An image model's image chats: the template's own marker for each image part, encoded as its
    // one special token.
    for case in m
        .golden
        .get("image_chat")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let name = case["name"].as_str().unwrap();
        let prompt = render(
            &template,
            &case["messages"],
            case["add_generation_prompt"].as_bool().unwrap(),
        )
        .unwrap();
        assert_eq!(
            prompt,
            case["prompt"].as_str().unwrap(),
            "{model}/{name}: rendered image-chat prompt"
        );
        assert_eq!(
            tok.chat_prompt(&prompt),
            Some(ids(&case["ids"])),
            "{model}/{name}: image-chat prompt ids"
        );
        let marker = case["image_marker"].as_str().unwrap();
        let marker_id = u32::try_from(case["image_marker_id"].as_u64().unwrap()).unwrap();
        assert_eq!(
            tok.encode(marker, false).unwrap(),
            vec![marker_id],
            "{model}/{name}: the image marker is one token"
        );
    }
}

/// Renders the OpenAI-shaped `messages` (each content a string, or a list of text and `image_url`
/// parts) with `template`.
fn render(
    template: &ChatTemplate,
    messages: &Value,
    gen: bool,
) -> Result<String, coral_frontend_openai::text::TextError> {
    let (mut roles, mut msg, mut kind, mut text) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, m) in messages.as_array().unwrap().iter().enumerate() {
        roles.push(m["role"].as_str().unwrap());
        match &m["content"] {
            Value::String(t) => {
                msg.push(u32::try_from(i).unwrap());
                kind.push(SegmentKind::Text);
                text.push(t.as_str());
            }
            Value::Array(parts) => {
                for p in parts {
                    msg.push(u32::try_from(i).unwrap());
                    if p["type"] == "image_url" {
                        kind.push(SegmentKind::Image);
                        text.push("");
                    } else {
                        kind.push(SegmentKind::Text);
                        text.push(p["text"].as_str().unwrap());
                    }
                }
            }
            c => panic!("content {c}"),
        }
    }
    template.render(&ChatSegments::new(&roles, &msg, &kind, &text).unwrap(), gen)
}

#[test]
fn qwen3_6() {
    check("qwen3_6", Source::Committed);
}

/// **How long a long prompt takes to encode** (Qwen3.6's tokenizer, about 100,000 tokens of English
/// text), printed for the transport's choice to encode long prompts off the connection's worker. A
/// measurement, not a check: run with `cargo test --release -p coral-openai-goldens --test text --
/// --ignored --nocapture encode_time`.
#[test]
#[ignore = "a timing measurement, printed; no pass or fail"]
fn encode_time_of_a_long_prompt() {
    let m = load("qwen3_6", Source::Committed);
    let tok = TextTokenizer::from_json(&m.files["tokenizer.json"]).unwrap();
    let sentence = "The quick brown fox jumps over the lazy dog while the server streams tokens to many clients. ";
    let text = sentence.repeat(5_500);
    let t = std::time::Instant::now();
    let ids = tok.prompt(&text).unwrap();
    let took = t.elapsed();
    eprintln!(
        "encode: {} tokens from {} bytes in {:?} ({:.2} us a token)",
        ids.len(),
        text.len(),
        took,
        took.as_secs_f64() * 1e6 / ids.len() as f64
    );
}

#[test]
#[ignore = "needs Gemma 3's tokenizer files (Gemma Terms of Use, not committed) in CORAL_HF_GEMMA3_DIR; run by the H100 package smoke"]
fn gemma3() {
    check("gemma3", Source::Env("CORAL_HF_GEMMA3_DIR"));
}

#[test]
#[ignore = "needs DeepSeek-V2-Lite's tokenizer files (DeepSeek model license, not committed) in CORAL_HF_DEEPSEEK_V2_LITE_DIR; run by the H100 package smoke"]
fn deepseek_v2_lite() {
    check(
        "deepseek_v2_lite",
        Source::Env("CORAL_HF_DEEPSEEK_V2_LITE_DIR"),
    );
}

/// The double-BOS guard: a Gemma chat prompt's ids hold exactly one BOS, because the template
/// writes it and the chat encode adds none. Encoding the rendered text as a completion prompt would
/// add a second; the goldens record that too, so this test fails if the two paths ever agree by
/// accident.
#[test]
#[ignore = "needs Gemma 3's tokenizer files (Gemma Terms of Use, not committed) in CORAL_HF_GEMMA3_DIR; run by the H100 package smoke"]
fn gemma3_chat_prompt_has_one_bos() {
    let m = load("gemma3", Source::Env("CORAL_HF_GEMMA3_DIR"));
    let tok = TextTokenizer::from_json(&m.files["tokenizer.json"]).unwrap();
    let bos = tok.encode("", true).unwrap();
    assert_eq!(bos.len(), 1, "Gemma's post-processor adds one BOS");
    let messages = serde_json::json!([{"role": "user", "content": "Hello! Who are you?"}]);
    let prompt = render(&template(&m), &messages, true).unwrap();
    let count = |ids: &[u32]| ids.iter().filter(|&&i| i == bos[0]).count();
    assert_eq!(
        count(&tok.chat_prompt(&prompt).unwrap()),
        1,
        "chat prompt: exactly one BOS"
    );
    assert_eq!(
        count(&tok.prompt(&prompt).unwrap()),
        2,
        "the completion encode of the same text doubles it"
    );
}

/// The committed goldens record the double BOS a completion-style encode would give, so the guard
/// above is checked against Hugging Face even where the Gemma files are absent.
#[test]
fn gemma3_goldens_record_one_bos_on_the_chat_path() {
    let golden: Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("gemma3/golden.json")).unwrap())
            .unwrap();
    let bos = ids(&golden["encode"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "empty")
        .unwrap()["ids"]);
    assert_eq!(bos.len(), 1);
    for case in golden["chat"].as_array().unwrap() {
        let count = |v: &Value| ids(v).iter().filter(|&&i| i == bos[0]).count();
        assert_eq!(count(&case["ids"]), 1, "{}: chat path", case["name"]);
        assert_eq!(
            count(&case["ids_with_specials"]),
            2,
            "{}: completion encode",
            case["name"]
        );
    }
}

/// The committed Gemma 3 image-chat goldens hold exactly one image marker token per image part in
/// vLLM's chat-path ids (the marker's expansion into image tokens is the multimodal path's, not
/// recorded here), checked even where the Gemma files are absent.
#[test]
fn gemma3_image_goldens_hold_one_marker_per_image() {
    let golden: Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("gemma3/golden.json")).unwrap())
            .unwrap();
    let cases = golden["image_chat"]
        .as_array()
        .expect("gemma3 golden.json has image_chat cases");
    assert!(!cases.is_empty());
    for case in cases {
        let marker = u32::try_from(case["image_marker_id"].as_u64().unwrap()).unwrap();
        let images = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["content"].as_array())
            .flatten();
        let images = images.filter(|p| p["type"] == "image_url").count();
        let chat = ids(&case["ids"]);
        assert_eq!(
            chat.iter().filter(|&&i| i == marker).count(),
            images,
            "{}: one marker per image",
            case["name"]
        );
    }
}

#[test]
fn qwen_refuses_an_empty_conversation() {
    let m = load("qwen3_6", Source::Committed);
    let none = ChatSegments::new(&[], &[], &[], &[]).unwrap();
    assert!(template(&m)
        .render(&none, true)
        .unwrap_err()
        .0
        .contains("No messages provided"));
}

/// DeepSeek-V2-Lite's tokenizer_config.json says `add_bos_token: true`, but its tokenizer.json's
/// post-processor adds no BOS. vLLM 0.34 (transformers 5.22.2 loads it as a `TokenizersBackend`)
/// follows tokenizer.json, so a completion prompt gets no BOS, and we match vLLM: the goldens were
/// recorded through vLLM's own tokenizer. The chat template writes the BOS on the chat path.
#[test]
fn deepseek_completion_prompts_follow_vllm_not_add_bos_token() {
    let golden: Value = serde_json::from_slice(
        &std::fs::read(fixtures().join("deepseek_v2_lite/golden.json")).unwrap(),
    )
    .unwrap();
    let empty = golden["encode"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "empty")
        .unwrap();
    assert_eq!(empty["add_special_tokens"], true);
    assert_eq!(
        ids(&empty["ids"]),
        Vec::<u32>::new(),
        "vLLM adds no BOS to a DeepSeek-V2-Lite completion prompt"
    );
    for case in golden["chat"].as_array().unwrap() {
        assert_eq!(
            ids(&case["ids"]).first(),
            Some(&100000),
            "{}: the template writes the BOS",
            case["name"]
        );
    }
}

#[test]
fn sha256_matches_the_standard_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let long = vec![b'a'; 1000];
    assert_eq!(
        sha256_hex(&long),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}

/// **The text vLLM keeps at a stop token** (`stop_golden.json`, from vLLM 0.34.0's own incremental
/// detokenizer fed one token per step): a request that ends at one of its `stop_token_ids` reports
/// the token but leaves its text out, unless `include_stop_str_in_output`; with no stop at all the
/// text is every token's. Our decode of the ids vLLM keeps, without the stop token's text unless
/// included, is vLLM's text, and its streamed pieces add up to it. The tokenizer's end-of-sequence
/// id (`stop_reason` null in vLLM) is `<|im_end|>`.
#[test]
fn qwen_stop_token_text_is_vllms() {
    let (m, cases) = stops("qwen3_6");
    let tok = TextTokenizer::from_json(&m.files["tokenizer.json"]).unwrap();
    assert_eq!(
        tok.eos_id(&m.files["tokenizer_config.json"]).unwrap(),
        Some(248046)
    );
    let mut checked = 0;
    for c in cases.iter().filter(|c| c.stop.is_empty()) {
        // The cases with stop strings are `qwen_stop_string_text_is_vllms`'s.
        let at_stop_token = matches!(c.stop_reason, StopReasonGolden::Token(_));
        let shown = if at_stop_token && !c.include {
            &c.kept_ids[..c.kept_ids.len() - 1]
        } else {
            &c.kept_ids[..]
        };
        assert_eq!(tok.decode(shown, true).unwrap(), c.text, "{}", c.name);
        assert_eq!(
            c.deltas.concat(),
            c.text,
            "{}: the streamed pieces add up to the text",
            c.name
        );
        if let StopReasonGolden::Token(t) = c.stop_reason {
            assert_eq!(Some(&t), c.kept_ids.last(), "{}", c.name);
            assert_eq!(c.finish_reason, "stop");
        }
        checked += 1;
    }
    assert_eq!(
        checked, 4,
        "no_stop and stop_token_id, each with include_stop_str_in_output false and true"
    );
}

/// **The text vLLM keeps at a stop string** (the cases of `stop_golden.json` that have one). Each
/// token's bytes go into the matcher one token a step, as vLLM was fed: it names the string that
/// vLLM names, stops at the token where vLLM stops and keeps vLLM's text. A request's stop token
/// ends it before the token's text reaches the matcher, unless included.
#[test]
fn qwen_stop_string_text_is_vllms() {
    let (m, cases) = stops("qwen3_6");
    let tok = TextTokenizer::from_json(&m.files["tokenizer.json"]).unwrap();
    let mut checked = 0;
    for c in cases.iter().filter(|c| !c.stop.is_empty()) {
        let mut strings = ByteStrings::new();
        c.stop
            .iter()
            .for_each(|s| strings.push_string(s.as_bytes()));
        let mut matcher = StopText::of_stops(&strings, c.include);
        let (mut hit, mut taken) = (None, 0);
        for &id in &c.ids {
            taken += 1;
            let stop_token = c.stop_token_ids.contains(&id);
            if !stop_token || c.include {
                let mut bytes = Vec::new();
                tok.push_bytes(id, &mut bytes);
                hit = matcher.push(&bytes);
            }
            if stop_token || hit.is_some() {
                break;
            }
        }
        let mut sent = Vec::new();
        matcher.release(true, &mut sent);
        assert_eq!(String::from_utf8_lossy(&sent), c.text, "{}", c.name);
        assert_eq!(taken, c.kept_ids.len(), "{}: the tokens taken", c.name);
        if let StopReasonGolden::Text(want) = &c.stop_reason {
            assert_eq!(
                hit.map(|k| &c.stop[k]),
                Some(want),
                "{}: the stop string",
                c.name
            );
        } else {
            assert_eq!(hit, None, "{}: no stop string", c.name);
        }
        checked += 1;
    }
    assert_eq!(checked, 20, "every case with a stop string");
}

/// The tokens of a chat are the same from every kept beginning, for the texts `all` one after the
/// other: how many tokens there were, and how many were taken from a kept chat.
fn kept_as_whole(tok: &TextTokenizer, all: &[String]) -> (usize, u64) {
    let kept = KeptChats::at_most(1 << 24, 40);
    let me = Some(kept.client("127.0.0.1", std::iter::empty()));
    let mut tokens = 0;
    for text in all {
        let whole = tok.chat_prompt(text);
        assert_eq!(kept.chat_prompt(tok, me, text), whole, "{text:?}");
        tokens += whole.map_or(0, |ids| ids.len());
    }
    (tokens, kept.again())
}

/// Texts made of `marks`, of their halves and of pieces that a tokenizer may join or change across
/// a cut: every second one goes on from an earlier one, cut at some letter.
fn broken_texts(marks: &[String], count: usize) -> Vec<String> {
    let halves = marks.iter().flat_map(|m| {
        let at = m
            .char_indices()
            .nth(m.chars().count() / 2)
            .map_or(0, |(i, _)| i);
        [m[..at].to_string(), m[at..].to_string()]
    });
    let plain = [
        "a",
        " a",
        "Hello",
        " world",
        "'s",
        "12",
        "345",
        " ",
        "  ",
        "\n",
        "\n\n",
        "\r\n",
        "\t",
        "é",
        "e",
        "\u{301}",
        "\u{327}",
        "한",
        "\u{1100}",
        "\u{1161}",
        "你好",
        "▁",
        "�",
        "🙂",
        "\u{200d}",
        "👩",
        "<",
        "|",
        ">",
        "<|",
        "|>",
        "<unk>",
        "<0x0A>",
        "<think>",
        "</think>",
        "<tool_call>",
        "user\n",
        "assistant\n",
        "\u{a0}",
        "\u{3000}",
        ".",
        "!?",
    ];
    let pieces: Vec<String> = marks
        .iter()
        .cloned()
        .chain(halves)
        .chain(plain.map(String::from))
        .collect();
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    let mut below = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        usize::try_from(x % n as u64).unwrap()
    };
    let mut all: Vec<String> = vec![];
    for i in 0..count {
        let mut t = String::new();
        if i % 2 == 1 {
            // One of the last, which are still kept.
            let old: Vec<char> = all[i - 1 - below(i.min(20))].chars().collect();
            t.extend(&old[..old.len() - below(old.len().min(12) + 1)]);
        }
        // Every second piece is a mark or a half of one.
        (0..1 + below(12)).for_each(|k| {
            t += &pieces[below(if k % 2 == 0 {
                marks.len() * 3
            } else {
                pieces.len()
            })]
        });
        all.push(t);
    }
    all
}

/// The special tokens of a `tokenizer.json`, at most ten.
fn special(json: &[u8]) -> Vec<String> {
    let doc: Value = serde_json::from_slice(json).unwrap();
    let all = doc["added_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|t| t["special"] == true);
    all.map(|t| t["content"].as_str().unwrap().to_string())
        .take(10)
        .collect()
}

/// **A chat's tokens do not hang on what was kept of it**: the goldens' chats, each and then with
/// another behind it, and thousands of texts made to break a cut, with the model's own tokenizer.
fn keeps(tok: &TextTokenizer, json: &[u8], chats: &[String], name: &str) {
    assert!(
        tok.has_marks(),
        "{name}: the tokenizer starts anew nowhere, so no chat is kept"
    );
    let on: Vec<String> = chats
        .iter()
        .flat_map(|c| [c.clone(), format!("{c}{}", chats[0])])
        .collect();
    let (tokens, again) = kept_as_whole(tok, &on);
    assert!(
        chats.is_empty() || again > 0,
        "{name}: no chat went on from a kept one"
    );
    let (more, more_again) = kept_as_whole(tok, &broken_texts(&special(json), 3000));
    println!("{name}: {again} of {tokens} tokens of the chats taken from a kept one, {more_again} of {more} of the made texts");
    assert!(more_again > 3000, "{name}: {more_again}");
}

/// The same for each `<name>.json` in the directory that `CORAL_TOKENIZERS` names, and how long the
/// next turn of a long chat takes. By hand: a served model's tokenizer that may not be committed.
#[test]
#[ignore = "needs tokenizer files that are not committed, in the directory CORAL_TOKENIZERS; by hand"]
fn kept_chats_of_other_tokenizers() {
    let dir = std::env::var("CORAL_TOKENIZERS").unwrap();
    let mut asked = 0;
    for f in std::fs::read_dir(dir).unwrap() {
        let path = f.unwrap().path();
        let json = std::fs::read(&path).unwrap();
        let tok = TextTokenizer::from_json(&json).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        keeps(&tok, &json, &[], &name);
        next_turn(&tok, &special(&json)[0], &name);
        asked += 1;
    }
    assert!(asked > 0);
}

/// Prints how long the next turn of a chat takes to encode, whole and with the chat kept: messages
/// of this package's own texts, the middle of nine chats. The kept way goes first, for the crate
/// remembers words that it has cut.
fn next_turn(tok: &TextTokenizer, mark: &str, name: &str) {
    let text = concat!(
        include_str!("text.rs"),
        include_str!("pictures.rs"),
        include_str!("../src/lib.rs")
    );
    let words: Vec<&str> = text.split_inclusive(' ').collect();
    for messages in [4usize, 14, 40] {
        let (mut whole, mut kept_us, mut n) = (vec![], vec![], 0);
        for chat in 0..9 {
            let message = |i: usize| -> String {
                words
                    .iter()
                    .cycle()
                    .skip((chat * 1_709 + i * 180) % words.len())
                    .take(90 + 90 * (i % 2))
                    .copied()
                    .collect()
            };
            let turn = |last: usize| {
                (0..last)
                    .map(|i| format!("{mark}{}", message(i)))
                    .collect::<String>()
                    + mark
            };
            let kept = KeptChats::default();
            let me = Some(kept.client("127.0.0.1", std::iter::empty()));
            kept.chat_prompt(tok, me, &turn(messages - 2)).unwrap();
            let text = turn(messages);
            let t = std::time::Instant::now();
            let a = kept.chat_prompt(tok, me, &text).unwrap();
            kept_us.push(t.elapsed().as_micros());
            let t = std::time::Instant::now();
            assert_eq!(tok.chat_prompt(&text).unwrap(), a);
            whole.push(t.elapsed().as_micros());
            n = a.len();
        }
        whole.sort_unstable();
        kept_us.sort_unstable();
        println!(
            "{name}: {messages} messages, {n} tokens: {} us whole, {} us with the chat kept",
            whole[4], kept_us[4]
        );
    }
}
