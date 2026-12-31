//! The tiny model's text side, as a Hugging Face model directory would hold it: one character a
//! token, and token 31 ends a reply. Written out here, so that a server test needs no download.
use serde_json::json;

/// The characters of tokens 0 to 30. Token 31 is [`END`].
pub const LETTERS: &str = "abcdefghijklmnopqrstuvwxyz .,!?";

/// The text of the token that ends a reply, the model's `eos_token_id`.
pub const END: &str = "<|end|>";

/// The text of ordinary tokens; `None` for one that is not below 31.
pub fn text(ids: &[u32]) -> Option<String> {
    ids.iter()
        .map(|id| LETTERS.chars().nth(*id as usize))
        .collect()
}

/// The bytes of `tokenizer.json`: a byte-level tokenizer without merges, which adds nothing to a
/// prompt.
pub fn tokenizer_json() -> String {
    // A byte-level tokenizer writes a space as U+0120.
    let stored = |c: char| if c == ' ' { '\u{120}' } else { c };
    let ordinary = LETTERS
        .chars()
        .enumerate()
        .map(|(id, c)| (stored(c).to_string(), json!(id)));
    let vocab: serde_json::Map<String, serde_json::Value> = ordinary.collect();
    let level = json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false });
    let end = json!({
        "id": 31, "content": END, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
        "special": true
    });
    let model = json!({
        "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
        "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
        "vocab": vocab, "merges": []
    });
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [end], "normalizer": null,
        "pre_tokenizer": level, "post_processor": null, "decoder": level, "model": model
    })
    .to_string()
}

/// The bytes of `tokenizer_config.json`. Its chat template writes the messages one after another
/// and nothing else, so a chat of one message is that message's prompt.
pub fn tokenizer_config_json() -> String {
    let template = "{% for m in messages %}{{ m['content'] }}{% endfor %}";
    json!({ "eos_token": END, "model_max_length": 64, "chat_template": template }).to_string()
}
