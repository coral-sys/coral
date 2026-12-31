//! The tiny tokenizer through the text frontend's loader.
use coral_frontend_openai::text::{ChatTemplate, TextTokenizer};
use coral_test_plans::tiny::words::{text, tokenizer_config_json, tokenizer_json, END};
use coral_test_plans::tiny::CLIENTS;

#[test]
fn a_prompts_text_is_its_tokens() {
    let t = TextTokenizer::from_json(tokenizer_json().as_bytes()).expect("a tokenizer");
    assert_eq!(t.len(), 32);
    for c in &CLIENTS {
        let written = text(c.prompt).expect("ordinary tokens");
        assert_eq!(t.prompt(&written).expect("tokens"), c.prompt);
        assert_eq!(
            t.decode(&c.tokens, true).expect("text"),
            text(&c.tokens).expect("ordinary tokens")
        );
    }
    // A character outside the 31 is no token.
    assert_ne!(t.prompt("a-b"), Some(vec![0, 27, 1]));
}

#[test]
fn the_end_token_ends_a_reply_and_the_chat_template_adds_nothing() {
    let t = TextTokenizer::from_json(tokenizer_json().as_bytes()).expect("a tokenizer");
    let config = tokenizer_config_json();
    assert_eq!(t.eos_id(config.as_bytes()).expect("a config"), Some(31));
    assert!(t.is_special(31) && !t.is_special(0));
    assert_eq!(t.encode(END, false).expect("tokens"), [31]);
    assert!(ChatTemplate::from_hf(config.as_bytes(), None)
        .expect("a config")
        .is_some());
}
