//! A small model with Llama 3.1's keys: two layers, f32, the output head tied to the token table.
use coral_model_llama31::{Config, Model};
use coral_test_plans::config;
use coral_test_plans::llama::EIGHT_B;

/// The 8B model's `config.json` with small sizes. Each value stands once in the file.
pub fn tiny() -> Model {
    with_key_heads(1)
}

/// [`tiny`] with another number of key heads. Two cards need an even one.
pub fn with_key_heads(heads: u64) -> Model {
    let key_heads = format!("\"num_key_value_heads\":{heads}");
    let sizes = [
        ("\"hidden_size\":4096", "\"hidden_size\":16"),
        ("\"intermediate_size\":14336", "\"intermediate_size\":24"),
        ("\"num_attention_heads\":32", "\"num_attention_heads\":2"),
        ("\"num_hidden_layers\":32", "\"num_hidden_layers\":2"),
        ("\"num_key_value_heads\":8", &key_heads),
        ("\"vocab_size\":128256", "\"vocab_size\":32"),
        (
            "\"tie_word_embeddings\":false",
            "\"tie_word_embeddings\":true",
        ),
        ("\"bfloat16\"", "\"float32\""),
    ];
    let text = sizes.iter().fold(EIGHT_B.to_string(), |text, (old, new)| {
        assert_eq!(text.matches(old).count(), 1, "{old}");
        text.replace(old, new)
    });
    Model::new(Config::read(&mut config(&text).expect("config.json")).expect("config"))
        .expect("graph")
}
