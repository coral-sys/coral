//! The entry by `model_type`: a Llama configuration opens, with its rotary table's words; another
//! family, no `model_type` and a key no part of the model reads are each refused by name.
use super::*;
use coral_plan_schema::config::model_for;
use std::collections::BTreeMap;

fn config(more: &[(&str, ConfigValue)]) -> ConfigReader {
    let int = |k: &str, n| (k.to_string(), ConfigValue::Int(n));
    let text = |k: &str, s: &str| (k.to_string(), ConfigValue::Text(s.to_string()));
    let mut m: BTreeMap<String, ConfigValue> = [
        text("model_type", "llama"),
        text("hidden_act", "silu"),
        text("torch_dtype", "float32"),
        int("hidden_size", 16),
        int("intermediate_size", 24),
        int("num_attention_heads", 2),
        int("num_key_value_heads", 1),
        int("num_hidden_layers", 2),
        int("vocab_size", 32),
        int("max_position_embeddings", 64),
        int("eos_token_id", 31),
        ("rms_norm_eps".to_string(), ConfigValue::Real(1e-5)),
        ("rope_theta".to_string(), ConfigValue::Real(10_000.0)),
    ]
    .into_iter()
    .collect();
    m.extend(more.iter().map(|(k, v)| (k.to_string(), v.clone())));
    ConfigReader::new(m)
}

#[test]
fn a_llama_configuration_opens_with_its_rotary_table() {
    let Ok(lm) = open(config(&[])) else {
        panic!("refused")
    };
    let t = lm.rope_table();
    assert_eq!((t.name, t.dtype, t.shape), ("rope.cos_sin", "F32", [64, 8]));
    assert_eq!(t.words, vec![64, 8, 10_000, 0, 0, 0, 0, 0, 1]);
    assert!(lm.reference().is_ok_and(|r| !r.data.weights.is_empty()));
}

#[test]
fn another_family_no_model_type_and_an_unread_key_are_refused() {
    let gemma = config(&[("model_type", ConfigValue::Text("gemma3".into()))]);
    assert!(matches!(open(gemma).err(), Some(ModelError::Unsupported(k, _)) if k == "model_type"));
    let mut m = BTreeMap::new();
    m.insert("hidden_size".to_string(), ConfigValue::Int(16));
    assert_eq!(
        open(ConfigReader::new(m)).err(),
        Some(ModelError::Missing("model_type".into()))
    );
    let extra = config(&[("sliding_window", ConfigValue::Int(4))]);
    assert_eq!(
        open(extra).err(),
        Some(ModelError::Unread(vec!["sliding_window".into()]))
    );
}

/// `model_for` over this crate's one family answers a configuration's `model_type` as [`open`]
/// does.
#[test]
fn the_family_found_by_its_model_type_is_the_one_that_opens() {
    let found = |mut c: ConfigReader| model_for(&[&Llama31], &mut c).map(|m| m.name());
    assert_eq!(found(config(&[])), Ok("Llama 3.1"));
    assert!(open(config(&[])).is_ok());
    let missing = ConfigReader::new(BTreeMap::from([(
        "hidden_size".to_string(),
        ConfigValue::Int(16),
    )]));
    let other = |v: ConfigValue| config(&[("model_type", v)]);
    let refused = [
        missing,
        other(ConfigValue::Text("gemma3".into())),
        other(ConfigValue::Int(1)),
        other(ConfigValue::Null),
    ];
    for c in refused {
        let why = open(c.clone()).err();
        assert!(why.is_some(), "{c:?} opens");
        assert_eq!(found(c).err(), why);
    }
}
