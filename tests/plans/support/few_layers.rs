//! A target's model with a few layers of each kind, for the tests that ask what more layers would
//! only repeat.
use super::as_started::quick;
use serde_json::{json, Value};

/// The published `config.json` `text` with four layers where it lists their kinds, three where the
/// first are dense, six where a drafter beside it reads the rows of three layers, and else two,
/// with one of them global where every sixth is. DeepSeek-V4's has a layer of each make
/// ([`quick`]).
pub fn few_layers(text: &str) -> Result<String, String> {
    let quick = quick(text)?;
    if quick != text {
        return Ok(quick);
    }
    let mut all: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let of = if all.get("text_config").is_some() {
        &mut all["text_config"]
    } else {
        &mut all
    };
    let n = if let Some(kinds) = of.get_mut("layer_types").and_then(Value::as_array_mut) {
        kinds.truncate(4);
        4
    } else if of.get("first_k_dense_replace").is_some() {
        3
    } else if of.get("drafter").is_some() {
        6
    } else {
        2
    };
    if of.get("sliding_window_pattern").is_some() {
        of["sliding_window_pattern"] = json!(2);
    }
    if of
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .is_none_or(|had| had <= n)
    {
        return Err(format!("no more than {n} layers"));
    }
    of["num_hidden_layers"] = json!(n);
    Ok(all.to_string())
}
