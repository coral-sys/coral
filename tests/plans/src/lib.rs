//! Coral plan tests: a model's builder paired with laws, operators, kernel libraries and decode
//! rules. Outside the claim.
#![forbid(unsafe_code)]

use crate::libraries::{LmLaw, LmLibrary};
use coral_collections::ragged::Ragged;
use coral_plan_ir::plugin::Library;
use coral_plan_schema::config::{ConfigReader, ConfigValue};
use std::collections::BTreeMap;

pub mod admission;
pub mod authors;
pub mod block;
pub mod budget;
pub mod card_kernels;
pub mod checkpoint;
pub mod contracts;
pub mod deepseek;
pub mod deepseek4;
pub mod deepseek_h100;
pub mod fed;
pub mod folded;
pub mod gemma3;
pub mod gemma3_27b;
pub mod h100;
pub mod h100_files;
pub mod homes;
pub mod lasting;
pub mod libraries;
pub mod listed;
pub mod llama;
pub mod loads;
pub mod made_up;
pub mod moved;
pub mod passed;
pub mod picture;
pub mod picture_cpu;
pub mod picture_plan;
pub mod plain;
pub mod planted;
pub mod qwen36;
pub mod qwen36_h100;
pub mod read;
pub mod start;
pub mod tiny;
pub mod v4_slice;
pub mod wrong_launches;

/// What a capture of `n` ops asks for whose ops all run one after the other: each behind all before
/// it.
#[must_use]
pub fn one_after_the_other(n: usize) -> Ragged<usize> {
    let mut needs = Ragged::new();
    for j in 0..n {
        needs.push_row(&(0..j).collect::<Vec<_>>());
    }
    needs
}

/// The served library's operators: a test's plans meet the same list as a server's.
pub type Ops = <LmLibrary as Library>::Ops;

/// The number formats of the same library.
pub type Codecs = <LmLibrary as Library>::Codecs;

/// Its partition law.
pub type Law = LmLaw;

/// A configuration value from parsed JSON.
fn value(v: &serde_json::Value) -> ConfigValue {
    match v {
        serde_json::Value::Null => ConfigValue::Null,
        serde_json::Value::Bool(b) => ConfigValue::Bool(*b),
        serde_json::Value::Number(n) => match n.as_i64() {
            Some(i) => ConfigValue::Int(i),
            None => ConfigValue::Real(n.as_f64().unwrap_or(f64::NAN)),
        },
        serde_json::Value::String(s) => ConfigValue::Text(s.clone()),
        serde_json::Value::Array(a) => ConfigValue::List(a.iter().map(value).collect()),
        serde_json::Value::Object(m) => {
            ConfigValue::Map(m.iter().map(|(k, v)| (k.clone(), value(v))).collect())
        }
    }
}

/// A reader of the configuration in `text` (a `config.json`).
pub fn config(text: &str) -> Result<ConfigReader, String> {
    match serde_json::from_str::<serde_json::Value>(text).map_err(|e| e.to_string())? {
        serde_json::Value::Object(m) => {
            let map: BTreeMap<String, ConfigValue> =
                m.iter().map(|(k, v)| (k.clone(), value(v))).collect();
            Ok(ConfigReader::new(map))
        }
        _ => Err("a config.json holds an object".into()),
    }
}
