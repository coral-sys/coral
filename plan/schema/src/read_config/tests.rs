//! `config.json` into the reader: real files, every value kind, and each refusal by name.
use super::*;
use crate::config::ModelError;

const EIGHT_B: &[u8] = include_bytes!("llama31_8b.config.json");

fn refused(json: &str) -> &'static str {
    match read_config(json.as_bytes()) {
        Ok(_) => panic!("accepted: {json}"),
        Err(e) => e.what,
    }
}

#[test]
fn llama31_8b_config_reads() {
    let mut r = read_config(EIGHT_B).unwrap();
    assert_eq!(
        r.get("model_type"),
        Some(&ConfigValue::Text("llama".into()))
    );
    assert_eq!(r.size("hidden_size"), Ok(4096));
    assert_eq!(r.size("num_hidden_layers"), Ok(32));
    assert_eq!(
        r.get("rope_scaling.rope_type"),
        Some(&ConfigValue::Text("llama3".into()))
    );
    assert!(
        matches!(r.get("rms_norm_eps"), Some(ConfigValue::Real(x)) if (*x - 1e-5).abs() < 1e-12)
    );
}

#[test]
fn every_value_kind() {
    let json = r#" { "a": -12, "b": 1.5e-3, "c": true, "d": null, "e": [1, "x", false],
        "f": {"g": {"h": 0}}, "s": "q\"\\\/\b\f\n\r\té😀", "big": 1e300, "z": 0.0 } "#;
    let mut r = read_config(json.as_bytes()).unwrap();
    assert_eq!(r.get("a"), Some(&ConfigValue::Int(-12)));
    assert_eq!(r.get("b"), Some(&ConfigValue::Real(1.5e-3)));
    assert_eq!(r.get("c"), Some(&ConfigValue::Bool(true)));
    assert_eq!(r.get("d"), Some(&ConfigValue::Null));
    let list = vec![
        ConfigValue::Int(1),
        ConfigValue::Text("x".into()),
        ConfigValue::Bool(false),
    ];
    assert_eq!(r.get("e"), Some(&ConfigValue::List(list)));
    assert_eq!(r.get("f.g.h"), Some(&ConfigValue::Int(0)));
    assert_eq!(
        r.get("s"),
        Some(&ConfigValue::Text(
            "q\"\\/\u{8}\u{c}\n\r\t\u{e9}\u{1F600}".into()
        ))
    );
    assert_eq!(r.get("big"), Some(&ConfigValue::Real(1e300)));
    assert_eq!(r.get("z"), Some(&ConfigValue::Real(0.0)));
    assert!(read_config(b"{}").is_ok());
}

#[test]
fn each_refusal_names_what_is_wrong() {
    assert_eq!(refused("[1]"), "the file is not one JSON object");
    assert_eq!(refused(r#"{"a": 1,}"#), "a key is not a string");
    assert_eq!(refused(r#"{"a": [1,]}"#), "not a JSON value");
    assert_eq!(refused(r#"{"a": 1, "a": 2}"#), "a key given twice");
    assert_eq!(refused("{\"a\": 1} // note"), "text after the object");
    assert_eq!(refused(r#"{"a": 01}"#), "no ',' or '}' after a value");
    assert_eq!(refused(r#"{"a": 1"#), "no ',' or '}' after a value");
    assert_eq!(refused(r#"{"a": "x"#), "the file ends inside a string");
    assert_eq!(refused(r#"{"a": "\ud83d"}"#), "a lone high surrogate");
    assert_eq!(refused(r#"{"a": "\udc00"}"#), "a lone low surrogate");
    assert_eq!(refused(r#"{"a": "\q"}"#), "an unknown escape");
    assert_eq!(
        refused(r#"{"a": "\u+041"}"#),
        "a \\u escape that is not four hex digits"
    );
    assert_eq!(
        refused("{\"a\": \"\u{1}\"}"),
        "a control character inside a string"
    );
    assert_eq!(refused(r#"{"a": 1.}"#), "a fraction without digits");
    assert_eq!(refused(r#"{"a": 1e}"#), "an exponent without digits");
    assert_eq!(refused(r#"{"a": 1e999}"#), "a number out of range");
    assert_eq!(refused(r#"{"a": tru}"#), "not a JSON value");
    assert_eq!(refused(r#"{"a" 1}"#), "no ':' after a key");
    let deep = format!("{{\"a\": {}{}}}", "[".repeat(80), "]".repeat(80));
    assert_eq!(refused(&deep), "nested too deep");
}

/// A nested key and a dotted key that name one setting both read, and the reader refuses them when
/// it finishes, so neither value is dropped in silence.
#[test]
fn a_setting_given_nested_and_dotted_is_refused() {
    let c = read_config(br#"{"rope_scaling": {"factor": 8.0}, "rope_scaling.factor": 1.0}"#)
        .expect("read");
    assert_eq!(
        c.finish(),
        Err(ModelError::Twice(vec!["rope_scaling.factor".to_string()]))
    );
}

#[test]
fn an_error_says_where() {
    let Err(e) = read_config(br#"{"a": 1, "a": 2}"#) else {
        panic!("accepted")
    };
    assert_eq!((e.at, e.what), (9, "a key given twice"));
}
